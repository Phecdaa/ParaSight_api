import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from app.config import Settings
from app.errors import AppError
from app.gradcam import compute_cam_from_features, overlay_gradcam
from app.services.annotation import draw_annotations
from app.services.image_utils import encode_data_uri
from app.services.segmentation import segment_cells
from app.services.yolo_detector import YoloSmearDetector

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Sistem ini adalah prototipe/alat bantu riset dan BUKAN pengganti "
    "diagnosis medis profesional. Konsultasikan hasil dengan tenaga medis."
)


@dataclass
class PredictionResult:
    prediction: str
    raw_sigmoid: float
    confidence: float
    threshold: float
    gradcam_base64: str
    disclaimer: str = DISCLAIMER
    mode: str = "single"


@dataclass
class CellPrediction:
    index: int
    bbox: list[int]
    prediction: str
    confidence: float
    raw_sigmoid: float
    threshold: float
    gradcam_base64: Optional[str] = None


@dataclass
class SmearResult:
    image_width: int
    image_height: int
    total_cells: int
    parasitized_count: int
    uninfected_count: int
    parasitemia_rate: float
    annotated_image_base64: str
    cells: list[CellPrediction] = field(default_factory=list)
    cells_truncated: bool = False
    message: Optional[str] = None
    disclaimer: str = DISCLAIMER
    mode: str = "smear"


class _LiteRTBackend:
    """Engine inferensi ringan berbasis LiteRT (~90 MB RAM, tanpa TensorFlow)."""

    def __init__(self, tflite_path: Path, head_path: Path):
        from ai_edge_litert.interpreter import Interpreter

        threads = max(1, int(os.getenv("LITERT_THREADS", "2")))
        self.interpreter = Interpreter(model_path=str(tflite_path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.inp_idx = self.interpreter.get_input_details()[0]["index"]
        self.out_idx = self.interpreter.get_output_details()[0]["index"]

        weights = np.load(head_path)
        self.kernel_1d = weights["kernel"].astype(np.float32).reshape(-1)
        self.bias = float(weights["bias"].reshape(-1)[0])

    def extract_one(self, rgb_224: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.expand_dims(rgb_224.astype(np.float32), axis=0)
        self.interpreter.set_tensor(self.inp_idx, x)
        self.interpreter.invoke()
        conv_out = self.interpreter.get_tensor(self.out_idx)[0].copy()  # (7, 7, 1280)
        pooled = conv_out.mean(axis=(0, 1))
        logit = float(np.dot(pooled, self.kernel_1d) + self.bias)
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
        return prob, conv_out


class _KerasBackend:
    """Fallback engine berbasis TensorFlow/Keras (untuk eksekusi lokal dari file .keras)."""

    def __init__(self, keras_path: Path, last_conv_layer_name: str):
        import tensorflow as tf

        model = tf.keras.models.load_model(keras_path, compile=False)
        self.rescaling = next(l for l in model.layers if isinstance(l, tf.keras.layers.Rescaling))
        try:
            base_model = model.get_layer("mobilenetv2_1.00_224")
        except ValueError:
            base_model = next(
                l for l in model.layers if isinstance(l, tf.keras.Model) and l is not model.layers[0]
            )
        dense = next(l for l in model.layers if isinstance(l, tf.keras.layers.Dense))
        kernel, bias = dense.get_weights()
        self.kernel_1d = kernel.astype(np.float32).reshape(-1)
        self.bias = float(bias.reshape(-1)[0])

        conv_output = base_model.get_layer(last_conv_layer_name).output
        self.extractor = tf.keras.Model(inputs=base_model.inputs, outputs=conv_output)

    def extract_one(self, rgb_224: np.ndarray) -> tuple[float, np.ndarray]:
        x = np.expand_dims(rgb_224.astype(np.float32), axis=0)
        x = self.rescaling(x)
        out = self.extractor(x, training=False)
        conv_tensor = out[0] if isinstance(out, (list, tuple)) else out
        conv_out = np.asarray(conv_tensor, dtype=np.float32)[0]
        pooled = conv_out.mean(axis=(0, 1))
        logit = float(np.dot(pooled, self.kernel_1d) + self.bias)
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
        return prob, conv_out


def load_model(settings: Settings) -> Any:
    tflite_path = settings.model_path.with_name("malaria_backbone.tflite")
    head_path = settings.model_path.with_name("head_weights.npz")

    if tflite_path.exists() and head_path.exists():
        logger.info("Menggunakan engine ringan LiteRT (Single-Cell): %s", tflite_path)
        return _LiteRTBackend(tflite_path, head_path)

    if settings.model_path.exists():
        logger.info("Menggunakan engine Keras (Single-Cell): %s", settings.model_path)
        return _KerasBackend(settings.model_path, settings.last_conv_layer_name)

    raise FileNotFoundError(
        f"Model tidak ditemukan baik di {tflite_path} maupun {settings.model_path}"
    )


class MalariaInferenceService:
    def __init__(self, backend: Any, settings: Settings):
        self.backend = backend
        self.settings = settings
        self._lock = threading.Lock()
        self._yolo_lock = threading.Lock()
        self.yolo_detector: Optional[YoloSmearDetector] = None

        if settings.yolo_model_path.exists():
            try:
                logger.info("Memuat detektor multi-sel YOLOv8n LiteRT: %s", settings.yolo_model_path)
                self.yolo_detector = YoloSmearDetector(
                    settings.yolo_model_path,
                    conf_thresh=settings.yolo_conf_threshold,
                    para_conf_thresh=settings.yolo_para_conf_threshold,
                    iou_thresh=settings.yolo_iou_threshold,
                )
            except Exception:
                logger.exception("Gagal memuat malaria_yolo.tflite; fallback ke segmentasi OpenCV")
                self.yolo_detector = None
        else:
            logger.info(
                "File %s belum tersedia; mode multi-sel menggunakan fallback OpenCV Watershed.",
                settings.yolo_model_path,
            )

    def warm_up(self) -> None:
        size = self.settings.input_size
        dummy = np.zeros((size, size, 3), dtype=np.uint8)
        with self._lock:
            self.backend.extract_one(dummy)
        if self.yolo_detector is not None:
            with self._yolo_lock:
                self.yolo_detector.warm_up()

    def _classify(self, raw: float) -> tuple[str, float]:
        if raw < self.settings.threshold:
            return "Parasitized", (1.0 - raw) * 100.0
        return "Uninfected", raw * 100.0

    # single mode
    def predict(self, rgb: np.ndarray) -> PredictionResult:
        try:
            with self._lock:
                raw, conv_out = self.backend.extract_one(rgb)
            raw = float(np.clip(raw, 0.0, 1.0))
            heatmap = compute_cam_from_features(
                conv_out,
                self.backend.kernel_1d,
                raw_prob=raw,
                threshold=self.settings.threshold,
            )
            overlay = overlay_gradcam(rgb, heatmap, alpha=self.settings.gradcam_alpha)
            gradcam_b64 = encode_data_uri(overlay, "PNG")
        except Exception:
            logger.exception("Inferensi / Grad-CAM single gagal")
            raise AppError(500, "INFERENCE_FAILED", "Terjadi kesalahan saat menjalankan prediksi.")

        label, conf = self._classify(raw)
        return PredictionResult(
            prediction=label,
            raw_sigmoid=raw,
            confidence=round(conf, 2),
            threshold=self.settings.threshold,
            gradcam_base64=gradcam_b64,
        )

    def _analyze_smear_yolo(self, rgb: np.ndarray) -> SmearResult:
        s = self.settings
        h, w = rgb.shape[:2]

        try:
            with self._yolo_lock:
                det = self.yolo_detector.detect(rgb, max_cells=s.max_smear_cells)  # type: ignore[union-attr]
        except Exception:
            logger.exception("Deteksi YOLOv8n gagal")
            raise AppError(500, "INFERENCE_FAILED", "Gagal menjalankan deteksi multi-sel YOLOv8n.")

        if not det.cells:
            return SmearResult(
                image_width=w,
                image_height=h,
                total_cells=0,
                parasitized_count=0,
                uninfected_count=0,
                parasitemia_rate=0.0,
                annotated_image_base64=encode_data_uri(rgb, "JPEG"),
                message=(
                    "Tidak ada sel darah merah yang terdeteksi. Pastikan gambar berupa foto mikroskopis "
                    "apusan darah yang fokus."
                ),
            )

        preds: list[CellPrediction] = [
            CellPrediction(
                index=i,
                bbox=list(c.bbox),
                prediction=c.prediction,
                confidence=c.confidence,
                raw_sigmoid=c.raw_sigmoid,
                threshold=s.threshold,
            )
            for i, c in enumerate(det.cells, start=1)
        ]

        # Grad-CAM untuk sel prioritas (sel Parasitized diutamakan)
        para = sorted(
            (i for i, p in enumerate(preds) if p.prediction == "Parasitized"),
            key=lambda i: -preds[i].confidence,
        )
        unin = sorted(
            (i for i, p in enumerate(preds) if p.prediction == "Uninfected"),
            key=lambda i: preds[i].confidence,
        )
        selected = (para + unin)[: s.smear_gradcam_max_cells]
        for idx_cell in selected:
            try:
                x1, y1, x2, y2 = preds[idx_cell].bbox
                patch = rgb[y1:y2, x1:x2]
                if patch.size == 0:
                    continue
                crop_224 = np.asarray(
                    Image.fromarray(patch).resize((s.input_size, s.input_size), Image.BILINEAR),
                    dtype=np.uint8,
                )
                with self._lock:
                    _, conv_out = self.backend.extract_one(crop_224)
                hm = compute_cam_from_features(
                    conv_out,
                    self.backend.kernel_1d,
                    raw_prob=preds[idx_cell].raw_sigmoid,
                    threshold=s.threshold,
                )
                ov = overlay_gradcam(crop_224, hm, alpha=s.gradcam_alpha)
                preds[idx_cell].gradcam_base64 = encode_data_uri(ov, "PNG")
            except Exception:
                logger.exception("Grad-CAM gagal untuk sel YOLO #%d", preds[idx_cell].index)

        total = len(preds)
        n_para = len(para)
        annotated = draw_annotations(rgb, [(p.index, tuple(p.bbox), p.prediction) for p in preds])

        return SmearResult(
            image_width=w,
            image_height=h,
            total_cells=total,
            parasitized_count=n_para,
            uninfected_count=total - n_para,
            parasitemia_rate=round(n_para / total * 100.0, 2) if total else 0.0,
            annotated_image_base64=encode_data_uri(annotated, "JPEG"),
            cells=preds,
            cells_truncated=det.truncated,
            message=(
                f"Terdeteksi {det.candidates_found} sel; ditampilkan {total} sel "
                f"(batas max_smear_cells={s.max_smear_cells})."
                if det.truncated
                else None
            ),
        )

    # smear mode
    def analyze_smear(self, rgb: np.ndarray) -> SmearResult:
        if self.yolo_detector is not None:
            return self._analyze_smear_yolo(rgb)

        s = self.settings
        h, w = rgb.shape[:2]

        # Fallback: Segmentasi OpenCV Watershed jika malaria_yolo.tflite belum tersedia
        try:
            seg = segment_cells(rgb, s)
        except Exception:
            logger.exception("Segmentasi gagal")
            raise AppError(500, "SEGMENTATION_FAILED", "Gagal memproses segmentasi sel pada citra apusan.")

        if not seg.cells:
            return SmearResult(
                image_width=w,
                image_height=h,
                total_cells=0,
                parasitized_count=0,
                uninfected_count=0,
                parasitemia_rate=0.0,
                annotated_image_base64=encode_data_uri(rgb, "JPEG"),
                message=(
                    "Tidak ada sel terdeteksi. Pastikan gambar berupa apusan darah yang fokus "
                    "dengan kontras sel yang jelas."
                ),
            )

        preds: list[CellPrediction] = []
        conv_maps: list[np.ndarray] = []
        try:
            with self._lock:
                for i, cell in enumerate(seg.cells, start=1):
                    raw, conv_out = self.backend.extract_one(cell.crop)
                    raw_f = float(np.clip(raw, 0.0, 1.0))
                    label, conf = self._classify(raw_f)
                    preds.append(
                        CellPrediction(
                            index=i,
                            bbox=list(cell.bbox),
                            prediction=label,
                            confidence=round(conf, 2),
                            raw_sigmoid=raw_f,
                            threshold=s.threshold,
                        )
                    )
                    conv_maps.append(conv_out)
        except Exception:
            logger.exception("Inferensi multi-sel gagal")
            raise AppError(500, "INFERENCE_FAILED", "Terjadi kesalahan saat menjalankan prediksi.")

        para = sorted(
            (i for i, p in enumerate(preds) if p.prediction == "Parasitized"),
            key=lambda i: -preds[i].confidence,
        )
        unin = sorted(
            (i for i, p in enumerate(preds) if p.prediction == "Uninfected"),
            key=lambda i: preds[i].confidence,
        )
        selected = (para + unin)[: s.smear_gradcam_max_cells]
        for idx_cell in selected:
            try:
                hm = compute_cam_from_features(
                    conv_maps[idx_cell],
                    self.backend.kernel_1d,
                    raw_prob=preds[idx_cell].raw_sigmoid,
                    threshold=s.threshold,
                )
                ov = overlay_gradcam(seg.cells[idx_cell].crop, hm, alpha=s.gradcam_alpha)
                preds[idx_cell].gradcam_base64 = encode_data_uri(ov, "PNG")
            except Exception:
                logger.exception("Grad-CAM gagal untuk sel #%d", preds[idx_cell].index)
        del conv_maps

        total = len(preds)
        n_para = len(para)
        annotated = draw_annotations(rgb, [(p.index, tuple(p.bbox), p.prediction) for p in preds])

        return SmearResult(
            image_width=w,
            image_height=h,
            total_cells=total,
            parasitized_count=n_para,
            uninfected_count=total - n_para,
            parasitemia_rate=round(n_para / total * 100.0, 2) if total else 0.0,
            annotated_image_base64=encode_data_uri(annotated, "JPEG"),
            cells=preds,
            cells_truncated=seg.truncated,
            message=(
                f"Terdeteksi {seg.candidates_found} kandidat sel; {total} sel dianalisis "
                f"(batas max_smear_cells={s.max_smear_cells})."
                if seg.truncated
                else None
            ),
        )
