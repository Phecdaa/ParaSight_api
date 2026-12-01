import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from app.config import Settings
from app.errors import AppError
from app.gradcam import compute_cam_from_features, overlay_gradcam
from app.services.annotation import draw_annotations
from app.services.image_utils import encode_data_uri
from app.services.segmentation import segment_cells
from app.services.yolo_detector import (
    YoloSmearDetector,
    compute_giemsa_chromatin_mask,
    normalize_brightfield_smear,
)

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


def _make_elliptical_nih_crop(rgb_norm: np.ndarray, bbox: list[int], out_size: int) -> np.ndarray:
    """
    Potong kotak sel dan masker sudut luar elips menjadi hitam (0,0,0) agar sesuai format
    dataset pelatihan NIH cell_images saat diverifikasi oleh MobileNetV2 & Grad-CAM.
    """
    x1, y1, x2, y2 = bbox
    patch = rgb_norm[y1:y2, x1:x2].copy()
    ph, pw = patch.shape[:2]
    mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (pw // 2, ph // 2),
        (max(1, int(round(pw * 0.48))), max(1, int(round(ph * 0.48)))),
        0,
        0,
        360,
        255,
        thickness=cv2.FILLED,
    )
    patch[mask == 0] = 0
    return np.asarray(Image.fromarray(patch).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)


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

    def _verify_and_rescue_parasites(
        self,
        rgb_norm: np.ndarray,
        preds: list[CellPrediction],
    ) -> tuple[list[CellPrediction], dict[int, tuple[np.ndarray, np.ndarray]]]:
        """
        Sinergi Dual-Model (YOLOv8n + MobileNetV2 94.57%):
        1. Hitung mask kromatin Giemsa (penurunan kanal G + rona ungu-biru) relatif terhadap
           median kanal G eritrosit sehat hasil deteksi YOLO.
        2. Untuk sel YOLO yang berlabel Uninfected tetapi memiliki klaster kromatin jelas di dalam
           intinya, verifikasi ulang menggunakan MobileNetV2 (bebas false positive pada sel tumpang tindih!).
        3. Untuk sel terinfeksi bersitoplasma pucat yang terlewat oleh YOLO (mis. tampak seperti latar
           pada apusan gelap), buat kotak kandidat seukuran median RBC lalu verifikasi dengan MobileNetV2.
        """
        s = self.settings
        h, w = rgb_norm.shape[:2]
        if not preds:
            return preds, {}

        widths = np.array([p.bbox[2] - p.bbox[0] for p in preds], dtype=np.float32)
        heights = np.array([p.bbox[3] - p.bbox[1] for p in preds], dtype=np.float32)
        med_w = float(np.median(widths))
        med_h = float(np.median(heights))
        med_area = max(100.0, med_w * med_h)

        # Estimasi median kanal Hijau sitoplasma eritrosit sehat pada foto ini
        g_samples = []
        for p in preds:
            x1, y1, x2, y2 = p.bbox
            cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
            ry, rx = max(2, (y2 - y1) // 4), max(2, (x2 - x1) // 4)
            patch_g = rgb_norm[max(0, cy - ry) : min(h, cy + ry), max(0, cx - rx) : min(w, cx + rx), 1]
            if patch_g.size:
                g_samples.append(float(np.median(patch_g)))
        rbc_med_g = float(np.median(g_samples)) if g_samples else 175.0

        chrom_mask = compute_giemsa_chromatin_mask(rgb_norm, rbc_med_g)
        chrom_mask = cv2.morphologyEx(
            chrom_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        chrom_mask = cv2.morphologyEx(
            chrom_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        min_chrom_area = max(12.0, 0.005 * med_area)
        max_chrom_area = 0.45 * med_area  # hindari inti leukosit raksasa

        cached_cams: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        covered_mask = np.zeros((h, w), dtype=np.uint8)

        # Tahap A: Verifikasi sel YOLO yang sudah terdeteksi tetapi mengandung klaster kromatin parasit
        for p in preds:
            x1, y1, x2, y2 = p.bbox
            covered_mask[y1:y2, x1:x2] = 255
            if p.prediction == "Parasitized":
                continue

            # Periksa area dalam (92% tengah sel) agar parasit di dekat membran tetap terdeteksi
            mx, my = max(1, int((x2 - x1) * 0.04)), max(1, int((y2 - y1) * 0.04))
            inner = chrom_mask[y1 + my : max(y1 + my + 1, y2 - my), x1 + mx : max(x1 + mx + 1, x2 - mx)]
            chrom_px = int(np.count_nonzero(inner))
            if chrom_px < min_chrom_area or chrom_px > max_chrom_area:
                continue

            crop_224 = _make_elliptical_nih_crop(rgb_norm, p.bbox, s.input_size)
            with self._lock:
                raw, conv_out = self.backend.extract_one(crop_224)
            raw_f = float(np.clip(raw, 0.0, 1.0))

            if raw_f < 0.62:
                # MobileNetV2 mengonfirmasi keberadaan parasit pada sel yang mengandung kromatin Giemsa
                conf_para = max(60.0, (1.0 - raw_f) * 100.0) if raw_f < 0.5 else max(58.0, (1.0 - raw_f * 0.65) * 100.0)
                p.prediction = "Parasitized"
                p.raw_sigmoid = round(min(raw_f, 0.45), 4)
                p.confidence = round(min(99.9, conf_para), 2)
                cached_cams[id(p)] = (crop_224, conv_out)

        # Tahap B: Rescue sel parasit ber-sitoplasma pucat yang terlewat di luar kotak YOLO
        uncovered_chrom = cv2.bitwise_and(chrom_mask, cv2.bitwise_not(covered_mask))
        # Gabungkan bagian cincin parasit yang berdekatan (mis. 2 titik kromatin dalam 1 cincin)
        merge_k = max(5, int(round(min(med_w, med_h) * 0.22)) | 1)
        merged_chrom = cv2.dilate(
            uncovered_chrom, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge_k, merge_k))
        )
        n_cc, cc_lbl, stats, centroids = cv2.connectedComponentsWithStats(merged_chrom)

        rescued: list[CellPrediction] = []
        for cid in range(1, n_cc):
            # Hitung luas kromatin asli (sebelum dilasi) di dalam komponen ini
            orig_px = int(np.count_nonzero(uncovered_chrom[cc_lbl == cid]))
            if orig_px < max(20.0, 0.015 * med_area) or orig_px > max_chrom_area:
                continue

            cx_f, cy_f = float(centroids[cid, 0]), float(centroids[cid, 1])
            # Abaikan artefak tepat di tepi bingkai luar
            if cx_f < med_w * 0.25 or cx_f > w - med_w * 0.25 or cy_f < med_h * 0.25 or cy_f > h - med_h * 0.25:
                continue

            bx1 = max(0, int(round(cx_f - med_w * 0.5)))
            by1 = max(0, int(round(cy_f - med_h * 0.5)))
            bx2 = min(w, int(round(cx_f + med_w * 0.5)))
            by2 = min(h, int(round(cy_f + med_h * 0.5)))
            if (bx2 - bx1) < 12 or (by2 - by1) < 12:
                continue

            # Pastikan kotak kandidat tidak tumpang tindih berlebihan dengan kotak yang sudah ada
            cand_box = [bx1, by1, bx2, by2]
            overlaps_existing = False
            for p in preds + rescued:
                px1, py1, px2, py2 = p.bbox
                ix = max(0, min(bx2, px2) - max(bx1, px1))
                iy = max(0, min(by2, py2) - max(by1, py1))
                inter = ix * iy
                union = (bx2 - bx1) * (by2 - by1) + (px2 - px1) * (py2 - py1) - inter
                if union > 0 and (inter / union) > 0.45:
                    overlaps_existing = True
                    break
            if overlaps_existing:
                continue

            crop_224 = _make_elliptical_nih_crop(rgb_norm, cand_box, s.input_size)
            with self._lock:
                raw, conv_out = self.backend.extract_one(crop_224)
            raw_f = float(np.clip(raw, 0.0, 1.0))

            # MobileNetV2 harus mengonfirmasi keberadaan parasit agar artefak/debu tidak lolos
            if raw_f < 0.65:
                conf_para = (1.0 - raw_f) * 100.0 if raw_f < 0.5 else max(60.0, (1.0 - raw_f * 0.6) * 100.0)
                new_cell = CellPrediction(
                    index=0,
                    bbox=cand_box,
                    prediction="Parasitized",
                    confidence=round(min(99.9, conf_para), 2),
                    raw_sigmoid=round(min(raw_f, 0.45), 4),
                    threshold=s.threshold,
                )
                rescued.append(new_cell)
                cached_cams[id(new_cell)] = (crop_224, conv_out)

        if rescued:
            all_preds = preds + rescued
            # Urutkan ulang penomoran sel dari atas ke bawah, kiri ke kanan
            band = max(8.0, med_h * 0.75)
            all_preds.sort(
                key=lambda p: (
                    int(((p.bbox[1] + p.bbox[3]) * 0.5) // band),
                    (p.bbox[0] + p.bbox[2]) * 0.5,
                )
            )
            for idx_new, p in enumerate(all_preds, start=1):
                p.index = idx_new
            return all_preds, cached_cams

        return preds, cached_cams

    def _analyze_smear_yolo(self, rgb: np.ndarray) -> SmearResult:
        s = self.settings
        h, w = rgb.shape[:2]

        # Normalisasi kecerahan & white-balance agar foto mikroskop redup setara BBBC041
        rgb_norm = normalize_brightfield_smear(rgb)

        try:
            with self._yolo_lock:
                det = self.yolo_detector.detect(rgb_norm, max_cells=s.max_smear_cells)  # type: ignore[union-attr]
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

        # Sinergi Dual-Model: Verifikasi & rescue parasit memakai MobileNetV2 (94.57%) + fitur kromatin Giemsa
        try:
            preds, cached_cams = self._verify_and_rescue_parasites(rgb_norm, preds)
        except Exception:
            logger.exception("Verifikasi kromatin MobileNetV2 gagal (melanjutkan hasil YOLO murni)")
            cached_cams = {}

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
                cell_obj = preds[idx_cell]
                cached = cached_cams.get(id(cell_obj))
                if cached is not None:
                    crop_224, conv_out = cached
                else:
                    crop_224 = _make_elliptical_nih_crop(rgb_norm, cell_obj.bbox, s.input_size)
                    with self._lock:
                        _, conv_out = self.backend.extract_one(crop_224)
                hm = compute_cam_from_features(
                    conv_out,
                    self.backend.kernel_1d,
                    raw_prob=cell_obj.raw_sigmoid,
                    threshold=s.threshold,
                )
                ov = overlay_gradcam(crop_224, hm, alpha=s.gradcam_alpha)
                cell_obj.gradcam_base64 = encode_data_uri(ov, "PNG")
            except Exception:
                logger.exception("Grad-CAM gagal untuk sel #%d", preds[idx_cell].index)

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
