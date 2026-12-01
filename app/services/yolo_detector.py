from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np

# Ukuran rata-rata sel eritrosit pada dataset pelatihan BBBC041 saat citra 1600x1200 di-letterbox ke 640x640
TARGET_TRAINING_CELL_PX = 40.0


@dataclass
class YoloCellBox:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) pada citra kerja
    prediction: str                  # "Parasitized" | "Uninfected"
    confidence: float                # 0.0 - 100.0
    raw_sigmoid: float               # 0.0 - 1.0 (< 0.5 Parasitized, >= 0.5 Uninfected)


@dataclass
class YoloDetectionResult:
    cells: list[YoloCellBox]
    candidates_found: int
    truncated: bool


def normalize_brightfield_smear(rgb: np.ndarray) -> np.ndarray:
    """
    Normalisasi kecerahan & white-balance foto mikroskop yang redup/underexposed
    (mis. latar abu-coklat RGB ~145) agar sesuai distribusi brightfield dataset BBBC041 & NIH
    (latar plasma putih-terang RGB ~232, 232, 236).
    """
    h, w = rgb.shape[:2]
    cy0, cy1 = h // 6, max(h // 6 + 1, (5 * h) // 6)
    cx0, cx1 = w // 6, max(w // 6 + 1, (5 * w) // 6)
    center = rgb[cy0:cy1, cx0:cx1]

    # Abaikan gambar berlatar hitam pekat (bukan brightfield)
    p90 = np.percentile(center.reshape(-1, 3), 90, axis=0).astype(np.float32)
    if float(p90.min()) < 75.0:
        return rgb

    target = np.array([232.0, 232.0, 236.0], dtype=np.float32)
    gain = np.clip(target / np.maximum(p90, 1.0), 0.90, 1.85)
    if float(np.max(np.abs(gain - 1.0))) < 0.04:
        return rgb

    return np.clip(rgb.astype(np.float32) * gain[None, None, :], 0.0, 255.0).astype(np.uint8)


def compute_giemsa_chromatin_mask(rgb_norm: np.ndarray, rbc_med_g: float) -> np.ndarray:
    """
    Deteksi piksel kromatin parasit Plasmodium pada pewarnaan Giemsa (mencakup rona
    biru-ungu maupun magenta-ungu) dengan membandingkan penurunan kanal Hijau terhadap
    median sitoplasma eritrosit sehat (rbc_med_g) serta dominasi kanal Biru-Ungu (B - G).
    Tahan terhadap bayangan tumpukan eritrosit sehat (yang tetap kemerahan dengan B - G kecil).
    """
    f = rgb_norm.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]

    g_drop = rbc_med_g - g
    bg_diff = b - g
    br_diff = b - r

    mask = (g_drop >= 40.0) & (bg_diff >= 22.0) & (br_diff >= -30.0) & (g <= 150.0)
    return mask.astype(np.uint8) * 255


def _iou_with_one(box: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xx1 = np.maximum(box[0], others[:, 0])
    yy1 = np.maximum(box[1], others[:, 1])
    xx2 = np.minimum(box[2], others[:, 2])
    yy2 = np.minimum(box[3], others[:, 3])

    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = max(1e-6, float((box[2] - box[0]) * (box[3] - box[1])))
    area_b = np.maximum(1e-6, (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]))

    union = area_a + area_b - inter
    iou = inter / np.maximum(union, 1e-6)
    iomin = inter / np.minimum(area_a, area_b)
    return iou, iomin


def _class_agnostic_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    cls_ids: np.ndarray,
    iou_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    NMS lintas kelas agar 1 sel fisik tidak mendapat 2 kotak ganda.
    Prioritaskan deteksi Parasitized (cls 0) bila ada kandidat tumpang tindih pada sel yang sama.
    """
    if len(boxes) == 0:
        return boxes, scores, cls_ids

    effective_rank = np.where(cls_ids == 0, scores + 0.15, scores)
    order = np.argsort(-effective_rank)

    keep_boxes: list[np.ndarray] = []
    keep_scores: list[float] = []
    keep_cls: list[int] = []

    while order.size > 0:
        idx = int(order[0])
        cur_box = boxes[idx].copy()
        cur_score = float(scores[idx])
        cur_cls = int(cls_ids[idx])

        if order.size == 1:
            keep_boxes.append(cur_box)
            keep_scores.append(cur_score)
            keep_cls.append(cur_cls)
            break

        rest = order[1:]
        iou, iomin = _iou_with_one(cur_box, boxes[rest])
        suppressed_mask = (iou > iou_thresh) | (iomin > 0.72)

        if cur_cls == 1 and np.any(suppressed_mask):
            sup_indices = rest[suppressed_mask]
            para_sup = sup_indices[cls_ids[sup_indices] == 0]
            if para_sup.size > 0:
                best_para = int(para_sup[np.argmax(scores[para_sup])])
                cur_cls = 0
                cur_score = float(scores[best_para])
                cur_box = boxes[best_para].copy()

        keep_boxes.append(cur_box)
        keep_scores.append(cur_score)
        keep_cls.append(cur_cls)

        order = rest[~suppressed_mask]

    return (
        np.stack(keep_boxes, axis=0),
        np.asarray(keep_scores, dtype=np.float32),
        np.asarray(keep_cls, dtype=np.int32),
    )


class YoloSmearDetector:
    """
    Detektor multi-sel ringan berbasis YOLOv8n LiteRT (.tflite).
    Dilengkapi Brightfield Exposure Normalization + Auto-Scale Calibration (~40px target).
    """

    def __init__(
        self,
        tflite_path: Path,
        conf_thresh: float = 0.25,
        para_conf_thresh: float = 0.16,
        iou_thresh: float = 0.45,
    ):
        from ai_edge_litert.interpreter import Interpreter

        threads = max(1, int(os.getenv("LITERT_THREADS", "2")))
        self.interpreter = Interpreter(model_path=str(tflite_path), num_threads=threads)
        self.interpreter.allocate_tensors()

        inp_detail = self.interpreter.get_input_details()[0]
        out_detail = self.interpreter.get_output_details()[0]
        self.inp_idx = int(inp_detail["index"])
        self.out_idx = int(out_detail["index"])
        self.inp_dtype = inp_detail["dtype"]

        inp_shape = [int(x) for x in inp_detail["shape"]]
        if len(inp_shape) == 4 and inp_shape[1] == 3:
            self.nchw = True
            self.img_size = inp_shape[2]
        else:
            self.nchw = False
            self.img_size = inp_shape[1]

        self.conf_thresh = conf_thresh
        self.para_conf_thresh = para_conf_thresh
        self.iou_thresh = iou_thresh

    def _preprocess(self, rgb: np.ndarray, zoom: float = 1.0) -> tuple[np.ndarray, float, int, int, int, int]:
        h0, w0 = rgb.shape[:2]
        base_scale = min(self.img_size / h0, self.img_size / w0)
        scale = base_scale * float(np.clip(zoom, 0.20, 1.0))
        nw = max(1, int(round(w0 * scale)))
        nh = max(1, int(round(h0 * scale)))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (nw, nh), interpolation=interp)

        canvas = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
        pad_x = (self.img_size - nw) // 2
        pad_y = (self.img_size - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        arr = canvas.astype(np.float32) / 255.0
        if self.nchw:
            arr = np.transpose(arr, (2, 0, 1))[None, ...]
        else:
            arr = arr[None, ...]

        return np.ascontiguousarray(arr, dtype=self.inp_dtype), scale, pad_x, pad_y, nw, nh

    def warm_up(self) -> None:
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        inp, _, _, _, _, _ = self._preprocess(dummy, zoom=1.0)
        self.interpreter.set_tensor(self.inp_idx, inp)
        self.interpreter.invoke()

    def _run_pass(
        self, rgb: np.ndarray, zoom: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        h0, w0 = rgb.shape[:2]
        inp, scale, pad_x, pad_y, nw, nh = self._preprocess(rgb, zoom=zoom)

        self.interpreter.set_tensor(self.inp_idx, inp)
        self.interpreter.invoke()
        raw_out = np.asarray(self.interpreter.get_tensor(self.out_idx), dtype=np.float32)

        mat = raw_out[0] if raw_out.ndim == 3 else raw_out
        if mat.shape[0] < mat.shape[1]:
            mat = mat.T  # (8400, 6)

        boxes_cxcywh = mat[:, :4].copy()
        cls_scores = mat[:, 4:6]
        if float(np.min(cls_scores)) < -0.05 or float(np.max(cls_scores)) > 1.05:
            cls_scores = 1.0 / (1.0 + np.exp(-np.clip(cls_scores, -60.0, 60.0)))

        para_scores = cls_scores[:, 0]
        unin_scores = cls_scores[:, 1]

        is_para = (para_scores >= self.para_conf_thresh) & (para_scores >= unin_scores * 0.50)
        is_unin = (~is_para) & (unin_scores >= self.conf_thresh)
        mask = is_para | is_unin

        empty = (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            0.0,
        )
        if not np.any(mask):
            return empty

        boxes_cxcywh = boxes_cxcywh[mask]
        cls_ids = np.where(is_para[mask], 0, 1).astype(np.int32)
        confs = np.where(cls_ids == 0, para_scores[mask], unin_scores[mask]).astype(np.float32)

        if float(np.max(boxes_cxcywh)) <= 2.0:
            boxes_cxcywh *= float(self.img_size)

        cx_640, cy_640 = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1]
        in_fov = (
            (cx_640 >= pad_x + 2)
            & (cx_640 <= pad_x + nw - 2)
            & (cy_640 >= pad_y + 2)
            & (cy_640 <= pad_y + nh - 2)
        )
        if not np.any(in_fov):
            return empty

        boxes_cxcywh = boxes_cxcywh[in_fov]
        confs = confs[in_fov]
        cls_ids = cls_ids[in_fov]

        med_side_640 = float(np.median(0.5 * (boxes_cxcywh[:, 2] + boxes_cxcywh[:, 3])))

        x1 = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5 - pad_x) / scale
        y1 = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5 - pad_y) / scale
        x2 = (boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5 - pad_x) / scale
        y2 = (boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5 - pad_y) / scale

        x1 = np.clip(x1, 0.0, float(w0))
        y1 = np.clip(y1, 0.0, float(h0))
        x2 = np.clip(x2, 0.0, float(w0))
        y2 = np.clip(y2, 0.0, float(h0))

        valid = ((x2 - x1) >= 6.0) & ((y2 - y1) >= 6.0)
        if not np.any(valid):
            return empty

        xyxy = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1)
        xyxy, confs, cls_ids = _class_agnostic_nms(xyxy, confs[valid], cls_ids[valid], self.iou_thresh)
        return xyxy, confs, cls_ids, med_side_640

    def detect(self, rgb_norm: np.ndarray, max_cells: int = 120) -> YoloDetectionResult:
        h0, w0 = rgb_norm.shape[:2]

        # Pass 1: skala penuh 640x640
        xyxy, confs, cls_ids, med_side_640 = self._run_pass(rgb_norm, zoom=1.0)

        # Auto-Scale Calibration untuk foto crop zoom dekat
        if len(xyxy) == 0:
            xyxy2, confs2, cls_ids2, _ = self._run_pass(rgb_norm, zoom=0.42)
            if len(xyxy2) > 0:
                xyxy, confs, cls_ids = xyxy2, confs2, cls_ids2
        elif med_side_640 > 54.0:
            opt_zoom = float(np.clip(TARGET_TRAINING_CELL_PX / med_side_640, 0.28, 0.75))
            xyxy2, confs2, cls_ids2, _ = self._run_pass(rgb_norm, zoom=opt_zoom)
            if len(xyxy2) > 0:
                all_boxes = np.concatenate([xyxy2, xyxy], axis=0)
                all_confs = np.concatenate([np.minimum(1.0, confs2 * 1.05), confs * 0.92], axis=0)
                all_cls = np.concatenate([cls_ids2, cls_ids], axis=0)
                xyxy, confs, cls_ids = _class_agnostic_nms(all_boxes, all_confs, all_cls, self.iou_thresh)

        found = int(len(xyxy))
        if found == 0:
            return YoloDetectionResult(cells=[], candidates_found=0, truncated=False)

        truncated = found > max_cells
        if truncated:
            priority = np.lexsort((-confs, cls_ids))[:max_cells]
            xyxy = xyxy[priority]
            confs = confs[priority]
            cls_ids = cls_ids[priority]

        bh = xyxy[:, 3] - xyxy[:, 1]
        band = max(8.0, float(np.median(bh)) * 0.75)
        cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
        cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
        order = np.lexsort((cx, np.floor(cy / band)))

        cells: list[YoloCellBox] = []
        for idx in order:
            bx1, by1, bx2, by2 = (
                int(round(xyxy[idx, 0])),
                int(round(xyxy[idx, 1])),
                int(round(xyxy[idx, 2])),
                int(round(xyxy[idx, 3])),
            )
            bx2 = max(bx1 + 1, min(w0, bx2))
            by2 = max(by1 + 1, min(h0, by2))

            c_id = int(cls_ids[idx])
            conf_01 = float(np.clip(confs[idx], 0.0, 1.0))
            if c_id == 0:
                label = "Parasitized"
                raw_sig = float(np.clip(0.5 * (1.0 - conf_01), 0.0, 0.49))
            else:
                label = "Uninfected"
                raw_sig = float(np.clip(0.5 + 0.5 * conf_01, 0.50, 1.0))

            cells.append(
                YoloCellBox(
                    bbox=(bx1, by1, bx2, by2),
                    prediction=label,
                    confidence=round(conf_01 * 100.0, 2),
                    raw_sigmoid=round(raw_sig, 4),
                )
            )

        return YoloDetectionResult(cells=cells, candidates_found=found, truncated=truncated)
