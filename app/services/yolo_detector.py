from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np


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
    Jika ada kotak kecil yang terkurung di dalam kotak sel (IoMin > 0.78) dan salah satunya
    berlabel Parasitized (0) dengan skor memadai, label Parasitized dipertahankan.
    """
    if len(boxes) == 0:
        return boxes, scores, cls_ids

    order = np.argsort(-scores)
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
        suppressed_mask = (iou > iou_thresh) | (iomin > 0.78)

        # Jika ada kandidat tumpang tindih di sel yang sama yang mendeteksi Parasitized kuat, prioritaskan Parasitized
        if cur_cls == 1 and np.any(suppressed_mask):
            sup_indices = rest[suppressed_mask]
            para_sup = sup_indices[cls_ids[sup_indices] == 0]
            if para_sup.size > 0:
                best_para = int(para_sup[np.argmax(scores[para_sup])])
                if float(scores[best_para]) >= 0.30:
                    cur_cls = 0
                    cur_score = float(scores[best_para])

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
    Mendukung otomatis layout NCHW (litert-torch) maupun NHWC (onnx2tf).
    Kelas:
      0 -> Parasitized
      1 -> Uninfected
    """

    def __init__(self, tflite_path: Path, conf_thresh: float = 0.25, iou_thresh: float = 0.45):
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
        self.iou_thresh = iou_thresh

    def _preprocess(self, rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h0, w0 = rgb.shape[:2]
        scale = min(self.img_size / h0, self.img_size / w0)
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

        return np.ascontiguousarray(arr, dtype=self.inp_dtype), scale, pad_x, pad_y

    def warm_up(self) -> None:
        dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        inp, _, _, _ = self._preprocess(dummy)
        self.interpreter.set_tensor(self.inp_idx, inp)
        self.interpreter.invoke()

    def detect(self, rgb: np.ndarray, max_cells: int = 120) -> YoloDetectionResult:
        h0, w0 = rgb.shape[:2]
        inp, scale, pad_x, pad_y = self._preprocess(rgb)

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

        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_scores)), cls_ids]

        mask = confs >= self.conf_thresh
        if not np.any(mask):
            return YoloDetectionResult(cells=[], candidates_found=0, truncated=False)

        boxes_cxcywh = boxes_cxcywh[mask]
        confs = confs[mask]
        cls_ids = cls_ids[mask]

        # Deteksi otomatis apakah koordinat ternormalisasi [0..1] atau sudah skala piksel [0..img_size]
        if float(np.max(boxes_cxcywh)) <= 2.0:
            boxes_cxcywh *= float(self.img_size)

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
            return YoloDetectionResult(cells=[], candidates_found=0, truncated=False)

        xyxy = np.stack([x1[valid], y1[valid], x2[valid], y2[valid]], axis=1)
        confs = confs[valid]
        cls_ids = cls_ids[valid]

        xyxy, confs, cls_ids = _class_agnostic_nms(xyxy, confs, cls_ids, self.iou_thresh)
        found = int(len(xyxy))
        if found == 0:
            return YoloDetectionResult(cells=[], candidates_found=0, truncated=False)

        truncated = found > max_cells
        if truncated:
            # Utamakan sel Parasitized (cls 0) lalu confidence tertinggi agar parasit tidak pernah terpotong
            priority = np.lexsort((-confs, cls_ids))[:max_cells]
            xyxy = xyxy[priority]
            confs = confs[priority]
            cls_ids = cls_ids[priority]

        # Urutkan nomor sel dari atas ke bawah, kiri ke kanan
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
                # Petakan ke rentang [0.0, 0.49] agar konsisten dengan konvensi < 0.5 = Parasitized
                raw_sig = float(np.clip(0.5 * (1.0 - conf_01), 0.0, 0.49))
            else:
                label = "Uninfected"
                # Petakan ke rentang [0.50, 1.0] agar konsisten dengan konvensi >= 0.5 = Uninfected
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
