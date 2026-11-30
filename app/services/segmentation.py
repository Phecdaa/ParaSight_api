from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)

CORE_RATIO = 0.55
MIN_FILL_RATIO = 0.42
REL_AREA_MIN, REL_AREA_MAX = 0.35, 2.15


@dataclass
class CellCandidate:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 (x2/y2 eksklusif)
    area: int
    crop: np.ndarray  # (out, out, 3) RGB uint8


@dataclass
class SegmentationResult:
    cells: list[CellCandidate]
    candidates_found: int
    truncated: bool


def _empty() -> SegmentationResult:
    return SegmentationResult(cells=[], candidates_found=0, truncated=False)


def _build_fov_and_binary_mask(gray: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Buat mask biner sel sekaligus mengabaikan vignette hitam di tepi lensa mikroskop.
    Mendukung apusan darah berlatar terang (standar Giemsa) maupun berlatar gelap.
    """
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    cy0, cy1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    cx0, cx1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center_p75 = float(np.percentile(blur[cy0:cy1, cx0:cx1], 75))

    fov = np.full((h, w), 255, dtype=np.uint8)
    if center_p75 > 110.0:
        # Deteksi area gelap pekat yang menempel di bingkai luar (vignette lensa mikroskop)
        dark = (blur < 40).astype(np.uint8)
        n_lbl, lbl = cv2.connectedComponents(dark)
        if n_lbl > 1:
            border_labels = np.unique(
                np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])
            )
            border_labels = border_labels[border_labels > 0]
            if border_labels.size:
                vignette = np.isin(lbl, border_labels)
                fov[vignette] = 0
                fov = cv2.erode(fov, kernel, iterations=2)

        valid_px = blur[fov > 0]
        if valid_px.size < 64:
            return np.zeros_like(gray), fov

        otsu_val, _ = cv2.threshold(
            valid_px.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        mask = np.where((blur <= otsu_val) & (fov > 0), 255, 0).astype(np.uint8)
    else:
        # Latar gelap (mis. kolase sel berlatar hitam)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.count_nonzero(mask) / (h * w) > 0.75:
            mask = cv2.bitwise_not(mask)

    return mask, fov


def _fill_cell_holes(mask: np.ndarray, max_hole_area: float) -> np.ndarray:
    """Isi lubang kecil di tengah sel (central pallor) tanpa menutup celah latar antar-sel."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return np.zeros_like(mask)

    filled = np.zeros_like(mask)
    hier = hierarchy[0]
    for i, cnt in enumerate(contours):
        if hier[i][3] == -1:
            cv2.drawContours(filled, contours, i, 255, thickness=cv2.FILLED)

    for i, cnt in enumerate(contours):
        if hier[i][3] != -1 and cv2.contourArea(cnt) > max_hole_area:
            cv2.drawContours(filled, contours, i, 0, thickness=cv2.FILLED)

    return filled


def _label_boxes(markers: np.ndarray):
    w = markers.shape[1]
    flat = markers.ravel()
    idx = np.flatnonzero(flat >= 2)
    if idx.size == 0:
        return None
    lab = flat[idx]
    order = np.argsort(lab, kind="stable")
    lab_s, idx_s = lab[order], idx[order]
    ys, xs = np.divmod(idx_s, w)
    starts = np.flatnonzero(np.r_[True, lab_s[1:] != lab_s[:-1]])
    labels = lab_s[starts]
    areas = np.diff(np.r_[starts, lab_s.size])
    x0 = np.minimum.reduceat(xs, starts)
    x1 = np.maximum.reduceat(xs, starts)
    y0 = np.minimum.reduceat(ys, starts)
    y1 = np.maximum.reduceat(ys, starts)
    return labels, areas, x0, y0, x1, y1


def _make_crop(rgb, markers, label, box, pad_frac, mode, bg_color, out_size) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    side = max(8, int(round(max(bw, bh) * (1.0 + 2.0 * pad_frac))))
    cx, cy = (x0 + x1 + 1) / 2.0, (y0 + y1 + 1) / 2.0
    sx0, sy0 = int(round(cx - side / 2.0)), int(round(cy - side / 2.0))

    cx0, cy0 = max(sx0, 0), max(sy0, 0)
    cx1, cy1 = min(sx0 + side, w), min(sy0 + side, h)
    patch = rgb[cy0:cy1, cx0:cx1].copy()

    fill = np.zeros(3, np.uint8) if mode == "black" else bg_color
    if mode != "keep":
        region = (markers[cy0:cy1, cx0:cx1] == label).astype(np.uint8)
        dil_k = max(3, int(round(side / 28))) | 1
        region = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)))
        patch[region == 0] = fill

    canvas = np.empty((side, side, 3), np.uint8)
    canvas[:] = fill
    canvas[cy0 - sy0 : cy0 - sy0 + patch.shape[0], cx0 - sx0 : cx0 - sx0 + patch.shape[1]] = patch
    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (out_size, out_size), interpolation=interp)


def segment_cells(rgb: np.ndarray, s: "Settings") -> SegmentationResult:
    h, w = rgb.shape[:2]
    img_area = h * w

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.std()) < s.smear_min_contrast:
        return _empty()

    k = max(3, int(round(min(h, w) / 200))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    mask, fov = _build_fov_and_binary_mask(gray, kernel)
    if np.count_nonzero(mask) == 0:
        return _empty()

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    filled = _fill_cell_holes(mask, max_hole_area=0.025 * img_area)
    if np.count_nonzero(filled) == 0:
        return _empty()

    # Inti sel via distance transform (tahan terhadap outlier sel darah putih besar)
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    win = max(7, int(round(min(h, w) / 36))) | 1
    local_max = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
    peaks = dist[(dist == local_max) & (dist > 2.0)]
    if peaks.size:
        ref = float(np.percentile(peaks, 75))
        valid_peaks = peaks[peaks >= 0.25 * ref]
        r_typ = float(np.median(valid_peaks)) if valid_peaks.size else float(np.median(peaks))
    else:
        r_typ = float(dist.max())
    if r_typ <= 1.5:
        return _empty()

    core = (dist >= CORE_RATIO * r_typ).astype(np.uint8) * 255
    n_core, core_lbl = cv2.connectedComponents(core)
    if n_core <= 1:
        return _empty()

    # Watershed untuk memisahkan sel yang saling bersentuhan
    try:
        markers = core_lbl.astype(np.int32) + 1
        sure_bg = cv2.dilate(filled, kernel)
        markers[(sure_bg > 0) & (core == 0)] = 0
        markers = cv2.watershed(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)
    except cv2.error:
        logger.warning("Watershed gagal; fallback ke connected components", exc_info=True)
        _, lbl = cv2.connectedComponents(filled)
        markers = np.where(lbl > 0, lbl + 1, 1).astype(np.int32)

    boxes = _label_boxes(markers)
    if boxes is None:
        return _empty()
    labels, areas, x0, y0, x1, y1 = boxes
    bw, bh = x1 - x0 + 1, y1 - y0 + 1

    fov_area = max(1, int(np.count_nonzero(fov)))
    keep = (areas >= s.smear_min_area_frac * fov_area) & (areas <= s.smear_max_area_frac * fov_area)
    ar = s.smear_max_aspect_ratio
    keep &= (bw / bh <= ar) & (bh / bw <= ar)
    keep &= (areas / (bw * bh)) >= MIN_FILL_RATIO
    if keep.sum() >= 5:
        med = float(np.median(areas[keep]))
        keep &= (areas >= REL_AREA_MIN * med) & (areas <= REL_AREA_MAX * med)

    touches = (x0 <= 1) | (y0 <= 1) | (x1 >= w - 2) | (y1 >= h - 2)
    if (keep & ~touches).any():
        keep &= ~touches

    cand = np.flatnonzero(keep)
    found = int(cand.size)
    if found == 0:
        return _empty()

    truncated = found > s.max_smear_cells
    if truncated:
        med = float(np.median(areas[cand]))
        cand = cand[np.argsort(np.abs(areas[cand] - med))[: s.max_smear_cells]]

    band = max(1.0, float(np.median(bh[cand])))
    cyc = (y0[cand] + y1[cand] + 1) / 2.0
    cxc = (x0[cand] + x1[cand] + 1) / 2.0
    cand = cand[np.lexsort((cxc, np.floor(cyc / band)))]

    bg_px = rgb[(filled == 0) & (fov > 0)]
    bg_color = np.median(bg_px, axis=0).astype(np.uint8) if bg_px.size else np.full(3, 255, np.uint8)

    cells: list[CellCandidate] = []
    for i in cand:
        box = (int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i]))
        crop = _make_crop(
            rgb,
            markers,
            int(labels[i]),
            box,
            s.smear_crop_padding,
            s.smear_crop_background,
            bg_color,
            s.input_size,
        )
        cells.append(
            CellCandidate(
                bbox=(box[0], box[1], box[2] + 1, box[3] + 1),
                area=int(areas[i]),
                crop=crop,
            )
        )

    return SegmentationResult(cells=cells, candidates_found=found, truncated=truncated)
