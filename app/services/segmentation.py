from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)

CORE_RATIO = 0.48
MIN_FILL_RATIO = 0.52
REL_AREA_MIN, REL_AREA_MAX = 0.42, 1.65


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


def _build_fov_and_binary_mask(rgb: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Buat mask biner sel menggunakan kombinasi Green-channel (sangat sensitif terhadap
    pewarnaan Giemsa & sitoplasma sel parasit yang pucat) + jarak warna CIELAB terhadap
    latar plasma, sambil mengabaikan vignette hitam di tepi lensa mikroskop.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    green = rgb[:, :, 1]
    blur_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    blur_g = cv2.GaussianBlur(green, (5, 5), 0)

    cy0, cy1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    cx0, cx1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center_p75 = float(np.percentile(blur_gray[cy0:cy1, cx0:cx1], 75))

    fov = np.full((h, w), 255, dtype=np.uint8)
    if center_p75 > 110.0:
        dark = (blur_gray < 40).astype(np.uint8)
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

        valid_g = blur_g[fov > 0]
        if valid_g.size < 64:
            return np.zeros((h, w), dtype=np.uint8), fov

        # 1. Otsu pada Green channel (jauh lebih kontras untuk eritrosit & parasit Giemsa)
        otsu_g, _ = cv2.threshold(
            valid_g.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        mask_g = (blur_g <= min(250.0, float(otsu_g) + 3.0)) & (fov > 0)

        # 2. Jarak warna CIELAB terhadap latar plasma agar sel parasit ber-sitoplasma pucat tetap tertangkap
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        bg_mask = (~mask_g) & (fov > 0)
        if np.count_nonzero(bg_mask) >= 64:
            bg_lab = np.median(lab[bg_mask], axis=0)
            dist_lab = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
            dist_u8 = np.clip(dist_lab * 2.5, 0, 255).astype(np.uint8)
            otsu_d, _ = cv2.threshold(
                dist_u8[fov > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            mask_lab = (dist_u8 >= max(12.0, float(otsu_d) * 0.88)) & (fov > 0)
            mask = np.where(mask_g | mask_lab, 255, 0).astype(np.uint8)
        else:
            mask = np.where(mask_g, 255, 0).astype(np.uint8)
    else:
        _, mask = cv2.threshold(blur_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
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


def _white_balance_for_nih(rgb: np.ndarray, bg_color: np.ndarray) -> np.ndarray:
    """
    Normalisasi white-balance pencahayaan mikroskop agar rona sitoplasma sel sesuai
    distribusi dataset pelatihan NIH (latar putih netral).
    """
    bg_f = bg_color.astype(np.float32)
    if float(bg_f.min()) < 115.0:
        return rgb
    target = float(np.clip(bg_f.max(), 220.0, 245.0))
    gain = np.clip(target / np.maximum(bg_f, 1.0), 0.80, 1.30)
    if float(np.max(np.abs(gain - 1.0))) < 0.02:
        return rgb
    return np.clip(rgb.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)


def _label_boxes(cell_labels: np.ndarray):
    w = cell_labels.shape[1]
    flat = cell_labels.ravel()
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


def _make_crop(
    rgb: np.ndarray,
    cell_labels: np.ndarray,
    label: int,
    box: tuple[int, int, int, int],
    pad_frac: float,
    mode: str,
    bg_color: np.ndarray,
    out_size: int,
) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    pad_x = int(round(bw * pad_frac))
    pad_y = int(round(bh * pad_frac))

    cx0, cy0 = max(x0 - pad_x, 0), max(y0 - pad_y, 0)
    cx1, cy1 = min(x1 + 1 + pad_x, w), min(y1 + 1 + pad_y, h)

    patch = rgb[cy0:cy1, cx0:cx1].copy()
    fill = np.zeros(3, np.uint8) if mode == "black" else bg_color
    if mode != "keep":
        region = cell_labels[cy0:cy1, cx0:cx1] == label
        if min(bw, bh) >= 48:
            region_u8 = cv2.erode(
                region.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1,
            )
            if np.count_nonzero(region_u8) >= 0.7 * np.count_nonzero(region):
                region = region_u8 > 0
        patch[~region] = fill
        ry, rx = np.nonzero(region)
        if ry.size:
            patch = patch[ry.min() : ry.max() + 1, rx.min() : rx.max() + 1]

    pil_crop = Image.fromarray(patch).resize((out_size, out_size), Image.BILINEAR)
    return np.asarray(pil_crop, dtype=np.uint8)


def segment_cells(rgb: np.ndarray, s: "Settings") -> SegmentationResult:
    h, w = rgb.shape[:2]
    img_area = h * w

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.std()) < s.smear_min_contrast:
        return _empty()

    k = max(3, int(round(min(h, w) / 220))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    mask, fov = _build_fov_and_binary_mask(rgb, kernel)
    if np.count_nonzero(mask) == 0:
        return _empty()

    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    filled = _fill_cell_holes(mask, max_hole_area=0.025 * img_area)
    if np.count_nonzero(filled) == 0:
        return _empty()

    # Tahap 1: estimasi kasar radius tipikal sel (r_typ)
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    win_coarse = max(7, int(round(min(h, w) / 36))) | 1
    local_max1 = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win_coarse, win_coarse)))
    peaks = dist[(dist == local_max1) & (dist > 2.0)]
    if peaks.size:
        ref = float(np.percentile(peaks, 75))
        valid_peaks = peaks[peaks >= 0.30 * ref]
        r_typ = float(np.median(valid_peaks)) if valid_peaks.size else float(np.median(peaks))
    else:
        r_typ = float(dist.max())
    if r_typ <= 1.5:
        return _empty()

    # Tahap 2: jendela pemisah 0.85 * r_typ agar pasangan sel bertumpuk tetap terbelah menjadi 2 sel
    win_adapt = max(7, int(round(0.85 * r_typ))) | 1
    local_max2 = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win_adapt, win_adapt)))
    seed_peaks = ((dist == local_max2) & (dist >= CORE_RATIO * r_typ)).astype(np.uint8) * 255
    core = cv2.dilate(
        seed_peaks,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(0.32 * r_typ)) | 1),) * 2),
    )
    core = cv2.bitwise_and(core, filled)

    n_core, core_lbl = cv2.connectedComponents(core)
    if n_core <= 1:
        return _empty()

    # Watershed memisahkan sel bersentuhan
    try:
        markers = core_lbl.astype(np.int32) + 1
        sure_bg = cv2.dilate(filled, kernel)
        markers[(sure_bg > 0) & (core == 0)] = 0
        markers = cv2.watershed(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)
    except cv2.error:
        logger.warning("Watershed gagal; fallback ke connected components", exc_info=True)
        _, lbl = cv2.connectedComponents(filled)
        markers = np.where(lbl > 0, lbl + 1, 1).astype(np.int32)

    cell_labels = np.where((markers >= 2) & (filled > 0), markers, 0).astype(np.int32)

    boxes = _label_boxes(cell_labels)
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
    rgb_norm = _white_balance_for_nih(rgb, bg_color)

    cells: list[CellCandidate] = []
    for i in cand:
        box = (int(x0[i]), int(y0[i]), int(x1[i]), int(y1[i]))
        crop = _make_crop(
            rgb_norm,
            cell_labels,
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
