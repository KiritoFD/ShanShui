"""Extract painting core (M), void/cloud/water (V), solid/rock/tree (F), and seal/border (X) masks."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class RegionMasks:
    core_m: np.ndarray        # bool (H, W)
    void_v: np.ndarray        # bool (H, W)
    solid_f: np.ndarray       # bool (H, W)
    exclude_x: np.ndarray     # bool (H, W)
    y_paper: float
    paper_uncertainty: float
    coverage_m: float
    coverage_v: float
    coverage_f: float
    valid_flag: bool


def resize_keep_aspect(rgb_u8: np.ndarray, max_edge: int = 512) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    m = max(h, w)
    if m <= max_edge:
        return rgb_u8
    scale = max_edge / float(m)
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)


def _detect_border_mask(rgb_u8: np.ndarray) -> np.ndarray:
    """Detect uniform mounting borders along image edges."""
    h, w = rgb_u8.shape[:2]
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad = gx + gy

    border = np.zeros((h, w), dtype=bool)
    max_b_y = max(2, int(0.08 * h))
    max_b_x = max(2, int(0.08 * w))

    # Top / bottom uniform strips
    for y in range(max_b_y):
        if grad[y, :].mean() < 0.025 and gray[y, :].std() < 0.04:
            border[y, :] = True
        else:
            break
    for y in range(h - 1, h - 1 - max_b_y, -1):
        if grad[y, :].mean() < 0.025 and gray[y, :].std() < 0.04:
            border[y, :] = True
        else:
            break
    for x in range(max_b_x):
        if grad[:, x].mean() < 0.025 and gray[:, x].std() < 0.04:
            border[:, x] = True
        else:
            break
    for x in range(w - 1, w - 1 - max_b_x, -1):
        if grad[:, x].mean() < 0.025 and gray[:, x].std() < 0.04:
            border[:, x] = True
        else:
            break
    return border


def _detect_red_seal_mask(rgb_u8: np.ndarray) -> np.ndarray:
    """Detect red vermilion seals (印章) to exclude from ink/palette statistics."""
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red = ((h_ch <= 12) | (h_ch >= 168)) & (s_ch >= 95) & (v_ch >= 60)
    mask_u8 = red.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    seal = np.zeros_like(red, dtype=bool)
    img_area = rgb_u8.shape[0] * rgb_u8.shape[1]
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        # Seals are compact and small-to-medium relative to painting
        if 12 <= area <= 0.04 * img_area:
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            ar = max(bw, bh) / max(1, min(bw, bh))
            if ar < 4.0:
                seal[labels == i] = True
    if seal.any():
        seal = cv2.dilate(seal.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    return seal


def extract_region_masks(rgb_u8: np.ndarray, *, max_edge: int = 512) -> RegionMasks:
    """Extract M (core), V (void), F (solid), X (seal/border) from RGB uint8 image."""
    img = resize_keep_aspect(rgb_u8, max_edge=max_edge)
    border = _detect_border_mask(img)
    seals = _detect_red_seal_mask(img)
    exclude_x = border | seals
    core_m = ~border

    # Luminance & local texture
    rgb_f = img.astype(np.float32) / 255.0
    y = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy + 1e-8)
    # Smooth local texture energy
    local_tex = cv2.GaussianBlur(grad, (0, 0), sigmaX=3.0)

    valid_vals = y[core_m & (~exclude_x)]
    if valid_vals.size < 64:
        return RegionMasks(
            core_m=core_m,
            void_v=np.zeros_like(core_m),
            solid_f=core_m,
            exclude_x=exclude_x,
            y_paper=0.85,
            paper_uncertainty=1.0,
            coverage_m=float(core_m.mean()),
            coverage_v=0.0,
            coverage_f=float(core_m.mean()),
            valid_flag=False,
        )

    # Estimate paper/silk background luminance from bright low-texture pixels
    low_tex_thr = float(np.percentile(local_tex[core_m & (~exclude_x)], 35))
    paper_candidates = y[core_m & (~exclude_x) & (local_tex <= low_tex_thr)]
    if paper_candidates.size >= 32:
        y_paper = float(np.percentile(paper_candidates, 85))
        paper_std = float(np.std(paper_candidates))
    else:
        y_paper = float(np.percentile(valid_vals, 90))
        paper_std = float(np.std(valid_vals))

    y_paper = float(np.clip(y_paper, 0.25, 0.99))

    # Void V: bright relative to paper AND low local texture
    rel_y_thr = max(y_paper - 0.14, float(np.percentile(valid_vals, 55)))
    tex_thr = float(np.percentile(local_tex[core_m & (~exclude_x)], 45))
    tex_thr = max(tex_thr, 0.035)
    void_raw = core_m & (~exclude_x) & (y >= rel_y_thr) & (local_tex <= tex_thr)
    # Morphological clean to remove 1-px speckles
    k3 = np.ones((3, 3), np.uint8)
    void_clean = cv2.morphologyEx(void_raw.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
    void_v = void_clean & core_m & (~exclude_x)

    solid_f = core_m & (~void_v) & (~exclude_x)

    m_area = max(1, int(core_m.sum()))
    cov_m = float(core_m.mean())
    cov_v = float(void_v.sum() / m_area)
    cov_f = float(solid_f.sum() / m_area)
    valid_flag = bool(cov_m >= 0.50 and solid_f.sum() >= 64)

    return RegionMasks(
        core_m=core_m,
        void_v=void_v,
        solid_f=solid_f,
        exclude_x=exclude_x,
        y_paper=y_paper,
        paper_uncertainty=round(paper_std, 5),
        coverage_m=round(cov_m, 5),
        coverage_v=round(cov_v, 5),
        coverage_f=round(cov_f, 5),
        valid_flag=valid_flag,
    )
