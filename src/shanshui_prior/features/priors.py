"""L0 interpretable Shanshui prior features (V, B, I, C, P, A) on CPU."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from src.shanshui_prior.masks.regions import RegionMasks, extract_region_masks, resize_keep_aspect

FEATURE_COLUMNS: list[str] = [
    # Mask validity
    "m_coverage", "v_coverage", "f_coverage", "y_paper", "paper_uncertainty", "mask_valid",
    # V: Void & Solid-Void Contrast
    "v_ratio", "v_largest_cc_ratio", "v_cc_count", "v_boundary_density",
    "v_spatial_entropy_4x4", "v_e_f", "v_e_v", "v_contrast_log",
    # B: Bone-method & Brushwork
    "b_coherence_fine", "b_coherence_coarse", "b_orient_entropy",
    "b_xdog_density", "b_stroke_continuity", "b_dir_anisotropy",
    # I: Ink Gradation & Wash Diffusion
    "i_opt_density_mean", "i_opt_density_std", "i_opt_density_iqr", "i_opt_density_q90_q10",
    "i_wash_transition_width", "i_dry_wet_ratio",
    # C: Composition & Visual Order
    "c_ink_com_x", "c_ink_com_y", "c_com_offset",
    "c_vertical_layering", "c_local_symmetry", "c_focus_concentration",
    # P: Palette & Sub-style Coloration (Oklab)
    "p_chroma_mean", "p_chroma_q90", "p_ochre_frac", "p_blue_green_frac", "p_color_ink_edge_align",
    # A2: Standalone Abstraction / Photo Residual
    "a_highfreq_ratio", "a_micro_noise_v",
]


def _rgb_to_oklab_np(rgb_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lin = np.where(rgb_f <= 0.04045, rgb_f / 12.92, np.power(np.clip((rgb_f + 0.055) / 1.055, 1e-6, None), 2.4))
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]
    l = np.cbrt(np.clip(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 1e-6, None))
    m = np.cbrt(np.clip(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 1e-6, None))
    s = np.cbrt(np.clip(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 1e-6, None))
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    A = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    B = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return L, A, B


def _structure_tensor_coherence(y: np.ndarray, sigma: float, mask: np.ndarray) -> tuple[float, float]:
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=sigma)
    trace = jxx + jyy
    diff = jxx - jyy
    disc = np.sqrt(np.clip(diff * diff + 4.0 * jxy * jxy, 0.0, None))
    l1 = 0.5 * (trace + disc)
    l2 = 0.5 * (trace - disc)
    coh = (l1 - l2) / (l1 + l2 + 1e-5)

    # Orientation entropy on pixels with non-trivial gradient
    mag = np.sqrt(gx * gx + gy * gy)
    sel = mask & (mag > float(np.percentile(mag[mask], 40)) if mask.any() else False)
    if not sel.any():
        return 0.0, 0.0
    ang = (np.arctan2(gy[sel], gx[sel]) + np.pi) % np.pi  # [0, pi)
    hist, _ = np.histogram(ang, bins=16, range=(0.0, math.pi))
    p = hist.astype(np.float64) / max(1.0, float(hist.sum()))
    p = p[p > 0]
    ent = float(-(p * np.log2(p)).sum() / math.log2(16.0))
    return float(coh[mask].mean()), ent


def extract_prior_features(
    rgb_u8: np.ndarray,
    *,
    max_edge: int = 512,
    masks: RegionMasks | None = None,
) -> dict[str, float]:
    """Compute all L0 Shanshui prior features on a single RGB uint8 image."""
    img = resize_keep_aspect(rgb_u8, max_edge=max_edge)
    if masks is None:
        masks = extract_region_masks(img, max_edge=max_edge)

    rgb_f = img.astype(np.float32) / 255.0
    y = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    M, V, F, X = masks.core_m, masks.void_v, masks.solid_f, masks.exclude_x
    m_area = max(1, int(M.sum()))

    # --- V: Void & Solid-Void Contrast ---
    v_u8 = V.astype(np.uint8)
    num_cc, _, stats, _ = cv2.connectedComponentsWithStats(v_u8, connectivity=8)
    sig_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_cc) if stats[i, cv2.CC_STAT_AREA] >= 16]
    v_largest = max(sig_areas) / m_area if sig_areas else 0.0
    v_cc_count = float(len(sig_areas))
    # Boundary density of V inside M
    contours, _ = cv2.findContours(v_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(len(c) for c in contours)
    v_boundary_density = float(perim / m_area)

    # 4x4 spatial entropy of V
    h, w = V.shape
    grid_v = np.zeros(16, dtype=np.float64)
    idx = 0
    for r in range(4):
        r0, r1 = (r * h) // 4, ((r + 1) * h) // 4
        for c in range(4):
            c0, c1 = (c * w) // 4, ((c + 1) * w) // 4
            grid_v[idx] = float(V[r0:r1, c0:c1].sum())
            idx += 1
    tot_v = grid_v.sum()
    if tot_v > 0:
        pv = grid_v / tot_v
        pv = pv[pv > 0]
        v_spatial_entropy = float(-(pv * np.log2(pv)).sum() / math.log2(16.0))
    else:
        v_spatial_entropy = 0.0

    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy + 1e-8)
    e_f = float(np.median(grad[F])) if F.sum() >= 16 else 0.0
    e_v = float(np.median(grad[V])) if V.sum() >= 16 else 1e-3
    v_contrast_log = float(math.log((e_f + 1e-3) / (e_v + 1e-3)))

    # --- B: Bone-method & Brushwork ---
    coh_fine, ent_orient = _structure_tensor_coherence(y, sigma=1.5, mask=F)
    coh_coarse, _ = _structure_tensor_coherence(y, sigma=3.5, mask=F)

    # XDoG strokes
    g1 = cv2.GaussianBlur(y, (0, 0), sigmaX=1.0)
    g2 = cv2.GaussianBlur(y, (0, 0), sigmaX=2.2)
    dog = g1 - 0.98 * g2
    xdog = (dog < -0.012) & F
    b_xdog_density = float(xdog.sum() / max(1, int(F.sum())))

    num_st, _, st_stats, _ = cv2.connectedComponentsWithStats(xdog.astype(np.uint8), connectivity=8)
    long_px = sum(int(st_stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_st) if st_stats[i, cv2.CC_STAT_AREA] >= 12)
    b_stroke_continuity = float(long_px / max(1, int(xdog.sum())))

    # Directional anisotropy across 4 Gabor orientations
    dir_energies = []
    for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
        kern = cv2.getGaborKernel((9, 9), 2.5, theta, 5.0, 0.5, 0, ktype=cv2.CV_32F)
        resp = np.abs(cv2.filter2D(y, cv2.CV_32F, kern))
        dir_energies.append(float(resp[F].mean()) if F.any() else 0.0)
    de_arr = np.asarray(dir_energies, dtype=np.float64)
    b_dir_anisotropy = float(de_arr.std() / (de_arr.mean() + 1e-6))

    # --- I: Ink Gradation & Wash Diffusion ---
    m_clean = M & (~X)
    opt_d = np.clip(-np.log((y + 0.02) / (masks.y_paper + 0.02)), 0.0, 3.0)
    d_vals = opt_d[m_clean] if m_clean.sum() >= 32 else opt_d.ravel()
    i_mean = float(d_vals.mean())
    i_std = float(d_vals.std())
    q10, q25, q75, q90 = np.percentile(d_vals, [10, 25, 75, 90])
    i_iqr = float(q75 - q25)
    i_q90_q10 = float(q90 - q10)

    # Boundary transition width: ratio of blurred gradient to fine gradient on edges in F
    y_blur = cv2.GaussianBlur(y, (0, 0), sigmaX=2.0)
    gx_b = cv2.Sobel(y_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(y_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_b = np.sqrt(gx_b * gx_b + gy_b * gy_b + 1e-8)
    edge_sel = F & (grad > float(np.percentile(grad[F], 65)) if F.any() else False)
    if edge_sel.any():
        ratio = grad_b[edge_sel] / (grad[edge_sel] + 1e-4)
        i_wash_width = float(np.median(ratio))
        i_dry_wet = float((ratio < 0.45).mean())
    else:
        i_wash_width = 0.0
        i_dry_wet = 0.0

    # --- C: Composition & Visual Order ---
    ys, xs = np.nonzero(m_clean)
    if ys.size >= 32:
        w_ink = np.clip(opt_d[ys, xs], 0.0, None) + 1e-4
        w_sum = float(w_ink.sum())
        com_x = float((xs * w_ink).sum() / (w_sum * max(1, w - 1)))
        com_y = float((ys * w_ink).sum() / (w_sum * max(1, h - 1)))
    else:
        com_x, com_y = 0.5, 0.5
    c_com_offset = float(math.hypot(com_x - 0.5, com_y - 0.5))

    # Vertical layering: bottom-third ink density minus top-third ink density
    h3 = max(1, h // 3)
    top_d = float(opt_d[:h3, :][m_clean[:h3, :]].mean()) if m_clean[:h3, :].any() else 0.0
    bot_d = float(opt_d[2 * h3 :, :][m_clean[2 * h3 :, :]].mean()) if m_clean[2 * h3 :, :].any() else 0.0
    c_vertical_layering = float(bot_d - top_d)

    # Coarse left-right symmetry
    y_small = cv2.resize(y, (32, 32), interpolation=cv2.INTER_AREA)
    y_flip = np.fliplr(y_small)
    if y_small.std() > 1e-5:
        c_local_symmetry = float(np.corrcoef(y_small.ravel(), y_flip.ravel())[0, 1])
    else:
        c_local_symmetry = 0.0

    # Focus concentration (normalized variance of 4x4 gradient energy)
    blk_e = np.zeros(16, dtype=np.float64)
    idx = 0
    for r in range(4):
        r0, r1 = (r * h) // 4, ((r + 1) * h) // 4
        for c in range(4):
            c0, c1 = (c * w) // 4, ((c + 1) * w) // 4
            sub = m_clean[r0:r1, c0:c1]
            blk_e[idx] = float(grad[r0:r1, c0:c1][sub].mean()) if sub.any() else 0.0
            idx += 1
    c_focus_concentration = float(blk_e.std() / (blk_e.mean() + 1e-6))

    # --- P: Palette & Sub-style Coloration (Oklab) ---
    _, ok_a, ok_b = _rgb_to_oklab_np(rgb_f)
    chroma = np.sqrt(ok_a * ok_a + ok_b * ok_b)
    if m_clean.any():
        ch_m = chroma[m_clean]
        p_chroma_mean = float(ch_m.mean())
        p_chroma_q90 = float(np.percentile(ch_m, 90))
        ochre = (ok_a[m_clean] > 0.012) & (ok_b[m_clean] > 0.015) & (ch_m > 0.032)
        bgreen = ((ok_a[m_clean] < -0.012) | (ok_b[m_clean] < -0.015)) & (ch_m > 0.032)
        p_ochre_frac = float(ochre.mean())
        p_bgreen_frac = float(bgreen.mean())
        if F.sum() >= 16 and V.sum() >= 16:
            p_color_align = float(chroma[F].mean() - chroma[V].mean())
        else:
            p_color_align = 0.0
    else:
        p_chroma_mean = p_chroma_q90 = p_ochre_frac = p_bgreen_frac = p_color_align = 0.0

    # --- A2: Standalone Abstraction / Photo Residual ---
    lap3 = np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=3))
    coarse_diff = np.abs(y - cv2.GaussianBlur(y, (0, 0), sigmaX=4.0))
    a_highfreq_ratio = float(lap3[F].mean() / (coarse_diff[F].mean() + 1e-4)) if F.any() else 0.0
    a_micro_noise_v = float(lap3[V].mean()) if V.any() else 0.0

    return {
        "m_coverage": masks.coverage_m,
        "v_coverage": masks.coverage_v,
        "f_coverage": masks.coverage_f,
        "y_paper": masks.y_paper,
        "paper_uncertainty": masks.paper_uncertainty,
        "mask_valid": 1.0 if masks.valid_flag else 0.0,
        "v_ratio": masks.coverage_v,
        "v_largest_cc_ratio": round(v_largest, 6),
        "v_cc_count": v_cc_count,
        "v_boundary_density": round(v_boundary_density, 6),
        "v_spatial_entropy_4x4": round(v_spatial_entropy, 6),
        "v_e_f": round(e_f, 6),
        "v_e_v": round(e_v, 6),
        "v_contrast_log": round(v_contrast_log, 6),
        "b_coherence_fine": round(coh_fine, 6),
        "b_coherence_coarse": round(coh_coarse, 6),
        "b_orient_entropy": round(ent_orient, 6),
        "b_xdog_density": round(b_xdog_density, 6),
        "b_stroke_continuity": round(b_stroke_continuity, 6),
        "b_dir_anisotropy": round(b_dir_anisotropy, 6),
        "i_opt_density_mean": round(i_mean, 6),
        "i_opt_density_std": round(i_std, 6),
        "i_opt_density_iqr": round(i_iqr, 6),
        "i_opt_density_q90_q10": round(i_q90_q10, 6),
        "i_wash_transition_width": round(i_wash_width, 6),
        "i_dry_wet_ratio": round(i_dry_wet, 6),
        "c_ink_com_x": round(com_x, 6),
        "c_ink_com_y": round(com_y, 6),
        "c_com_offset": round(c_com_offset, 6),
        "c_vertical_layering": round(c_vertical_layering, 6),
        "c_local_symmetry": round(c_local_symmetry, 6),
        "c_focus_concentration": round(c_focus_concentration, 6),
        "p_chroma_mean": round(p_chroma_mean, 6),
        "p_chroma_q90": round(p_chroma_q90, 6),
        "p_ochre_frac": round(p_ochre_frac, 6),
        "p_blue_green_frac": round(p_bgreen_frac, 6),
        "p_color_ink_edge_align": round(p_color_align, 6),
        "a_highfreq_ratio": round(a_highfreq_ratio, 6),
        "a_micro_noise_v": round(a_micro_noise_v, 6),
    }


def extract_paired_abstraction(src_rgb_u8: np.ndarray, out_rgb_u8: np.ndarray) -> dict[str, float]:
    """Compute A1 selective detail release: coarse structure consistency S vs high-freq residual R."""
    s_img = resize_keep_aspect(src_rgb_u8, max_edge=256)
    o_img = cv2.resize(out_rgb_u8, (s_img.shape[1], s_img.shape[0]), interpolation=cv2.INTER_AREA)

    sy = cv2.cvtColor(s_img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    oy = cv2.cvtColor(o_img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Coarse 32x32 structure consistency S
    sy_c = cv2.resize(sy, (32, 32), interpolation=cv2.INTER_AREA).ravel()
    oy_c = cv2.resize(oy, (32, 32), interpolation=cv2.INTER_AREA).ravel()
    s_corr = float(np.corrcoef(sy_c, oy_c)[0, 1]) if sy_c.std() > 1e-5 and oy_c.std() > 1e-5 else 0.0

    # High-frequency residual R (detail correlation)
    sy_hp = (sy - cv2.GaussianBlur(sy, (0, 0), sigmaX=2.5)).ravel()
    oy_hp = (oy - cv2.GaussianBlur(oy, (0, 0), sigmaX=2.5)).ravel()
    r_corr = float(np.corrcoef(sy_hp, oy_hp)[0, 1]) if sy_hp.std() > 1e-5 and oy_hp.std() > 1e-5 else 0.0

    return {
        "a1_struct_s": round(s_corr, 6),
        "a1_highfreq_r": round(r_corr, 6),
        "a1_selective_release": round(s_corr - r_corr, 6),
    }
