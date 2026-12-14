"""P2.1 Explicit Prior Probes: Regional Conditional Info Density, HF Source Separation, Real Manifold."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from src.shanshui_prior.masks.regions import extract_region_masks, resize_keep_aspect


def _shannon_entropy(vals: np.ndarray, bins: int = 32) -> float:
    if vals.size < 8:
        return 0.0
    hist, _ = np.histogram(vals, bins=bins, range=(0.0, 1.0), density=False)
    p = hist.astype(np.float64) / max(1.0, float(hist.sum()))
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def extract_regional_conditional_priors(
    rgb_u8: np.ndarray,
    *,
    ref_ink_hist_vals: np.ndarray | None = None,
    max_edge: int = 256,
) -> dict[str, float]:
    """Probe 1: P(ink_stats | region, spatial_layer) conditional information allocation."""
    img = resize_keep_aspect(rgb_u8, max_edge=max_edge)
    masks = extract_region_masks(img, max_edge=max_edge)
    h, w = masks.core_m.shape
    y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # High-frequency energy via DoG
    g_lo = cv2.GaussianBlur(y, (0, 0), sigmaX=2.2)
    hf = np.abs(y - g_lo)

    # 1) Foreground (bottom 1/3 solid) vs Background/far (top 1/3 solid) HF ratio
    fg_mask = masks.solid_f[2 * h // 3 :, :]
    bg_mask = masks.solid_f[: h // 3, :]
    fg_hf = float(hf[2 * h // 3 :, :][fg_mask].mean()) if fg_mask.sum() >= 16 else float(hf[2 * h // 3 :, :].mean())
    bg_hf = float(hf[: h // 3, :][bg_mask].mean()) if bg_mask.sum() >= 16 else float(hf[: h // 3, :].mean())
    fg_bg_hf_ratio = float(np.clip(fg_hf / max(1e-4, bg_hf), 0.0, 10.0))

    # 2) Solid vs Void local entropy ratio
    ent_f = _shannon_entropy(y[masks.solid_f]) if masks.solid_f.sum() >= 32 else 0.0
    ent_v = _shannon_entropy(y[masks.void_v]) if masks.void_v.sum() >= 32 else 0.0
    solid_void_ent_ratio = float(np.clip(ent_f / max(0.1, ent_v), 0.0, 10.0))

    # 3) Local ink distribution Wasserstein distance to real painting reference
    f_vals = y[masks.solid_f]
    if ref_ink_hist_vals is not None and f_vals.size >= 32 and ref_ink_hist_vals.size >= 32:
        ink_w1 = float(wasserstein_distance(f_vals[::4], ref_ink_hist_vals[::4]))
    else:
        ink_w1 = 0.0

    # 4) Void connectivity & boundary complexity (qigong holes vs fragmented white specks)
    v_u8 = masks.void_v.astype(np.uint8)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(v_u8, connectivity=8)
    if n_cc > 1:
        areas = sorted([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)], reverse=True)
        largest_share = areas[0] / max(1, sum(areas))
        contours, _ = cv2.findContours(v_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = sum(cv2.arcLength(c, True) for c in contours)
        area_tot = max(1.0, float(v_u8.sum()))
        void_complexity = float(perim / (2.0 * math.sqrt(math.pi * area_tot)))
    else:
        largest_share = 0.0
        void_complexity = 0.0

    # 5) Multi-scale directional covariance (fine sigma=1.5 vs coarse sigma=4.5 gradient orientation alignment)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    ang = np.arctan2(gy, gx)
    c2_f = cv2.GaussianBlur(np.cos(2 * ang), (0, 0), sigmaX=1.5)
    s2_f = cv2.GaussianBlur(np.sin(2 * ang), (0, 0), sigmaX=1.5)
    c2_c = cv2.GaussianBlur(np.cos(2 * ang), (0, 0), sigmaX=4.5)
    s2_c = cv2.GaussianBlur(np.sin(2 * ang), (0, 0), sigmaX=4.5)
    align = (c2_f * c2_c + s2_f * s2_c)[masks.solid_f]
    multiscale_dir_cov = float(align.mean()) if align.size >= 32 else 0.0

    # 6) Adjacent F/V boundary information-density jump
    edge_band = cv2.dilate(v_u8, np.ones((5, 5), np.uint8)) - cv2.erode(v_u8, np.ones((5, 5), np.uint8))
    bnd = edge_band > 0
    local_std = np.sqrt(np.clip(cv2.GaussianBlur(y * y, (5, 5), 1.5) - cv2.GaussianBlur(y, (5, 5), 1.5) ** 2, 0.0, None))
    adj_density_jump = float(local_std[bnd].mean()) if bnd.sum() >= 16 else 0.0

    return {
        "p1_fg_bg_hf_ratio": round(fg_bg_hf_ratio, 4),
        "p1_solid_void_ent_ratio": round(solid_void_ent_ratio, 4),
        "p1_ink_wasserstein": round(ink_w1, 4),
        "p1_void_largest_share": round(float(largest_share), 4),
        "p1_void_complexity": round(float(min(20.0, void_complexity)), 4),
        "p1_multiscale_dir_cov": round(multiscale_dir_cov, 4),
        "p1_adj_density_jump": round(adj_density_jump, 4),
    }


def _gabor_band_responses(y: np.ndarray) -> list[np.ndarray]:
    resps = []
    for lam in (4.0, 8.0, 14.0):
        for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
            kern = cv2.getGaborKernel((15, 15), sigma=lam * 0.45, theta=theta, lambd=lam, gamma=0.6, psi=0)
            kern = kern - kern.mean()
            resps.append(cv2.filter2D(y, cv2.CV_32F, kern))
    return resps


def extract_hf_source_separation(
    src_rgb: np.ndarray,
    out_rgb: np.ndarray,
    *,
    real_band_profile: np.ndarray | None = None,
    max_edge: int = 256,
) -> dict[str, float]:
    """Probe 2: Separate photo HF inheritance R_b(src, out) vs target-domain brush HF D_b(out, P_real)."""
    s = resize_keep_aspect(src_rgb, max_edge=max_edge)
    o = cv2.resize(out_rgb, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    sy = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    oy = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    masks_o = extract_region_masks(o, max_edge=max_edge)
    f_mask = masks_o.solid_f

    sb = _gabor_band_responses(sy)
    ob = _gabor_band_responses(oy)
    corrs = []
    energies = []
    for sr, orr in zip(sb, ob):
        e_o = float(np.abs(orr[f_mask]).mean()) if f_mask.sum() >= 32 else float(np.abs(orr).mean())
        energies.append(e_o)
        if f_mask.sum() >= 64:
            sv, ov = np.abs(sr[f_mask]), np.abs(orr[f_mask])
            if sv.std() > 1e-5 and ov.std() > 1e-5:
                corrs.append(float(np.corrcoef(sv, ov)[0, 1]))

    r_b_inherit = float(np.mean(corrs)) if corrs else 0.0
    e_vec = np.asarray(energies, dtype=np.float32)
    if real_band_profile is not None and len(real_band_profile) == len(e_vec):
        d_b_real = float(np.linalg.norm(e_vec - real_band_profile) / max(1e-4, float(np.linalg.norm(real_band_profile))))
    else:
        d_b_real = 0.0

    # Cross-scale HF energy ratio (fine lam=4 vs coarse lam=14)
    fine_e = float(np.mean(e_vec[:4]))
    coarse_e = float(np.mean(e_vec[8:]))
    cross_scale_ratio = float(np.clip(fine_e / max(1e-4, coarse_e), 0.0, 10.0))

    return {
        "p2_rb_inherit": round(r_b_inherit, 4),
        "p2_db_real": round(d_b_real, 4),
        "p2_cross_scale_ratio": round(cross_scale_ratio, 4),
        "p2_fine_hf_energy": round(fine_e, 4),
    }


def make_probe2_negative_controls(rgb_u8: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """Generate 3 mandatory negative controls for Probe 2: simple blur, local warp, random texture."""
    h, w = rgb_u8.shape[:2]
    blur = cv2.GaussianBlur(rgb_u8, (0, 0), sigmaX=4.5)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warp = cv2.remap(
        rgb_u8,
        np.clip(xs + 8.0 * np.sin(2 * np.pi * ys / 80.0), 0, w - 1),
        np.clip(ys + 8.0 * np.cos(2 * np.pi * xs / 80.0), 0, h - 1),
        interpolation=cv2.INTER_LINEAR,
    )
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 22.0, size=rgb_u8.shape).astype(np.float32)
    rand_tex = np.clip(rgb_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return {"neg_blur": blur, "neg_warp": warp, "neg_rand_tex": rand_tex}


class RealManifoldModel:
    """Probe 3: PCA + LedoitWolf Mahalanobis + KNN distance in feature space per style."""

    def __init__(self, n_components: int = 12, k_nn: int = 5) -> None:
        self.n_components = n_components
        self.k_nn = k_nn
        self.models: dict[str, dict[str, Any]] = {}

    def fit(self, style_to_feats: dict[str, np.ndarray]) -> None:
        for style, X in style_to_feats.items():
            if len(X) < 5:
                continue
            n_comp = min(self.n_components, X.shape[0] - 1, X.shape[1])
            pca = PCA(n_components=max(2, n_comp), random_state=42)
            Z = pca.fit_transform(X)
            lw = LedoitWolf().fit(Z)
            nn = NearestNeighbors(n_neighbors=min(self.k_nn, len(Z))).fit(Z)
            self.models[style] = {"pca": pca, "lw": lw, "nn": nn}

    def score(self, feat_vec: np.ndarray, style: str) -> dict[str, float]:
        if style not in self.models:
            return {"p3_mahalanobis": 0.0, "p3_knn_dist": 0.0}
        m = self.models[style]
        z = m["pca"].transform(feat_vec.reshape(1, -1))
        mahal = float(np.sqrt(max(0.0, m["lw"].mahalanobis(z)[0])))
        dists, _ = m["nn"].kneighbors(z)
        return {"p3_mahalanobis": round(mahal, 4), "p3_knn_dist": round(float(dists.mean()), 4)}
