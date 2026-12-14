"""P1.2 Prior-guided draft routing over K=8 HELIOS and K=8 cheap candidate pools."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.shanshui_prior.features.priors import extract_prior_features
from src.shanshui_prior.masks.regions import resize_keep_aspect
from src.shanshui_prior.p1.drafts import (
    HeliosDraftGenerator,
    apply_void_carve_rgb,
    build_anchor_and_void_masks,
    make_cheap_freq_draft,
)
from src.shanshui_prior.p1.evaluator import compute_s_rel

ROUTER_FEATURES = (
    "v_ratio",
    "v_contrast_log",
    "i_opt_density_iqr",
    "b_stroke_continuity",
    "p_chroma_mean",
    "p_ochre_frac",
    "p_blue_green_frac",
)

HELIOS_POOL_K8: list[dict[str, Any]] = [
    {"id": "k0", "mode": "ecore", "lam": 0.50, "strength": 0.70, "a3_gate": "G0", "void_strength": 0.0},
    {"id": "k1", "mode": "ecore", "lam": 0.90, "strength": 0.85, "a3_gate": "G0", "void_strength": 0.0},
    {"id": "k2", "mode": "ep", "lam": None, "strength": 0.75, "a3_gate": "G0", "void_strength": 0.0},
    {"id": "k3", "mode": "ep", "lam": None, "strength": 1.00, "a3_gate": "G0", "void_strength": 0.0},
    {"id": "k4", "mode": "ep", "lam": None, "strength": 0.75, "a3_gate": "G2", "void_strength": 0.0},
    {"id": "k5", "mode": "ep", "lam": None, "strength": 1.00, "a3_gate": "G2", "void_strength": 0.0},
    {"id": "k6", "mode": "ep", "lam": None, "strength": 0.85, "a3_gate": "G2", "void_strength": 0.45},
    {"id": "k7", "mode": "ep", "lam": None, "strength": 0.85, "a3_gate": "G2", "void_strength": 0.85},
]

CHEAP_POOL_K8: list[dict[str, Any]] = [
    {"id": "c0", "passes": 1, "sigma": 40, "void_strength": 0.0},
    {"id": "c1", "passes": 2, "sigma": 60, "void_strength": 0.0},
    {"id": "c2", "passes": 3, "sigma": 75, "void_strength": 0.0},
    {"id": "c3", "passes": 1, "sigma": 40, "void_strength": 0.45},
    {"id": "c4", "passes": 2, "sigma": 60, "void_strength": 0.45},
    {"id": "c5", "passes": 3, "sigma": 75, "void_strength": 0.45},
    {"id": "c6", "passes": 2, "sigma": 60, "void_strength": 0.85},
    {"id": "c7", "passes": 3, "sigma": 75, "void_strength": 0.85},
]


def fit_frozen_r_train_bands(p0_dir: Path, out_cache: Path | None = None, max_per_style: int = 80) -> dict[str, Any]:
    """Compute frozen q10-q90 prior bands from P0 R_train paintings per style."""
    if out_cache is not None and out_cache.exists():
        return json.loads(out_cache.read_text(encoding="utf-8"))

    manifest_path = p0_dir / "manifests/asset_manifest.jsonl"
    rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bands: dict[str, dict[str, dict[str, float]]] = {}

    for style in ("ink_wash", "light_crimson", "blue_green"):
        cands = [
            r for r in rows
            if r["domain"] == "R_real_painting"
            and r["split"] == "R_train"
            and r["style"] == style
            and not r.get("was_grayed_in_v2", False)
        ][:max_per_style]
        feats = []
        for r in cands:
            try:
                rgb = np.asarray(Image.open(r["path"]).convert("RGB"))
                pf = extract_prior_features(rgb, max_edge=256)
                feats.append(pf)
            except Exception:
                continue
        style_bands: dict[str, dict[str, float]] = {}
        for col in ROUTER_FEATURES:
            vals = np.array([float(f[col]) for f in feats if np.isfinite(f.get(col, np.nan))], dtype=np.float64)
            if len(vals) == 0:
                style_bands[col] = {"q10": 0.0, "q50": 0.5, "q90": 1.0, "iqr": 0.5}
            else:
                q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
                style_bands[col] = {
                    "q10": round(float(q10), 6),
                    "q50": round(float(q50), 6),
                    "q90": round(float(q90), 6),
                    "iqr": round(float(max(1e-4, q75 - q25)), 6),
                }
        bands[style] = style_bands

    if out_cache is not None:
        out_cache.parent.mkdir(parents=True, exist_ok=True)
        out_cache.write_text(json.dumps(bands, indent=2), encoding="utf-8")
    return bands


def compute_dist_t(
    cand_rgb: np.ndarray,
    src_rgb: np.ndarray,
    *,
    style: str,
    bands: dict[str, Any],
    s_rel_floor: float = 0.68,
) -> dict[str, float]:
    """Bounded prior distance dist_t(d) to frozen R_train q10-q90 band + anchor-safety gate."""
    pf = extract_prior_features(cand_rgb, max_edge=256)
    sr = compute_s_rel(src_rgb, cand_rgb)
    style_b = bands[style]

    penalties = []
    for col in ROUTER_FEATURES:
        val = float(pf.get(col, 0.0))
        b = style_b[col]
        # Zero penalty inside [q10, q90]; linear normalized distance outside
        if val < b["q10"]:
            d = (b["q10"] - val) / max(1e-4, b["iqr"])
        elif val > b["q90"]:
            d = (val - b["q90"]) / max(1e-4, b["iqr"])
        else:
            d = 0.0
        # Soft tie-breaker toward q50 inside the band
        d_mid = 0.10 * abs(val - b["q50"]) / max(1e-4, b["iqr"])
        penalties.append(min(4.0, d) + d_mid)

    band_dist = float(np.mean(penalties))
    safety_penalty = 2.5 * max(0.0, s_rel_floor - sr["s_rel"])
    total_dist = band_dist + safety_penalty
    return {
        "dist_t": round(total_dist, 4),
        "band_dist": round(band_dist, 4),
        "safety_penalty": round(safety_penalty, 4),
        "s_rel": sr["s_rel"],
    }


def _apply_partial_void(rgb: np.ndarray, v1_soft: np.ndarray, style: str, void_strength: float) -> np.ndarray:
    if void_strength <= 0.0:
        return rgb
    carved = apply_void_carve_rgb(rgb, v1_soft, style)
    out = rgb.astype(np.float32) * (1.0 - void_strength) + carved.astype(np.float32) * void_strength
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_cheap_variant(src_rgb: np.ndarray, v1_soft: np.ndarray, style: str, spec: dict[str, Any]) -> np.ndarray:
    """Generate one cheap non-HELIOS candidate from CHEAP_POOL_K8."""
    img = resize_keep_aspect(src_rgb, max_edge=512)
    sm = img
    for _ in range(int(spec["passes"])):
        sm = cv2.bilateralFilter(sm, d=9, sigmaColor=int(spec["sigma"]), sigmaSpace=int(spec["sigma"]))
    # Apply style color moment matching via make_cheap_freq_draft-compatible Lab shift
    base_styled = make_cheap_freq_draft(sm, style)
    return _apply_partial_void(base_styled, v1_soft, style, float(spec["void_strength"]))


def generate_k8_helios_pool(
    gen: HeliosDraftGenerator,
    src_pil: Image.Image,
    *,
    style: str,
    seed: int,
    m_info: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Generate K=8 HELIOS candidates and return per-candidate dicts + timing."""
    src_rgb = np.asarray(src_pil.convert("RGB"))
    t0 = time.perf_counter()
    if m_info is None:
        m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=seed, max_edge=512)
    t_mask = time.perf_counter() - t0

    cands = []
    t_gen_start = time.perf_counter()
    cached_g2_85: np.ndarray | None = None
    for spec in HELIOS_POOL_K8:
        t_c0 = time.perf_counter()
        if spec["id"] in {"k6", "k7"} and cached_g2_85 is not None:
            arr = _apply_partial_void(cached_g2_85, m_info["v1_soft"], style, float(spec["void_strength"]))
        else:
            pil_out, _ = gen.generate(
                src_pil,
                style=style,
                mode=spec["mode"],
                a3_gate=spec["a3_gate"],
                alpha_anchor=m_info["alpha_anchor"] if spec["a3_gate"] == "G2" else None,
                strength=float(spec["strength"]),
                lam=spec["lam"],
                seed=seed,
            )
            arr = np.asarray(pil_out)
            if spec["id"] == "k6":
                cached_g2_85 = arr
                arr = _apply_partial_void(arr, m_info["v1_soft"], style, float(spec["void_strength"]))
        cands.append({
            "cand_id": spec["id"],
            "spec": spec,
            "rgb": arr,
            "gen_sec": round(time.perf_counter() - t_c0, 4),
        })
    t_gen = time.perf_counter() - t_gen_start
    return cands, {"mask_sec": round(t_mask, 4), "gen_k8_sec": round(t_gen, 4)}


def route_candidates(
    cands: list[dict[str, Any]],
    src_rgb: np.ndarray,
    *,
    style: str,
    bands: dict[str, Any],
    k_limit: int = 8,
) -> dict[str, Any]:
    """Score first `k_limit` candidates with dist_t and return winner + latency breakdown."""
    t0 = time.perf_counter()
    scored = []
    for c in cands[:k_limit]:
        sc = compute_dist_t(c["rgb"], src_rgb, style=style, bands=bands)
        scored.append({**c, **sc})
    route_sec = time.perf_counter() - t0
    best = min(scored, key=lambda x: x["dist_t"])
    return {
        "best_cand_id": best["cand_id"],
        "best_dist_t": best["dist_t"],
        "best_s_rel": best["s_rel"],
        "best_rgb": best["rgb"],
        "route_sec": round(route_sec, 4),
        "gen_sec": round(sum(c.get("gen_sec", 0.0) for c in cands[:k_limit]), 4),
        "all_scores": [{k: v for k, v in s.items() if k != "rgb"} for s in scored],
    }
