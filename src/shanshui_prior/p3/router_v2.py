"""P3_S0: Frozen 11D Golden-Probe Router v2 with source-clutter safety floor."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.shanshui_prior.masks.regions import resize_keep_aspect
from src.shanshui_prior.p1.evaluator import compute_s_rel
from src.shanshui_prior.p2.probes import extract_hf_source_separation, extract_regional_conditional_priors

PROBE_11D = [
    "p2_rb_inherit",
    "p2_db_real",
    "p2_cross_scale_ratio",
    "p2_fine_hf_energy",
    "p1_fg_bg_hf_ratio",
    "p1_solid_void_ent_ratio",
    "p1_ink_wasserstein",
    "p1_void_largest_share",
    "p1_void_complexity",
    "p1_multiscale_dir_cov",
    "p1_adj_density_jump",
]


def compute_source_clutter(src_rgb: np.ndarray, max_edge: int = 256) -> float:
    """Measure source photo high-frequency clutter C_src."""
    img = resize_keep_aspect(src_rgb, max_edge=max_edge)
    y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g_lo = cv2.GaussianBlur(y, (0, 0), sigmaX=2.2)
    return round(float(np.abs(y - g_lo).mean()), 6)


def fit_and_freeze_router_v2(
    p2_probes_csv: Path,
    p2_vlm_jsonl: Path,
    dev_sources: list[dict[str, Any]],
    out_weights_path: Path,
) -> dict[str, Any]:
    """Fit 11D StandardScaler + Ridge exclusively on P2 Dev data and freeze weights."""
    df_p = pd.read_csv(p2_probes_csv)
    df_v = pd.DataFrame([json.loads(l) for l in p2_vlm_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()])
    df = pd.merge(df_p, df_v, on="item_id", how="inner").dropna(subset=PROBE_11D + ["q_cont_mean"])

    X = df[PROBE_11D].to_numpy(dtype=np.float64)
    y = df["q_cont_mean"].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(X)
    ridge = Ridge(alpha=10.0).fit(scaler.transform(X), y)

    clutters = []
    for ph in dev_sources:
        rgb = np.asarray(Image.open(ph["path"]).convert("RGB"))
        clutters.append(compute_source_clutter(rgb))
    c_src_q30 = float(np.percentile(clutters, 30)) if clutters else 0.02

    weights = {
        "features": PROBE_11D,
        "mean": [round(float(v), 6) for v in scaler.mean_],
        "scale": [round(float(max(1e-6, v)), 6) for v in scaler.scale_],
        "coef": [round(float(v), 6) for v in ridge.coef_],
        "intercept": round(float(ridge.intercept_), 6),
        "c_src_q30": round(c_src_q30, 6),
        "n_fit_samples": int(len(df)),
    }
    out_weights_path.parent.mkdir(parents=True, exist_ok=True)
    out_weights_path.write_text(json.dumps(weights, indent=2), encoding="utf-8")
    return weights


def score_11d_phys(src_rgb: np.ndarray, cand_rgb: np.ndarray, weights: dict[str, Any]) -> dict[str, float]:
    """Compute unbounded continuous 11D physical probe score q_phys."""
    p1_f = extract_regional_conditional_priors(cand_rgb)
    p2_f = extract_hf_source_separation(src_rgb, cand_rgb)
    feat_map = {**p1_f, **p2_f}
    x = np.array([float(feat_map[k]) for k in weights["features"]], dtype=np.float64)
    mu = np.asarray(weights["mean"], dtype=np.float64)
    sc = np.asarray(weights["scale"], dtype=np.float64)
    coef = np.asarray(weights["coef"], dtype=np.float64)
    q_phys = float(np.dot((x - mu) / sc, coef) + float(weights["intercept"]))
    return {"q_phys": round(q_phys, 4), **p1_f, **p2_f}


def route_v2_select(
    src_rgb: np.ndarray,
    cands: dict[str, np.ndarray],
    weights: dict[str, Any],
    *,
    s_rel_floor: float = 0.80,
) -> dict[str, Any]:
    """Source-clutter-gated 11D Router v2 over {ep_g0, ep_g2, ep_g2_void}."""
    c_src = compute_source_clutter(src_rgb)
    if c_src <= float(weights["c_src_q30"]) and "ep_g0" in cands:
        sc = score_11d_phys(src_rgb, cands["ep_g0"], weights)
        sr = compute_s_rel(src_rgb, cands["ep_g0"])
        return {"selected": "ep_g0", "reason": "low_clutter_floor", "c_src": c_src, "s_rel": sr["s_rel"], **sc}

    scored = []
    for name, arr in cands.items():
        sr = compute_s_rel(src_rgb, arr)
        sc = score_11d_phys(src_rgb, arr, weights)
        penalty = 2.0 * max(0.0, s_rel_floor - sr["s_rel"])
        scored.append({"name": name, "obj": sc["q_phys"] - penalty, "s_rel": sr["s_rel"], **sc})
    best = max(scored, key=lambda x: x["obj"])
    return {"selected": best["name"], "reason": "probe_11d_opt", "c_src": c_src, **{k: v for k, v in best.items() if k != "name"}}
