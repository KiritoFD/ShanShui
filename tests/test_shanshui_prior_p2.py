"""Unit tests for ShanShui P2 Mechanism Probing: Probes 1-3, VLM A/B/C logprobs, 5-gate screening, config hash."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.shanshui_prior.p1.qwen_adapter import compute_task_config_hash
from src.shanshui_prior.p2.probes import (
    RealManifoldModel,
    extract_hf_source_separation,
    extract_regional_conditional_priors,
    make_probe2_negative_controls,
)
from src.shanshui_prior.p2.vlm_probe import evaluate_five_gates, parse_abc_logprobs


def test_probe1_and_probe2_with_negative_controls() -> None:
    rng = np.random.default_rng(11)
    img = np.full((256, 256, 3), 230, dtype=np.uint8)
    img[100:220, 40:210, :] = 65
    img = np.clip(img.astype(np.int16) + rng.integers(-10, 11, size=img.shape), 0, 255).astype(np.uint8)

    p1 = extract_regional_conditional_priors(img)
    assert "p1_fg_bg_hf_ratio" in p1 and "p1_adj_density_jump" in p1

    negs = make_probe2_negative_controls(img, seed=42)
    assert set(negs.keys()) == {"neg_blur", "neg_warp", "neg_rand_tex"}
    s_id = extract_hf_source_separation(img, img)
    s_blur = extract_hf_source_separation(img, negs["neg_blur"])
    assert s_id["p2_rb_inherit"] >= s_blur["p2_rb_inherit"]


def test_probe3_manifold_fit_and_score() -> None:
    rng = np.random.default_rng(5)
    feats = {"ink_wash": rng.normal(0.0, 1.0, size=(30, 16))}
    mdl = RealManifoldModel(n_components=6, k_nn=3)
    mdl.fit(feats)
    sc = mdl.score(np.zeros(16), "ink_wash")
    assert sc["p3_mahalanobis"] >= 0.0 and sc["p3_knn_dist"] >= 0.0


def test_parse_abc_logprobs_normal_swapped_and_missing() -> None:
    lps = [{"token": "C", "logprob": -0.2}, {"token": "B", "logprob": -2.0}, {"token": "A", "logprob": -4.0}]
    res = parse_abc_logprobs(lps, swapped=False)
    assert res["p_good"] > res["p_mid"] > res["p_bad"]
    assert res["missing_abc"] == 0
    assert 0.8 < res["q_cont"] <= 1.0

    res_sw = parse_abc_logprobs(lps, swapped=True)
    assert res_sw["p_bad"] > res_sw["p_good"]

    res_miss = parse_abc_logprobs([{"token": "C", "logprob": -0.1}], swapped=False)
    assert res_miss["missing_abc"] == 2
    assert res_miss["p_bad"] > 0.0


def test_evaluate_five_gates() -> None:
    rng = np.random.default_rng(9)
    rows = []
    for s in range(10):
        for arm in ("A1", "A2", "A3"):
            x1 = rng.normal()
            y = 0.5 + 0.2 * x1 + 0.05 * rng.normal()
            rows.append({"source_id": f"src_{s}", "arm": arm, "f1": x1, "f2": rng.normal(), "q_cont_mean": y})
    df = pd.DataFrame(rows)
    res = evaluate_five_gates(df, ["f1", "f2"])
    assert res["gate1_within_arm_rho"] > 0.5
    assert res["gate2_loao_rho"] > 0.5
    assert res["gate3_lso_rho"] > 0.5


def test_config_hash_distinguishes_rfull_from_d00() -> None:
    base = {"prompt": "p", "semantic_paths": ["a.png"], "spatial_paths": ["a.png"], "seed": 42, "schedule_knots": None}
    rfull = {**base, "schedule_knots": [1.0] * 8}
    assert compute_task_config_hash(base) != compute_task_config_hash(rfull)
