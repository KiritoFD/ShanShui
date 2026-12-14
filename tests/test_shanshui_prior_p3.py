"""Unit tests for ShanShui P3: Router v2, Pairwise Logit Probe, Bradley-Terry Elo, and hash bridging."""
from __future__ import annotations

import numpy as np

from src.shanshui_prior.p1.qwen_adapter import compute_task_config_hash
from src.shanshui_prior.p3.pairwise_probe import compute_bradley_terry_elo, parse_ab_logprobs
from src.shanshui_prior.p3.router_v2 import PROBE_11D, route_v2_select


def test_router_v2_low_clutter_floor_and_high_clutter_selection() -> None:
    weights = {
        "features": PROBE_11D,
        "mean": [0.0] * len(PROBE_11D),
        "scale": [1.0] * len(PROBE_11D),
        "coef": [0.1] * len(PROBE_11D),
        "intercept": 0.5,
        "c_src_q30": 0.015,
    }
    clean_sky = np.full((128, 128, 3), 230, dtype=np.uint8)
    cands = {"ep_g0": clean_sky, "ep_g2": clean_sky, "ep_g2_void": clean_sky}
    res_clean = route_v2_select(clean_sky, cands, weights)
    assert res_clean["selected"] == "ep_g0" and res_clean["reason"] == "low_clutter_floor"

    rng = np.random.default_rng(1)
    noisy = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
    res_noisy = route_v2_select(noisy, {"ep_g0": noisy, "ep_g2": noisy, "ep_g2_void": noisy}, weights)
    assert res_noisy["reason"] == "probe_11d_opt"


def test_pairwise_ab_logprobs_and_elo() -> None:
    res = parse_ab_logprobs([{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.5}])
    assert res["p_A"] > 0.85 and res["missing_ab"] == 0

    elo = compute_bradley_terry_elo([("Champ", "Base", 0.75), ("Champ", "Base", 0.70)])
    assert elo["Champ"] > elo["Base"]


def test_bridge_sigma_start_in_config_hash() -> None:
    t1 = {"prompt": "p", "semantic_paths": ["a"], "spatial_paths": ["b"], "bridge_sigma_start": None}
    t2 = {**t1, "bridge_sigma_start": 0.50}
    assert compute_task_config_hash(t1) != compute_task_config_hash(t2)
