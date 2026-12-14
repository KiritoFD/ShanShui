"""Unit tests for Shanshui P0 masks, prior features, and paired abstraction."""
from __future__ import annotations

import numpy as np

from src.shanshui_prior.features.priors import (
    FEATURE_COLUMNS,
    extract_paired_abstraction,
    extract_prior_features,
)
from src.shanshui_prior.masks.regions import extract_region_masks


def _make_synthetic_painting() -> np.ndarray:
    rng = np.random.default_rng(42)
    img = np.full((256, 256, 3), 235, dtype=np.uint8)
    # Draw mountain-like dark ink mass in lower-left/center
    for y in range(110, 240):
        x_end = int(80 + (y - 110) * 1.1)
        img[y, 20:min(240, x_end), :] = rng.integers(35, 95, size=(1, 1, 3))
    # Add a small red seal
    img[30:46, 205:221, 0] = 205
    img[30:46, 205:221, 1] = 28
    img[30:46, 205:221, 2] = 25
    return img


def test_masks_and_features_contract() -> None:
    img = _make_synthetic_painting()
    masks = extract_region_masks(img, max_edge=256)
    assert masks.valid_flag
    assert 0.15 < masks.coverage_v < 0.85
    assert 0.10 < masks.coverage_f < 0.85
    # Red seal should be excluded
    assert masks.exclude_x[35:42, 210:216].any()

    feats = extract_prior_features(img, max_edge=256, masks=masks)
    assert set(FEATURE_COLUMNS).issubset(feats.keys())
    for k in FEATURE_COLUMNS:
        assert np.isfinite(feats[k]), f"{k} is not finite: {feats[k]}"
    assert feats["v_contrast_log"] > 0.0


def test_paired_abstraction_sensitivity() -> None:
    rng = np.random.default_rng(7)
    src = np.zeros((256, 256, 3), dtype=np.uint8)
    src[:, :128, :] = 180
    src[:, 128:, :] = 60
    # Add fine photo noise
    noisy = np.clip(src.astype(np.int16) + rng.integers(-25, 26, size=src.shape), 0, 255).astype(np.uint8)
    # Abstracted output keeps coarse layout but drops fine noise
    abstracted = src.copy()

    res_noisy = extract_paired_abstraction(noisy, noisy)
    res_abs = extract_paired_abstraction(noisy, abstracted)
    assert res_abs["a1_struct_s"] > 0.85
    assert res_abs["a1_highfreq_r"] < res_noisy["a1_highfreq_r"]
    assert res_abs["a1_selective_release"] > res_noisy["a1_selective_release"]
