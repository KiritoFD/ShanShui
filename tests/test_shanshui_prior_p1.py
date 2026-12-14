"""Unit tests for ShanShui P1: anchor/void masks, schedule interpolation, S_rel, router, and protocol lock."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.p1.drafts import apply_void_carve_rgb, build_anchor_and_void_masks
from src.shanshui_prior.p1.evaluator import compute_s_rel
from src.shanshui_prior.p1.protocol import lock_protocol
from src.shanshui_prior.p1.qwen_adapter import interpolate_schedule
from src.shanshui_prior.p1.router import compute_dist_t


def _synthetic_landscape(h: int = 256, w: int = 256) -> np.ndarray:
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    # Upper sky/void is bright; middle mountain mass is dark textured; lower foreground anchor is dark
    cv2.fillPoly(img, [np.array([[20, 180], [90, 80], [160, 120], [230, 70], [250, 180]])], (55, 60, 65))
    cv2.rectangle(img, (0, 215), (w, h), (40, 45, 50), -1)
    rng = np.random.default_rng(7)
    noise = rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_anchor_and_void_masks_zero_overlap_and_matched_sham() -> None:
    rgb = _synthetic_landscape()
    res = build_anchor_and_void_masks(rgb, style="ink_wash", seed=42, max_edge=256)
    assert res["anchor_overlap_v1"] < 1e-6, f"V1 must not overlap anchor: {res['anchor_overlap_v1']}"
    if res["v1_mass"] > 1e-3:
        rel_diff = abs(res["v1_mass"] - res["vsham_mass"]) / res["v1_mass"]
        assert rel_diff < 0.25, f"Vsham mass {res['vsham_mass']} too far from V1 {res['v1_mass']}"
    carved = apply_void_carve_rgb(rgb, res["v1_soft"], "ink_wash")
    assert carved.shape == rgb.shape and carved.dtype == np.uint8


def test_interpolate_schedule_bounds_and_endpoints() -> None:
    knots = [1.0, 1.0, 1.0, 0.6, 0.2, 0.2, 0.2, 0.2]
    sched = interpolate_schedule(knots, 20)
    assert len(sched) == 20
    assert sched[0] == 1.0 and sched[-1] == 0.2
    assert all(0.2 <= v <= 1.0 for v in sched)
    assert sum(sched) > 2.0


def test_s_rel_counterfactual_sensitivity() -> None:
    rgb = _synthetic_landscape()
    h, w = rgb.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    warped = cv2.remap(
        rgb,
        np.clip(xs + 6.0 * np.sin(2 * np.pi * ys / 96.0), 0, w - 1),
        np.clip(ys + 6.0 * np.cos(2 * np.pi * xs / 96.0), 0, h - 1),
        interpolation=cv2.INTER_LINEAR,
    )
    deleted = rgb.copy()
    deleted[: h // 2, :, :] = 240
    flipped = np.flipud(rgb)

    s_id = compute_s_rel(rgb, rgb)["s_rel"]
    s_warp = compute_s_rel(rgb, warped)["s_rel"]
    s_del = compute_s_rel(rgb, deleted)["s_rel"]
    s_flip = compute_s_rel(rgb, flipped)["s_rel"]

    assert s_id >= s_warp
    assert s_warp > s_del, f"Expected warp ({s_warp}) > peak_delete ({s_del})"
    assert s_warp > s_flip, f"Expected warp ({s_warp}) > layer_flip ({s_flip})"


def test_compute_dist_t_and_safety_gate() -> None:
    rgb = _synthetic_landscape()
    bands = {
        "ink_wash": {
            col: {"q10": 0.0, "q50": 0.5, "q90": 1.0, "iqr": 0.5}
            for col in ("v_ratio", "v_contrast_log", "i_opt_density_iqr", "b_stroke_continuity", "p_chroma_mean", "p_ochre_frac", "p_blue_green_frac")
        }
    }
    sc_id = compute_dist_t(rgb, rgb, style="ink_wash", bands=bands, s_rel_floor=0.68)
    sc_flip = compute_dist_t(np.flipud(rgb), rgb, style="ink_wash", bands=bands, s_rel_floor=0.95)
    assert sc_id["dist_t"] >= 0.0
    assert sc_flip["safety_penalty"] > sc_id["safety_penalty"]


def test_lock_protocol_disjointness(tmp_path: Path) -> None:
    p0_dir = tmp_path / "runs/shanshui_prior/p0_test"
    (p0_dir / "manifests").mkdir(parents=True)
    rows = []
    for i in range(15):
        rows.append({"work_id": f"res_{i}", "domain": "N_natural_photo", "split": "N_test_reserve", "path": f"res_{i}.jpg"})
    for i in range(30):
        rows.append({"work_id": f"tst_{i}", "domain": "N_natural_photo", "split": "T_test", "path": f"tst_{i}.jpg"})
    for i in range(10):
        rows.append({"work_id": f"dev_{i}", "domain": "N_natural_photo", "split": "G_dev", "path": f"dev_{i}.jpg"})
    (p0_dir / "manifests/asset_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (p0_dir / "manifests/qwen_train_refs.json").write_text(json.dumps({"ink_wash": {"path": "r1.jpg"}}), encoding="utf-8")

    cfg = ShanshuiPriorConfig(
        run_id="p1_test",
        shanshui_root=str(tmp_path),
        output_root="runs/shanshui_prior/p1_test",
        seed=123,
        extra={"p0_run_dir": "runs/shanshui_prior/p0_test", "dev_sources": 12, "holdout_sources": 24, "second_seed_sources": 8},
    )
    out = lock_protocol(cfg)
    assert out["dev_sources"] == 12 and out["holdout_sources"] == 24
    lock = json.loads(Path(out["lock_path"]).read_text(encoding="utf-8"))
    dev_ids = {r["work_id"] for r in lock["dev_sources"]}
    hold_ids = {r["work_id"] for r in lock["holdout_sources"]}
    assert dev_ids.isdisjoint(hold_ids)
    assert all(wid.startswith("res_") for wid in dev_ids)
