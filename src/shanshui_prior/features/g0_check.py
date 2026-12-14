"""P0.1 / G0 measurability, mask coverage, and JPEG/resize stability check."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import FEATURE_COLUMNS, extract_prior_features
from src.shanshui_prior.masks.regions import extract_region_masks


def _jpeg_reencode(rgb_u8: np.ndarray, quality: int = 80) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _resize_roundtrip(rgb_u8: np.ndarray, scale: float = 0.75) -> np.ndarray:
    h, w = rgb_u8.shape[:2]
    nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    small = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def run_g0_check(cfg: ShanshuiPriorConfig, *, sample_n: int = 60) -> dict[str, Any]:
    run_dir = cfg.run_dir
    manifest_path = run_dir / "manifests/asset_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run P0.0 audit first: {manifest_path}")

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    r_rows = [r for r in rows if r["domain"] == "R_real_painting"][:sample_n]

    base_feats = []
    jpeg_diffs = []
    resize_diffs = []
    valid_flags = []
    cov_m, cov_v, cov_f = [], [], []

    for r in r_rows:
        p = Path(r["path"])
        if not p.exists():
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        masks = extract_region_masks(rgb, max_edge=cfg.analysis_max_edge)
        f0 = extract_prior_features(rgb, max_edge=cfg.analysis_max_edge, masks=masks)
        f_jpg = extract_prior_features(_jpeg_reencode(rgb, quality=80), max_edge=cfg.analysis_max_edge)
        f_res = extract_prior_features(_resize_roundtrip(rgb, scale=0.75), max_edge=cfg.analysis_max_edge)

        base_feats.append(f0)
        valid_flags.append(masks.valid_flag)
        cov_m.append(masks.coverage_m)
        cov_v.append(masks.coverage_v)
        cov_f.append(masks.coverage_f)

        jpeg_diffs.append({k: abs(f_jpg[k] - f0[k]) for k in FEATURE_COLUMNS})
        resize_diffs.append({k: abs(f_res[k] - f0[k]) for k in FEATURE_COLUMNS})

    df_base = pd.DataFrame(base_feats)
    df_jpg = pd.DataFrame(jpeg_diffs)
    df_res = pd.DataFrame(resize_diffs)

    # Normalized MAE relative to cross-image IQR/std
    stability_rows = []
    for col in FEATURE_COLUMNS:
        std = float(df_base[col].std())
        iqr = float(np.percentile(df_base[col], 75) - np.percentile(df_base[col], 25))
        scale = max(std, iqr, 1e-6)
        jpg_nmae = float(df_jpg[col].mean() / scale)
        res_nmae = float(df_res[col].mean() / scale)
        stability_rows.append({
            "feature": col,
            "mean": round(float(df_base[col].mean()), 5),
            "std": round(std, 5),
            "jpeg80_nmae": round(jpg_nmae, 4),
            "resize75_nmae": round(res_nmae, 4),
            "g0_stable": bool(jpg_nmae < 0.35 and res_nmae < 0.45),
        })

    df_stab = pd.DataFrame(stability_rows)
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    df_stab.to_csv(reports_dir / "g0_stability.csv", index=False)

    summary = {
        "n_checked": len(base_feats),
        "valid_mask_rate": round(float(np.mean(valid_flags)) if valid_flags else 0.0, 4),
        "mean_coverage_m": round(float(np.mean(cov_m)) if cov_m else 0.0, 4),
        "mean_coverage_v": round(float(np.mean(cov_v)) if cov_v else 0.0, 4),
        "mean_coverage_f": round(float(np.mean(cov_f)) if cov_f else 0.0, 4),
        "g0_stable_features": int(df_stab["g0_stable"].sum()),
        "total_features": len(FEATURE_COLUMNS),
    }

    md = [
        "# Shanshui P0.1 G0 Measurability & Stability Report",
        "",
        f"- **Sampled Real Paintings**: {summary['n_checked']}",
        f"- **Valid Mask Rate**: {summary['valid_mask_rate']:.2%}",
        f"- **Mean Coverage**: M={summary['mean_coverage_m']:.3f}, V={summary['mean_coverage_v']:.3f}, F={summary['mean_coverage_f']:.3f}",
        f"- **G0 Stable Features (JPEG-80 nMAE < 0.35 & Resize-0.75 nMAE < 0.45)**: {summary['g0_stable_features']}/{summary['total_features']}",
        "",
        "| Feature | Mean | Std | JPEG-80 nMAE | Resize-0.75 nMAE | G0 Stable |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in stability_rows:
        md.append(
            f"| `{row['feature']}` | {row['mean']:.4f} | {row['std']:.4f} | "
            f"{row['jpeg80_nmae']:.4f} | {row['resize75_nmae']:.4f} | {'PASS' if row['g0_stable'] else 'WARN'} |"
        )
    (reports_dir / "G0_MEASURABILITY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P0.1 G0 measurability check.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample-n", type=int, default=60)
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_g0_check(cfg, sample_n=args.sample_n), indent=2))


if __name__ == "__main__":
    main()
