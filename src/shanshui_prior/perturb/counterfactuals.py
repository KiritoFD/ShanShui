"""P0.3 E2: Controlled counterfactual perturbations on CPU to test prior specificity & sensitivity."""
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
from src.shanshui_prior.masks.regions import extract_region_masks, resize_keep_aspect


def _perturb_void_texture(rgb: np.ndarray, void_v: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Inject photographic noise/texture into void V only (should drop v_contrast_log, raise a_micro_noise_v)."""
    out = rgb.astype(np.float32)
    noise = rng.normal(0.0, 28.0 * strength, size=rgb.shape).astype(np.float32)
    m = void_v[:, :, None].astype(np.float32)
    out = np.clip(out + noise * m, 0, 255).astype(np.uint8)
    return out


def _perturb_void_rearrange(rgb: np.ndarray, void_v: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Shuffle 32x32 blocks across the image, preserving total void area while breaking spatial order."""
    h, w = rgb.shape[:2]
    bs = 32
    gh, gw = h // bs, w // bs
    if gh < 2 or gw < 2:
        return rgb.copy()
    out = rgb.copy()
    coords = [(r, c) for r in range(gh) for c in range(gw)]
    n_swap = max(2, int(len(coords) * 0.5 * strength))
    sel = rng.choice(len(coords), size=min(len(coords), n_swap), replace=False)
    perm = sel.copy()
    rng.shuffle(perm)
    for src_i, dst_i in zip(sel, perm):
        sr, sc = coords[src_i]
        dr, dc = coords[dst_i]
        out[dr * bs : (dr + 1) * bs, dc * bs : (dc + 1) * bs] = rgb[sr * bs : (sr + 1) * bs, sc * bs : (sc + 1) * bs]
    return out


def _perturb_solid_blur(rgb: np.ndarray, solid_f: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Blur solid F region only (destroys brushwork B1/B2 while preserving global color/layout)."""
    sigma = 1.0 + 4.0 * strength
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    m = solid_f[:, :, None]
    return np.where(m, blurred, rgb)


def _perturb_solid_orient_scramble(rgb: np.ndarray, solid_f: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Randomly rotate 16x16 patches inside solid F (breaks stroke continuity & orientation coherence)."""
    h, w = rgb.shape[:2]
    bs = 16
    out = rgb.copy()
    for r in range(0, h - bs + 1, bs):
        for c in range(0, w - bs + 1, bs):
            if solid_f[r : r + bs, c : c + bs].mean() > 0.6 and rng.random() < strength:
                k = int(rng.integers(1, 4))
                out[r : r + bs, c : c + bs] = np.rot90(out[r : r + bs, c : c + bs], k=k)
    return out


def _perturb_ink_compress(rgb: np.ndarray, core_m: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Compress luminance dynamic range toward mean inside M (tests I1 ink gradation)."""
    arr = rgb.astype(np.float32)
    mean_v = arr[core_m].mean(axis=0, keepdims=True)
    alpha = 0.75 * strength
    out = arr.copy()
    out[core_m] = arr[core_m] * (1.0 - alpha) + mean_v * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def _perturb_nuisance_jpeg(rgb: np.ndarray, _mask: np.ndarray, strength: float, _rng: np.random.Generator) -> np.ndarray:
    q = int(round(90 - 40 * strength))
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _perturb_nuisance_tint(rgb: np.ndarray, _mask: np.ndarray, strength: float, _rng: np.random.Generator) -> np.ndarray:
    arr = rgb.astype(np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * (1.0 + 0.04 * strength), 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * (1.0 - 0.08 * strength), 0, 255)
    return arr.astype(np.uint8)


def run_e2_perturbations(cfg: ShanshuiPriorConfig, *, sample_r: int = 45, sample_n: int = 45) -> dict[str, Any]:
    run_dir = cfg.run_dir
    manifest_path = run_dir / "manifests/asset_manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    r_eval = [r for r in rows if r["domain"] == "R_real_painting" and r["split"] in {"R_val", "R_test"}][:sample_r]
    n_eval = [r for r in rows if r["domain"] == "N_natural_photo" and r["split"] == "G_dev"][:sample_n]
    targets = r_eval + n_eval

    rng = np.random.default_rng(cfg.seed)
    pert_specs = [
        ("void_texture_inject", "void", _perturb_void_texture),
        ("void_rearrange", "void", _perturb_void_rearrange),
        ("solid_stroke_blur", "solid", _perturb_solid_blur),
        ("solid_orient_scramble", "solid", _perturb_solid_orient_scramble),
        ("ink_compress", "core", _perturb_ink_compress),
        ("nuisance_jpeg", "core", _perturb_nuisance_jpeg),
        ("nuisance_tint", "core", _perturb_nuisance_tint),
    ]

    out_rows: list[dict[str, Any]] = []
    for item in targets:
        p = Path(item["path"])
        if not p.exists():
            continue
        rgb = resize_keep_aspect(np.asarray(Image.open(p).convert("RGB")), max_edge=cfg.analysis_max_edge)
        masks = extract_region_masks(rgb, max_edge=cfg.analysis_max_edge)
        f0 = extract_prior_features(rgb, max_edge=cfg.analysis_max_edge, masks=masks)

        for pname, mask_kind, fn in pert_specs:
            m_use = masks.void_v if mask_kind == "void" else (masks.solid_f if mask_kind == "solid" else masks.core_m)
            for strength in (0.33, 0.67, 1.00):
                p_img = fn(rgb, m_use, strength, rng)
                fp = extract_prior_features(p_img, max_edge=cfg.analysis_max_edge)
                rec: dict[str, Any] = {
                    "asset_id": item["asset_id"],
                    "domain": item["domain"],
                    "style": item["style"],
                    "perturbation": pname,
                    "strength": strength,
                }
                for col in FEATURE_COLUMNS:
                    rec[f"delta_{col}"] = round(fp[col] - f0[col], 6)
                out_rows.append(rec)

    df = pd.DataFrame(out_rows)
    feat_dir = run_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    csv_path = feat_dir / "perturbation_results.csv"
    df.to_csv(csv_path, index=False)

    # Summarize mean deltas at strength=1.0 across key target metrics
    key_cols = [
        "v_ratio", "v_contrast_log", "v_spatial_entropy_4x4",
        "b_coherence_fine", "b_stroke_continuity", "b_xdog_density",
        "i_opt_density_std", "i_wash_transition_width",
        "c_focus_concentration", "p_chroma_mean", "a_highfreq_ratio", "a_micro_noise_v",
    ]
    df_max = df[df["strength"] == 1.00]
    summary_rows = []
    for pname, _, _ in pert_specs:
        sub = df_max[df_max["perturbation"] == pname]
        row = {"perturbation": pname}
        for kc in key_cols:
            row[kc] = round(float(sub[f"delta_{kc}"].mean()), 4)
        summary_rows.append(row)

    df_sum = pd.DataFrame(summary_rows)
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(reports_dir / "e2_summary.csv", index=False)

    md = [
        "# Shanshui P0.3 E2 Counterfactual Perturbation Report",
        "",
        f"- **Evaluated Images**: {len(targets)} ({len(r_eval)} real paintings + {len(n_eval)} dev photos)",
        f"- **Total Perturbation Runs**: {len(df)} (7 perturbations × 3 strengths)",
        "",
        "## Mean ΔFeature at Strength = 1.00",
        "",
        "| Perturbation | Δv_contrast_log | Δb_coh_fine | Δb_stroke_cont | Δi_std | Δp_chroma | Δa_micro_noise_v |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| `{r['perturbation']}` | {r['v_contrast_log']:+.4f} | {r['b_coherence_fine']:+.4f} | "
            f"{r['b_stroke_continuity']:+.4f} | {r['i_opt_density_std']:+.4f} | "
            f"{r['p_chroma_mean']:+.4f} | {r['a_micro_noise_v']:+.4f} |"
        )
    (reports_dir / "E2_PERTURBATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    return {"n_images": len(targets), "total_rows": len(df)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P0.3 E2 counterfactual perturbations.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_e2_perturbations(cfg), indent=2))


if __name__ == "__main__":
    main()
