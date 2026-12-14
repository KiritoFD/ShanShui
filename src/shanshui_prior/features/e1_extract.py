"""P0.3 E1: Extract L0 features across R/N, run anti-shortcut & source-holdout validation."""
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import FEATURE_COLUMNS, extract_prior_features
from src.shanshui_prior.masks.regions import resize_keep_aspect


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta in [-1, 1]: P(a > b) - P(a < b)."""
    if a.size == 0 or b.size == 0:
        return 0.0
    # Vectorized exact computation for moderate sizes
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (a.size * b.size))


def _transform_gray(rgb_u8: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    return np.stack([g, g, g], axis=-1)


def _transform_fog(rgb_u8: np.ndarray) -> np.ndarray:
    h = rgb_u8.shape[0]
    y_grad = np.linspace(0.55, 0.05, h, dtype=np.float32)[:, None, None]
    out = rgb_u8.astype(np.float32) * (1.0 - y_grad) + 235.0 * y_grad
    return np.clip(out, 0, 255).astype(np.uint8)


def _transform_std_jpg80(rgb_u8: np.ndarray) -> np.ndarray:
    im = resize_keep_aspect(rgb_u8, max_edge=512)
    buf = io.BytesIO()
    Image.fromarray(im).save(buf, format="JPEG", quality=80)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _transform_tint(rgb_u8: np.ndarray) -> np.ndarray:
    arr = rgb_u8.astype(np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.04 + 6.0, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.01 + 2.0, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.90, 0, 255)
    return arr.astype(np.uint8)


def _auc_and_delta(df_pos: pd.DataFrame, df_neg: pd.DataFrame, col: str) -> tuple[float, float]:
    y_true = np.concatenate([np.ones(len(df_pos)), np.zeros(len(df_neg))])
    y_score = np.concatenate([df_pos[col].to_numpy(), df_neg[col].to_numpy()])
    if np.std(y_score) < 1e-12:
        return 0.5, 0.0
    auc = float(roc_auc_score(y_true, y_score))
    if auc < 0.5:
        auc = 1.0 - auc
    delta = _cliffs_delta(df_pos[col].to_numpy(), df_neg[col].to_numpy())
    return round(auc, 4), round(delta, 4)


def run_e1(cfg: ShanshuiPriorConfig) -> dict[str, Any]:
    run_dir = cfg.run_dir
    manifest_path = run_dir / "manifests/asset_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records: list[dict[str, Any]] = []

    for i, r in enumerate(rows):
        p = Path(r["path"])
        if not p.exists():
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        feats = extract_prior_features(rgb, max_edge=cfg.analysis_max_edge)
        rec = {
            "asset_id": r["asset_id"],
            "domain": r["domain"],
            "group_id": r["group_id"],
            "source": r["source"],
            "style": r["style"],
            "split": r["split"],
            "variant": "original",
        }
        rec.update(feats)
        records.append(rec)

        # Anti-shortcut variants on balanced 150 R + 150 N subset
        if r["domain"] == "N_natural_photo" and len([x for x in records if x["variant"] == "N_grayscale"]) < 150:
            for vname, fn in (("N_grayscale", _transform_gray), ("N_fog_sim", _transform_fog)):
                vf = extract_prior_features(fn(rgb), max_edge=cfg.analysis_max_edge)
                vrec = {**rec, "domain": vname, "variant": vname}
                vrec.update(vf)
                records.append(vrec)
        if r["domain"] == "R_real_painting" and len([x for x in records if x["variant"] == "R_std_jpg80"]) < 150:
            for vname, fn in (("R_std_jpg80", _transform_std_jpg80), ("R_tint_shift", _transform_tint)):
                vf = extract_prior_features(fn(rgb), max_edge=cfg.analysis_max_edge)
                vrec = {**rec, "domain": vname, "variant": vname}
                vrec.update(vf)
                records.append(vrec)

        if (i + 1) % 300 == 0:
            print(f"[E1] processed {i + 1}/{len(rows)} assets", flush=True)

    df = pd.DataFrame(records)
    feat_dir = run_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    pq_path = feat_dir / "feature_table.parquet"
    df.to_parquet(pq_path, index=False)

    df_r = df[df["domain"] == "R_real_painting"]
    df_n = df[df["domain"] == "N_natural_photo"]
    df_ng = df[df["domain"] == "N_grayscale"]
    df_nf = df[df["domain"] == "N_fog_sim"]
    df_rs = df[df["domain"] == "R_std_jpg80"]

    # Group-wise 5-fold CV linear probe (sklearn LogisticRegression) on R vs N
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    df_rn = pd.concat([df_r, df_n], ignore_index=True)
    y_rn = (df_rn["domain"] == "R_real_painting").astype(int).to_numpy()
    X_rn = df_rn[FEATURE_COLUMNS].fillna(0.0).to_numpy()
    groups_rn = df_rn["group_id"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    cv_aucs = []
    for tr_idx, va_idx in gkf.split(X_rn, y_rn, groups_rn):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
        clf.fit(X_rn[tr_idx], y_rn[tr_idx])
        prob = clf.predict_proba(X_rn[va_idx])[:, 1]
        cv_aucs.append(float(roc_auc_score(y_rn[va_idx], prob)))

    # Leave-one-source-out: train on clap+wash_trainB, test on clpd vs N
    df_r_clpd = df_r[df_r["source"] == "clpd"]
    df_r_other = df_r[df_r["source"] != "clpd"]
    loso_auc = 0.5
    if len(df_r_clpd) >= 20 and len(df_r_other) >= 20:
        n_half = len(df_n) // 2
        X_tr = pd.concat([df_r_other, df_n.iloc[:n_half]])[FEATURE_COLUMNS].fillna(0.0).to_numpy()
        y_tr = np.concatenate([np.ones(len(df_r_other)), np.zeros(n_half)])
        X_te = pd.concat([df_r_clpd, df_n.iloc[n_half:]])[FEATURE_COLUMNS].fillna(0.0).to_numpy()
        y_te = np.concatenate([np.ones(len(df_r_clpd)), np.zeros(len(df_n) - n_half)])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
        clf.fit(X_tr, y_tr)
        loso_auc = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))

    metric_rows = []
    for col in FEATURE_COLUMNS:
        auc_rn, d_rn = _auc_and_delta(df_r, df_n, col)
        auc_rng, d_rng = _auc_and_delta(df_r, df_ng, col)
        auc_rnf, _ = _auc_and_delta(df_r, df_nf, col)
        auc_std, _ = _auc_and_delta(df_rs, df_n, col)
        g1_pass = bool(auc_rn >= 0.65 and auc_rng >= 0.60 and auc_std >= 0.65)
        metric_rows.append({
            "feature": col,
            "r_mean": round(float(df_r[col].mean()), 4),
            "n_mean": round(float(df_n[col].mean()), 4),
            "auc_R_vs_N": auc_rn,
            "cliffs_delta": d_rn,
            "auc_R_vs_N_gray": auc_rng,
            "auc_R_vs_N_fog": auc_rnf,
            "auc_Rstd_vs_N": auc_std,
            "g1_pass": g1_pass,
        })

    df_m = pd.DataFrame(metric_rows).sort_values("auc_R_vs_N", ascending=False)
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    df_m.to_csv(reports_dir / "e1_metrics.csv", index=False)

    md = [
        "# Shanshui P0.3 E1 Distribution & Anti-Shortcut Report",
        "",
        f"- **Total Feature Rows (`feature_table.parquet`)**: {len(df)} (R={len(df_r)}, N={len(df_n)}, anti-shortcut controls={len(df)-len(df_r)-len(df_n)})",
        f"- **GroupKFold (5-fold, group=work_id) Linear Probe ROC-AUC (`R vs N`)**: {np.mean(cv_aucs):.4f} ± {np.std(cv_aucs):.4f}",
        f"- **Leave-One-Source-Out (`clpd` held out) ROC-AUC**: {loso_auc:.4f}",
        f"- **G1-passing individual features (AUC_RN >= 0.65, AUC_RN_gray >= 0.60, AUC_Rstd >= 0.65)**: {int(df_m['g1_pass'].sum())}/{len(df_m)}",
        "",
        "## Top Discriminative Features (Sorted by AUC R vs N)",
        "",
        "| Feature | R mean | N mean | AUC(R vs N) | Cliff's δ | AUC(R vs Gray) | AUC(R vs Fog) | AUC(R_std vs N) | G1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for _, row in df_m.head(20).iterrows():
        md.append(
            f"| `{row['feature']}` | {row['r_mean']:.4f} | {row['n_mean']:.4f} | "
            f"{row['auc_R_vs_N']:.4f} | {row['cliffs_delta']:+.4f} | {row['auc_R_vs_N_gray']:.4f} | "
            f"{row['auc_R_vs_N_fog']:.4f} | {row['auc_Rstd_vs_N']:.4f} | {'PASS' if row['g1_pass'] else '-'} |"
        )
    (reports_dir / "E1_DISTRIBUTION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    return {
        "total_rows": len(df),
        "cv_auc_mean": round(float(np.mean(cv_aucs)), 4),
        "loso_clpd_auc": round(loso_auc, 4),
        "g1_pass_count": int(df_m["g1_pass"].sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P0.3 E1 feature extraction and anti-shortcut audit.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_e1(cfg), indent=2))


if __name__ == "__main__":
    main()
