"""P0.4 E3: Pairwise perception alignment (M0 baseline vs M1 L0 priors vs M2 combined)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import FEATURE_COLUMNS, extract_paired_abstraction, extract_prior_features

M0_COLS = ["m0_luma_mean", "m0_luma_std", "m0_sat_mean", "m0_edge_mean", "a1_struct_s", "a1_highfreq_r"]


def _extract_m0(rgb_u8: np.ndarray) -> dict[str, float]:
    import cv2
    arr = rgb_u8.astype(np.float32) / 255.0
    y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    return {
        "m0_luma_mean": float(y.mean()),
        "m0_luma_std": float(y.std()),
        "m0_sat_mean": float(hsv[:, :, 1].mean()),
        "m0_edge_mean": float(edge.mean()),
    }


def _cluster_bootstrap_acc(y_true: np.ndarray, y_prob: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_by_c = {c: np.where(clusters == c)[0] for c in uniq}
    accs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_c[c] for c in sampled])
        acc = float(((y_prob[idx] >= 0.5) == y_true[idx]).mean())
        accs.append(acc)
    mean_acc = float(((y_prob >= 0.5) == y_true).mean())
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return round(mean_acc, 4), round(float(lo), 4), round(float(hi), 4)


def run_e3_alignment(cfg: ShanshuiPriorConfig, *, labels_name: str = "pairwise_labels_single.jsonl") -> dict[str, Any]:
    run_dir = cfg.run_dir
    pairs_path = run_dir / "annotation" / labels_name
    if not pairs_path.exists():
        pairs_path = run_dir / "annotation/pairwise_labels.jsonl"
    if not pairs_path.exists():
        raise FileNotFoundError(f"Missing pairwise labels: {pairs_path}")

    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    decided = [p for p in pairs if p.get("overall_winner") in {"A", "B"}]
    if len(decided) < 10:
        raise ValueError(f"Too few decided pairs ({len(decided)}) for E3 alignment")

    # Cache per-image features
    feat_cache: dict[str, dict[str, float]] = {}
    for p in decided:
        src_rgb = np.asarray(Image.open(p["source_path"]).convert("RGB"))
        for img_path in (p["path_1"], p["path_2"]):
            if img_path not in feat_cache:
                out_rgb = np.asarray(Image.open(img_path).convert("RGB"))
                f = extract_prior_features(out_rgb, max_edge=cfg.analysis_max_edge)
                f.update(extract_paired_abstraction(src_rgb, out_rgb))
                f.update(_extract_m0(out_rgb))
                feat_cache[img_path] = f

    m1_cols = [c for c in FEATURE_COLUMNS if c != "mask_valid"] + ["a1_selective_release"]
    all_cols = M0_COLS + m1_cols

    rows_x = []
    y_list = []
    groups = []
    for p in decided:
        f1 = feat_cache[p["path_1"]]
        f2 = feat_cache[p["path_2"]]
        diff = {c: f1[c] - f2[c] for c in all_cols}
        rows_x.append(diff)
        y_list.append(1 if p["overall_winner"] == "A" else 0)
        groups.append(p["source_id"])

    df_x = pd.DataFrame(rows_x)
    y = np.asarray(y_list, dtype=int)
    grp = np.asarray(groups)

    # Single-feature Spearman correlations on delta f vs winner
    single_corrs = []
    for c in m1_cols:
        rho, pval = spearmanr(df_x[c].to_numpy(), y)
        single_corrs.append({"feature": c, "spearman_rho": round(float(rho), 4), "p_value": round(float(pval), 5)})
    df_sc = pd.DataFrame(single_corrs).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False)

    # Grouped 5-fold CV for M0, M1, M2
    gkf = GroupKFold(n_splits=min(5, len(np.unique(grp))))
    model_results: dict[str, Any] = {}
    oof_probs: dict[str, np.ndarray] = {}

    for mname, cols in (("M0_baseline", M0_COLS), ("M1_priors", m1_cols), ("M2_combined", all_cols)):
        X = df_x[cols].fillna(0.0).to_numpy()
        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in gkf.split(X, y, grp):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.25))
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        oof_probs[mname] = oof
        acc, lo, hi = _cluster_bootstrap_acc(y, oof, grp, n_boot=2000, seed=cfg.seed)
        auc = round(float(roc_auc_score(y, oof)), 4)
        model_results[mname] = {"pair_acc": acc, "ci_95": [lo, hi], "roc_auc": auc}

    # Paired bootstrap M2 - M0
    rng = np.random.default_rng(cfg.seed)
    uniq = np.unique(grp)
    idx_by_c = {c: np.where(grp == c)[0] for c in uniq}
    diffs_m2_m0 = []
    for _ in range(2000):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_c[c] for c in sampled])
        acc2 = float(((oof_probs["M2_combined"][idx] >= 0.5) == y[idx]).mean())
        acc0 = float(((oof_probs["M0_baseline"][idx] >= 0.5) == y[idx]).mean())
        diffs_m2_m0.append(acc2 - acc0)
    d_lo, d_hi = np.percentile(diffs_m2_m0, [2.5, 97.5])
    delta_m2_m0 = {
        "mean_diff": round(model_results["M2_combined"]["pair_acc"] - model_results["M0_baseline"]["pair_acc"], 4),
        "ci_95": [round(float(d_lo), 4), round(float(d_hi), 4)],
    }

    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = {
        "note": "G3-VLM pre-screening using blind AB/BA Qwen3VL-8B-Instruct; human pilot pending.",
        "total_pairs": len(pairs),
        "decided_pairs": len(decided),
        "tie_rate": round(1.0 - len(decided) / max(1, len(pairs)), 4),
        "models": model_results,
        "delta_M2_minus_M0": delta_m2_m0,
        "top_single_features": df_sc.head(15).to_dict(orient="records"),
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Shanshui P0.4 E3 Perception Alignment Report (`PERCEPTION_ALIGNMENT.md`)",
        "",
        "> **Scope Note**: Labels in this round are **G3-VLM pre-screening** (`Qwen3VL-8B-Instruct` blind AB/BA). Professional & lay human pilot validation remains pending and is not claimed here.",
        "",
        f"- **Total Pairs**: {len(pairs)} (Decided A/B: {len(decided)}, Tie rate: {metrics_out['tie_rate']:.2%})",
        f"- **M0 (Baseline image/structure stats)**: Pair Acc = {model_results['M0_baseline']['pair_acc']:.4f} {model_results['M0_baseline']['ci_95']}, AUC = {model_results['M0_baseline']['roc_auc']:.4f}",
        f"- **M1 (L0 Shanshui Priors)**: Pair Acc = {model_results['M1_priors']['pair_acc']:.4f} {model_results['M1_priors']['ci_95']}, AUC = {model_results['M1_priors']['roc_auc']:.4f}",
        f"- **M2 (M0 + M1 Combined)**: Pair Acc = {model_results['M2_combined']['pair_acc']:.4f} {model_results['M2_combined']['ci_95']}, AUC = {model_results['M2_combined']['roc_auc']:.4f}",
        f"- **Δ(M2 − M0)**: {delta_m2_m0['mean_diff']:+.4f} (95% cluster-bootstrap CI: {delta_m2_m0['ci_95']})",
        "",
        "## Top Single-Feature Correlations (ΔFeature vs Winner)",
        "",
        "| Feature | Spearman ρ | p-value |",
        "|---|---:|---:|",
    ]
    for r in metrics_out["top_single_features"]:
        md.append(f"| `{r['feature']}` | {r['spearman_rho']:+.4f} | {r['p_value']:.5f} |")
    (reports_dir / "PERCEPTION_ALIGNMENT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return metrics_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P0.4 E3 perception alignment.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_e3_alignment(cfg), indent=2))


if __name__ == "__main__":
    main()
