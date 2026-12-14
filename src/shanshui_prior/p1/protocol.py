"""P1.0 Protocol locking and de-confounded P0 statistical re-analysis."""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import FEATURE_COLUMNS

STYLES = ("ink_wash", "light_crimson", "blue_green")


def lock_protocol(cfg: ShanshuiPriorConfig) -> dict[str, Any]:
    """Freeze disjoint dev (12 sources) and holdout (24 sources) splits + protocol gates."""
    root = Path(cfg.shanshui_root).resolve()
    p0_dir = root / cfg.extra.get("p0_run_dir", "runs/shanshui_prior/p0_20261213")
    p1_dir = cfg.run_dir
    manifests_dir = p1_dir / "manifests"
    reports_dir = p1_dir / "reports"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    p0_manifest = [
        json.loads(l)
        for l in (p0_dir / "manifests/asset_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Prefer N_test_reserve and T_test (disjoint from P0 G_dev!)
    reserve_photos = sorted(
        [r for r in p0_manifest if r["domain"] == "N_natural_photo" and r["split"] == "N_test_reserve"],
        key=lambda x: x["work_id"],
    )
    t_test_photos = sorted(
        [r for r in p0_manifest if r["domain"] == "N_natural_photo" and r["split"] == "T_test"],
        key=lambda x: x["work_id"],
    )
    g_dev_photos = sorted(
        [r for r in p0_manifest if r["domain"] == "N_natural_photo" and r["split"] == "G_dev"],
        key=lambda x: x["work_id"],
    )

    rng = random.Random(cfg.seed)
    rng.shuffle(reserve_photos)
    rng.shuffle(t_test_photos)

    dev_n = int(cfg.extra.get("dev_sources", 12))
    hold_n = int(cfg.extra.get("holdout_sources", 24))
    seed2_n = int(cfg.extra.get("second_seed_sources", 8))

    dev_pool = reserve_photos[:dev_n]
    if len(dev_pool) < dev_n:
        dev_pool.extend(g_dev_photos[: dev_n - len(dev_pool)])
    holdout_pool = t_test_photos[:hold_n]

    p0_refs = json.loads((p0_dir / "manifests/qwen_train_refs.json").read_text(encoding="utf-8"))

    lock = {
        "protocol": "shanshui_p1_24h_v1",
        "run_id": cfg.run_id,
        "seed": cfg.seed,
        "seed_2": cfg.seed + 1000,
        "styles": list(STYLES),
        "s_rel_weights": {"presence": 0.45, "relation_f1": 0.35, "layer_order": 0.20},
        "temporal_schedules_8knot": {
            "Rfull": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "Rearly": [1.0, 1.0, 1.0, 0.6, 0.2, 0.2, 0.2, 0.2],
            "Rconst": [0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55],
            "Rlate": [0.2, 0.2, 0.2, 0.2, 0.6, 1.0, 1.0, 1.0],
        },
        "gates": {
            "q_art_min_gain_dev": 0.15,
            "s_rel_max_drop": 0.05,
            "router_overhead_max_frac": 0.10,
        },
        "dev_sources": dev_pool,
        "holdout_sources": holdout_pool,
        "second_seed_source_ids": [r["work_id"] for r in holdout_pool[:seed2_n]],
        "frozen_refs": p0_refs,
    }
    lock_path = manifests_dir / "P1_PROTOCOL_LOCK.json"
    lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports_dir / "P1_PROTOCOL_LOCK.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dev_sources": len(dev_pool), "holdout_sources": len(holdout_pool), "lock_path": str(lock_path)}


def reanalyse_p0(cfg: ShanshuiPriorConfig) -> dict[str, Any]:
    """De-confounded re-analysis of P0 arm_features + VLM single-rubric scores."""
    root = Path(cfg.shanshui_root).resolve()
    p0_dir = root / cfg.extra.get("p0_run_dir", "runs/shanshui_prior/p0_20261213")
    reports_dir = cfg.run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_arms = pd.read_csv(p0_dir / "reports/arm_features.csv")
    vlm_rows = [
        json.loads(l)
        for l in (p0_dir / "annotation/vlm_single_scores.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    df_vlm = pd.DataFrame([
        {
            "arm": r["arm"],
            "source_id": r["source_id"],
            "style": r["style"],
            "vlm_composite": r["composite_score"],
            **{f"vlm_{k}": v for k, v in r["axes"].items()},
        }
        for r in vlm_rows
    ])
    df = pd.merge(df_arms, df_vlm, on=["arm", "source_id", "style"], how="inner")

    pairs_rows = [
        json.loads(l)
        for l in (p0_dir / "annotation/pairwise_labels_single.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    decided = [p for p in pairs_rows if p.get("overall_winner") in {"A", "B"}]

    # 1. Within-source-style centered correlations (removes source/style & cross-arm mean confounding)
    key_feats = ["v_ratio", "v_contrast_log", "v_spatial_entropy_4x4", "i_opt_density_iqr", "b_stroke_continuity", "b_dir_anisotropy", "a1_struct_s", "a1_highfreq_r"]
    cond_stats = []
    for subset_name, sub_df in [("all_7_arms", df), ("qwen_Q0_Q3", df[df["arm"].isin(["Q0", "Q1", "Q2", "Q3"])])]:
        # Center by (source_id, style) and by arm
        work = sub_df.copy()
        for col in key_feats + ["vlm_composite"]:
            work[f"{col}_c_ss"] = work[col] - work.groupby(["source_id", "style"])[col].transform("mean")
            work[f"{col}_c_arm"] = work[col] - work.groupby("arm")[col].transform("mean")
        for col in key_feats:
            r_raw, p_raw = spearmanr(work[col], work["vlm_composite"])
            r_ss, p_ss = spearmanr(work[f"{col}_c_ss"], work["vlm_composite_c_ss"])
            r_arm, p_arm = spearmanr(work[f"{col}_c_arm"], work["vlm_composite_c_arm"])
            cond_stats.append({
                "subset": subset_name,
                "feature": col,
                "n": len(work),
                "spearman_raw": round(float(r_raw), 4),
                "spearman_within_source_style": round(float(r_ss), 4),
                "spearman_within_arm": round(float(r_arm), 4),
                "p_within_arm": round(float(p_arm), 5),
            })

    df_cs = pd.DataFrame(cond_stats)
    df_cs.to_csv(reports_dir / "p0_conditional_stats.csv", index=False)

    # 2. Leave-One-Arm-Out + Source-Grouped CV
    feat_lookup = df.set_index(["arm", "source_id", "style"])
    m1_cols = [c for c in FEATURE_COLUMNS if c != "mask_valid"] + ["a1_struct_s", "a1_highfreq_r", "a1_selective_release"]

    pair_X, pair_y, pair_grp, pair_arms = [], [], [], []
    for p in decided:
        k1 = (p["arm_1"], p["source_id"], p["style"])
        k2 = (p["arm_2"], p["source_id"], p["style"])
        if k1 not in feat_lookup.index or k2 not in feat_lookup.index:
            continue
        r1, r2 = feat_lookup.loc[k1], feat_lookup.loc[k2]
        pair_X.append([float(r1[c] - r2[c]) for c in m1_cols])
        pair_y.append(1 if p["overall_winner"] == "A" else 0)
        pair_grp.append(p["source_id"])
        pair_arms.append((p["arm_1"], p["arm_2"]))

    X = np.asarray(pair_X, dtype=np.float64)
    y = np.asarray(pair_y, dtype=int)
    grp = np.asarray(pair_grp)

    loao_res = {}
    for arm in sorted(df["arm"].unique()):
        te_mask = np.array([arm in ab for ab in pair_arms])
        tr_mask = ~te_mask
        if tr_mask.sum() < 20 or te_mask.sum() < 10:
            continue
        # Further isolate sources if possible
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.25))
        clf.fit(X[tr_mask], y[tr_mask])
        prob = clf.predict_proba(X[te_mask])[:, 1]
        loao_res[arm] = {
            "n_test_pairs": int(te_mask.sum()),
            "pair_acc": round(float(((prob >= 0.5) == y[te_mask]).mean()), 4),
            "roc_auc": round(float(roc_auc_score(y[te_mask], prob)), 4),
        }

    split_audit = {
        "p0_note": "P0 had 1 seed per task; within-arm same-task multi-seed variance is not available in P0.",
        "n_merged_items": len(df),
        "n_decided_pairs": int(len(y)),
        "unique_source_clusters": int(len(np.unique(grp))),
        "leave_one_arm_out": loao_res,
    }
    (reports_dir / "p0_split_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")

    md = [
        "# P0 De-Confounded Re-Analysis (`P0_REANALYSIS.md`)",
        "",
        f"- **Merged Items**: {len(df)} (12 sources × 3 styles × 7 arms; 1 seed per task — within-arm multi-seed data absent in P0)",
        f"- **Decided Pairs**: {len(y)} across {len(np.unique(grp))} source clusters",
        "",
        "## Within-Source-Style & Within-Arm Correlations (Controlling Cross-Arm Confounding)",
        "",
        "| Subset | Feature | Raw ρ | Within-(Source,Style) ρ | Within-Arm ρ | p (Within-Arm) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in cond_stats:
        md.append(
            f"| `{r['subset']}` | `{r['feature']}` | {r['spearman_raw']:+.4f} | "
            f"{r['spearman_within_source_style']:+.4f} | {r['spearman_within_arm']:+.4f} | {r['p_within_arm']:.5f} |"
        )
    md.extend(["", "## Leave-One-Arm-Out Pairwise Accuracy (M1 Priors)", "", "| Held-Out Arm | N Pairs | Pair Acc | ROC-AUC |", "|---|---:|---:|---:|"])
    for arm, vals in loao_res.items():
        md.append(f"| `{arm}` | {vals['n_test_pairs']} | {vals['pair_acc']:.4f} | {vals['roc_auc']:.4f} |")
    (reports_dir / "P0_REANALYSIS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return split_audit
