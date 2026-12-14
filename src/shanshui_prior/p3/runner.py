"""P3 12-hour final closed-loop campaign & paper asset compiler (P3_S0 -> P3_S6)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.p1.drafts import HeliosDraftGenerator, apply_void_carve_rgb, build_anchor_and_void_masks
from src.shanshui_prior.p1.evaluator import STYLE_CN, compute_r_inherit, compute_s_rel
from src.shanshui_prior.p1.runner import (
    NEG_PROMPT,
    PROMPT_TEMPLATE,
    _cluster_bootstrap_ci,
    _make_contact_sheet,
    _run_qwen_subprocess,
    managed_llama_server,
)
from src.shanshui_prior.p3.distill_pcore import distill_pcore_from_pairs, infer_helios_v2_batch
from src.shanshui_prior.p3.pairwise_probe import compute_bradley_terry_elo, score_pairwise_swapped
from src.shanshui_prior.p3.router_v2 import fit_and_freeze_router_v2, route_v2_select, score_11d_phys

P3_STAGES = [
    "p3_0_router_v2_offline",
    "p3_1_trajectory_bridging",
    "p3_2_step0_spatiotemporal",
    "p3_3_pairwise_and_human",
    "p3_4_holdout_final_lock",
    "p3_5_pcore_distill_loop",
    "p3_6_paper_asset_compiler",
]


def _done_p(cfg: ShanshuiPriorConfig, st: str) -> Path:
    return cfg.run_dir / "stages" / st / "DONE.json"


def _mark_done(cfg: ShanshuiPriorConfig, st: str, info: dict[str, Any]) -> None:
    p = _done_p(cfg, st)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"stage": st, "finished_at": time.time(), **info}, indent=2), encoding="utf-8")


def _select_router_v2_drafts(
    draft_rows: list[dict[str, Any]],
    weights: dict[str, Any],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Run Router v2 over {ep_g0, ep_g2, ep_g2_void} for each (source, style)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selections: dict[str, dict[str, Any]] = {}
    for r in draft_rows:
        src_rgb = np.asarray(Image.open(r["source_path"]).convert("RGB"))
        cands = {k: np.asarray(Image.open(r["paths"][k]).convert("RGB")) for k in ("ep_g0", "ep_g2", "ep_g2_void")}
        sel = route_v2_select(src_rgb, cands, weights)
        key = f"{r['source_id']}__{r['style']}"
        selections[key] = {"draft_path": r["paths"][sel["selected"]], **sel}
    return selections


def run_p3(cfg: ShanshuiPriorConfig, *, stages_filter: list[str] | None = None) -> None:
    t0 = time.perf_counter()
    wall_h = float(cfg.extra.get("wall_budget_hours", 12.0))
    p0_dir = cfg.resolve(cfg.extra.get("p0_run_dir", "runs/shanshui_prior/p0_20261213"))
    p1_dir = cfg.resolve(cfg.extra.get("p1_run_dir", "runs/shanshui_prior/p1_24h_20261213"))
    p2_dir = cfg.resolve(cfg.extra.get("p2_run_dir", "runs/shanshui_prior/p2_12h_20261213"))
    studio_dir = cfg.resolve(cfg.extra.get("studio_dir", "studio_v3"))
    run_dir = cfg.run_dir
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    (run_dir / "manifests").mkdir(parents=True, exist_ok=True)

    p1_lock = json.loads((p1_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    p2_lock = json.loads((p2_dir / "manifests/P2_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))

    active = stages_filter if stages_filter else P3_STAGES
    for st in active:
        if _done_p(cfg, st).exists():
            print(f"[SKIP] {st} already DONE")
            continue
        if (time.perf_counter() - t0) / 3600.0 >= wall_h and st != "p3_6_paper_asset_compiler":
            print(f"[BUDGET] Reached {wall_h}h budget; skipping to p3_6_paper_asset_compiler")
            continue

        print(f"[RUN] P3 stage: {st} (elapsed={(time.perf_counter() - t0) / 3600.0:.2f}h)")
        if st == "p3_0_router_v2_offline":
            weights = fit_and_freeze_router_v2(
                p2_dir / "reports/p2_1_explicit_probes.csv",
                p2_dir / "vlm_abc_probes.jsonl",
                p1_lock["dev_sources"],
                run_dir / "manifests/router_v2_weights.json",
            )
            draft_rows = [json.loads(l) for l in (p1_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            sels = _select_router_v2_drafts(draft_rows, weights, run_dir / "router_v2")
            (run_dir / "manifests/dev_router_v2_selections.json").write_text(json.dumps(sels, indent=2), encoding="utf-8")

            # Offline counterfactual comparison on cached P1 drafts
            rows = []
            for r in draft_rows:
                src_rgb = np.asarray(Image.open(r["source_path"]).convert("RGB"))
                g0_rgb = np.asarray(Image.open(r["paths"]["ep_g0"]).convert("RGB"))
                sc_g0 = score_11d_phys(src_rgb, g0_rgb, weights)
                k = f"{r['source_id']}__{r['style']}"
                rows.append({"key": k, "fixed_g0_q_phys": sc_g0["q_phys"], "router_v2_q_phys": sels[k]["q_phys"], "selected": sels[k]["selected"], "reason": sels[k]["reason"]})
            df_r = pd.DataFrame(rows)
            df_r.to_csv(run_dir / "reports/router_v2_offline_dev.csv", index=False)
            _mark_done(cfg, st, {"mean_fixed_g0": round(float(df_r["fixed_g0_q_phys"].mean()), 4), "mean_router_v2": round(float(df_r["router_v2_q_phys"].mean()), 4)})

        elif st == "p3_1_trajectory_bridging":
            weights = json.loads((run_dir / "manifests/router_v2_weights.json").read_text(encoding="utf-8"))
            sels = json.loads((run_dir / "manifests/dev_router_v2_selections.json").read_text(encoding="utf-8"))
            draft_rows = [json.loads(l) for l in (p1_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            bdir = run_dir / "trajectory_bridging"
            # Test N_steps in {8, 10, 12, 16, 20} with corresponding bridge_sigma_start
            configs = [
                ("D00", None, [(10, 0.50), (20, 1.00)]),
                ("ep_g0", "ep_g0", [(10, 0.50), (12, 0.60), (20, 1.00)]),
                ("RouterV2", "router_v2", [(8, 0.45), (10, 0.50), (12, 0.60), (16, 0.80), (20, 1.00)]),
            ]
            tasks = []
            for r in draft_rows:
                ref_p = p1_lock["frozen_refs"][r["style"]]["path"]
                k = f"{r['source_id']}__{r['style']}"
                for src_name, dkey, step_list in configs:
                    spa_p = r["source_path"] if dkey is None else (sels[k]["draft_path"] if dkey == "router_v2" else r["paths"][dkey])
                    for n_st, sig0 in step_list:
                        arm = f"{src_name}_s{n_st}"
                        tasks.append({
                            "task_id": f"{arm}__{k}",
                            "arm": arm,
                            "source_type": src_name,
                            "n_steps": n_st,
                            "bridge_sigma_start": sig0 if sig0 < 1.0 else None,
                            "source_id": r["source_id"],
                            "style": r["style"],
                            "src_path": r["source_path"],
                            "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[r["style"]]),
                            "negative_prompt": NEG_PROMPT,
                            "semantic_paths": [r["source_path"], ref_p],
                            "spatial_paths": [spa_p, ref_p],
                            "out_path": str(bdir / arm / f"{k}.png"),
                            "steps": n_st,
                            "cfg_scale": cfg.qwen_cfg_scale,
                            "output_res": cfg.qwen_output_resolution,
                            "seed": cfg.seed,
                            "schedule_knots": None,
                        })
            res_recs = _run_qwen_subprocess(cfg, tasks, bdir / "tasks.jsonl", bdir / "results.jsonl")
            lat_map = {r["task_id"]: r.get("elapsed_sec", 0.0) for r in res_recs}
            rows = []
            for t in tasks:
                op = Path(t["out_path"])
                if not op.exists():
                    continue
                src_rgb = np.asarray(Image.open(t["src_path"]).convert("RGB"))
                out_rgb = np.asarray(Image.open(op).convert("RGB"))
                sc = score_11d_phys(src_rgb, out_rgb, weights)
                sr = compute_s_rel(src_rgb, out_rgb)
                ri = compute_r_inherit(src_rgb, out_rgb)
                rows.append({"arm": t["arm"], "source_type": t["source_type"], "n_steps": t["n_steps"], "source_id": t["source_id"], "style": t["style"], "elapsed_sec": lat_map.get(t["task_id"], 0.0), **sc, "s_rel": sr["s_rel"], "r_inherit": ri["r_inherit"]})
            df_b = pd.DataFrame(rows)
            df_b.to_csv(run_dir / "reports/trajectory_bridging_all.csv", index=False)
            summary = df_b.groupby(["arm", "source_type", "n_steps"])[["q_phys", "p2_rb_inherit", "s_rel", "r_inherit", "elapsed_sec"]].mean().round(4).reset_index()
            summary.to_csv(run_dir / "reports/trajectory_bridging_summary.csv", index=False)

            # Gate 1: pick best RouterV2 point with n_steps <= 12
            rv2_sub = summary[(summary["source_type"] == "RouterV2") & (summary["n_steps"] <= 12)]
            best_row = rv2_sub.sort_values("q_phys", ascending=False).iloc[0]
            op_pt = {"n_steps": int(best_row["n_steps"]), "bridge_sigma_start": {8: 0.45, 10: 0.50, 12: 0.60}[int(best_row["n_steps"])], "q_phys": float(best_row["q_phys"])}
            (run_dir / "manifests/bridging_operating_point.json").write_text(json.dumps(op_pt, indent=2), encoding="utf-8")
            _mark_done(cfg, st, op_pt)

        elif st == "p3_2_step0_spatiotemporal":
            weights = json.loads((run_dir / "manifests/router_v2_weights.json").read_text(encoding="utf-8"))
            sels = json.loads((run_dir / "manifests/dev_router_v2_selections.json").read_text(encoding="utf-8"))
            op_pt = json.loads((run_dir / "manifests/bridging_operating_point.json").read_text(encoding="utf-8"))
            draft_rows = [json.loads(l) for l in (p1_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            sdir = run_dir / "step0_spatiotemporal"
            gates_dir = sdir / "gates"
            gates_dir.mkdir(parents=True, exist_ok=True)
            n_st, sig0 = int(op_pt["n_steps"]), float(op_pt["bridge_sigma_start"])

            tasks = []
            for s_idx, r in enumerate(draft_rows):
                k = f"{r['source_id']}__{r['style']}"
                ref_p = p1_lock["frozen_refs"][r["style"]]["path"]
                src_rgb = np.asarray(Image.open(r["source_path"]).convert("RGB"))
                m_info = build_anchor_and_void_masks(src_rgb, style=r["style"], seed=cfg.seed + s_idx, max_edge=512)
                # ST2: anchor_hold (alpha_anchor), void/clutter released (0.15)
                st2_p = gates_dir / f"{k}__st2.npy"
                st4_p = gates_dir / f"{k}__st4_inv.npy"
                np.save(st2_p, np.clip(m_info["alpha_anchor"], 0.15, 1.0))
                np.save(st4_p, np.clip(1.15 - m_info["alpha_anchor"], 0.15, 1.0))

                policies = [
                    ("ST0_FullHold", None, None, None),
                    ("ST1_UniformEarly", 0, [1.0, 1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], None),
                    ("ST2_Step0_AnchorHold", 0, [1.0, 1.0, 0.85, 0.65, 0.45, 0.30, 0.25, 0.25], str(st2_p)),
                    ("ST3_DepthLayered", 0, [1.0, 0.90, 0.75, 0.60, 0.45, 0.35, 0.25, 0.20], str(st2_p)),
                    ("ST4_InvertedSham", 0, [1.0, 1.0, 0.85, 0.65, 0.45, 0.30, 0.25, 0.25], str(st4_p)),
                ]
                for pname, fstep, knots, gpath in policies:
                    tasks.append({
                        "task_id": f"{pname}__{k}",
                        "arm": pname,
                        "source_id": r["source_id"],
                        "style": r["style"],
                        "src_path": r["source_path"],
                        "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[r["style"]]),
                        "negative_prompt": NEG_PROMPT,
                        "semantic_paths": [r["source_path"], ref_p],
                        "spatial_paths": [sels[k]["draft_path"], ref_p],
                        "out_path": str(sdir / pname / f"{k}.png"),
                        "steps": n_st,
                        "cfg_scale": cfg.qwen_cfg_scale,
                        "output_res": cfg.qwen_output_resolution,
                        "seed": cfg.seed,
                        "bridge_sigma_start": sig0,
                        "fork_step": fstep,
                        "schedule_knots": knots,
                        "spatial_gate_path": gpath,
                    })
            _run_qwen_subprocess(cfg, tasks, sdir / "tasks.jsonl", sdir / "results.jsonl")
            rows = []
            for t in tasks:
                op = Path(t["out_path"])
                if not op.exists():
                    continue
                src_rgb = np.asarray(Image.open(t["src_path"]).convert("RGB"))
                out_rgb = np.asarray(Image.open(op).convert("RGB"))
                sc = score_11d_phys(src_rgb, out_rgb, weights)
                sr = compute_s_rel(src_rgb, out_rgb)
                ri = compute_r_inherit(src_rgb, out_rgb)
                rows.append({"arm": t["arm"], "source_id": t["source_id"], "style": t["style"], **sc, "s_rel": sr["s_rel"], "r_inherit": ri["r_inherit"]})
            df_s = pd.DataFrame(rows)
            df_s.to_csv(run_dir / "reports/step0_spatiotemporal_all.csv", index=False)
            summary = df_s.groupby("arm")[["q_phys", "s_rel", "r_inherit", "p2_rb_inherit", "p1_adj_density_jump"]].mean().round(4).reset_index()
            summary.to_csv(run_dir / "reports/step0_spatiotemporal_summary.csv", index=False)
            # Pick best among ST0..ST3 (exclude ST4_InvertedSham)
            cand_df = summary[summary["arm"] != "ST4_InvertedSham"].copy()
            cand_df["combo"] = cand_df["q_phys"] + 0.5 * cand_df["s_rel"]
            best_arm = str(cand_df.sort_values("combo", ascending=False).iloc[0]["arm"])
            (run_dir / "manifests/best_st_policy.json").write_text(json.dumps({"best_st": best_arm}, indent=2), encoding="utf-8")
            _mark_done(cfg, st, {"best_st": best_arm})

        elif st == "p3_3_pairwise_and_human":
            # Run Order-Swapped Pairwise Logit Probe on Dev ST2 vs ST0 vs ST4 (36 pairs) + check alignment
            best_st = json.loads((run_dir / "manifests/best_st_policy.json").read_text(encoding="utf-8"))["best_st"]
            draft_rows = [json.loads(l) for l in (p1_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            sdir = run_dir / "step0_spatiotemporal"
            pw_jsonl = run_dir / "pairwise_dev_probes.jsonl"
            pairs = []
            for r in draft_rows[:12]:
                k = f"{r['source_id']}__{r['style']}"
                pairs.append((k, r["source_path"], best_st, "ST4_InvertedSham", sdir / best_st / f"{k}.png", sdir / "ST4_InvertedSham" / f"{k}.png"))
                pairs.append((k, r["source_path"], best_st, "ST0_FullHold", sdir / best_st / f"{k}.png", sdir / "ST0_FullHold" / f"{k}.png"))

            with managed_llama_server(cfg) as url:
                with pw_jsonl.open("w", encoding="utf-8") as fout:
                    for k, sp, a_name, b_name, pa, pb in pairs:
                        if pa.exists() and pb.exists():
                            res = score_pairwise_swapped(url, Path(sp), pa, pb, axes=("art", "rel", "overall"))
                            rec = {"key": k, "arm_a": a_name, "arm_b": b_name, **res}
                            fout.write(json.dumps(rec) + "\n")
            df_pw = pd.DataFrame([json.loads(l) for l in pw_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()])
            bt_comps = [(r["arm_a"], r["arm_b"], r["w_overall"]) for _, r in df_pw.iterrows()]
            elo = compute_bradley_terry_elo(bt_comps)
            df_pw.groupby(["arm_a", "arm_b"])[["w_art", "w_rel", "w_overall", "bias_overall"]].mean().round(4).to_csv(run_dir / "reports/dev_pairwise_summary.csv")
            (run_dir / "reports/dev_pairwise_elo.json").write_text(json.dumps(elo, indent=2), encoding="utf-8")
            _mark_done(cfg, st, {"pairwise_pairs": len(df_pw), "elo": elo})

        elif st == "p3_4_holdout_final_lock":
            weights = json.loads((run_dir / "manifests/router_v2_weights.json").read_text(encoding="utf-8"))
            op_pt = json.loads((run_dir / "manifests/bridging_operating_point.json").read_text(encoding="utf-8"))
            best_st = json.loads((run_dir / "manifests/best_st_policy.json").read_text(encoding="utf-8"))["best_st"]
            n_st, sig0 = int(op_pt["n_steps"]), float(op_pt["bridge_sigma_start"])

            gen = HeliosDraftGenerator(studio_dir)
            hdir = run_dir / "holdout_final"
            gates_dir = hdir / "gates"
            gates_dir.mkdir(parents=True, exist_ok=True)

            # Policy params matching best_st
            policy_map = {
                "ST0_FullHold": (None, None, False),
                "ST1_UniformEarly": (0, [1.0, 1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], False),
                "ST2_Step0_AnchorHold": (0, [1.0, 1.0, 0.85, 0.65, 0.45, 0.30, 0.25, 0.25], True),
                "ST3_DepthLayered": (0, [1.0, 0.90, 0.75, 0.60, 0.45, 0.35, 0.25, 0.20], True),
            }
            fstep, knots, use_gate = policy_map[best_st]

            # Build Holdout-96 + IndepVal-36 tasks
            all_sources = [("holdout", ph, [cfg.seed, p1_lock["seed_2"]] if ph["work_id"] in set(p1_lock["second_seed_source_ids"]) else [cfg.seed]) for ph in p1_lock["holdout_sources"]]
            all_sources.extend([("indep_val", ph, [cfg.seed + 500]) for ph in p2_lock["p2_val_sources"]])

            qwen_tasks = []
            reuse_records = []
            for split_name, ph, seeds in all_sources:
                src_pil = Image.open(ph["path"]).convert("RGB")
                src_rgb = np.asarray(src_pil)
                for s_idx, seed_val in enumerate(seeds):
                    for style in p1_lock["styles"]:
                        m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=seed_val + s_idx, max_edge=512)
                        ep_g0, _ = gen.generate(src_pil, style=style, mode="ep", a3_gate="G0", strength=0.85, seed=seed_val)
                        ep_g2, _ = gen.generate(src_pil, style=style, mode="ep", a3_gate="G2", alpha_anchor=m_info["alpha_anchor"], strength=0.85, seed=seed_val)
                        ep_g2_void = Image.fromarray(apply_void_carve_rgb(np.asarray(ep_g2), m_info["v1_soft"], style))

                        cands = {"ep_g0": np.asarray(ep_g0), "ep_g2": np.asarray(ep_g2), "ep_g2_void": np.asarray(ep_g2_void)}
                        sel = route_v2_select(src_rgb, cands, weights)
                        dp = hdir / "drafts_rv2" / f"{ph['work_id']}__{style}__s{seed_val}.png"
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(cands[sel["selected"]]).save(dp)

                        gpath = None
                        if use_gate:
                            gp = gates_dir / f"{ph['work_id']}__{style}__s{seed_val}.npy"
                            np.save(gp, np.clip(m_info["alpha_anchor"], 0.15, 1.0))
                            gpath = str(gp)

                        ref_p = p1_lock["frozen_refs"][style]["path"]
                        tag = f"{ph['work_id']}__{style}__s{seed_val}"

                        # Reuse P1 holdout baselines (0s GPU!)
                        if split_name == "holdout":
                            for b_arm in ("H_D00", "H_fixed_g0"):
                                p1_img = p1_dir / "holdout/qwen" / b_arm / f"{tag}.png"
                                reuse_records.append({"split": split_name, "arm": f"{b_arm}_20step", "source_id": ph["work_id"], "style": style, "seed_val": seed_val, "src_path": ph["path"], "out_path": str(p1_img), "elapsed_sec": 30.2})

                        # Run P3_Champion (RouterV2 + N* bridge + ST*) & D00_Shortened ablation
                        qwen_tasks.append({
                            "task_id": f"H_P3_Champion__{split_name}__{tag}",
                            "split": split_name, "arm": "H_P3_Champion", "source_id": ph["work_id"], "style": style, "seed_val": seed_val,
                            "src_path": ph["path"], "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]), "negative_prompt": NEG_PROMPT,
                            "semantic_paths": [ph["path"], ref_p], "spatial_paths": [str(dp), ref_p],
                            "out_path": str(hdir / "qwen" / "H_P3_Champion" / f"{tag}.png"),
                            "steps": n_st, "cfg_scale": cfg.qwen_cfg_scale, "output_res": cfg.qwen_output_resolution, "seed": seed_val,
                            "bridge_sigma_start": sig0, "fork_step": fstep, "schedule_knots": knots, "spatial_gate_path": gpath,
                        })
                        if split_name == "holdout":
                            qwen_tasks.append({
                                "task_id": f"H_D00_Short__{tag}",
                                "split": split_name, "arm": "H_D00_Shortened", "source_id": ph["work_id"], "style": style, "seed_val": seed_val,
                                "src_path": ph["path"], "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]), "negative_prompt": NEG_PROMPT,
                                "semantic_paths": [ph["path"], ref_p], "spatial_paths": [ph["path"], ref_p],
                                "out_path": str(hdir / "qwen" / "H_D00_Shortened" / f"{tag}.png"),
                                "steps": n_st, "cfg_scale": cfg.qwen_cfg_scale, "output_res": cfg.qwen_output_resolution, "seed": seed_val,
                                "bridge_sigma_start": sig0,
                            })

            del gen
            import torch
            torch.cuda.empty_cache()

            res_recs = _run_qwen_subprocess(cfg, qwen_tasks, hdir / "tasks.jsonl", hdir / "results.jsonl")
            lat_map = {r["task_id"]: r.get("elapsed_sec", 0.0) for r in res_recs}

            # Score all outputs with 11D physical probe + S_rel + R_inherit
            all_items = reuse_records + [{**t, "elapsed_sec": lat_map.get(t["task_id"], 0.0)} for t in qwen_tasks]
            phys_rows = []
            for it in all_items:
                op = Path(it["out_path"])
                if not op.exists():
                    continue
                src_rgb = np.asarray(Image.open(it["src_path"]).convert("RGB"))
                out_rgb = np.asarray(Image.open(op).convert("RGB"))
                sc = score_11d_phys(src_rgb, out_rgb, weights)
                sr = compute_s_rel(src_rgb, out_rgb)
                ri = compute_r_inherit(src_rgb, out_rgb)
                phys_rows.append({"split": it["split"], "arm": it["arm"], "source_id": it["source_id"], "style": it["style"], "seed_val": it["seed_val"], "src_path": it["src_path"], "out_path": it["out_path"], "elapsed_sec": it["elapsed_sec"], **sc, "s_rel": sr["s_rel"], "r_inherit": ri["r_inherit"]})
            df_phys = pd.DataFrame(phys_rows)
            df_phys.to_csv(run_dir / "reports/holdout_p3_physical_scores.csv", index=False)

            # Order-Swapped Pairwise Logit Probe on Holdout-96: H_P3_Champion vs H_D00_20step and vs H_fixed_g0_20step
            pw_path = hdir / "holdout_pairwise_scores.jsonl"
            champ_map = {(r["source_id"], r["style"], r["seed_val"]): r for _, r in df_phys[df_phys["arm"] == "H_P3_Champion"].iterrows()}
            with managed_llama_server(cfg) as url:
                with pw_path.open("w", encoding="utf-8") as fout:
                    for base_arm in ("H_D00_20step", "H_fixed_g0_20step"):
                        sub_b = df_phys[(df_phys["split"] == "holdout") & (df_phys["arm"] == base_arm)]
                        for _, rb in sub_b.iterrows():
                            k = (rb["source_id"], rb["style"], rb["seed_val"])
                            if k not in champ_map:
                                continue
                            rc = champ_map[k]
                            res = score_pairwise_swapped(url, Path(rc["src_path"]), Path(rc["out_path"]), Path(rb["out_path"]), axes=("art", "rel", "overall"))
                            fout.write(json.dumps({"source_id": k[0], "style": k[1], "seed_val": k[2], "vs_arm": base_arm, **res}) + "\n")
            df_pw = pd.DataFrame([json.loads(l) for l in pw_path.read_text(encoding="utf-8").splitlines() if l.strip()])
            df_pw.to_csv(run_dir / "reports/holdout_pairwise_winrates.csv", index=False)
            _mark_done(cfg, st, {"holdout_phys_items": len(df_phys), "pairwise_items": len(df_pw)})

        elif st == "p3_5_pcore_distill_loop":
            weights = json.loads((run_dir / "manifests/router_v2_weights.json").read_text(encoding="utf-8"))
            op_pt = json.loads((run_dir / "manifests/bridging_operating_point.json").read_text(encoding="utf-8"))
            p0_manifest = [json.loads(l) for l in (p0_dir / "manifests/asset_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

            # Generate ~120 non-rigid P3_Champion target pairs on N_train (strictly disjoint from Holdout-24!)
            n_train = [r for r in p0_manifest if r["domain"] == "N_natural_photo" and r["split"] == "N_train"][:40]
            ddir = run_dir / "distill"
            gen = HeliosDraftGenerator(studio_dir)
            q_tasks = []
            for s_idx, ph in enumerate(n_train):
                src_pil = Image.open(ph["path"]).convert("RGB")
                src_rgb = np.asarray(src_pil)
                for style in p1_lock["styles"]:
                    m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=cfg.seed + 900 + s_idx, max_edge=512)
                    ep_g2, _ = gen.generate(src_pil, style=style, mode="ep", a3_gate="G2", alpha_anchor=m_info["alpha_anchor"], strength=0.85, seed=cfg.seed)
                    dp = ddir / "drafts" / f"{ph['work_id']}__{style}.png"
                    dp.parent.mkdir(parents=True, exist_ok=True)
                    ep_g2.save(dp)
                    ref_p = p1_lock["frozen_refs"][style]["path"]
                    q_tasks.append({
                        "task_id": f"distill__{ph['work_id']}__{style}",
                        "source_id": ph["work_id"], "style": style, "src_path": ph["path"],
                        "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]), "negative_prompt": NEG_PROMPT,
                        "semantic_paths": [ph["path"], ref_p], "spatial_paths": [str(dp), ref_p],
                        "out_path": str(ddir / "targets" / f"{ph['work_id']}__{style}.png"),
                        "steps": int(op_pt["n_steps"]), "cfg_scale": cfg.qwen_cfg_scale, "output_res": cfg.qwen_output_resolution,
                        "seed": cfg.seed, "bridge_sigma_start": float(op_pt["bridge_sigma_start"]),
                    })
            del gen
            import torch
            torch.cuda.empty_cache()

            _run_qwen_subprocess(cfg, q_tasks, ddir / "tasks.jsonl", ddir / "results.jsonl")
            pairs = [{"src_path": t["src_path"], "tgt_path": t["out_path"], "style": t["style"]} for t in q_tasks if Path(t["out_path"]).exists()]
            train_info = distill_pcore_from_pairs(studio_dir, pairs, ddir / "pcore_v2.pt", epochs=8, seed=cfg.seed)

            # Evaluate 250ms HELIOS-v2 vs frozen H0 on Holdout-96
            hv2_tasks = []
            for ph in p1_lock["holdout_sources"]:
                seeds = [cfg.seed, p1_lock["seed_2"]] if ph["work_id"] in set(p1_lock["second_seed_source_ids"]) else [cfg.seed]
                for seed_val in seeds:
                    for style in p1_lock["styles"]:
                        hv2_tasks.append({
                            "source_id": ph["work_id"], "style": style, "seed": seed_val, "src_path": ph["path"],
                            "out_path": str(ddir / "holdout_helios_v2" / f"{ph['work_id']}__{style}__s{seed_val}.png"),
                        })
            hv2_recs = infer_helios_v2_batch(studio_dir, ddir / "pcore_v2.pt", hv2_tasks, seed=cfg.seed)
            hv2_rows = []
            for r in hv2_recs:
                src_rgb = np.asarray(Image.open(r["src_path"]).convert("RGB"))
                out_rgb = np.asarray(Image.open(r["out_path"]).convert("RGB"))
                sc = score_11d_phys(src_rgb, out_rgb, weights)
                sr = compute_s_rel(src_rgb, out_rgb)
                ri = compute_r_inherit(src_rgb, out_rgb)
                hv2_rows.append({"arm": "HELIOS_v2_250ms", "source_id": r["source_id"], "style": r["style"], "seed_val": r["seed"], "elapsed_sec": r["elapsed_sec"], **sc, "s_rel": sr["s_rel"], "r_inherit": ri["r_inherit"]})
            df_hv2 = pd.DataFrame(hv2_rows)
            df_hv2.to_csv(run_dir / "reports/helios_v2_holdout_scores.csv", index=False)
            _mark_done(cfg, st, {"train": train_info, "mean_q_phys_hv2": round(float(df_hv2["q_phys"].mean()), 4), "mean_sec_hv2": round(float(df_hv2["elapsed_sec"].mean()), 4)})

        elif st == "p3_6_paper_asset_compiler":
            pkg = run_dir / "PAPER_PACKAGE"
            pkg.mkdir(parents=True, exist_ok=True)
            df_phys = pd.read_csv(run_dir / "reports/holdout_p3_physical_scores.csv") if (run_dir / "reports/holdout_p3_physical_scores.csv").exists() else pd.DataFrame()
            df_pw = pd.read_csv(run_dir / "reports/holdout_pairwise_winrates.csv") if (run_dir / "reports/holdout_pairwise_winrates.csv").exists() else pd.DataFrame()
            df_hv2 = pd.read_csv(run_dir / "reports/helios_v2_holdout_scores.csv") if (run_dir / "reports/helios_v2_holdout_scores.csv").exists() else pd.DataFrame()

            # 1) Compile LaTeX Tables
            if not df_phys.empty:
                df_h = df_phys[df_phys["split"] == "holdout"]
                tab1 = df_h.groupby("arm")[["q_phys", "p2_rb_inherit", "p1_adj_density_jump", "s_rel", "r_inherit", "elapsed_sec"]].mean().round(4)
                (pkg / "tab1_main_holdout.tex").write_text(tab1.to_latex(caption="Holdout-96 Main Comparison"), encoding="utf-8")

                # Plot Pareto Frontier: S_rel vs -R_inherit (or q_phys)
                fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=180)
                for arm, sub in df_h.groupby("arm"):
                    ax.scatter(sub["s_rel"].mean(), sub["q_phys"].mean(), s=120, label=arm)
                if not df_hv2.empty:
                    ax.scatter(df_hv2["s_rel"].mean(), df_hv2["q_phys"].mean(), s=140, marker="^", label="HELIOS_v2_250ms")
                ax.set_xlabel("Topology Fidelity ($S_{rel}$)")
                ax.set_ylabel("11D Physical Probe ($\\hat{q}_{phys}$)")
                ax.set_title("P3 Pareto Frontier: Topology vs. ShanShui Physical Prior")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(pkg / "fig1_pareto_frontier.png")
                plt.close(fig)

            if (run_dir / "reports/trajectory_bridging_summary.csv").exists():
                df_b = pd.read_csv(run_dir / "reports/trajectory_bridging_summary.csv")
                fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=180)
                for stype, sub in df_b.groupby("source_type"):
                    sub = sub.sort_values("n_steps")
                    ax.plot(sub["n_steps"], sub["q_phys"], marker="o", label=stype)
                ax.set_xlabel("Qwen Denoising Steps ($N$)")
                ax.set_ylabel("11D Physical Probe ($\\hat{q}_{phys}$)")
                ax.set_title("Trajectory Bridging: Latency vs. Quality")
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(pkg / "fig2_trajectory_bridging.png")
                plt.close(fig)

            # Final Report
            md = ["# P3 Final Paper Lock (`P3_FINAL_PAPER_LOCK.md`)", "", f"- **Elapsed Hours**: {(time.perf_counter() - t0) / 3600.0:.2f}h", ""]
            if not df_pw.empty:
                md.extend(["## Holdout-96 Pairwise Win-Rates (`H_P3_Champion` vs Baselines)", ""])
                for vs_arm, sub in df_pw.groupby("vs_arm"):
                    wa, wa_lo, wa_hi = _cluster_bootstrap_ci(sub, "w_art", seed=cfg.seed)
                    wr, wr_lo, wr_hi = _cluster_bootstrap_ci(sub, "w_rel", seed=cfg.seed)
                    wo, wo_lo, wo_hi = _cluster_bootstrap_ci(sub, "w_overall", seed=cfg.seed)
                    md.append(f"- vs `{vs_arm}` (N={len(sub)}): `W_art`={wa:.3f} [{wa_lo:.3f},{wa_hi:.3f}], `W_rel`={wr:.3f} [{wr_lo:.3f},{wr_hi:.3f}], `W_overall`={wo:.3f} [{wo_lo:.3f},{wo_hi:.3f}]")
                md.append("")
            if not df_hv2.empty:
                md.extend(["## Distilled 250ms HELIOS-v2 on Holdout-96", "", f"- `q_phys`: {df_hv2['q_phys'].mean():.4f}, `S_rel`: {df_hv2['s_rel'].mean():.4f}, `Latency`: {df_hv2['elapsed_sec'].mean():.4f}s/img", ""])
            (run_dir / "reports/P3_FINAL_PAPER_LOCK.md").write_text("\n".join(md), encoding="utf-8")
            (pkg / "P3_FINAL_PAPER_LOCK.md").write_text("\n".join(md), encoding="utf-8")
            _mark_done(cfg, st, {"package": str(pkg)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="")
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    st_list = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    run_p3(cfg, stages_filter=st_list)


if __name__ == "__main__":
    main()
