"""P2 12-hour serial Mechanism Probing controller (P2.0 -> P2.6)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import FEATURE_COLUMNS, extract_prior_features
from src.shanshui_prior.p1.drafts import build_anchor_and_void_masks
from src.shanshui_prior.p1.evaluator import STYLE_CN, compute_r_inherit, compute_s_rel
from src.shanshui_prior.p1.runner import NEG_PROMPT, PROMPT_TEMPLATE, _run_qwen_subprocess, managed_llama_server
from src.shanshui_prior.p2.probes import (
    RealManifoldModel,
    extract_hf_source_separation,
    extract_regional_conditional_priors,
    make_probe2_negative_controls,
)
from src.shanshui_prior.p2.vlm_probe import evaluate_five_gates, query_vlm_abc_probs

P2_STAGES = ["p2_0_freeze", "p2_1_priors", "p2_2_vlm_probe", "p2_3_trajectories", "p2_4_spatiotemporal_forks", "p2_5_independent_val", "p2_6_report"]


def _done_p(cfg: ShanshuiPriorConfig, st: str) -> Path:
    return cfg.run_dir / "stages" / st / "DONE.json"


def _mark_done(cfg: ShanshuiPriorConfig, st: str, info: dict[str, Any]) -> None:
    p = _done_p(cfg, st)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"stage": st, "finished_at": time.time(), **info}, indent=2), encoding="utf-8")


def _decode_trajectories_subproc(cfg: ShanshuiPriorConfig, traj_files: list[str], out_dir: Path) -> None:
    """Decode saved z0_hat steps [0, 2, 4, 6, 10, 15, 19] via Qwen VAE in 3dtex python."""
    out_dir.mkdir(parents=True, exist_ok=True)
    script = f"""
import json, numpy as np, torch
from pathlib import Path
from PIL import Image
from diffusers import QwenImage21Pipeline
pipe = QwenImage21Pipeline.from_pretrained({str(cfg.resolve(cfg.qwen_model_dir))!r}, torch_dtype=torch.bfloat16)
vae = pipe.vae.to('cuda')
l_mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to('cuda', vae.dtype)
l_std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to('cuda', vae.dtype)
for tp in {traj_files!r}:
    tp = Path(tp)
    data = np.load(tp)
    stem = tp.stem
    for k in data.files:
        if not k.endswith('_z0'):
            continue
        out_img_p = Path({str(out_dir)!r}) / f"{{stem}}__{{k}}.png"
        if out_img_p.exists():
            continue
        z = torch.from_numpy(data[k]).unsqueeze(0).unsqueeze(2).to('cuda', vae.dtype)
        z = z * l_std + l_mean
        with torch.inference_mode():
            dec = vae.decode(z, return_dict=False)[0][:, :, 0]
        pil = pipe.image_processor.postprocess(dec, output_type='pil')[0]
        pil.save(out_img_p)
"""
    tmp_py = cfg.run_dir / "logs" / "_decode_traj.py"
    tmp_py.parent.mkdir(parents=True, exist_ok=True)
    tmp_py.write_text(script, encoding="utf-8")
    subprocess.run([cfg.qwen_python, str(tmp_py)], check=True)


def run_p2(cfg: ShanshuiPriorConfig, *, stages_filter: list[str] | None = None) -> None:
    t0 = time.perf_counter()
    wall_h = float(cfg.extra.get("wall_budget_hours", 12.0))
    p0_dir = cfg.resolve(cfg.extra.get("p0_run_dir", "runs/shanshui_prior/p0_20261213"))
    p1_dir = cfg.resolve(cfg.extra.get("p1_run_dir", "runs/shanshui_prior/p1_24h_20261213"))
    run_dir = cfg.run_dir
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    (run_dir / "manifests").mkdir(parents=True, exist_ok=True)

    active = stages_filter if stages_filter else P2_STAGES
    for st in active:
        if _done_p(cfg, st).exists():
            print(f"[SKIP] {st} already DONE")
            continue
        if (time.perf_counter() - t0) / 3600.0 >= wall_h and st != "p2_6_report":
            print(f"[BUDGET] Reached {wall_h}h budget; jumping to p2_6_report")
            continue

        print(f"[RUN] P2 stage: {st}")
        if st == "p2_0_freeze":
            p0_manifest = [json.loads(l) for l in (p0_dir / "manifests/asset_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            p1_lock = json.loads((p1_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            used_ids = {r["work_id"] for r in p1_lock["dev_sources"]} | {r["work_id"] for r in p1_lock["holdout_sources"]}
            unseen = sorted(
                [r for r in p0_manifest if r["domain"] == "N_natural_photo" and r["split"] in {"T_test", "N_test_reserve"} and r["work_id"] not in used_ids],
                key=lambda x: x["work_id"],
            )
            rng = random.Random(cfg.seed + 2026)
            rng.shuffle(unseen)
            p2_val = unseen[:12]
            freeze = {"p2_val_sources": p2_val, "n_unseen_pool": len(unseen), "frozen_refs": p1_lock["frozen_refs"], "styles": p1_lock["styles"]}
            (run_dir / "manifests/P2_PROTOCOL_LOCK.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
            _mark_done(cfg, st, {"p2_val_sources": len(p2_val), "unseen_pool": len(unseen)})

        elif st == "p2_1_priors":
            p0_manifest = [json.loads(l) for l in (p0_dir / "manifests/asset_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            style_feats: dict[str, list[np.ndarray]] = {"ink_wash": [], "light_crimson": [], "blue_green": []}
            ref_ink_vals: dict[str, np.ndarray] = {}
            for style in ("ink_wash", "light_crimson", "blue_green"):
                cands = [r for r in p0_manifest if r["domain"] == "R_real_painting" and r["split"] == "R_train" and r["style"] == style and not r.get("was_grayed_in_v2", False)][:60]
                ys_all = []
                for r in cands:
                    try:
                        rgb = np.asarray(Image.open(r["path"]).convert("RGB"))
                        pf = extract_prior_features(rgb, max_edge=256)
                        vec = np.array([float(pf[c]) for c in FEATURE_COLUMNS if c != "mask_valid"], dtype=np.float32)
                        style_feats[style].append(vec)
                        if len(ys_all) < 10:
                            ys_all.append(cv2.cvtColor(cv2.resize(rgb, (128, 128)), cv2.COLOR_RGB2GRAY).astype(np.float32).ravel() / 255.0)
                    except Exception:
                        continue
                if ys_all:
                    ref_ink_vals[style] = np.concatenate(ys_all)

            manifold = RealManifoldModel(n_components=10, k_nn=5)
            manifold.fit({k: np.vstack(v) for k, v in style_feats.items() if len(v) >= 10})

            # Score P1 causal_panel + drafts
            scores_p = p1_dir / "causal_panel/scores.jsonl"
            items = [json.loads(l) for l in scores_p.read_text(encoding="utf-8").splitlines() if l.strip()] if scores_p.exists() else []
            rows = []
            for it in items:
                src_rgb = np.asarray(Image.open(it["src_path"]).convert("RGB"))
                out_rgb = np.asarray(Image.open(it["out_path"]).convert("RGB"))
                pf = extract_prior_features(out_rgb, max_edge=256)
                p1_f = extract_regional_conditional_priors(out_rgb, ref_ink_hist_vals=ref_ink_vals.get(it["style"]))
                p2_f = extract_hf_source_separation(src_rgb, out_rgb)
                vec = np.array([float(pf[c]) for c in FEATURE_COLUMNS if c != "mask_valid"], dtype=np.float32)
                p3_f = manifold.score(vec, it["style"])
                rows.append({**it, **p1_f, **p2_f, **p3_f})

            # Negative controls on 12 R_val paintings
            r_val = [r for r in p0_manifest if r["domain"] == "R_real_painting" and r["split"] == "R_val"][:12]
            cf_rows = []
            for r in r_val:
                rgb = np.asarray(Image.open(r["path"]).convert("RGB"))
                negs = make_probe2_negative_controls(rgb, seed=cfg.seed)
                for cname, img_c in [("real", rgb), *negs.items()]:
                    p2_f = extract_hf_source_separation(rgb, img_c)
                    p1_f = extract_regional_conditional_priors(img_c, ref_ink_hist_vals=ref_ink_vals.get(r["style"]))
                    cf_rows.append({"asset_id": r["asset_id"], "case": cname, **p1_f, **p2_f})

            df_p1 = pd.DataFrame(rows)
            df_p1.to_csv(run_dir / "reports/p2_1_explicit_probes.csv", index=False)
            df_cf = pd.DataFrame(cf_rows)
            df_cf.groupby("case")[["p1_adj_density_jump", "p2_rb_inherit", "p2_cross_scale_ratio"]].mean().round(4).to_csv(run_dir / "reports/p2_1_negative_controls.csv")
            _mark_done(cfg, st, {"probed_items": len(df_p1), "cf_items": len(df_cf)})

        elif st == "p2_2_vlm_probe":
            df_p1 = pd.read_csv(run_dir / "reports/p2_1_explicit_probes.csv")
            # Select 96 representative items across arms & styles
            samp = df_p1.groupby("arm", group_keys=False).apply(lambda g: g.head(12)).head(96)
            vlm_out_p = run_dir / "vlm_abc_probes.jsonl"
            done_ids: set[str] = set()
            if vlm_out_p.exists():
                for l in vlm_out_p.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        done_ids.add(json.loads(l)["item_id"])

            pending = [r for _, r in samp.iterrows() if r["item_id"] not in done_ids]
            if pending:
                with managed_llama_server(cfg) as url:
                    with vlm_out_p.open("a", encoding="utf-8") as fout:
                        for idx, r in enumerate(pending):
                            ip = Path(r["out_path"])
                            res_auth = query_vlm_abc_probs(url, ip, axis="auth", swapped=False)
                            res_brush = query_vlm_abc_probs(url, ip, axis="brush", swapped=False)
                            res_void = query_vlm_abc_probs(url, ip, axis="void", swapped=False)
                            q_mean = round((res_auth["q_cont"] + res_brush["q_cont"] + res_void["q_cont"]) / 3.0, 4)
                            rec = {"item_id": r["item_id"], "q_cont_auth": res_auth["q_cont"], "q_cont_brush": res_brush["q_cont"], "q_cont_void": res_void["q_cont"], "q_cont_mean": q_mean, "missing_abc": res_auth["missing_abc"]}
                            if idx < 24:
                                sw = query_vlm_abc_probs(url, ip, axis="auth", swapped=True)
                                rec["q_cont_auth_swapped"] = sw["q_cont"]
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()

            df_vlm = pd.DataFrame([json.loads(l) for l in vlm_out_p.read_text(encoding="utf-8").splitlines() if l.strip()])
            merged = pd.merge(df_p1, df_vlm, on="item_id", how="inner")
            probe_sets = {
                "P2_Probe1_Regional": ["p1_fg_bg_hf_ratio", "p1_solid_void_ent_ratio", "p1_ink_wasserstein", "p1_void_largest_share", "p1_void_complexity", "p1_multiscale_dir_cov", "p1_adj_density_jump"],
                "P2_Probe2_HFSep": ["p2_rb_inherit", "p2_db_real", "p2_cross_scale_ratio", "p2_fine_hf_energy"],
                "P2_Probe3_Manifold": ["p3_mahalanobis", "p3_knn_dist"],
                "P2_All_Explicit": ["p1_fg_bg_hf_ratio", "p1_solid_void_ent_ratio", "p1_void_complexity", "p1_adj_density_jump", "p2_rb_inherit", "p2_cross_scale_ratio", "p3_mahalanobis"],
            }
            lb = []
            for name, cols in probe_sets.items():
                g = evaluate_five_gates(merged, cols, target_col="q_cont_mean")
                lb.append({"probe": name, **g})
            pd.DataFrame(lb).to_csv(run_dir / "reports/five_gate_leaderboard.csv", index=False)
            _mark_done(cfg, st, {"vlm_probed": len(df_vlm)})

        elif st == "p2_3_trajectories":
            traj_dir = p1_dir / "conditioning_release/trajectories"
            traj_files = sorted(str(p) for p in traj_dir.glob("*.npz"))[:54]
            dec_dir = run_dir / "traj_decoded"
            if traj_files:
                _decode_trajectories_subproc(cfg, traj_files, dec_dir)

            # Measure S_rel, V, I, B at each step
            p1_lock = json.loads((p1_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            src_map = {r["work_id"]: r["path"] for r in p1_lock["dev_sources"]}
            rows = []
            for img_p in sorted(dec_dir.glob("*.png")):
                # stem: <sched>__<source_id>__<style>__s<step>_z0
                parts = img_p.stem.split("__")
                if len(parts) < 4:
                    continue
                sched, src_id, style, step_tag = parts[0], parts[1], parts[2], parts[3]
                step_num = int(step_tag.split("_")[0][1:])
                if src_id not in src_map:
                    continue
                src_rgb = np.asarray(Image.open(src_map[src_id]).convert("RGB"))
                out_rgb = np.asarray(Image.open(img_p).convert("RGB"))
                sr = compute_s_rel(src_rgb, out_rgb)
                ri = compute_r_inherit(src_rgb, out_rgb)
                pf = extract_prior_features(out_rgb, max_edge=256)
                rows.append({"schedule": sched, "source_id": src_id, "style": style, "step": step_num, "s_rel": sr["s_rel"], "r_inherit": ri["r_inherit"], "v_ratio": pf["v_ratio"], "b_stroke_continuity": pf["b_stroke_continuity"]})
            df_t = pd.DataFrame(rows)
            if not df_t.empty:
                df_t.to_csv(run_dir / "reports/trajectory_dynamics.csv", index=False)
                df_t.groupby(["schedule", "step"])[["s_rel", "r_inherit", "v_ratio", "b_stroke_continuity"]].mean().round(4).to_csv(run_dir / "reports/trajectory_summary.csv")
            _mark_done(cfg, st, {"trajectories": len(traj_files), "step_rows": len(df_t)})

        elif st == "p2_4_spatiotemporal_forks":
            p1_lock = json.loads((p1_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            draft_rows = [json.loads(l) for l in (p1_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            fdir = run_dir / "spatiotemporal_forks"
            gates_dir = fdir / "gates"
            gates_dir.mkdir(parents=True, exist_ok=True)
            tasks = []
            for s_idx, r in enumerate(draft_rows):
                src_rgb = np.asarray(Image.open(r["source_path"]).convert("RGB"))
                m_info = build_anchor_and_void_masks(src_rgb, style=r["style"], seed=cfg.seed + s_idx, max_edge=512)
                # F2: keep anchor/main mass (alpha_anchor), release background; F3: keep void (v1_soft), release solid interior
                f2_path = gates_dir / f"{r['source_id']}__{r['style']}__f2.npy"
                f3_path = gates_dir / f"{r['source_id']}__{r['style']}__f3.npy"
                np.save(f2_path, np.clip(m_info["alpha_anchor"], 0.15, 1.0))
                np.save(f3_path, np.clip(0.2 + 0.8 * m_info["v1_soft"], 0.2, 1.0))

                ref_p = p1_lock["frozen_refs"][r["style"]]["path"]
                fork_specs = [
                    ("F0_keep_all", None, None, None),
                    ("F1_release_all", 4, [1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2], None),
                    ("F2_keep_anchor", 4, [1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2], str(f2_path)),
                    ("F3_keep_void", 4, [1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2], str(f3_path)),
                ]
                for fname, fstep, knots, gpath in fork_specs:
                    tasks.append({
                        "task_id": f"{fname}__{r['source_id']}__{r['style']}",
                        "arm": fname,
                        "source_id": r["source_id"],
                        "style": r["style"],
                        "src_path": r["source_path"],
                        "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[r["style"]]),
                        "negative_prompt": NEG_PROMPT,
                        "semantic_paths": [r["source_path"], ref_p],
                        "spatial_paths": [r["paths"]["ep_g2_void"], ref_p],
                        "out_path": str(fdir / fname / f"{r['source_id']}__{r['style']}.png"),
                        "steps": cfg.qwen_steps,
                        "cfg_scale": cfg.qwen_cfg_scale,
                        "output_res": cfg.qwen_output_resolution,
                        "seed": cfg.seed,
                        "fork_step": fstep,
                        "schedule_knots": knots,
                        "spatial_gate_path": gpath,
                    })
            _run_qwen_subprocess(cfg, tasks, fdir / "tasks.jsonl", fdir / "results.jsonl")
            rows = []
            for t in tasks:
                if not Path(t["out_path"]).exists():
                    continue
                src_rgb = np.asarray(Image.open(t["src_path"]).convert("RGB"))
                out_rgb = np.asarray(Image.open(t["out_path"]).convert("RGB"))
                sr = compute_s_rel(src_rgb, out_rgb)
                ri = compute_r_inherit(src_rgb, out_rgb)
                p1_f = extract_regional_conditional_priors(out_rgb)
                rows.append({"arm": t["arm"], "source_id": t["source_id"], "style": t["style"], **sr, **ri, **p1_f})
            df_f = pd.DataFrame(rows)
            df_f.groupby("arm")[["s_rel", "r_inherit", "p1_adj_density_jump", "p1_void_complexity"]].mean().round(4).to_csv(run_dir / "reports/spatiotemporal_forks_summary.csv")
            _mark_done(cfg, st, {"fork_items": len(df_f)})

        elif st == "p2_5_independent_val":
            p2_lock = json.loads((run_dir / "manifests/P2_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            vdir = run_dir / "independent_val"
            gates_dir = vdir / "gates"
            gates_dir.mkdir(parents=True, exist_ok=True)
            tasks = []
            for s_idx, ph in enumerate(p2_lock["p2_val_sources"]):
                src_rgb = np.asarray(Image.open(ph["path"]).convert("RGB"))
                for style in p2_lock["styles"]:
                    m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=cfg.seed + 500 + s_idx, max_edge=512)
                    f2_path = gates_dir / f"{ph['work_id']}__{style}__f2.npy"
                    np.save(f2_path, np.clip(m_info["alpha_anchor"], 0.15, 1.0))
                    ref_p = p2_lock["frozen_refs"][style]["path"]
                    for arm, fstep, knots, gpath in [
                        ("V_baseline_Rfull", None, [1.0] * 8, None),
                        ("V_spatiotemporal_F2", 4, [1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2], str(f2_path)),
                    ]:
                        tasks.append({
                            "task_id": f"{arm}__{ph['work_id']}__{style}",
                            "arm": arm,
                            "source_id": ph["work_id"],
                            "style": style,
                            "src_path": ph["path"],
                            "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]),
                            "negative_prompt": NEG_PROMPT,
                            "semantic_paths": [ph["path"], ref_p],
                            "spatial_paths": [ph["path"], ref_p],
                            "out_path": str(vdir / arm / f"{ph['work_id']}__{style}.png"),
                            "steps": cfg.qwen_steps,
                            "cfg_scale": cfg.qwen_cfg_scale,
                            "output_res": cfg.qwen_output_resolution,
                            "seed": cfg.seed + 500,
                            "fork_step": fstep,
                            "schedule_knots": knots,
                            "spatial_gate_path": gpath,
                        })
            _run_qwen_subprocess(cfg, tasks, vdir / "tasks.jsonl", vdir / "results.jsonl")
            v_rows = []
            with managed_llama_server(cfg) as url:
                for t in tasks:
                    op = Path(t["out_path"])
                    if not op.exists():
                        continue
                    src_rgb = np.asarray(Image.open(t["src_path"]).convert("RGB"))
                    out_rgb = np.asarray(Image.open(op).convert("RGB"))
                    sr = compute_s_rel(src_rgb, out_rgb)
                    ri = compute_r_inherit(src_rgb, out_rgb)
                    abc = query_vlm_abc_probs(url, op, axis="auth", swapped=False)
                    v_rows.append({"arm": t["arm"], "source_id": t["source_id"], "style": t["style"], "s_rel": sr["s_rel"], "r_inherit": ri["r_inherit"], "q_cont_auth": abc["q_cont"]})
            df_v = pd.DataFrame(v_rows)
            df_v.groupby("arm")[["q_cont_auth", "s_rel", "r_inherit"]].mean().round(4).to_csv(run_dir / "reports/independent_val_summary.csv")
            _mark_done(cfg, st, {"val_items": len(df_v)})

        elif st == "p2_6_report":
            md = ["# P2 Mechanism Probing Report (`P2_MECHANISM_REPORT.md`)", "", f"- **Elapsed Hours**: {(time.perf_counter() - t0) / 3600.0:.2f}h", ""]
            for title, csv_name in [
                ("Five-Gate Linear Probe Leaderboard", "five_gate_leaderboard.csv"),
                ("Probe 2 Negative Controls", "p2_1_negative_controls.csv"),
                ("Trajectory Crystallization Summary", "trajectory_summary.csv"),
                ("Spatiotemporal Fork Interventions (F0-F3)", "spatiotemporal_forks_summary.csv"),
                ("Independent 12-Source Validation", "independent_val_summary.csv"),
            ]:
                p = run_dir / "reports" / csv_name
                if p.exists():
                    md.extend([f"## {title}", "", p.read_text(encoding="utf-8"), ""])
            (run_dir / "reports/P2_MECHANISM_REPORT.md").write_text("\n".join(md), encoding="utf-8")
            _mark_done(cfg, st, {"report": str(run_dir / "reports/P2_MECHANISM_REPORT.md")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="")
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    st_list = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    run_p2(cfg, stages_filter=st_list)


if __name__ == "__main__":
    main()
