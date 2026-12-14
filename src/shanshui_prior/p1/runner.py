"""P1 24-hour serial experiment controller with atomic resume, VRAM isolation, and time budgeting."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
import urllib.request

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import extract_prior_features
from src.shanshui_prior.p1.drafts import (
    HeliosDraftGenerator,
    build_anchor_and_void_masks,
    build_dev_drafts,
)
from src.shanshui_prior.p1.evaluator import (
    STYLE_CN,
    audit_evaluator,
    compute_r_inherit,
    compute_s_rel,
    score_q_art_q_rel,
)
from src.shanshui_prior.p1.protocol import lock_protocol, reanalyse_p0
from src.shanshui_prior.p1.router import (
    CHEAP_POOL_K8,
    HELIOS_POOL_K8,
    fit_frozen_r_train_bands,
    generate_cheap_variant,
    generate_k8_helios_pool,
    route_candidates,
)

PROMPT_TEMPLATE = (
    "以输入照片的主要山水意象和空间关系为创作依据，重绘为传统中国山水画（{style_cn}）。"
    "保留山体、水系、主要树丛及必要的亭桥关系，但允许重新组织局部形体和层次。"
    "以有结构的用笔表现山石和树木，云水与远景可以虚化，安排自然的虚实关系，避免保留摄影式高频细节。"
    "按目标设色方式处理主体，不把纸张泛黄或印章当作风格。不要添加虚假的题跋、印章、画框或装饰边。"
)
NEG_PROMPT = "摄影细节, 相机噪点, 真实反光, 现代插画, 3D渲染, 虚假题跋, 红色印章, 画框, 装饰边框"

STAGES = [
    "lock_protocol",
    "reanalyse_p0",
    "audit_evaluator",
    "qwen_smoke",
    "draft_interventions",
    "causal_panel",
    "conditioning_release",
    "router_validation",
    "holdout_once",
    "report_and_archive",
]


@contextmanager
def managed_llama_server(cfg: ShanshuiPriorConfig, port: int = 18091):
    """Start llama-server for VLM scoring and terminate cleanly to free VRAM."""
    server_bin = str(cfg.resolve(cfg.llama_server_bin))
    model_path = str(cfg.resolve(cfg.vlm_model_gguf))
    mmproj_path = str(cfg.resolve(cfg.vlm_mmproj_gguf))
    log_path = cfg.run_dir / "logs" / "llama_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            server_bin,
            "-m", model_path,
            "--mmproj", mmproj_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-c", "4096",
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise TimeoutError("llama-server did not become healthy within 120s")
        yield url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_f.close()


def _run_qwen_subprocess(cfg: ShanshuiPriorConfig, tasks: list[dict[str, Any]], tasks_path: Path, results_path: Path) -> list[dict[str, Any]]:
    """Invoke QwenBatch worker in 3dtex python so GPU VRAM is isolated and freed on exit."""
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    tasks_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8")
    cmd = [
        cfg.qwen_python,
        "-m",
        "src.shanshui_prior.p1.qwen_adapter",
        "--model-dir",
        str(cfg.resolve(cfg.qwen_model_dir)),
        "--tasks",
        str(tasks_path),
        "--results",
        str(results_path),
    ]
    subprocess.run(cmd, check=True)
    return [json.loads(l) for l in results_path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _score_batch_cpu_and_vlm(
    cfg: ShanshuiPriorConfig,
    items: list[dict[str, Any]],
    scores_jsonl: Path,
    *,
    run_vlm: bool = True,
) -> pd.DataFrame:
    """Compute CPU priors/S_rel/R_inherit and optionally VLM Q_art/Q_rel with atomic JSONL resume."""
    scores_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict[str, Any]] = {}
    if scores_jsonl.exists():
        for l in scores_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["item_id"]] = r

    pending = [it for it in items if it["item_id"] not in done and Path(it["out_path"]).exists()]
    if pending:
        if run_vlm:
            with managed_llama_server(cfg) as vlm_url:
                with scores_jsonl.open("a", encoding="utf-8") as fout:
                    for it in pending:
                        src_rgb = np.asarray(Image.open(it["src_path"]).convert("RGB"))
                        out_rgb = np.asarray(Image.open(it["out_path"]).convert("RGB"))
                        pf = extract_prior_features(out_rgb, max_edge=256)
                        sr = compute_s_rel(src_rgb, out_rgb)
                        ri = compute_r_inherit(src_rgb, out_rgb)
                        vlm = score_q_art_q_rel(vlm_url, Path(it["src_path"]), Path(it["out_path"]))
                        rec = {**it, **sr, **ri, **vlm, **{k: pf[k] for k in ("v_ratio", "v_contrast_log", "b_stroke_continuity", "i_opt_density_iqr", "p_chroma_mean")}}
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done[it["item_id"]] = rec
        else:
            with scores_jsonl.open("a", encoding="utf-8") as fout:
                for it in pending:
                    src_rgb = np.asarray(Image.open(it["src_path"]).convert("RGB"))
                    out_rgb = np.asarray(Image.open(it["out_path"]).convert("RGB"))
                    pf = extract_prior_features(out_rgb, max_edge=256)
                    sr = compute_s_rel(src_rgb, out_rgb)
                    ri = compute_r_inherit(src_rgb, out_rgb)
                    rec = {**it, **sr, **ri, **{k: pf[k] for k in ("v_ratio", "v_contrast_log", "b_stroke_continuity", "i_opt_density_iqr", "p_chroma_mean")}}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done[it["item_id"]] = rec

    rows = [done[it["item_id"]] for it in items if it["item_id"] in done]
    return pd.DataFrame(rows)


def _cluster_bootstrap_ci(df: pd.DataFrame, col: str, cluster_col: str = "source_id", n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    clusters = df[cluster_col].unique()
    if len(clusters) == 0 or col not in df.columns:
        return 0.0, 0.0, 0.0
    grouped = {c: df[df[cluster_col] == c][col].dropna().to_numpy() for c in clusters}
    means = []
    for _ in range(n_boot):
        samp = rng.choice(clusters, size=len(clusters), replace=True)
        vals = np.concatenate([grouped[c] for c in samp if len(grouped[c]) > 0])
        if len(vals) > 0:
            means.append(float(vals.mean()))
    if not means:
        return 0.0, 0.0, 0.0
    return round(float(df[col].mean()), 4), round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def _make_contact_sheet(pairs: list[tuple[str, Path]], out_path: Path, cols: int = 4, thumb: int = 256) -> None:
    if not pairs:
        return
    rows = (len(pairs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + 24)), (245, 243, 238))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, p) in enumerate(pairs):
        r, c = divmod(idx, cols)
        x0, y0 = c * thumb, r * (thumb + 24)
        if p.exists():
            im = Image.open(p).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        draw.text((x0 + 6, y0 + thumb + 4), label[:34], fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def _stage_done_path(cfg: ShanshuiPriorConfig, stage: str) -> Path:
    return cfg.run_dir / "stages" / stage / "DONE.json"


def _mark_done(cfg: ShanshuiPriorConfig, stage: str, summary: dict[str, Any]) -> None:
    p = _stage_done_path(cfg, stage)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"stage": stage, "finished_at": time.time(), **summary}, indent=2), encoding="utf-8")


def run_pipeline(cfg: ShanshuiPriorConfig, *, stages_filter: list[str] | None = None, stop_after: str | None = None) -> None:
    t_start = time.perf_counter()
    wall_budget_h = float(cfg.extra.get("wall_budget_hours", 24.0))
    explore_cutoff_h = float(cfg.extra.get("explore_cutoff_hours", 22.0))

    def elapsed_h() -> float:
        return (time.perf_counter() - t_start) / 3600.0

    p0_dir = cfg.resolve(cfg.extra.get("p0_run_dir", "runs/shanshui_prior/p0_20261213"))
    run_dir = cfg.run_dir
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)

    active_stages = stages_filter if stages_filter else STAGES
    for stage in active_stages:
        if _stage_done_path(cfg, stage).exists():
            print(f"[SKIP] {stage} already DONE")
            if stop_after == stage:
                break
            continue

        if elapsed_h() >= wall_budget_h and stage not in {"report_and_archive"}:
            print(f"[BUDGET] Reached wall budget ({elapsed_h():.2f}h >= {wall_budget_h}h); skipping to report_and_archive")
            continue

        print(f"[RUN] Stage: {stage} (elapsed={elapsed_h():.2f}h)")
        if stage == "lock_protocol":
            res = lock_protocol(cfg)
            fit_frozen_r_train_bands(p0_dir, out_cache=run_dir / "manifests/r_train_bands.json")
            _mark_done(cfg, stage, res)

        elif stage == "reanalyse_p0":
            res = reanalyse_p0(cfg)
            _mark_done(cfg, stage, {"n_merged": res["n_merged_items"], "n_pairs": res["n_decided_pairs"]})

        elif stage == "audit_evaluator":
            res = audit_evaluator(cfg)
            _mark_done(cfg, stage, {"cases": list(res.keys())})

        elif stage == "qwen_smoke":
            lock = json.loads((run_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            ph = lock["dev_sources"][0]
            ref_p = lock["frozen_refs"]["ink_wash"]["path"]
            smoke_dir = run_dir / "smoke"
            tasks = [
                {
                    "task_id": "smoke_d00",
                    "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN["ink_wash"]),
                    "negative_prompt": NEG_PROMPT,
                    "semantic_paths": [ph["path"], ref_p],
                    "spatial_paths": [ph["path"], ref_p],
                    "out_path": str(smoke_dir / "smoke_d00.png"),
                    "steps": cfg.qwen_steps,
                    "cfg_scale": cfg.qwen_cfg_scale,
                    "output_res": cfg.qwen_output_resolution,
                    "seed": cfg.seed,
                    "schedule_knots": None,
                },
                {
                    "task_id": "smoke_rearly",
                    "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN["ink_wash"]),
                    "negative_prompt": NEG_PROMPT,
                    "semantic_paths": [ph["path"], ref_p],
                    "spatial_paths": [ph["path"], ref_p],
                    "out_path": str(smoke_dir / "smoke_rearly.png"),
                    "steps": cfg.qwen_steps,
                    "cfg_scale": cfg.qwen_cfg_scale,
                    "output_res": cfg.qwen_output_resolution,
                    "seed": cfg.seed,
                    "schedule_knots": lock["temporal_schedules_8knot"]["Rearly"],
                },
            ]
            recs = _run_qwen_subprocess(cfg, tasks, smoke_dir / "tasks.jsonl", smoke_dir / "results.jsonl")
            _mark_done(cfg, stage, {"n_smoke": len(recs), "max_vram_gb": max(r["peak_vram_gb"] for r in recs)})

        elif stage == "draft_interventions":
            res = build_dev_drafts(cfg)
            torch.cuda.empty_cache()
            draft_rows = [json.loads(l) for l in (run_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            items = []
            for r in draft_rows:
                for arm in ("e_only", "ep_g0", "ep_g1", "ep_g2", "ep_g2_void", "ep_g2_sham", "cheap_freq", "cheap_void"):
                    items.append({
                        "item_id": f"draft__{arm}__{r['source_id']}__{r['style']}",
                        "arm": arm,
                        "source_id": r["source_id"],
                        "style": r["style"],
                        "src_path": r["source_path"],
                        "out_path": r["paths"][arm],
                    })
            df_sc = _score_batch_cpu_and_vlm(cfg, items, run_dir / "drafts/draft_scores.jsonl", run_vlm=True)
            grp = df_sc.groupby("arm")[["q_art", "q_rel", "s_rel", "r_inherit", "v_ratio"]].mean().round(4)
            grp.to_csv(run_dir / "reports/draft_intervention_summary.csv")
            _mark_done(cfg, stage, {"draft_sets": res["draft_sets"], "scored": len(df_sc)})

        elif stage == "causal_panel":
            lock = json.loads((run_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            draft_rows = [json.loads(l) for l in (run_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            arms = [
                ("Q_D00", None),
                ("Q_Eonly", "e_only"),
                ("Q_EP_G0", "ep_g0"),
                ("Q_EP_G2", "ep_g2"),
                ("Q_EP_G2_V1", "ep_g2_void"),
                ("Q_EP_G2_Vsham", "ep_g2_sham"),
                ("Q_cheap_freq", "cheap_freq"),
                ("Q_cheap_void", "cheap_void"),
            ]
            cdir = run_dir / "causal_panel"
            tasks = []
            for r in draft_rows:
                ref_p = lock["frozen_refs"][r["style"]]["path"]
                for arm_name, draft_key in arms:
                    spa = r["source_path"] if draft_key is None else r["paths"][draft_key]
                    tasks.append({
                        "task_id": f"{arm_name}__{r['source_id']}__{r['style']}",
                        "arm": arm_name,
                        "source_id": r["source_id"],
                        "style": r["style"],
                        "src_path": r["source_path"],
                        "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[r["style"]]),
                        "negative_prompt": NEG_PROMPT,
                        "semantic_paths": [r["source_path"], ref_p],
                        "spatial_paths": [spa, ref_p],
                        "out_path": str(cdir / arm_name / f"{r['source_id']}__{r['style']}.png"),
                        "steps": cfg.qwen_steps,
                        "cfg_scale": cfg.qwen_cfg_scale,
                        "output_res": cfg.qwen_output_resolution,
                        "seed": cfg.seed,
                        "schedule_knots": None,
                    })
            _run_qwen_subprocess(cfg, tasks, cdir / "tasks.jsonl", cdir / "results.jsonl")
            items = [{"item_id": t["task_id"], "arm": t["arm"], "source_id": t["source_id"], "style": t["style"], "src_path": t["src_path"], "out_path": t["out_path"]} for t in tasks]
            df_sc = _score_batch_cpu_and_vlm(cfg, items, cdir / "scores.jsonl", run_vlm=True)
            grp = df_sc.groupby("arm")[["q_art", "q_rel", "s_rel", "r_inherit", "v_ratio"]].mean().round(4)
            grp.to_csv(run_dir / "reports/causal_panel_summary.csv")
            _mark_done(cfg, stage, {"scored": len(df_sc)})

        elif stage == "conditioning_release":
            lock = json.loads((run_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            draft_rows = [json.loads(l) for l in (run_dir / "drafts/draft_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            rdir = run_dir / "conditioning_release"
            tasks = []
            for r in draft_rows:
                ref_p = lock["frozen_refs"][r["style"]]["path"]
                for sched_name, knots in lock["temporal_schedules_8knot"].items():
                    tasks.append({
                        "task_id": f"{sched_name}__{r['source_id']}__{r['style']}",
                        "arm": sched_name,
                        "source_id": r["source_id"],
                        "style": r["style"],
                        "src_path": r["source_path"],
                        "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[r["style"]]),
                        "negative_prompt": NEG_PROMPT,
                        "semantic_paths": [r["source_path"], ref_p],
                        "spatial_paths": [r["paths"]["ep_g2_void"], ref_p],
                        "out_path": str(rdir / sched_name / f"{r['source_id']}__{r['style']}.png"),
                        "steps": cfg.qwen_steps,
                        "cfg_scale": cfg.qwen_cfg_scale,
                        "output_res": cfg.qwen_output_resolution,
                        "seed": cfg.seed,
                        "schedule_knots": knots,
                    })
            _run_qwen_subprocess(cfg, tasks, rdir / "tasks.jsonl", rdir / "results.jsonl")
            items = [{"item_id": t["task_id"], "arm": t["arm"], "source_id": t["source_id"], "style": t["style"], "src_path": t["src_path"], "out_path": t["out_path"]} for t in tasks]
            df_sc = _score_batch_cpu_and_vlm(cfg, items, rdir / "scores.jsonl", run_vlm=True)
            grp = df_sc.groupby("arm")[["q_art", "q_rel", "s_rel", "r_inherit"]].mean().round(4)
            grp.to_csv(run_dir / "reports/conditioning_release_summary.csv")
            _mark_done(cfg, stage, {"scored": len(df_sc)})

        elif stage == "router_validation":
            lock = json.loads((run_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            bands = json.loads((run_dir / "manifests/r_train_bands.json").read_text(encoding="utf-8"))
            studio_dir = cfg.resolve(cfg.extra.get("studio_dir", "studio_v3"))
            gen = HeliosDraftGenerator(studio_dir)
            rv_dir = run_dir / "router_validation"
            rv_dir.mkdir(parents=True, exist_ok=True)

            routing_rows = []
            qwen_tasks = []
            rng = random.Random(cfg.seed)
            for s_idx, ph in enumerate(lock["dev_sources"]):
                src_pil = Image.open(ph["path"]).convert("RGB")
                src_rgb = np.asarray(src_pil)
                for style in lock["styles"]:
                    m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=cfg.seed + s_idx, max_edge=512)
                    h_cands, h_time = generate_k8_helios_pool(gen, src_pil, style=style, seed=cfg.seed + s_idx, m_info=m_info)
                    c_cands = [
                        {"cand_id": sp["id"], "spec": sp, "rgb": generate_cheap_variant(src_rgb, m_info["v1_soft"], style, sp), "gen_sec": 0.02}
                        for sp in CHEAP_POOL_K8
                    ]
                    r_h1 = route_candidates(h_cands, src_rgb, style=style, bands=bands, k_limit=1)
                    r_h4 = route_candidates(h_cands, src_rgb, style=style, bands=bands, k_limit=4)
                    r_h8 = route_candidates(h_cands, src_rgb, style=style, bands=bands, k_limit=8)
                    r_c8 = route_candidates(c_cands, src_rgb, style=style, bands=bands, k_limit=8)

                    rand_cand = rng.choice(h_cands)
                    fixed_cand = h_cands[3]  # k3: EP s=1.00 G0

                    selected = {
                        "fixed": fixed_cand["rgb"],
                        "random": rand_cand["rgb"],
                        "prior_helios": r_h8["best_rgb"],
                        "prior_cheap": r_c8["best_rgb"],
                    }
                    ref_p = lock["frozen_refs"][style]["path"]
                    for method, arr in selected.items():
                        dp = rv_dir / "drafts" / method / f"{ph['work_id']}__{style}.png"
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(arr).save(dp)
                        qwen_tasks.append({
                            "task_id": f"{method}__{ph['work_id']}__{style}",
                            "arm": method,
                            "source_id": ph["work_id"],
                            "style": style,
                            "src_path": ph["path"],
                            "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]),
                            "negative_prompt": NEG_PROMPT,
                            "semantic_paths": [ph["path"], ref_p],
                            "spatial_paths": [str(dp), ref_p],
                            "out_path": str(rv_dir / "qwen" / method / f"{ph['work_id']}__{style}.png"),
                            "steps": cfg.qwen_steps,
                            "cfg_scale": cfg.qwen_cfg_scale,
                            "output_res": cfg.qwen_output_resolution,
                            "seed": cfg.seed,
                            "schedule_knots": None,
                        })

                    # 6x3 exhaustive oracle on first 6 dev sources if within explore cutoff
                    if s_idx < 6 and elapsed_h() < explore_cutoff_h:
                        for hc in h_cands:
                            op = rv_dir / "oracle_drafts" / f"{ph['work_id']}__{style}__{hc['cand_id']}.png"
                            op.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(hc["rgb"]).save(op)
                            qwen_tasks.append({
                                "task_id": f"oracle_{hc['cand_id']}__{ph['work_id']}__{style}",
                                "arm": f"oracle_{hc['cand_id']}",
                                "source_id": ph["work_id"],
                                "style": style,
                                "src_path": ph["path"],
                                "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]),
                                "negative_prompt": NEG_PROMPT,
                                "semantic_paths": [ph["path"], ref_p],
                                "spatial_paths": [str(op), ref_p],
                                "out_path": str(rv_dir / "oracle_qwen" / f"{ph['work_id']}__{style}__{hc['cand_id']}.png"),
                                "steps": cfg.qwen_steps,
                                "cfg_scale": cfg.qwen_cfg_scale,
                                "output_res": cfg.qwen_output_resolution,
                                "seed": cfg.seed,
                                "schedule_knots": None,
                            })

                    routing_rows.append({
                        "source_id": ph["work_id"],
                        "style": style,
                        "h1_gen_sec": r_h1["gen_sec"], "h1_route_sec": r_h1["route_sec"],
                        "h4_gen_sec": r_h4["gen_sec"], "h4_route_sec": r_h4["route_sec"],
                        "h8_gen_sec": r_h8["gen_sec"], "h8_route_sec": r_h8["route_sec"],
                        "h8_winner": r_h8["best_cand_id"], "c8_winner": r_c8["best_cand_id"],
                    })

            del gen
            torch.cuda.empty_cache()
            pd.DataFrame(routing_rows).to_csv(run_dir / "reports/router_latency.csv", index=False)
            _run_qwen_subprocess(cfg, qwen_tasks, rv_dir / "tasks.jsonl", rv_dir / "results.jsonl")
            items = [{"item_id": t["task_id"], "arm": t["arm"], "source_id": t["source_id"], "style": t["style"], "src_path": t["src_path"], "out_path": t["out_path"]} for t in qwen_tasks]
            df_sc = _score_batch_cpu_and_vlm(cfg, items, rv_dir / "scores.jsonl", run_vlm=True)
            df_cmp = df_sc[df_sc["arm"].isin(["fixed", "random", "prior_helios", "prior_cheap"])]
            df_cmp.groupby("arm")[["q_art", "q_rel", "s_rel"]].mean().round(4).to_csv(run_dir / "reports/router_36task_summary.csv")
            _mark_done(cfg, stage, {"routing_tasks": len(routing_rows), "scored": len(df_sc)})

        elif stage == "holdout_once":
            lock = json.loads((run_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            bands = json.loads((run_dir / "manifests/r_train_bands.json").read_text(encoding="utf-8"))
            studio_dir = cfg.resolve(cfg.extra.get("studio_dir", "studio_v3"))
            gen = HeliosDraftGenerator(studio_dir)
            hdir = run_dir / "holdout"
            hdir.mkdir(parents=True, exist_ok=True)

            # Check if Rearly passed dev gates in conditioning_release
            best_sched = None
            rel_csv = run_dir / "reports/conditioning_release_summary.csv"
            if rel_csv.exists():
                df_rel = pd.read_csv(rel_csv).set_index("arm")
                if "Rearly" in df_rel.index and "Rfull" in df_rel.index:
                    if df_rel.loc["Rearly", "q_art"] >= df_rel.loc["Rfull", "q_art"] + 0.05 and df_rel.loc["Rearly", "s_rel"] >= df_rel.loc["Rfull", "s_rel"] - 0.05:
                        best_sched = lock["temporal_schedules_8knot"]["Rearly"]

            qwen_tasks = []
            for s_idx, ph in enumerate(lock["holdout_sources"]):
                src_pil = Image.open(ph["path"]).convert("RGB")
                src_rgb = np.asarray(src_pil)
                seeds = [cfg.seed, lock["seed_2"]] if ph["work_id"] in set(lock["second_seed_source_ids"]) else [cfg.seed]
                for seed_val in seeds:
                    for style in lock["styles"]:
                        m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=seed_val + s_idx, max_edge=512)
                        h_cands, _ = generate_k8_helios_pool(gen, src_pil, style=style, seed=seed_val + s_idx, m_info=m_info)
                        c_cands = [
                            {"cand_id": sp["id"], "spec": sp, "rgb": generate_cheap_variant(src_rgb, m_info["v1_soft"], style, sp), "gen_sec": 0.02}
                            for sp in CHEAP_POOL_K8
                        ]
                        r_h8 = route_candidates(h_cands, src_rgb, style=style, bands=bands, k_limit=8)
                        r_c8 = route_candidates(c_cands, src_rgb, style=style, bands=bands, k_limit=8)
                        ref_p = lock["frozen_refs"][style]["path"]

                        arm_drafts: dict[str, tuple[str, list[float] | None]] = {"H_D00": (ph["path"], None)}
                        for m_name, arr in [("H_fixed_g0", h_cands[3]["rgb"]), ("H_prior_cheap", r_c8["best_rgb"]), ("H_prior_helios", r_h8["best_rgb"])]:
                            dp = hdir / "drafts" / m_name / f"{ph['work_id']}__{style}__s{seed_val}.png"
                            dp.parent.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(arr).save(dp)
                            arm_drafts[m_name] = (str(dp), None)
                        if best_sched is not None:
                            arm_drafts["H_prior_helios_rel"] = (arm_drafts["H_prior_helios"][0], best_sched)

                        for arm_name, (spa_p, knots) in arm_drafts.items():
                            qwen_tasks.append({
                                "task_id": f"{arm_name}__{ph['work_id']}__{style}__s{seed_val}",
                                "arm": arm_name,
                                "source_id": ph["work_id"],
                                "style": style,
                                "seed_val": seed_val,
                                "src_path": ph["path"],
                                "prompt": PROMPT_TEMPLATE.format(style_cn=STYLE_CN[style]),
                                "negative_prompt": NEG_PROMPT,
                                "semantic_paths": [ph["path"], ref_p],
                                "spatial_paths": [spa_p, ref_p],
                                "out_path": str(hdir / "qwen" / arm_name / f"{ph['work_id']}__{style}__s{seed_val}.png"),
                                "steps": cfg.qwen_steps,
                                "cfg_scale": cfg.qwen_cfg_scale,
                                "output_res": cfg.qwen_output_resolution,
                                "seed": seed_val,
                                "schedule_knots": knots,
                            })

            del gen
            torch.cuda.empty_cache()
            _run_qwen_subprocess(cfg, qwen_tasks, hdir / "tasks.jsonl", hdir / "results.jsonl")
            items = [{"item_id": t["task_id"], "arm": t["arm"], "source_id": t["source_id"], "style": t["style"], "src_path": t["src_path"], "out_path": t["out_path"]} for t in qwen_tasks]
            df_sc = _score_batch_cpu_and_vlm(cfg, items, hdir / "scores.jsonl", run_vlm=True)
            df_sc.to_csv(run_dir / "reports/holdout_scores.csv", index=False)
            _mark_done(cfg, stage, {"holdout_items": len(df_sc)})

        elif stage == "report_and_archive":
            lock = json.loads((run_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
            h_csv = run_dir / "reports/holdout_scores.csv"
            md = ["# P1 24h Final Decision (`FINAL_DECISION.md`)", "", f"- **Elapsed Hours**: {elapsed_h():.2f}h", ""]
            if h_csv.exists():
                df_h = pd.read_csv(h_csv)
                md.extend(["## Holdout Results (24 Sources × 3 Styles + 8 Second-Seed, Cluster-Bootstrap 95% CI)", "", "| Arm | N | `Q_art` (95% CI) | `Q_rel` (95% CI) | `S_rel` (95% CI) | `R_inherit` |", "|---|---:|---|---|---|---:|"])
                for arm, sub in df_h.groupby("arm"):
                    qa, qa_lo, qa_hi = _cluster_bootstrap_ci(sub, "q_art", seed=cfg.seed)
                    qr, qr_lo, qr_hi = _cluster_bootstrap_ci(sub, "q_rel", seed=cfg.seed)
                    sr, sr_lo, sr_hi = _cluster_bootstrap_ci(sub, "s_rel", seed=cfg.seed)
                    ri = round(float(sub["r_inherit"].mean()), 4)
                    md.append(f"| `{arm}` | {len(sub)} | {qa:.3f} [{qa_lo:.3f}, {qa_hi:.3f}] | {qr:.3f} [{qr_lo:.3f}, {qr_hi:.3f}] | {sr:.3f} [{sr_lo:.3f}, {sr_hi:.3f}] | {ri:.4f} |")

                # Contact sheets & human blind review bundle
                sheets_dir = run_dir / "sheets"
                pairs = []
                for ph in lock["holdout_sources"][:8]:
                    for arm in ("H_D00", "H_prior_helios"):
                        p = run_dir / "holdout/qwen" / arm / f"{ph['work_id']}__ink_wash__s{cfg.seed}.png"
                        pairs.append((f"{arm}:{ph['work_id']}", p))
                _make_contact_sheet(pairs, sheets_dir / "holdout_ink_wash_grid.jpg")

                blind_dir = run_dir / "human_blind_review"
                blind_dir.mkdir(parents=True, exist_ok=True)
                rng = random.Random(cfg.seed)
                blind_key = []
                for ph in lock["holdout_sources"][:12]:
                    arms_b = ["H_D00", "H_fixed_g0", "H_prior_cheap", "H_prior_helios"]
                    rng.shuffle(arms_b)
                    item_dir = blind_dir / ph["work_id"]
                    item_dir.mkdir(parents=True, exist_ok=True)
                    mapping = {}
                    for slot, arm in zip(["A", "B", "C", "D"], arms_b):
                        src_img = run_dir / "holdout/qwen" / arm / f"{ph['work_id']}__ink_wash__s{cfg.seed}.png"
                        if src_img.exists():
                            Image.open(src_img).save(item_dir / f"{slot}.png")
                        mapping[slot] = arm
                    blind_key.append({"source_id": ph["work_id"], "mapping": mapping})
                (blind_dir / "blind_key.json").write_text(json.dumps(blind_key, indent=2), encoding="utf-8")

            (run_dir / "reports/FINAL_DECISION.md").write_text("\n".join(md) + "\n", encoding="utf-8")
            _mark_done(cfg, stage, {"elapsed_h": round(elapsed_h(), 3)})

        if stop_after == stage:
            print(f"[STOP] Requested stop_after={stage}")
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default="")
    ap.add_argument("--stop-after", default="")
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    st_list = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    run_pipeline(cfg, stages_filter=st_list, stop_after=args.stop_after or None)


if __name__ == "__main__":
    main()
