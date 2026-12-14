"""Qwen-Image-2.1 smoke, 24x3 panel (Q0-Q3), and 12x3 structure arms (S0-S3) on 4090."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from src.shanshui_prior.config import ShanshuiPriorConfig

STYLE_CN = {
    "ink_wash": "水墨",
    "light_crimson": "浅绛",
    "blue_green": "青绿",
}

Q0_TEMPLATE = "将输入照片重绘为传统中国{style_cn}山水画，保留主要山体、水系与空间关系。"

Q1_TEMPLATE = (
    "以输入照片的主要山水意象和空间关系为创作依据，重绘为传统中国山水画（{style_cn}）。"
    "保留山体、水系、主要树丛及必要的亭桥关系，但允许重新组织局部形体和层次。"
    "以有结构的用笔表现山石和树木，云水与远景可以虚化，安排自然的虚实关系，避免保留摄影式高频细节。"
    "按目标设色方式处理主体，不把纸张泛黄或印章当作风格。不要添加虚假的题跋、印章、画框或装饰边。"
)

NEGATIVE_PROMPT = "摄影细节, 相机噪点, 真实反光, 现代插画, 3D渲染, 虚假题跋, 红色印章, 画框, 装饰边框"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _select_train_refs(manifest_rows: list[dict[str, Any]], seed: int) -> dict[str, dict[str, Any]]:
    rng = random.Random(seed)
    refs: dict[str, dict[str, Any]] = {}
    for style in ("ink_wash", "light_crimson", "blue_green"):
        # Prefer museum-collection CLPD paintings (no artron watermarks)
        cands = [
            r for r in manifest_rows
            if r["domain"] == "R_real_painting"
            and r["split"] == "R_train"
            and r["style"] == style
            and r.get("source") == "clpd"
            and not r.get("was_grayed_in_v2", False)
            and float(r.get("style_confidence", 0.0)) >= 0.90
        ]
        if not cands:
            cands = [
                r for r in manifest_rows
                if r["domain"] == "R_real_painting"
                and r["split"] == "R_train"
                and r["style"] == style
                and not r.get("was_grayed_in_v2", False)
            ]
        cands = sorted(cands, key=lambda x: x["asset_id"])
        refs[style] = rng.choice(cands)
    return refs


def _target_hw(pil_img: Image.Image, target_res: int) -> tuple[int, int]:
    w, h = pil_img.size
    scale = target_res / float((w * h) ** 0.5)
    nw = max(256, int(round(w * scale / 16.0)) * 16)
    nh = max(256, int(round(h * scale / 16.0)) * 16)
    return nh, nw


def _make_structure_input(src_pil: Image.Image, mode: str) -> Image.Image:
    """Create S1 (edge-preserving smooth) or S2 (semantic abstraction sketch) RGB input."""
    arr = np.asarray(src_pil.convert("RGB"))
    if mode == "S0":
        return src_pil.convert("RGB")
    if mode == "S1":
        # Edge-preserving bilateral abstraction (removes camera micro-texture, keeps ridges)
        sm = cv2.bilateralFilter(arr, d=9, sigmaColor=55, sigmaSpace=55)
        sm = cv2.bilateralFilter(sm, d=9, sigmaColor=55, sigmaSpace=55)
        return Image.fromarray(sm)
    if mode == "S2":
        # Selective semantic abstraction: coarse structure + soft XDoG ridge cues, zero camera high-freq
        sm = cv2.bilateralFilter(arr, d=11, sigmaColor=75, sigmaSpace=75)
        gray = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        g1 = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
        g2 = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.8)
        dog = g1 - 0.98 * g2
        edges = np.clip(1.0 + np.tanh(12.0 * (dog + 0.015)), 0.0, 1.0)
        # Blend soft desaturated coarse tone with structural strokes
        coarse = cv2.GaussianBlur(sm, (0, 0), sigmaX=4.0).astype(np.float32) / 255.0
        out = np.clip(coarse * (0.65 + 0.35 * edges[:, :, None]), 0.0, 1.0)
        return Image.fromarray((out * 255.0).round().astype(np.uint8))
    raise ValueError(f"Unknown structure mode: {mode}")


def _load_qwen_pipeline(model_dir: str):
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    return pipe


def _run_one(
    pipe,
    *,
    prompt: str,
    images: list[Image.Image],
    seed: int,
    steps: int,
    cfg_scale: float,
    output_res: int,
    height: int,
    width: int,
) -> tuple[Image.Image, float, float]:
    torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    t0 = time.perf_counter()
    res = pipe(
        prompt=prompt,
        image=images if len(images) > 1 else images[0],
        negative_prompt=NEGATIVE_PROMPT,
        true_cfg_scale=cfg_scale,
        height=height,
        width=width,
        num_inference_steps=steps,
        output_resolution=output_res,
        generator=gen,
        use_kv_cache=True,
    )
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    return res.images[0], dt, peak_gb


def run_qwen_tasks(cfg: ShanshuiPriorConfig, *, mode: str) -> dict[str, Any]:
    run_dir = cfg.run_dir
    manifest_path = run_dir / "manifests/asset_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    dev_photos = sorted(
        [r for r in manifest_rows if r["domain"] == "N_natural_photo" and r["split"] == "G_dev"],
        key=lambda x: x["asset_id"],
    )
    if not dev_photos:
        raise ValueError("No G_dev photos found in asset_manifest.jsonl")

    refs = _select_train_refs(manifest_rows, cfg.seed)
    refs_out = run_dir / "manifests/qwen_train_refs.json"
    refs_out.write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")

    pred_dir = run_dir / "predictions/qwen"
    pred_dir.mkdir(parents=True, exist_ok=True)
    log_path = pred_dir / f"{mode}_tasks.jsonl"

    # Resume support: load already completed task_ids
    done_ids: set[str] = set()
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "OK" and Path(rec["output_path"]).exists():
                    done_ids.add(rec["task_id"])

    tasks: list[dict[str, Any]] = []
    if mode == "smoke":
        for idx, style in enumerate(("ink_wash", "light_crimson", "blue_green")):
            ph = dev_photos[idx % len(dev_photos)]
            tasks.append({"arm": "Q1", "photo": ph, "style": style, "use_ref": False, "struct": "S0"})
            tasks.append({"arm": "Q3", "photo": ph, "style": style, "use_ref": True, "struct": "S0"})
    elif mode == "panel24":
        for ph in dev_photos[: cfg.dev_photo_count]:
            for style in ("ink_wash", "light_crimson", "blue_green"):
                tasks.append({"arm": "Q0", "photo": ph, "style": style, "use_ref": False, "struct": "S0"})
                tasks.append({"arm": "Q1", "photo": ph, "style": style, "use_ref": False, "struct": "S0"})
                tasks.append({"arm": "Q2", "photo": ph, "style": style, "use_ref": True, "struct": "S0"})
                tasks.append({"arm": "Q3", "photo": ph, "style": style, "use_ref": True, "struct": "S0"})
    elif mode == "struct12":
        for ph in dev_photos[: cfg.struct_photo_count]:
            for style in ("ink_wash", "light_crimson", "blue_green"):
                for smode in ("S1", "S2"):
                    tasks.append({"arm": f"Q1_{smode}", "photo": ph, "style": style, "use_ref": False, "struct": smode})
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    pending = []
    for i, t in enumerate(tasks):
        tid = f"{t['arm']}__{t['photo']['work_id']}__{t['style']}"
        t["task_id"] = tid
        t["seed"] = cfg.seed + i
        if tid not in done_ids:
            pending.append(t)

    if not pending:
        return {"mode": mode, "total_tasks": len(tasks), "completed_now": 0, "already_done": len(done_ids)}

    pipe = _load_qwen_pipeline(cfg.qwen_model_dir)
    latencies = []
    peaks = []

    with log_path.open("a", encoding="utf-8") as lf:
        for t in pending:
            arm = t["arm"]
            style = t["style"]
            style_cn = STYLE_CN[style]
            src_pil = Image.open(t["photo"]["path"]).convert("RGB")
            cond_pil = _make_structure_input(src_pil, t["struct"])

            if arm.startswith("Q0") or arm.startswith("Q2"):
                prompt = Q0_TEMPLATE.format(style_cn=style_cn)
            else:
                prompt = Q1_TEMPLATE.format(style_cn=style_cn)

            images = [cond_pil]
            ref_id = None
            if t["use_ref"]:
                ref_rec = refs[style]
                ref_pil = Image.open(ref_rec["path"]).convert("RGB")
                images.append(ref_pil)
                ref_id = ref_rec["asset_id"]
                prompt = f"以图一为构图与意象依据，仅参考图二的笔墨与设色风格（不复制图二景物或文字水印）。{prompt}"

            h_out, w_out = _target_hw(cond_pil, cfg.qwen_output_resolution)
            out_img, dt, peak_gb = _run_one(
                pipe,
                prompt=prompt,
                images=images,
                seed=t["seed"],
                steps=cfg.qwen_steps,
                cfg_scale=cfg.qwen_cfg_scale,
                output_res=cfg.qwen_output_resolution,
                height=h_out,
                width=w_out,
            )
            out_file = pred_dir / arm / f"{t['photo']['work_id']}__{style}.png"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(out_file)

            latencies.append(dt)
            peaks.append(peak_gb)
            rec = {
                "task_id": t["task_id"],
                "arm": arm,
                "struct_mode": t["struct"],
                "source_id": t["photo"]["work_id"],
                "source_path": t["photo"]["path"],
                "style": style,
                "ref_id": ref_id,
                "seed": t["seed"],
                "steps": cfg.qwen_steps,
                "cfg_scale": cfg.qwen_cfg_scale,
                "output_res": cfg.qwen_output_resolution,
                "output_path": str(out_file),
                "output_sha256": _sha256_file(out_file),
                "elapsed_sec": round(dt, 3),
                "peak_vram_gb": round(peak_gb, 3),
                "status": "OK",
            }
            lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lf.flush()
            print(f"[{mode}] {t['task_id']} -> {dt:.2f}s peak={peak_gb:.2f}GB", flush=True)

    return {
        "mode": mode,
        "total_tasks": len(tasks),
        "completed_now": len(pending),
        "already_done": len(done_ids),
        "mean_sec": round(float(np.mean(latencies)), 3) if latencies else 0.0,
        "max_peak_vram_gb": round(float(np.max(peaks)), 3) if peaks else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Qwen-Image-2.1 smoke/panel24/struct12.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["smoke", "panel24", "struct12"])
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_qwen_tasks(cfg, mode=args.mode), indent=2))


if __name__ == "__main__":
    main()
