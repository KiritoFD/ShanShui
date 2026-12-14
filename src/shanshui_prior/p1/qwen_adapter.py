"""P1.3 Semantic-Spatial branch decoupling & temporal release adapter for QwenImage21Pipeline."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image
import torch


def interpolate_schedule(knots: list[float], steps: int) -> list[float]:
    """Interpolate 8-knot schedule [high noise -> low noise] to `steps` denoising iterations."""
    if steps <= 1:
        return [float(knots[0])]
    x_src = np.linspace(0.0, 1.0, len(knots))
    x_dst = np.linspace(0.0, 1.0, steps)
    return [round(float(v), 4) for v in np.interp(x_dst, x_src, knots)]


class QwenBranchAdapter:
    """External adapter separating semantic_image (MLLM) and spatial_image (VAE) + temporal release."""

    def __init__(self, pipe) -> None:
        self.pipe = pipe
        self._prompt_cache: dict[str, tuple[Any, ...]] = {}

    @torch.inference_mode()
    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        semantic_images: list[Image.Image],
        spatial_images: list[Image.Image],
        height: int,
        width: int,
        steps: int = 20,
        cfg_scale: float = 4.0,
        output_res: int = 512,
        seed: int = 42,
        schedule_knots: list[float] | None = None,
        save_trajectory_path: str | Path | None = None,
        fork_step: int | None = None,
        spatial_gate_2d: np.ndarray | None = None,
        semantic_cache_key: str | None = None,
        bridge_sigma_start: float | None = None,
    ) -> tuple[Image.Image, dict[str, Any]]:
        pipe = self.pipe
        device = next(pipe.transformer.parameters()).device
        multiple_of = pipe.vae_scale_factor * 2
        width = width // multiple_of * multiple_of
        height = height // multiple_of * multiple_of

        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (  # type: ignore
            QwenImage21KVCache,
            calculate_dimensions,
            calculate_shift,
            retrieve_timesteps,
        )

        def _prep_imgs(imgs: list[Image.Image]):
            sizes, pil_res, vae_ts = [], [], []
            for img in imgs:
                im = img.convert("RGBA") if img.mode != "RGBA" else img
                iw, ih = im.size
                tw, th, _ = calculate_dimensions(output_res * output_res, iw / ih)
                sizes.append((tw, th))
                pil_res.append(pipe.image_processor.resize(im, width=tw, height=th))
                vae_ts.append(pipe.image_processor.preprocess(im, width=tw, height=th).unsqueeze(2))
            return sizes, pil_res, vae_ts

        sem_sizes, sem_pils, _ = _prep_imgs(semantic_images)
        spa_sizes, _, spa_vaes = _prep_imgs(spatial_images)
        if sem_sizes != spa_sizes:
            # Align spatial resize to match semantic token layout if aspect differs
            spa_vaes = [
                pipe.image_processor.preprocess(
                    img.convert("RGBA") if img.mode != "RGBA" else img,
                    width=sw,
                    height=sh,
                ).unsqueeze(2)
                for img, (sw, sh) in zip(spatial_images, sem_sizes)
            ]
            spa_sizes = sem_sizes

        do_cfg = cfg_scale > 1.0 and bool(negative_prompt)
        if semantic_cache_key is not None and semantic_cache_key in self._prompt_cache:
            c_pe, c_pm, c_ipm, c_ne, c_nm, c_nipm = self._prompt_cache[semantic_cache_key]
            prompt_embeds = c_pe.to(device)
            prompt_mask = c_pm.to(device) if c_pm is not None else None
            img_pad_mask = c_ipm.to(device) if c_ipm is not None else None
            if do_cfg and c_ne is not None:
                neg_embeds = c_ne.to(device)
                neg_mask = c_nm.to(device) if c_nm is not None else None
                neg_pad_mask = c_nipm.to(device) if c_nipm is not None else None
        else:
            prompt_embeds, prompt_mask, img_pad_mask = pipe.encode_prompt(
                image=sem_pils, prompt=prompt, device=device, num_images_per_prompt=1
            )
            neg_embeds = neg_mask = neg_pad_mask = None
            if do_cfg:
                neg_embeds, neg_mask, neg_pad_mask = pipe.encode_prompt(
                    image=sem_pils, prompt=negative_prompt, device=device, num_images_per_prompt=1
                )
            if semantic_cache_key is not None:
                self._prompt_cache[semantic_cache_key] = (
                    prompt_embeds.cpu(),
                    prompt_mask.cpu() if prompt_mask is not None else None,
                    img_pad_mask.cpu() if img_pad_mask is not None else None,
                    neg_embeds.cpu() if neg_embeds is not None else None,
                    neg_mask.cpu() if neg_mask is not None else None,
                    neg_pad_mask.cpu() if neg_pad_mask is not None else None,
                )

        gen = torch.Generator(device="cuda").manual_seed(seed)
        latents, input_images_latents = pipe.prepare_latents(
            spa_vaes, 1, pipe.transformer.config.in_channels, height, width, prompt_embeds.dtype, device, gen, None
        )

        sig_start = 1.0
        if bridge_sigma_start is not None and 0.05 < float(bridge_sigma_start) < 1.0:
            if input_images_latents is not None and input_images_latents.shape[1] >= latents.shape[1]:
                sig_start = float(bridge_sigma_start)
                z_draft = input_images_latents[:, : latents.shape[1], :]
                latents = (1.0 - sig_start) * z_draft + sig_start * latents

        img_shapes = [[*[(1, h // pipe.vae_scale_factor, w // pipe.vae_scale_factor) for w, h in spa_sizes], (1, height // pipe.vae_scale_factor, width // pipe.vae_scale_factor)]]
        sigmas = np.linspace(sig_start, 1.0 / max(steps, 20), steps)
        mu = calculate_shift(
            latents.shape[1],
            pipe.scheduler.config.get("base_image_seq_len", 256),
            pipe.scheduler.config.get("max_image_seq_len", 4096),
            pipe.scheduler.config.get("base_shift", 0.5),
            pipe.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=mu)
        img_pad_mask = torch.cat([img_pad_mask, img_pad_mask.new_ones(img_pad_mask.shape[0], latents.shape[1] // 4)], dim=1)
        if do_cfg:
            neg_pad_mask = torch.cat([neg_pad_mask, neg_pad_mask.new_ones(neg_pad_mask.shape[0], latents.shape[1] // 4)], dim=1)

        # Temporal release requires disabling KV cache so varying spatial condition is recomputed each step
        is_dynamic = (schedule_knots is not None) or (fork_step is not None)
        alphas = interpolate_schedule(schedule_knots, len(timesteps)) if schedule_knots is not None else [1.0] * len(timesteps)
        cache_enabled = (not is_dynamic) and bool(pipe.transformer.config.causal_condition)
        n_blk = len(pipe.transformer.transformer_blocks)
        cond_cache = QwenImage21KVCache(n_blk) if cache_enabled else None
        neg_cache = QwenImage21KVCache(n_blk) if (cache_enabled and do_cfg) else None

        # Precompute spatial token gate if provided for F2/F3 fork interventions
        spa_token_gate = None
        if spatial_gate_2d is not None and input_images_latents is not None:
            # Map 2D gate to first spatial image tokens (src image tokens = (sh//16)*(sw//16))
            import cv2
            sw0, sh0 = spa_sizes[0]
            gh, gw = sh0 // (pipe.vae_scale_factor * 2), sw0 // (pipe.vae_scale_factor * 2)
            g_res = cv2.resize(spatial_gate_2d.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA).ravel()
            n_src_tok = len(g_res)
            full_g = torch.ones((1, input_images_latents.shape[1], 1), device=device, dtype=input_images_latents.dtype)
            if input_images_latents.shape[1] >= n_src_tok:
                full_g[0, :n_src_tok, 0] = torch.from_numpy(g_res).to(device=device, dtype=input_images_latents.dtype)
            spa_token_gate = full_g

        traj_steps = {0, 2, 4, 6, 10, 15, max(0, len(timesteps) - 1)}
        traj_buf: dict[str, np.ndarray] = {}

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pipe.scheduler.set_begin_index(0)
        for i, t in enumerate(timesteps):
            kv_mode = "extract" if (cache_enabled and i == 0) else ("cached" if cache_enabled else None)
            alpha_i = alphas[i]
            cur_spa = input_images_latents
            if cur_spa is not None:
                if fork_step is not None and i >= fork_step:
                    if spa_token_gate is not None:
                        cur_spa = cur_spa * spa_token_gate * alpha_i
                    else:
                        cur_spa = cur_spa * alpha_i
                elif schedule_knots is not None:
                    cur_spa = cur_spa * alpha_i
            model_in = torch.cat([cur_spa, latents], dim=1) if cur_spa is not None else latents
            ts_vec = t.expand(latents.shape[0]).to(latents.dtype)

            with pipe.transformer.cache_context("cond"):
                noise_pred = pipe.transformer(
                    hidden_states=model_in,
                    timestep=ts_vec / 1000,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_mask,
                    img_shapes=img_shapes,
                    img_mask=img_pad_mask,
                    kv_cache=cond_cache,
                    kv_cache_mode=kv_mode,
                    return_dict=False,
                )[0][:, -latents.size(1) :]

            if do_cfg:
                with pipe.transformer.cache_context("uncond"):
                    neg_pred = pipe.transformer(
                        hidden_states=model_in,
                        timestep=ts_vec / 1000,
                        encoder_hidden_states=neg_embeds,
                        encoder_hidden_states_mask=neg_mask,
                        img_shapes=img_shapes,
                        img_mask=neg_pad_mask,
                        kv_cache=neg_cache,
                        kv_cache_mode=kv_mode,
                        return_dict=False,
                    )[0][:, -latents.size(1) :]
                noise_pred = neg_pred + cfg_scale * (noise_pred - neg_pred)

            if save_trajectory_path is not None and i in traj_steps:
                sigma_i = float(pipe.scheduler.sigmas[i]) if hasattr(pipe.scheduler, "sigmas") else float(t) / 1000.0
                z0_hat = latents - sigma_i * noise_pred
                z0_u = pipe._unpack_latents(z0_hat, height, width, pipe.vae_scale_factor).detach().cpu().to(torch.float16).numpy()[0, :, 0]
                vt_u = pipe._unpack_latents(noise_pred, height, width, pipe.vae_scale_factor).detach().cpu().to(torch.float16).numpy()[0, :, 0]
                traj_buf[f"s{i}_z0"] = z0_u
                traj_buf[f"s{i}_vt"] = vt_u
                traj_buf[f"s{i}_sigma"] = np.array([sigma_i], dtype=np.float32)

            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        if save_trajectory_path is not None and traj_buf:
            tp = Path(save_trajectory_path)
            tp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(tp, **traj_buf)

        latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor).to(pipe.vae.dtype)
        l_mean = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        l_std = torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        latents = latents * l_std + l_mean
        decoded = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
        pil_out = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        return pil_out, {
            "elapsed_sec": round(dt, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "kv_cache": cache_enabled,
            "schedule": alphas if is_dynamic else "full_1.0",
        }


def compute_task_config_hash(t: dict[str, Any]) -> str:
    """Deterministic hash of equivalent Qwen generation config (weights, prompt, inputs, seed, cache mode)."""
    key_obj = {
        "prompt": t.get("prompt", ""),
        "negative_prompt": t.get("negative_prompt", ""),
        "semantic_paths": [str(p) for p in t.get("semantic_paths", [])],
        "spatial_paths": [str(p) for p in t.get("spatial_paths", [])],
        "steps": int(t.get("steps", 20)),
        "cfg_scale": float(t.get("cfg_scale", 4.0)),
        "output_res": int(t.get("output_res", 512)),
        "seed": int(t.get("seed", 42)),
        "schedule_knots": t.get("schedule_knots"),
        "fork_step": t.get("fork_step"),
        "spatial_gate_path": t.get("spatial_gate_path"),
        "bridge_sigma_start": t.get("bridge_sigma_start"),
    }
    raw = json.dumps(key_obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _sem_cache_key(t: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            {"p": t["prompt"], "np": t.get("negative_prompt", ""), "s": t["semantic_paths"], "r": int(t.get("output_res", 512))},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]


def run_qwen_batch(model_dir: str, tasks_jsonl: str, results_jsonl: str) -> None:
    """Two-phase GPU Qwen runner: (1) batch text_encoder on GPU + disk cache, (2) unload text_encoder, keep transformer+vae resident on GPU."""
    from diffusers import QwenImage21Pipeline  # type: ignore
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions  # type: ignore

    tasks_path = Path(tasks_jsonl)
    res_path = Path(results_jsonl)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = res_path.parents[1] / "_qwen_cache"
    prompt_cache_dir = res_path.parents[1] / "_qwen_prompt_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache_dir.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("task_id") and Path(rec["out_path"]).exists():
                    done_ids.add(rec["task_id"])
            except Exception:
                pass

    tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = [t for t in tasks if t["task_id"] not in done_ids]
    if not pending:
        return

    # Identify tasks that actually need GPU generation (not hitting _qwen_cache)
    need_gen: list[dict[str, Any]] = []
    for t in pending:
        cfg_hash = compute_task_config_hash(t)
        out_p = Path(t["out_path"])
        traj_p = t.get("save_trajectory_path") or (
            str(res_path.parent / "trajectories" / f"{t['task_id']}.npz") if "conditioning_release" in str(out_p) else None
        )
        if not ((cache_dir / f"{cfg_hash}.png").exists() and (cache_dir / f"{cfg_hash}.json").exists() and traj_p is None):
            need_gen.append(t)

    pipe = None
    adapter = None
    if need_gen:
        # Phase 1: Batch-encode all missing semantic prompts using text_encoder on GPU
        missing_sem: dict[str, dict[str, Any]] = {}
        for t in need_gen:
            sk = _sem_cache_key(t)
            if not (prompt_cache_dir / f"{sk}.pt").exists() and sk not in missing_sem:
                missing_sem[sk] = t

        pipe = QwenImage21Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        if missing_sem:
            pipe.text_encoder.to("cuda")
            t_enc0 = time.perf_counter()
            with torch.inference_mode():
                for sk, t in missing_sem.items():
                    out_res = int(t.get("output_res", 512))
                    sem_pils = []
                    for sp in t["semantic_paths"]:
                        im = Image.open(sp).convert("RGBA")
                        tw, th, _ = calculate_dimensions(out_res * out_res, im.size[0] / im.size[1])
                        sem_pils.append(pipe.image_processor.resize(im, width=tw, height=th))
                    pe, pm, ipm = pipe.encode_prompt(image=sem_pils, prompt=t["prompt"], device="cuda", num_images_per_prompt=1)
                    neg_p = t.get("negative_prompt", "")
                    if float(t.get("cfg_scale", 4.0)) > 1.0 and bool(neg_p):
                        ne, nm, nipm = pipe.encode_prompt(image=sem_pils, prompt=neg_p, device="cuda", num_images_per_prompt=1)
                    else:
                        ne = nm = nipm = None
                    torch.save(
                        (
                            pe.cpu(),
                            pm.cpu() if pm is not None else None,
                            ipm.cpu() if ipm is not None else None,
                            ne.cpu() if ne is not None else None,
                            nm.cpu() if nm is not None else None,
                            nipm.cpu() if nipm is not None else None,
                        ),
                        prompt_cache_dir / f"{sk}.pt",
                    )
            print(f"[Qwen Phase 1] Encoded {len(missing_sem)} unique prompts on GPU in {time.perf_counter() - t_enc0:.1f}s")

        # Unload text_encoder completely and keep transformer + vae resident on GPU (zero PCIe offload)
        if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            del pipe.text_encoder
            pipe.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        adapter = QwenBranchAdapter(pipe)

    with res_path.open("a", encoding="utf-8") as fout:
        for t in pending:
            cfg_hash = compute_task_config_hash(t)
            cached_png = cache_dir / f"{cfg_hash}.png"
            cached_meta = cache_dir / f"{cfg_hash}.json"
            out_p = Path(t["out_path"])
            out_p.parent.mkdir(parents=True, exist_ok=True)

            traj_p = t.get("save_trajectory_path")
            if traj_p is None and "conditioning_release" in str(out_p):
                traj_p = str(res_path.parent / "trajectories" / f"{t['task_id']}.npz")

            if cached_png.exists() and cached_meta.exists() and traj_p is None:
                shutil.copy2(cached_png, out_p)
                meta = json.loads(cached_meta.read_text(encoding="utf-8"))
                meta["cache_hit"] = True
                rec = {
                    "task_id": t["task_id"],
                    "out_path": str(out_p),
                    **{k: v for k, v in t.items() if k not in {"prompt", "negative_prompt"}},
                    **meta,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                continue

            assert adapter is not None
            sem_key = _sem_cache_key(t)
            if sem_key not in adapter._prompt_cache:
                adapter._prompt_cache[sem_key] = torch.load(prompt_cache_dir / f"{sem_key}.pt", map_location="cpu", weights_only=True)

            sem_pils = [Image.open(p).convert("RGB") for p in t["semantic_paths"]]
            spa_pils = [Image.open(p).convert("RGB") for p in t["spatial_paths"]]
            w, h = sem_pils[0].size
            out_res = int(t.get("output_res", 512))
            scale = out_res / float(max(w, h))
            th = max(32, int(round(h * scale)) // 16 * 16)
            tw = max(32, int(round(w * scale)) // 16 * 16)

            gate_2d = np.load(t["spatial_gate_path"]) if t.get("spatial_gate_path") else None

            pil_out, meta = adapter.generate(
                prompt=t["prompt"],
                negative_prompt=t.get("negative_prompt", ""),
                semantic_images=sem_pils,
                spatial_images=spa_pils,
                height=th,
                width=tw,
                steps=int(t.get("steps", 20)),
                cfg_scale=float(t.get("cfg_scale", 4.0)),
                output_res=out_res,
                seed=int(t.get("seed", 42)),
                schedule_knots=t.get("schedule_knots"),
                save_trajectory_path=traj_p,
                fork_step=t.get("fork_step"),
                spatial_gate_2d=gate_2d,
                semantic_cache_key=sem_key,
                bridge_sigma_start=t.get("bridge_sigma_start"),
            )
            pil_out.save(out_p)
            pil_out.save(cached_png)
            cached_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            rec = {
                "task_id": t["task_id"],
                "out_path": str(out_p),
                "traj_path": traj_p,
                "cache_hit": False,
                **{k: v for k, v in t.items() if k not in {"prompt", "negative_prompt"}},
                **meta,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    run_qwen_batch(args.model_dir, args.tasks, args.results)
