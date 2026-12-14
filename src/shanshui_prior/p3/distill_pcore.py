"""P3_S5: Distill non-rigid P3_Champion repainting pairs back into 250ms HELIOS P-Core v2."""
from __future__ import annotations

import copy
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.shanshui_prior.p1.drafts import HeliosDraftGenerator, build_anchor_and_void_masks


def distill_pcore_from_pairs(
    studio_dir: Path,
    pairs: list[dict[str, Any]],
    out_ckpt_path: Path,
    *,
    epochs: int = 8,
    lr: float = 1.5e-5,
    tau_min: float = 0.25,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Fine-tune a copy of PCoreSLFUNet via Flow Matching on (src_photo, p3_target) pairs."""
    gen = HeliosDraftGenerator(studio_dir)
    eng = gen.engine
    pcore_v2 = copy.deepcopy(eng.pcore).to(eng.device).float()
    pcore_v2.train()

    # Freeze everything except pcore_v2
    opt = torch.optim.AdamW(pcore_v2.parameters(), lr=lr, weight_decay=1e-4)
    rng = torch.Generator(device=eng.device).manual_seed(seed)

    # Pre-encode latent pairs to CPU so training loop is fast
    cached: list[dict[str, Any]] = []
    with torch.inference_mode():
        for p in pairs:
            src_pil = Image.open(p["src_path"]).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
            tgt_pil = Image.open(p["tgt_path"]).convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
            xs = torch.from_numpy(np.asarray(src_pil, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(eng.device)
            xt = torch.from_numpy(np.asarray(tgt_pil, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(eng.device)

            zb = (eng.a0.encode(xs.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float()
            zt = (eng.a0.encode(xt.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float()
            y16 = gen._y16(zb, eng.w_luma, eng.b_luma)
            p16 = eng.cnx.extract_gray_layout(xs)
            q32 = gen._q32(p16, eng.w_stiefel)
            style_key = p["style"] if p["style"] in eng.styles else eng.styles[0]
            tid = torch.tensor([eng.styles.index(style_key)], dtype=torch.long, device=eng.device)
            u_st = gen._match_k8(p16, tid, eng.sh_bank)
            cached.append({
                "zt": zt.cpu(),
                "y16": y16.cpu(),
                "q32": q32.cpu(),
                "tid": tid.cpu(),
                "u_st": u_st.cpu(),
            })

    t0 = time.perf_counter()
    losses = []
    f_false = torch.zeros((1,), dtype=torch.bool, device=eng.device)
    lsc = torch.full((1,), 0.92, dtype=torch.float32, device=eng.device)
    gam = torch.full((1,), 1.0, dtype=torch.float32, device=eng.device)

    for ep in range(epochs):
        ep_loss = 0.0
        perm = torch.randperm(len(cached), generator=torch.Generator().manual_seed(seed + ep)).tolist()
        for idx in perm:
            item = cached[idx]
            zt = item["zt"].to(eng.device)
            y16 = item["y16"].to(eng.device)
            q32 = item["q32"].to(eng.device)
            tid = item["tid"].to(eng.device)
            u_st = item["u_st"].to(eng.device)

            eps = torch.randn(zt.shape, generator=rng, device=eng.device, dtype=torch.float32)
            t = tau_min + (1.0 - tau_min) * torch.rand((1,), generator=rng, device=eng.device, dtype=torch.float32)
            z_t = (1.0 - t.view(1, 1, 1, 1)) * eps + t.view(1, 1, 1, 1) * zt
            v_target = zt - eps

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = pcore_v2(
                    z_t, y16, q32, tid, u_st, t,
                    drop_style=f_false, drop_content=f_false, layout_scale=lsc, gamma=gam,
                ).float()
            loss = F.mse_loss(v_pred, v_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pcore_v2.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        losses.append(round(ep_loss / max(1, len(cached)), 5))

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": pcore_v2.state_dict(), "losses": losses, "n_pairs": len(cached)}, out_ckpt_path)
    dt = time.perf_counter() - t0
    del gen, pcore_v2
    torch.cuda.empty_cache()
    return {"n_pairs": len(cached), "epochs": epochs, "losses": losses, "train_sec": round(dt, 2), "ckpt_path": str(out_ckpt_path)}


@torch.inference_mode()
def infer_helios_v2_batch(
    studio_dir: Path,
    pcore_v2_ckpt: Path,
    tasks: list[dict[str, Any]],
    *,
    seed: int = 20261213,
) -> list[dict[str, Any]]:
    """Run standalone 250ms HELIOS-v2 inference (G2 A3 gating + distilled pcore_v2) on Holdout."""
    gen = HeliosDraftGenerator(studio_dir)
    ckpt = torch.load(pcore_v2_ckpt, map_location="cpu", weights_only=False)
    gen.engine.pcore.load_state_dict(ckpt["state_dict"])
    gen.engine.pcore.eval()

    results = []
    for idx, t in enumerate(tasks):
        src_pil = Image.open(t["src_path"]).convert("RGB")
        m_info = build_anchor_and_void_masks(np.asarray(src_pil), style=t["style"], seed=seed + idx, max_edge=512)
        t0 = time.perf_counter()
        out_pil, _ = gen.generate(
            src_pil,
            style=t["style"],
            mode="ep",
            a3_gate="G2",
            alpha_anchor=m_info["alpha_anchor"],
            strength=0.90,
            seed=int(t.get("seed", seed)),
        )
        dt = time.perf_counter() - t0
        out_p = Path(t["out_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_pil.save(out_p)
        results.append({**t, "elapsed_sec": round(dt, 4)})
    del gen
    torch.cuda.empty_cache()
    return results
