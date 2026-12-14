"""P1.1 HELIOS in-situ A3 intervention, Topological Void Carving (V1/Vsham), and cheap baselines."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.masks.regions import extract_region_masks, resize_keep_aspect


def build_anchor_and_void_masks(
    src_rgb: np.ndarray,
    *,
    style: str,
    seed: int,
    max_edge: int = 512,
) -> dict[str, Any]:
    """Compute anchor_map (ridges/shorelines/fg) and safe V1 void_mask + same-area Vsham mask."""
    img = resize_keep_aspect(src_rgb, max_edge=max_edge)
    h, w = img.shape[:2]
    masks = extract_region_masks(img, max_edge=max_edge)
    y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Anchor map: strong structural edges + lower-third foreground anchors
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_thr = float(np.percentile(grad, 78))
    anchor_raw = (grad >= edge_thr).astype(np.uint8)
    anchor_dil = cv2.dilate(anchor_raw, np.ones((7, 7), np.uint8), iterations=1) > 0
    # Protect bottom 20% foreground anchors
    anchor = anchor_dil.copy()
    anchor[int(0.82 * h) :, :] = anchor[int(0.82 * h) :, :] | masks.solid_f[int(0.82 * h) :, :]

    # Safe void candidates: existing bright/low-tex V or upper/mid low-gradient bands outside anchor
    safe_pool = (~anchor) & masks.core_m
    low_grad = grad <= float(np.percentile(grad, 50))
    v1_cand = safe_pool & (masks.void_v | (low_grad & (y >= float(np.percentile(y, 45)))))

    # Style-dependent void target fraction (blue_green denser, ink_wash more generous)
    target_frac = {"ink_wash": 0.22, "light_crimson": 0.16, "blue_green": 0.10}.get(style, 0.16)
    cur_frac = float(v1_cand.mean())
    if cur_frac > target_frac * 1.35:
        # Keep top-luminance / lowest-gradient subset
        score = y - 2.0 * grad
        score[~v1_cand] = -999.0
        thr = float(np.percentile(score[v1_cand], 100.0 * (1.0 - target_frac / max(cur_frac, 1e-5))))
        v1_hard = v1_cand & (score >= thr)
    else:
        v1_hard = v1_cand

    # Feather V1 soft mask [0, 1]
    v1_soft = cv2.GaussianBlur(v1_hard.astype(np.float32), (0, 0), sigmaX=6.0)
    v1_soft = np.clip(v1_soft * (~anchor).astype(np.float32), 0.0, 1.0)

    # Sham mask: random smooth blobs in safe_pool matched to V1 total mass
    rng = np.random.default_rng(seed)
    target_mass = float(v1_soft.sum())
    noise = rng.normal(0.0, 1.0, size=(h // 8 + 1, w // 8 + 1)).astype(np.float32)
    noise_up = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    noise_up[~safe_pool] = -999.0
    if safe_pool.sum() > 32 and target_mass > 10.0:
        keep_p = float(np.clip(target_mass / max(1.0, float(safe_pool.sum())), 0.02, 0.85))
        thr_s = float(np.percentile(noise_up[safe_pool], 100.0 * (1.0 - keep_p)))
        sham_hard = safe_pool & (noise_up >= thr_s)
        sham_soft = cv2.GaussianBlur(sham_hard.astype(np.float32), (0, 0), sigmaX=6.0)
        sham_soft = np.clip(sham_soft * (~anchor).astype(np.float32), 0.0, 1.0)
        # Rescale to match V1 mass closely
        if sham_soft.sum() > 1e-3:
            sham_soft = np.clip(sham_soft * (target_mass / float(sham_soft.sum())), 0.0, 1.0)
    else:
        sham_soft = np.zeros((h, w), dtype=np.float32)

    # Soft anchor alpha for A3 latent gating [0.15..1.0]
    alpha_anchor = cv2.GaussianBlur(anchor.astype(np.float32), (0, 0), sigmaX=5.0)
    alpha_anchor = np.clip(0.15 + 0.85 * alpha_anchor, 0.15, 1.0)

    return {
        "anchor_bool": anchor,
        "alpha_anchor": alpha_anchor,
        "v1_soft": v1_soft,
        "vsham_soft": sham_soft,
        "anchor_overlap_v1": float((v1_soft[anchor]).mean()) if anchor.any() else 0.0,
        "v1_mass": float(v1_soft.mean()),
        "vsham_mass": float(sham_soft.mean()),
    }


def apply_void_carve_rgb(draft_rgb: np.ndarray, void_soft: np.ndarray, style: str) -> np.ndarray:
    """Blend RGB draft with style-appropriate paper/silk tone using soft void mask."""
    paper_rgb = {
        "ink_wash": np.array([242.0, 240.0, 234.0], dtype=np.float32),
        "light_crimson": np.array([238.0, 229.0, 210.0], dtype=np.float32),
        "blue_green": np.array([236.0, 232.0, 218.0], dtype=np.float32),
    }.get(style, np.array([240.0, 238.0, 232.0], dtype=np.float32))
    m = cv2.resize(void_soft, (draft_rgb.shape[1], draft_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)[:, :, None]
    out = draft_rgb.astype(np.float32) * (1.0 - 0.85 * m) + paper_rgb[None, None, :] * (0.85 * m)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_cheap_freq_draft(src_rgb: np.ndarray, style: str) -> np.ndarray:
    """Non-HELIOS cheap baseline: edge-preserving smoothing + target-style color moment matching."""
    img = resize_keep_aspect(src_rgb, max_edge=512)
    sm = cv2.bilateralFilter(img, d=9, sigmaColor=60, sigmaSpace=60)
    sm = cv2.bilateralFilter(sm, d=9, sigmaColor=60, sigmaSpace=60)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Target style coarse Lab moments (L_mean, L_std, a_mean, b_mean)
    targets = {
        "ink_wash": (165.0, 42.0, 128.0, 131.0),
        "light_crimson": (162.0, 40.0, 132.0, 139.0),
        "blue_green": (158.0, 42.0, 118.0, 134.0),
    }[style]
    l_mu, l_sd, a_mu, b_mu = targets
    l_cur_mu, l_cur_sd = float(lab[:, :, 0].mean()), max(1e-4, float(lab[:, :, 0].std()))
    lab[:, :, 0] = np.clip((lab[:, :, 0] - l_cur_mu) / l_cur_sd * l_sd + l_mu, 0, 255)
    lab[:, :, 1] = np.clip(lab[:, :, 1] * 0.35 + a_mu * 0.65, 0, 255)
    lab[:, :, 2] = np.clip(lab[:, :, 2] * 0.35 + b_mu * 0.65, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


class HeliosDraftGenerator:
    """Wrapper around studio_v3 ShanshuiEngine supporting in-situ A3 gating (G0/G1/G2) and E-only."""

    def __init__(self, studio_dir: Path) -> None:
        if str(studio_dir) not in sys.path:
            sys.path.insert(0, str(studio_dir))
        from studio_pkg.infer import ShanshuiEngine  # type: ignore
        from studio_pkg.models import (  # type: ignore
            build_pcore_startpoint,
            decode_s10,
            gaussian_lowpass_2d,
            integrate_v33_trajectory,
            make_v35_schedule,
            match_cnx_k8_submode,
            project_latent_y16_lcn,
            rgb_to_structure_64,
            stiefel_polar_quotient,
        )
        self.engine = ShanshuiEngine(studio_dir)
        self._build_start = build_pcore_startpoint
        self._decode = decode_s10
        self._lowpass = gaussian_lowpass_2d
        self._integrate = integrate_v33_trajectory
        self._sched = make_v35_schedule
        self._match_k8 = match_cnx_k8_submode
        self._y16 = project_latent_y16_lcn
        self._c64 = rgb_to_structure_64
        self._q32 = stiefel_polar_quotient

    @torch.inference_mode()
    def generate(
        self,
        src_img: Image.Image,
        *,
        style: str,
        mode: str = "ep",
        a3_gate: str = "G0",
        alpha_anchor: np.ndarray | None = None,
        strength: float = 0.85,
        lam: float | None = None,
        seed: int = 42,
    ) -> tuple[Image.Image, dict[str, Any]]:
        eng = self.engine
        style_key = style if style in eng.styles else eng.styles[0]
        tid = eng.styles.index(style_key)
        tid_t = torch.tensor([tid], dtype=torch.long, device=eng.device)
        rgb512 = src_img.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb512, dtype=np.float32) / 255.0
        xb = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(eng.device)

        gen = torch.Generator(device=eng.device).manual_seed(int(seed))
        eps = torch.randn((1, 4, 64, 64), generator=gen, device=eng.device, dtype=torch.float32)
        zb = (eng.a0.encode(xb.half() * 2.0 - 1.0).latent_dist.mean * 0.18215).float()
        y16 = self._y16(zb, eng.w_luma, eng.b_luma)
        p16 = eng.cnx.extract_gray_layout(xb)
        q32 = self._q32(p16, eng.w_stiefel)
        u_st = self._match_k8(p16, tid_t, eng.sh_bank)
        c64 = self._c64(xb).float()

        if mode == "ecore":
            lam_u = round(1.30 * strength, 3) if lam is None else float(lam)
            zo = eng.ecore(zb, c64, q32, tid_t, torch.full((1,), lam_u, device=eng.device), eng.ec_raw_stats, eng.ec_priors, noise=eps)
            alpha_stats = {"min": 1.0, "mean": 1.0, "max": 1.0}
        else:
            sv = round(0.50 + 0.75 * strength, 3)
            kw = self._sched(sv, ws_mul=1.0, wc_mul=1.2, dtau0=-0.05)
            sched_lam = float(kw.pop("draft_lambda", 0.75))
            lam_u = sched_lam if lam is None else float(lam)
            zd = eng.ecore(zb, c64, q32, tid_t, torch.full((1,), lam_u, device=eng.device), eng.ec_raw_stats, eng.ec_priors, noise=eps)
            zs = self._build_start(zd, tid_t, eng.a3_priors, alpha_y=1.0, alpha_c=1.0)

            # In-situ A3 L_high intervention on zs (64x64 latent)
            p_y = eng.a3_priors["P_Y"].to(eng.device)
            zy = torch.einsum("ij,bjhw->bihw", p_y, zs.float())
            l_low = self._lowpass(zy, kernel_size=19, sigma=4.5)
            l_high = zy - l_low
            if a3_gate == "G0":
                alpha_stats = {"min": 1.0, "mean": 1.0, "max": 1.0}
            elif a3_gate == "G1":
                zs = zs - l_high
                alpha_stats = {"min": 0.0, "mean": 0.0, "max": 0.0}
            elif a3_gate == "G2":
                if alpha_anchor is None:
                    raise ValueError("alpha_anchor required for G2")
                a64 = cv2.resize(alpha_anchor.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
                a_t = torch.from_numpy(a64).to(device=eng.device, dtype=torch.float32).view(1, 1, 64, 64)
                zs = zs - (1.0 - a_t) * l_high
                alpha_stats = {"min": float(a64.min()), "mean": float(a64.mean()), "max": float(a64.max())}
            else:
                raise ValueError(f"Unknown a3_gate: {a3_gate}")

            zo = self._integrate(eng.pcore, zs, eps, y16, q32, tid_t, u_st, steps=6, **kw)

        out01 = self._decode(eng.s10, zo)[0]
        out_u8 = (out01.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_u8), {"mode": mode, "a3_gate": a3_gate, "alpha_stats": alpha_stats}


def build_dev_drafts(cfg: ShanshuiPriorConfig) -> dict[str, Any]:
    """Generate all P1.1 dev drafts (E-only, EP G0/G1/G2, V1, Vsham, cheap_freq, cheap_void)."""
    p1_dir = cfg.run_dir
    lock = json.loads((p1_dir / "manifests/P1_PROTOCOL_LOCK.json").read_text(encoding="utf-8"))
    studio_dir = cfg.resolve(cfg.extra.get("studio_dir", "studio_v3"))
    gen = HeliosDraftGenerator(studio_dir)

    drafts_root = p1_dir / "drafts"
    drafts_root.mkdir(parents=True, exist_ok=True)
    manifest_out = drafts_root / "draft_manifest.jsonl"

    records = []
    for s_idx, ph in enumerate(lock["dev_sources"]):
        src_id = ph["work_id"]
        src_pil = Image.open(ph["path"]).convert("RGB")
        src_rgb = np.asarray(src_pil)
        for style in lock["styles"]:
            m_info = build_anchor_and_void_masks(src_rgb, style=style, seed=cfg.seed + s_idx, max_edge=512)
            mask_dir = drafts_root / "masks"
            mask_dir.mkdir(parents=True, exist_ok=True)
            v1_p = mask_dir / f"{src_id}__{style}__v1.png"
            vs_p = mask_dir / f"{src_id}__{style}__vsham.png"
            Image.fromarray((m_info["v1_soft"] * 255).round().astype(np.uint8)).save(v1_p)
            Image.fromarray((m_info["vsham_soft"] * 255).round().astype(np.uint8)).save(vs_p)

            # Generate base drafts
            e_only, _ = gen.generate(src_pil, style=style, mode="ecore", strength=0.75, seed=cfg.seed + s_idx)
            ep_g0, _ = gen.generate(src_pil, style=style, mode="ep", a3_gate="G0", strength=0.85, seed=cfg.seed + s_idx)
            ep_g1, _ = gen.generate(src_pil, style=style, mode="ep", a3_gate="G1", strength=0.85, seed=cfg.seed + s_idx)
            ep_g2, g2_meta = gen.generate(
                src_pil, style=style, mode="ep", a3_gate="G2", alpha_anchor=m_info["alpha_anchor"], strength=0.85, seed=cfg.seed + s_idx
            )
            c_freq_arr = make_cheap_freq_draft(src_rgb, style)
            c_void_arr = apply_void_carve_rgb(c_freq_arr, m_info["v1_soft"], style)
            ep_g0_void = Image.fromarray(apply_void_carve_rgb(np.asarray(ep_g0), m_info["v1_soft"], style))
            ep_g2_void = Image.fromarray(apply_void_carve_rgb(np.asarray(ep_g2), m_info["v1_soft"], style))
            ep_g2_sham = Image.fromarray(apply_void_carve_rgb(np.asarray(ep_g2), m_info["vsham_soft"], style))

            variants = {
                "e_only": e_only,
                "ep_g0": ep_g0,
                "ep_g1": ep_g1,
                "ep_g2": ep_g2,
                "ep_g0_void": ep_g0_void,
                "ep_g2_void": ep_g2_void,
                "ep_g2_sham": ep_g2_sham,
                "cheap_freq": Image.fromarray(c_freq_arr),
                "cheap_void": Image.fromarray(c_void_arr),
            }
            paths = {}
            for vname, im in variants.items():
                vp = drafts_root / vname / f"{src_id}__{style}.png"
                vp.parent.mkdir(parents=True, exist_ok=True)
                im.save(vp)
                paths[vname] = str(vp)

            records.append({
                "source_id": src_id,
                "source_path": ph["path"],
                "style": style,
                "v1_mask": str(v1_p),
                "vsham_mask": str(vs_p),
                "v1_mass": round(m_info["v1_mass"], 4),
                "vsham_mass": round(m_info["vsham_mass"], 4),
                "anchor_overlap_v1": round(m_info["anchor_overlap_v1"], 6),
                "g2_alpha_mean": round(g2_meta["alpha_stats"]["mean"], 4),
                "paths": paths,
            })

    manifest_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    reports_dir = p1_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    md = [
        "# P1.1 Draft Interventions & Void Safety (`DRAFT_INTERVENTIONS.md`)",
        "",
        f"- **Generated Draft Sets**: {len(records)} (12 dev sources × 3 styles × 9 draft variants)",
        f"- **Mean V1 Void Mass**: {np.mean([r['v1_mass'] for r in records]):.4f}",
        f"- **Mean Vsham Mass**: {np.mean([r['vsham_mass'] for r in records]):.4f}",
        f"- **Max Anchor Overlap**: {max(r['anchor_overlap_v1'] for r in records):.6f}",
        f"- **Mean G2 Alpha**: {np.mean([r['g2_alpha_mean'] for r in records]):.4f}",
    ]
    (reports_dir / "DRAFT_INTERVENTIONS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"draft_sets": len(records)}
