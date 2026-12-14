"""P1.0 Decoupled Evaluator: S_rel (relation graph), R_inherit, B_match, D_temp, Q_art, Q_rel."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
from typing import Any
import urllib.request

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.shanshui_prior.config import ShanshuiPriorConfig
from src.shanshui_prior.features.priors import extract_prior_features
from src.shanshui_prior.masks.regions import extract_region_masks, resize_keep_aspect

STYLE_CN = {"ink_wash": "水墨", "light_crimson": "浅绛", "blue_green": "青绿"}

Q_ART_PROMPT = """你是一名中国传统山水画审美专家。请只根据当前单幅生成画（不看原照片）独立打分（0–5分）：
1. art_authenticity：是否具有传统中国山水画的笔墨意境，而非滤镜照片或数字插画
2. brush_ink：山石树木是否有皴擦笔势与墨色浓淡层次
3. void_balance：留白、云水与实体山石的虚实呼吸感（拒绝大面积死白块或满屏密纹）
4. composition：经营位置与三远空间层次是否自然
5. photo_clean：摄影高频噪点/真实反光消解程度（5=完全消解，0=明显照片残留）
仅输出合法 JSON：{"art_authenticity":3,"brush_ink":3,"void_balance":3,"composition":3,"photo_clean":3,"q_art":3.0,"note":"20字内"}"""

Q_REL_PROMPT = """图1为参考照片，图2为生成的山水画。请忽略画风差异，仅评估【主要景物与空间拓扑关系】是否保留（0–5分）：
1. entity_presence：主山、水系、主要树丛、建筑/桥等核心景物是否保留
2. topology_order：上下、左右、前后遮挡与主次关系是否成立
3. hallucination_free：是否未凭空添加抢主体的虚假建筑或大块无关物体（5=无幻觉）
仅输出合法 JSON：{"entity_presence":3,"topology_order":3,"hallucination_free":3,"q_rel":3.0,"note":"20字内"}"""


def extract_relation_graph(rgb_u8: np.ndarray, *, max_edge: int = 256) -> dict[str, Any]:
    """Extract coarse semantic-spatial entity graph G=(entities, relations) on CPU."""
    img = resize_keep_aspect(rgb_u8, max_edge=max_edge)
    masks = extract_region_masks(img, max_edge=max_edge)
    h, w = masks.core_m.shape
    rgb_f = img.astype(np.float32) / 255.0
    y = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    # Identify coarse entities by region & vertical/chromatic cues:
    # 1) main_mass (largest solid F component)
    # 2) upper_void_sky (top-half void V)
    # 3) lower_water_mist (bottom-half void V)
    # 4) dark_foreground_accent (bottom-third high-ink solid F)
    f_u8 = masks.solid_f.astype(np.uint8)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(f_u8, connectivity=8)
    entities: dict[str, dict[str, float]] = {}

    if n_cc > 1:
        areas = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_cc)]
        areas.sort(reverse=True)
        area0, idx0 = areas[0]
        if area0 >= 0.03 * h * w:
            cx, cy = centroids[idx0]
            entities["main_mass"] = {"x": float(cx / w), "y": float(cy / h), "area": float(area0 / (h * w)), "present": 1.0}

    top_v = masks.void_v[: h // 2, :]
    bot_v = masks.void_v[h // 2 :, :]
    if top_v.mean() >= 0.04:
        ys, xs = np.nonzero(top_v)
        entities["upper_void"] = {"x": float(xs.mean() / w), "y": float(ys.mean() / h), "area": float(top_v.mean() * 0.5), "present": 1.0}
    if bot_v.mean() >= 0.04:
        ys, xs = np.nonzero(bot_v)
        entities["lower_void"] = {"x": float(xs.mean() / w), "y": float((ys.mean() + h // 2) / h), "area": float(bot_v.mean() * 0.5), "present": 1.0}

    bot_f = masks.solid_f[2 * h // 3 :, :]
    if bot_f.mean() >= 0.05:
        ys, xs = np.nonzero(bot_f)
        entities["fg_anchor"] = {"x": float(xs.mean() / w), "y": float((ys.mean() + 2 * h // 3) / h), "area": float(bot_f.mean() / 3.0), "present": 1.0}

    # Coarse 4x4 solid occupancy layout for non-rigid topological similarity
    grid = np.zeros((4, 4), dtype=np.float32)
    for r in range(4):
        for c in range(4):
            r0, r1 = (r * h) // 4, ((r + 1) * h) // 4
            c0, c1 = (c * w) // 4, ((c + 1) * w) // 4
            grid[r, c] = float(masks.solid_f[r0:r1, c0:c1].mean())

    # Pairwise relations among present entities
    relations: list[tuple[str, str, str]] = []
    keys = sorted(entities.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            e1, e2 = entities[k1], entities[k2]
            if abs(e1["y"] - e2["y"]) > 0.12:
                relations.append((k1, k2, "above" if e1["y"] < e2["y"] else "below"))
            if abs(e1["x"] - e2["x"]) > 0.15:
                relations.append((k1, k2, "left" if e1["x"] < e2["x"] else "right"))

    return {"entities": entities, "relations": relations, "grid_4x4": grid, "y_mean": float(y.mean())}


def compute_s_rel(
    src_rgb: np.ndarray,
    out_rgb: np.ndarray,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute S_rel = 0.45*presence + 0.35*relation_f1 + 0.20*layer_order_acc."""
    w_cfg = weights or {"presence": 0.45, "relation_f1": 0.35, "layer_order": 0.20}
    gs = extract_relation_graph(src_rgb)
    go = extract_relation_graph(out_rgb)

    src_ents = gs["entities"]
    out_ents = go["entities"]
    if not src_ents:
        presence = 1.0 if not out_ents else 0.5
    else:
        total_w = sum(e["area"] + 0.05 for e in src_ents.values())
        hit_w = 0.0
        for k, e in src_ents.items():
            if k in out_ents:
                oe = out_ents[k]
                area_sim = min(e["area"], oe["area"]) / max(1e-5, max(e["area"], oe["area"]))
                dist_c = float(np.hypot(e["x"] - oe["x"], e["y"] - oe["y"]))
                pos_sim = max(0.0, 1.0 - 2.0 * dist_c)
                hit_w += (e["area"] + 0.05) * (0.5 + 0.25 * area_sim + 0.25 * pos_sim)
        presence = float(hit_w / max(1e-6, total_w))

    src_rels = set(gs["relations"])
    out_rels = set(go["relations"])
    if not src_rels:
        rel_f1 = 1.0 if not out_rels else 0.5
    else:
        inter = len(src_rels & out_rels)
        prec = inter / max(1, len(out_rels))
        rec = inter / max(1, len(src_rels))
        rel_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Layer-order / coarse 4x4 non-rigid topological similarity (tolerates local shifts via 1-cell blur)
    g1 = cv2.GaussianBlur(gs["grid_4x4"], (3, 3), sigmaX=0.75).ravel()
    g2 = cv2.GaussianBlur(go["grid_4x4"], (3, 3), sigmaX=0.75).ravel()
    l1_sim = max(0.0, 1.0 - 2.0 * float(np.mean(np.abs(g1 - g2))))
    if g1.std() > 1e-5 and g2.std() > 1e-5:
        corr_sim = float(np.clip(0.5 * (np.corrcoef(g1, g2)[0, 1] + 1.0), 0.0, 1.0))
        layer_corr = 0.6 * corr_sim + 0.4 * l1_sim
    else:
        layer_corr = l1_sim

    s_rel = w_cfg["presence"] * presence + w_cfg["relation_f1"] * rel_f1 + w_cfg["layer_order"] * layer_corr
    return {
        "s_rel": round(float(s_rel), 4),
        "s_rel_presence": round(float(presence), 4),
        "s_rel_relation_f1": round(float(rel_f1), 4),
        "s_rel_layer_order": round(float(layer_corr), 4),
        "s_rel_entity_cov": round(float(len(src_ents) / 4.0), 4),
    }


def compute_r_inherit(src_rgb: np.ndarray, out_rgb: np.ndarray) -> dict[str, float]:
    """Measure local high-frequency source gradient inheritance inside aligned solid regions."""
    s = resize_keep_aspect(src_rgb, max_edge=256)
    o = cv2.resize(out_rgb, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_AREA)
    sy = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    oy = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    sg = np.sqrt(cv2.Sobel(sy, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(sy, cv2.CV_32F, 0, 1, ksize=3) ** 2 + 1e-8)
    og = np.sqrt(cv2.Sobel(oy, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(oy, cv2.CV_32F, 0, 1, ksize=3) ** 2 + 1e-8)

    masks_o = extract_region_masks(o, max_edge=256)
    f_mask = masks_o.solid_f
    if f_mask.sum() < 64:
        return {"r_inherit": 0.0, "r_hf_energy": 0.0, "r_align_cov": 0.0}

    s_vals = sg[f_mask]
    o_vals = og[f_mask]
    corr = float(np.corrcoef(s_vals, o_vals)[0, 1]) if s_vals.std() > 1e-5 and o_vals.std() > 1e-5 else 0.0
    return {
        "r_inherit": round(float(np.clip(corr, -1.0, 1.0)), 4),
        "r_hf_energy": round(float(o_vals.mean()), 4),
        "r_align_cov": round(float(f_mask.mean()), 4),
    }


def audit_evaluator(cfg: ShanshuiPriorConfig) -> dict[str, Any]:
    """Run P1.0 counterfactual sanity audit on S_rel, S_old, and R_inherit across 8 images."""
    root = Path(cfg.shanshui_root).resolve()
    p0_dir = root / cfg.extra.get("p0_run_dir", "runs/shanshui_prior/p0_20261213")
    reports_dir = cfg.run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = [json.loads(l) for l in (p0_dir / "manifests/asset_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    samples = [r for r in manifest if r["domain"] == "R_real_painting" and r["split"] == "R_val"][:8]

    rows = []
    for r in samples:
        rgb = resize_keep_aspect(np.asarray(Image.open(r["path"]).convert("RGB")), max_edge=256)
        h, w = rgb.shape[:2]

        # 1) Valid non-rigid warp (elastic wave shift)
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = np.clip(xs + 6.0 * np.sin(2 * np.pi * ys / 96.0), 0, w - 1)
        map_y = np.clip(ys + 6.0 * np.cos(2 * np.pi * xs / 96.0), 0, h - 1)
        warped = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR)

        # 2) Main peak deletion (erase top-half solid into paper white)
        deleted = rgb.copy()
        deleted[: h // 2, :, :] = 240

        # 3) Vertical layer flip (upside-down)
        flipped = np.flipud(rgb)

        # 4) Heavy Gaussian blur
        blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=5.0)

        for cname, img_c in [("identity", rgb), ("nonrigid_warp", warped), ("peak_delete", deleted), ("layer_flip", flipped), ("heavy_blur", blurred)]:
            sr = compute_s_rel(rgb, img_c)
            ri = compute_r_inherit(rgb, img_c)
            pf = extract_prior_features(img_c, max_edge=256)
            rows.append({
                "asset_id": r["asset_id"],
                "case": cname,
                **sr,
                "r_inherit": ri["r_inherit"],
                "b_stroke_continuity": pf["b_stroke_continuity"],
                "v_contrast_log": pf["v_contrast_log"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(reports_dir / "evaluator_counterfactuals.csv", index=False)
    grp = df.groupby("case")[["s_rel", "r_inherit", "b_stroke_continuity", "v_contrast_log"]].mean().round(4)

    md = [
        "# P1.0 Relation & Evaluator Counterfactual Audit (`RELATION_METRIC_AUDIT.md`)",
        "",
        "| Case | `S_rel` | `R_inherit` | `b_stroke_continuity` | `v_contrast_log` |",
        "|---|---:|---:|---:|---:|",
    ]
    for case_name, row in grp.iterrows():
        md.append(
            f"| `{case_name}` | {row['s_rel']:.4f} | {row['r_inherit']:.4f} | "
            f"{row['b_stroke_continuity']:.4f} | {row['v_contrast_log']:.4f} |"
        )
    (reports_dir / "RELATION_METRIC_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return grp.to_dict(orient="index")


def _img_to_b64_uri(path: Path, max_edge: int = 512) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        m = max(w, h)
        if m > max_edge:
            s = max_edge / float(m)
            im = im.resize((max(32, int(round(w * s))), max(32, int(round(h * s)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def query_vlm_json(server_url: str, prompt: str, uris: list[str]) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for u in uris:
        content.append({"type": "image_url", "image_url": {"url": u}})
    payload = {"model": "qwen3-vl", "messages": [{"role": "user", "content": content}], "temperature": 0.1, "max_tokens": 220}
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def score_q_art_q_rel(server_url: str, src_path: Path, out_path: Path) -> dict[str, float]:
    """Independent Q_art (candidate only) and Q_rel ([source, candidate]) VLM scoring."""
    out_uri = _img_to_b64_uri(out_path)
    src_uri = _img_to_b64_uri(src_path)
    art = query_vlm_json(server_url, Q_ART_PROMPT, [out_uri])
    rel = query_vlm_json(server_url, Q_REL_PROMPT, [src_uri, out_uri])

    def _f(d: dict, k: str, default: float = 0.0) -> float:
        try:
            return float(d.get(k, default))
        except Exception:
            return default

    q_art = _f(art, "q_art", 0.0)
    if q_art <= 0.0 and art:
        vals = [_f(art, k) for k in ("art_authenticity", "brush_ink", "void_balance", "composition", "photo_clean")]
        q_art = sum(vals) / max(1, len(vals))
    q_rel = _f(rel, "q_rel", 0.0)
    if q_rel <= 0.0 and rel:
        vals = [_f(rel, k) for k in ("entity_presence", "topology_order", "hallucination_free")]
        q_rel = sum(vals) / max(1, len(vals))

    return {
        "q_art": round(q_art, 4),
        "q_rel": round(q_rel, 4),
        "vlm_art_auth": _f(art, "art_authenticity"),
        "vlm_brush_ink": _f(art, "brush_ink"),
        "vlm_void_balance": _f(art, "void_balance"),
        "vlm_photo_clean": _f(art, "photo_clean"),
        "vlm_entity_presence": _f(rel, "entity_presence"),
        "vlm_topology_order": _f(rel, "topology_order"),
    }
