"""P3_S3: Order-Swapped Pairwise VLM Logit Probe & Bradley-Terry Elo."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np

from src.shanshui_prior.p1.evaluator import _img_to_b64_uri

PAIRWISE_PROMPTS = {
    "art": (
        "图1为生成画A，图2为生成画B。请忽略原照片差异，仅对比哪幅更具有传统中国山水画的笔墨气韵、皴擦层次与虚实留白（拒绝摄影残留与死白块）。\n"
        "只输出单个字母（A 或 B）："
    ),
    "rel": (
        "图1为参考照片，图2为生成画A，图3为生成画B。请忽略画风差异，仅对比哪幅更好地保留了参考照片的主要山体、水系与空间拓扑关系。\n"
        "只输出单个字母（A 或 B）："
    ),
    "overall": (
        "图1为参考照片，图2为生成画A，图3为生成画B。综合考虑传统中国山水画的笔墨意境与景物关系保真度，哪一幅整体更好？\n"
        "只输出单个字母（A 或 B）："
    ),
}


def parse_ab_logprobs(top_logprobs: list[dict[str, Any]]) -> dict[str, float]:
    """Normalize logits over {A, B} with conservative floor for missing token."""
    lp_map: dict[str, float] = {}
    for item in top_logprobs:
        tok = str(item.get("token", "")).strip()
        if tok in {"A", "B"} and tok not in lp_map:
            lp_map[tok] = float(item.get("logprob", -20.0))
    floor_lp = (min(lp_map.values()) - 2.0) if lp_map else -20.0
    la = lp_map.get("A", floor_lp)
    lb = lp_map.get("B", floor_lp)
    m = max(la, lb)
    ea, eb = math.exp(la - m), math.exp(lb - m)
    z = ea + eb
    return {"p_A": round(ea / z, 4), "p_B": round(eb / z, 4), "missing_ab": int(("A" not in lp_map) + ("B" not in lp_map))}


def _query_ab_once(server_url: str, prompt: str, uris: list[str]) -> dict[str, float]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for u in uris:
        content.append({"type": "image_url", "image_url": {"url": u}})
    payload = {
        "model": "qwen3-vl",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
    }
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    lp_info = choice.get("logprobs") or {}
    content_lps = lp_info.get("content") or []
    top_lps = content_lps[0].get("top_logprobs", []) if content_lps else []
    if not top_lps:
        txt = choice["message"]["content"].strip()[:1]
        top_lps = [{"token": txt, "logprob": 0.0}] if txt in {"A", "B"} else []
    return parse_ab_logprobs(top_lps)


def score_pairwise_swapped(
    server_url: str,
    src_path: Path,
    img_a_path: Path,
    img_b_path: Path,
    axes: tuple[str, ...] = ("art", "rel", "overall"),
) -> dict[str, float]:
    """Order-swapped pairwise win-rate W(A > B) = 0.5 * [p_A(A,B) + p_B(B,A)]."""
    ua = _img_to_b64_uri(img_a_path, max_edge=512)
    ub = _img_to_b64_uri(img_b_path, max_edge=512)
    us = _img_to_b64_uri(src_path, max_edge=512)
    out: dict[str, float] = {}
    for ax in axes:
        prompt = PAIRWISE_PROMPTS[ax]
        uris_fwd = [ua, ub] if ax == "art" else [us, ua, ub]
        uris_rev = [ub, ua] if ax == "art" else [us, ub, ua]
        fwd = _query_ab_once(server_url, prompt, uris_fwd)
        rev = _query_ab_once(server_url, prompt, uris_rev)
        win_a = 0.5 * (fwd["p_A"] + rev["p_B"])
        out[f"w_{ax}"] = round(win_a, 4)
        out[f"bias_{ax}"] = round(abs(fwd["p_A"] - rev["p_B"]), 4)
    return out


def compute_bradley_terry_elo(comparisons: list[tuple[str, str, float]], n_iter: int = 200) -> dict[str, float]:
    """Fit Bradley-Terry scores converted to Elo (base=1500) from soft win-rates (arm_a, arm_b, w_a)."""
    arms = sorted({a for a, _, _ in comparisons} | {b for _, b, _ in comparisons})
    if not arms:
        return {}
    s = {a: 1.0 for a in arms}
    for _ in range(n_iter):
        next_s = {}
        for i in arms:
            wins = 0.0
            denom = 0.0
            for a, b, w in comparisons:
                if a == i:
                    wins += w
                    denom += 1.0 / (s[i] + s[b])
                elif b == i:
                    wins += (1.0 - w)
                    denom += 1.0 / (s[a] + s[i])
            next_s[i] = max(1e-4, wins / max(1e-6, denom))
        gmean = math.exp(sum(math.log(v) for v in next_s.values()) / len(next_s))
        s = {k: v / gmean for k, v in next_s.items()}
    return {k: round(1500.0 + 400.0 * math.log10(v), 1) for k, v in s.items()}
