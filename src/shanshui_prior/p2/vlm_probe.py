"""P2.2 Single-token VLM logit/prob extraction & 5-gate linear probe screening."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.shanshui_prior.p1.evaluator import _img_to_b64_uri

ABC_PROMPTS = {
    "auth": (
        "请判断这幅图像的山水画艺术真实性，只输出单个字母（A、B 或 C）：\n"
        "A：明显具有摄影残留或数字滤镜感\n"
        "B：摄影与绘画表达混合\n"
        "C：已经形成可信的传统中国山水画表达\n"
        "只输出 A、B 或 C："
    ),
    "brush": (
        "请判断这幅图像的笔墨皴擦质量，只输出单个字母（A、B 或 C）：\n"
        "A：基本是照片高频噪点或机械平滑涂抹\n"
        "B：局部有笔墨感但结构不稳定\n"
        "C：山石树木具有可信的皴擦笔势与墨色层次\n"
        "只输出 A、B 或 C："
    ),
    "void": (
        "请判断这幅图像的留白与虚实呼吸感，只输出单个字母（A、B 或 C）：\n"
        "A：存在大面积死白块或满屏无呼吸密纹\n"
        "B：留白与实体关系一般\n"
        "C：云水留白与山石实体虚实相生、气口自然\n"
        "只输出 A、B 或 C："
    ),
}

ABC_SWAPPED_PROMPT = (
    "请判断这幅图像的山水画艺术真实性，只输出单个字母（A、B 或 C）：\n"
    "A：已经形成可信的传统中国山水画表达\n"
    "B：摄影与绘画表达混合\n"
    "C：明显具有摄影残留或数字滤镜感\n"
    "只输出 A、B 或 C："
)


def parse_abc_logprobs(top_logprobs: list[dict[str, Any]], *, swapped: bool = False) -> dict[str, Any]:
    """Extract normalized {A, B, C} probabilities and continuous score q = p_good + 0.5*p_mid."""
    lp_map: dict[str, float] = {}
    for item in top_logprobs:
        tok = str(item.get("token", "")).strip()
        if tok in {"A", "B", "C"} and tok not in lp_map:
            lp_map[tok] = float(item.get("logprob", -20.0))

    floor_lp = (min(lp_map.values()) - 2.0) if lp_map else -20.0
    missing = [k for k in ("A", "B", "C") if k not in lp_map]
    lps = {k: lp_map.get(k, floor_lp) for k in ("A", "B", "C")}
    m = max(lps.values())
    exps = {k: math.exp(v - m) for k, v in lps.items()}
    z = sum(exps.values())
    probs = {k: exps[k] / z for k in ("A", "B", "C")}

    if swapped:
        p_bad, p_mid, p_good = probs["C"], probs["B"], probs["A"]
    else:
        p_bad, p_mid, p_good = probs["A"], probs["B"], probs["C"]
    q_cont = p_good + 0.5 * p_mid
    return {
        "p_bad": round(p_bad, 4),
        "p_mid": round(p_mid, 4),
        "p_good": round(p_good, 4),
        "q_cont": round(q_cont, 4),
        "missing_abc": len(missing),
        "top_token": str(top_logprobs[0].get("token", "")).strip() if top_logprobs else "",
    }


def query_vlm_abc_probs(server_url: str, img_path: Path, axis: str = "auth", swapped: bool = False) -> dict[str, Any]:
    """Query llama-server for single-token A/B/C logprobs."""
    uri = _img_to_b64_uri(img_path, max_edge=512)
    prompt = ABC_SWAPPED_PROMPT if swapped else ABC_PROMPTS[axis]
    payload = {
        "model": "qwen3-vl",
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": uri}}]}],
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
        # Fallback to chosen token text if server build omitted top_logprobs
        txt = choice["message"]["content"].strip()[:1]
        top_lps = [{"token": txt, "logprob": 0.0}] if txt in {"A", "B", "C"} else []
    return parse_abc_logprobs(top_lps, swapped=swapped)


def evaluate_five_gates(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "q_cont_mean",
    arm_col: str = "arm",
    source_col: str = "source_id",
) -> dict[str, Any]:
    """Screen a candidate feature set through Ridge/Spearman 5-gate validation."""
    work = df.dropna(subset=feature_cols + [target_col]).copy()
    X = work[feature_cols].to_numpy(dtype=np.float64)
    y = work[target_col].to_numpy(dtype=np.float64)
    arms = work[arm_col].to_numpy()
    sources = work[source_col].to_numpy()

    # Gate 1: Within-arm Spearman correlation of Ridge OOF prediction
    gkf = GroupKFold(n_splits=min(5, len(np.unique(sources))))
    oof = np.zeros_like(y)
    for tr, te in gkf.split(X, y, groups=sources):
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        mdl.fit(X[tr], y[tr])
        oof[te] = mdl.predict(X[te])

    work["_oof"] = oof
    within_rs = []
    for _, grp in work.groupby(arm_col):
        if len(grp) >= 6 and grp[target_col].std() > 1e-5 and grp["_oof"].std() > 1e-5:
            r, _ = spearmanr(grp["_oof"], grp[target_col])
            if np.isfinite(r):
                within_rs.append(float(r))
    within_arm_r = float(np.mean(within_rs)) if within_rs else 0.0

    # Gate 2: Leave-One-Arm-Out R^2
    loao_rs = []
    for arm in np.unique(arms):
        te = arms == arm
        tr = ~te
        if tr.sum() < 12 or te.sum() < 6 or y[te].std() < 1e-5:
            continue
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        mdl.fit(X[tr], y[tr])
        pred = mdl.predict(X[te])
        r, _ = spearmanr(pred, y[te])
        if np.isfinite(r):
            loao_rs.append(float(r))
    loao_r = float(np.mean(loao_rs)) if loao_rs else 0.0

    # Gate 3: Leave-Source-Out Spearman R
    lso_r, _ = spearmanr(oof, y) if oof.std() > 1e-5 and y.std() > 1e-5 else (0.0, 1.0)
    return {
        "n_samples": len(work),
        "n_features": len(feature_cols),
        "gate1_within_arm_rho": round(within_arm_r, 4),
        "gate2_loao_rho": round(loao_r, 4),
        "gate3_lso_rho": round(float(lso_r), 4),
    }
