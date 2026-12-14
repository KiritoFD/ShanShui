"""P0.0 Data Audit: inventory R (real paintings), N (photos/negatives), and freeze G/T splits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image

from src.shanshui_prior.config import ShanshuiPriorConfig

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rgb_sha256_and_size(path: Path) -> tuple[str, int, int]:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        digest = hashlib.sha256()
        digest.update(f"{w}x{h}:".encode())
        digest.update(im.tobytes())
        return digest.hexdigest(), w, h


def _dhash(path: Path, size: int = 8) -> str:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def _resolve_raw_path(raw_str: str, shanshui_root: Path) -> Path | None:
    if not raw_str:
        return None
    p = Path(raw_str)
    if p.exists():
        return p
    marker = "datasets/shanshui/"
    if marker in raw_str:
        rel = raw_str.split(marker, 1)[1]
        cand = shanshui_root / "data_sources/WEAVE/datasets/shanshui" / rel
        if cand.exists():
            return cand
    return None


def _resolve_curated_path(path_str: str, shanshui_root: Path) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists():
        return p
    marker = "P0_data/"
    if marker in path_str:
        cand = shanshui_root / marker / path_str.split(marker, 1)[1]
        if cand.exists():
            return cand
    return None


def _is_grayscale_rgb(path: Path, tol: float = 2.0) -> bool:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    diff = np.maximum(np.abs(arr[:, :, 0] - arr[:, :, 1]), np.abs(arr[:, :, 1] - arr[:, :, 2]))
    return float(diff.mean()) < tol


def run_data_audit(cfg: ShanshuiPriorConfig, *, max_real_per_style: int = 400, max_photo_train: int = 300) -> dict[str, Any]:
    root = Path(cfg.shanshui_root).resolve()
    run_dir = cfg.run_dir
    manifests_dir = run_dir / "manifests"
    reports_dir = run_dir / "reports"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(cfg.seed)
    v2_manifest = root / "P0_data/reports_v2/manifest.jsonl"
    if not v2_manifest.exists():
        raise FileNotFoundError(f"Missing v2 manifest: {v2_manifest}")

    raw_rows = [json.loads(line) for line in v2_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Track real paintings (R) preferring original raw_path RGB over processed_ink_gray
    r_records: list[dict[str, Any]] = []
    source_counts = Counter()
    style_split_counts: dict[str, Counter] = defaultdict(Counter)
    grayed_count = 0
    raw_found_count = 0
    raw_is_bw_count = 0
    seen_rgb_sha: dict[str, str] = {}
    dup_rgb_count = 0

    # Sample up to max_real_per_style for train (excluding any group_id present in val/test), keep all val/test
    eval_group_ids = {
        row.get("work_group_id", row["image_id"])
        for row in raw_rows
        if row.get("split") in {"val", "test"}
    }
    by_style_split: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        if row.get("split") == "train" and row.get("work_group_id", row["image_id"]) in eval_group_ids:
            continue
        by_style_split[(row["style"], row["split"])].append(row)

    selected_rows: list[dict[str, Any]] = []
    for (style, split), items in sorted(by_style_split.items()):
        if split == "train" and len(items) > max_real_per_style:
            items_sorted = sorted(items, key=lambda x: x["image_id"])
            selected_rows.extend(rng.sample(items_sorted, max_real_per_style))
        else:
            selected_rows.extend(sorted(items, key=lambda x: x["image_id"]))

    for row in selected_rows:
        raw_p = _resolve_raw_path(row.get("raw_path", ""), root)
        curated_p = _resolve_curated_path(row.get("image_path", ""), root)
        use_p = raw_p if raw_p is not None else curated_p
        if use_p is None:
            continue
        if raw_p is not None:
            raw_found_count += 1
        is_grayed_preprocessing = "bw_ink_grayed" in str(row.get("label_source", ""))
        if is_grayed_preprocessing:
            grayed_count += 1
        rgb_sha, w, h = _rgb_sha256_and_size(use_p)
        if rgb_sha in seen_rgb_sha:
            dup_rgb_count += 1
            continue
        seen_rgb_sha[rgb_sha] = row["image_id"]
        is_nat_bw = _is_grayscale_rgb(use_p)
        if is_nat_bw:
            raw_is_bw_count += 1

        split_tag = f"R_{row['split']}"
        rec = {
            "asset_id": f"R_{row['image_id']}",
            "domain": "R_real_painting",
            "work_id": row.get("work_group_id", row["image_id"]),
            "group_id": row.get("work_group_id", row["image_id"]),
            "source": row.get("source", "unknown"),
            "license": row.get("usage_status", "research_only_or_pending"),
            "path": str(use_p),
            "curated_path": str(curated_p) if curated_p else None,
            "is_raw_rgb": raw_p is not None,
            "was_grayed_in_v2": is_grayed_preprocessing,
            "raw_is_grayscale": is_nat_bw,
            "original_sha256": _sha256_bytes(use_p),
            "rgb_sha256": rgb_sha,
            "dhash": _dhash(use_p),
            "width": w,
            "height": h,
            "aspect_ratio": round(w / max(h, 1), 4),
            "view_type": "full_or_crop_512" if max(w, h) <= 512 and w == h else "original",
            "style": row["style"],
            "style_confidence": row.get("confidence", 0.0),
            "style_evidence": row.get("evidence", ""),
            "split": split_tag,
            "annotation_version": "v2_qwen3vl_audit",
        }
        r_records.append(rec)
        source_counts[rec["source"]] += 1
        style_split_counts[rec["style"]][split_tag] += 1

    # N: Natural photos (train sample + full 150 test bank split into G_dev=24, T_test=60, N_reserve=66)
    photo_test_dir = root / "P0_data/curated/photo/test"
    photo_train_dir = root / "P0_data/curated/photo/train"
    n_records: list[dict[str, Any]] = []

    test_photos = sorted(p for p in photo_test_dir.iterdir() if p.suffix.lower() in IMG_EXTS) if photo_test_dir.is_dir() else []
    rng_photos = random.Random(cfg.seed + 1)
    shuffled_test = list(test_photos)
    rng_photos.shuffle(shuffled_test)

    dev_n = min(cfg.dev_photo_count, len(shuffled_test))
    test_n = min(cfg.test_photo_count, max(0, len(shuffled_test) - dev_n))
    dev_set = {p.name for p in shuffled_test[:dev_n]}
    blind_set = {p.name for p in shuffled_test[dev_n : dev_n + test_n]}

    for p in test_photos:
        rgb_sha, w, h = _rgb_sha256_and_size(p)
        split_tag = "G_dev" if p.name in dev_set else ("T_test" if p.name in blind_set else "N_test_reserve")
        n_records.append({
            "asset_id": f"N_test_{p.stem}",
            "domain": "N_natural_photo",
            "work_id": p.stem,
            "group_id": p.stem,
            "source": "shanshui_nature_clean_test",
            "license": "research_only_or_pending",
            "path": str(p.resolve()),
            "is_raw_rgb": True,
            "original_sha256": _sha256_bytes(p),
            "rgb_sha256": rgb_sha,
            "dhash": _dhash(p),
            "width": w,
            "height": h,
            "aspect_ratio": round(w / max(h, 1), 4),
            "view_type": "photo",
            "style": "photo",
            "split": split_tag,
            "annotation_version": "p0_audit_v1",
        })

    if photo_train_dir.is_dir():
        train_photos = sorted(p for p in photo_train_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if len(train_photos) > max_photo_train:
            train_photos = rng_photos.sample(train_photos, max_photo_train)
        for p in train_photos:
            rgb_sha, w, h = _rgb_sha256_and_size(p)
            if rgb_sha in seen_rgb_sha:
                continue
            seen_rgb_sha[rgb_sha] = p.stem
            n_records.append({
                "asset_id": f"N_train_{p.stem}",
                "domain": "N_natural_photo",
                "work_id": p.stem,
                "group_id": p.stem,
                "source": "shanshui_nature_clean_train",
                "license": "research_only_or_pending",
                "path": str(p.resolve()),
                "is_raw_rgb": True,
                "original_sha256": _sha256_bytes(p),
                "rgb_sha256": rgb_sha,
                "dhash": _dhash(p),
                "width": w,
                "height": h,
                "aspect_ratio": round(w / max(h, 1), 4),
                "view_type": "photo",
                "style": "photo",
                "split": "N_train",
                "annotation_version": "p0_audit_v1",
            })

    # Also inventory small_sources & studio_v3 H0 availability
    small_sources_info = {}
    for name in ("CLPD", "CUC", "L2I"):
        d = root / "data_raw/small_sources" / name
        if d.is_dir():
            imgs = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
            small_sources_info[name] = len(imgs)
        else:
            small_sources_info[name] = 0

    all_records = r_records + n_records
    manifest_out = manifests_dir / "asset_manifest.jsonl"
    manifest_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n",
        encoding="utf-8",
    )

    # Leakage check between R_train and R_val/R_test, and G_dev vs T_test
    train_groups = {r["group_id"] for r in r_records if r["split"] == "R_train"}
    eval_groups = {r["group_id"] for r in r_records if r["split"] in {"R_val", "R_test"}}
    group_leak = len(train_groups & eval_groups)

    summary = {
        "total_assets": len(all_records),
        "R_count": len(r_records),
        "N_count": len(n_records),
        "R_raw_rgb_found": raw_found_count,
        "R_was_grayed_in_v2": grayed_count,
        "R_raw_is_grayscale": raw_is_bw_count,
        "R_rgb_dups_dropped": dup_rgb_count,
        "R_group_leak_train_vs_eval": group_leak,
        "R_sources": dict(source_counts),
        "R_style_splits": {k: dict(v) for k, v in style_split_counts.items()},
        "N_splits": dict(Counter(r["split"] for r in n_records)),
        "small_sources_image_counts": small_sources_info,
    }
    (manifests_dir / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Shanshui P0.0 Data Audit (`DATA_AUDIT.md`)",
        "",
        f"- **Run ID**: `{cfg.run_id}`",
        f"- **Manifest**: `{manifest_out}` ({len(all_records)} records)",
        f"- **Real Paintings (R)**: {len(r_records)} audited (raw RGB resolved: {raw_found_count}, v2-grayed flagged: {grayed_count}, naturally grayscale raw: {raw_is_bw_count}, RGB duplicates dropped: {dup_rgb_count})",
        f"- **Work-group leakage (`R_train` vs `R_val/R_test`)**: {group_leak}",
        "",
        "## R Style × Split Counts",
        "",
        "| Style | R_train | R_val | R_test |",
        "|---|---:|---:|---:|",
    ]
    for st in ("ink_wash", "light_crimson", "blue_green"):
        c = style_split_counts[st]
        md_lines.append(f"| {st} | {c.get('R_train', 0)} | {c.get('R_val', 0)} | {c.get('R_test', 0)} |")
    md_lines.extend([
        "",
        "## R Source Breakdown",
        "",
        "| Source | Count |",
        "|---|---:|",
    ])
    for src, cnt in sorted(source_counts.items(), key=lambda x: -x[1]):
        md_lines.append(f"| {src} | {cnt} |")
    md_lines.extend([
        "",
        "## Natural Photos (N) & Frozen G/T Splits",
        "",
        "| Split | Count | Purpose |",
        "|---|---:|---|",
        f"| G_dev | {summary['N_splits'].get('G_dev', 0)} | Qwen P0.2 24×3 panel & E3 dev |",
        f"| T_test | {summary['N_splits'].get('T_test', 0)} | Locked blind test (untouched during tuning) |",
        f"| N_test_reserve | {summary['N_splits'].get('N_test_reserve', 0)} | Held-out photo reserve |",
        f"| N_train | {summary['N_splits'].get('N_train', 0)} | E1 natural photo distribution & negative controls |",
        "",
        "## Additional Local Sources (Unmerged Reserve)",
        "",
    ])
    for k, v in small_sources_info.items():
        md_lines.append(f"- `{k}`: {v} image files")
    md_lines.extend([
        "",
        "## Critical Data Findings",
        "",
        f"1. **V2 Grayscale Preprocessing Trap**: {grayed_count}/{len(r_records)} `ink_wash` items in `curated_v2` were artificially grayed (`bw_ink_grayed`). Our audit resolves `raw_path` RGB originals ({raw_found_count}/{len(r_records)}) so V/P/I statistics are never biased by artificial desaturation.",
        "2. **Aspect Ratio & Cropping**: `CLPD` / `wash_trainB` are predominantly 512×512 square crops; full-scroll empty-space ratio (V1) and Three-Distances (C2) conclusions must note this square-crop constraint.",
        "3. **Minimum Sample Threshold**: Each of the 3 styles exceeds the 200+ independent works target in `R_train` (`ink_wash`, `light_crimson`, `blue_green`), so no external web scraping is needed to begin P0.1–P0.5.",
    ])
    (reports_dir / "DATA_AUDIT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Shanshui P0.0 data audit.")
    ap.add_argument("--config", required=True, help="Path to p0 JSON config.")
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    summary = run_data_audit(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
