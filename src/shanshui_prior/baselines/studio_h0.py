"""Generate H0 (HELIOS Shanshui Studio v3 EP) and S3 (E-Core draft) on G_dev photos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image

from src.shanshui_prior.config import ShanshuiPriorConfig


def run_studio_h0(cfg: ShanshuiPriorConfig, *, studio_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(cfg.shanshui_root).resolve()
    sdir = Path(studio_dir).resolve() if studio_dir else (root / "studio_v3")
    if str(sdir) not in sys.path:
        sys.path.insert(0, str(sdir))

    from studio_pkg.infer import ShanshuiEngine  # type: ignore

    run_dir = cfg.run_dir
    manifest_path = run_dir / "manifests/asset_manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_photos = sorted(
        [r for r in rows if r["domain"] == "N_natural_photo" and r["split"] == "G_dev"],
        key=lambda x: x["asset_id"],
    )

    engine = ShanshuiEngine(sdir)
    h0_dir = run_dir / "predictions/qwen/H0"
    s3_dir = run_dir / "predictions/qwen/S3_draft"
    h0_dir.mkdir(parents=True, exist_ok=True)
    s3_dir.mkdir(parents=True, exist_ok=True)

    h0_count = 0
    s3_count = 0
    log_path = run_dir / "predictions/qwen/h0_tasks.jsonl"
    with log_path.open("w", encoding="utf-8") as lf:
        for idx, ph in enumerate(dev_photos[: cfg.dev_photo_count]):
            src_img = Image.open(ph["path"]).convert("RGB")
            for style in ("ink_wash", "light_crimson", "blue_green"):
                out_h0, meta_h0 = engine.stylize(
                    src_img, style=style, mode="ep", strength=0.85, steps=6, seed=cfg.seed + idx, ink_gray=False
                )
                p_h0 = h0_dir / f"{ph['work_id']}__{style}.png"
                out_h0.save(p_h0)
                h0_count += 1
                lf.write(json.dumps({
                    "task_id": f"H0__{ph['work_id']}__{style}",
                    "arm": "H0",
                    "source_id": ph["work_id"],
                    "source_path": ph["path"],
                    "style": style,
                    "output_path": str(p_h0),
                    "meta": meta_h0,
                    "status": "OK",
                }, ensure_ascii=False) + "\n")

                if idx < cfg.struct_photo_count:
                    out_s3, meta_s3 = engine.stylize(
                        src_img, style=style, mode="ecore", strength=0.75, steps=6, seed=cfg.seed + idx, ink_gray=False
                    )
                    p_s3 = s3_dir / f"{ph['work_id']}__{style}.png"
                    out_s3.save(p_s3)
                    s3_count += 1
    return {"h0_count": h0_count, "s3_count": s3_count}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run studio_v3 H0 and S3 draft generation.")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = ShanshuiPriorConfig.from_json(args.config)
    print(json.dumps(run_studio_h0(cfg), indent=2))


if __name__ == "__main__":
    main()
