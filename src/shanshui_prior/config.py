"""Unified configuration loader for Shanshui P0 prior discovery."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class ShanshuiPriorConfig:
    run_id: str = "p0_20261213"
    shanshui_root: str = "."
    output_root: str = "runs/shanshui_prior/p0_20261213"
    qwen_model_dir: str = "../models/Qwen-Image-2.1"
    qwen_python: str = "python"
    vlm_model_gguf: str = "P0_data/meta/vlm_weights/Qwen3VL-8B-Instruct-Q4_K_M.gguf"
    vlm_mmproj_gguf: str = "P0_data/meta/vlm_weights/mmproj-Qwen3VL-8B-Instruct-F16.gguf"
    llama_server_bin: str = "../llama.cpp/build/bin/llama-server"
    seed: int = 20261213
    analysis_max_edge: int = 512
    dev_photo_count: int = 24
    struct_photo_count: int = 12
    test_photo_count: int = 60
    qwen_steps: int = 20
    qwen_cfg_scale: float = 4.0
    qwen_output_resolution: int = 512
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "ShanshuiPriorConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in cls.__dataclass_fields__.values() if f.name != "extra"}
        kwargs = {k: v for k, v in raw.items() if k in known}
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(**kwargs, extra=extra)

    def resolve(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (Path(self.shanshui_root) / p).resolve()

    @property
    def run_dir(self) -> Path:
        return self.resolve(self.output_root)
