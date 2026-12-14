"""Semantic/physical region masks (M core, V void, F solid, X seal/border)."""
from __future__ import annotations

from .regions import RegionMasks, extract_region_masks

__all__ = ["RegionMasks", "extract_region_masks"]
