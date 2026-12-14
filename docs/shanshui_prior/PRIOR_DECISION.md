# Shanshui Prior Decision & Next-Stage Roadmap (`PRIOR_DECISION.md`)

## Decision Matrix

| Prior Group | Representative Features | Gate Status (G0/G1/G2/G3-VLM) | Decision | Recommended Injection |
|---|---|---|---|---|
| V (Void & Contrast) | `v_boundary_density`, `v_spatial_entropy_4x4`, `v_contrast_log` | G0 PASS, G1 PASS (AUC 0.85/0.84), G2 PASS (-0.87 under void noise) | **KEEP_AS_CONTROL / KEEP_AS_REWARD** | Region-specific void mask & solid-void contrast constraint |
| I (Ink Gradation) | `i_opt_density_iqr`, `i_opt_density_std` | G0 PASS, G1 PASS (AUC 0.85/0.84), G2 PASS (-0.33 under ink compress) | **KEEP_AS_DIAGNOSTIC / KEEP_AS_REWARD** | Optical-density quantile matching per sub-style |
| B (Brushwork & Bone) | `b_dir_anisotropy`, `b_stroke_continuity` (`b_coherence_fine` resolution-sensitive) | G0 mixed (anisotropy/continuity PASS), G1 PASS (AUC 0.71), G2 PASS (-0.69 under blur) | **KEEP_AS_DIAGNOSTIC** | Patch brushwork continuity gate (avoid raw coherence alone) |
| C (Composition & Order) | `c_vertical_layering`, `c_com_offset` | G0 PASS, G1 PASS (AUC 0.74/0.70) | **KEEP_AS_CONTROL** | Macro layout / Three-Distances vertical layering conditioning |
| P (Palette & Sub-style) | `p_ochre_frac`, `p_blue_green_frac`, `p_chroma_mean` | G0 PASS, G1 sub-style conditional | **KEEP_AS_CONTROL** | Sub-style Oklab distribution conditioning (independent of quality) |
| A (Selective Abstraction) | `a1_struct_s`, `a1_highfreq_r`, `a1_selective_release` | Paired source-output metric (validated in unit tests & Qwen arms) | **KEEP_AS_CONTROL** | Edge-preserving / semantic abstraction input (Route B) or LoRA release |

## E4 Fixed-Pool Reranking (G_dev)

- Evaluated Pairs: 451
- Distance-to-R (`sel_cols`) Win Rate: **58.98%**
- Selective Release (`S - R`) Win Rate: **33.26%**

## Limitations & Next Steps

1. **Human Pilot Pending**: E3/E4 pairwise alignment in this P0 run uses **G3-VLM (`Qwen3VL-8B-Instruct` blind AB/BA)**; professional Chinese painting & lay human pilot (120-180 pairs) is required before finalizing training weights.
2. **Square-Crop Bias in R**: CLPD/wash_trainB contain many 512×512 crops; full-scroll empty-space ratios (V1) should be calibrated on uncropped museum scrolls.
