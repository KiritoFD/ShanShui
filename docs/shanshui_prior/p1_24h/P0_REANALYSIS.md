# P0 De-Confounded Re-Analysis (`P0_REANALYSIS.md`)

- **Merged Items**: 252 (12 sources × 3 styles × 7 arms; 1 seed per task — within-arm multi-seed data absent in P0)
- **Decided Pairs**: 451 across 12 source clusters

## Within-Source-Style & Within-Arm Correlations (Controlling Cross-Arm Confounding)

| Subset | Feature | Raw ρ | Within-(Source,Style) ρ | Within-Arm ρ | p (Within-Arm) |
|---|---|---:|---:|---:|---:|
| `all_7_arms` | `v_ratio` | +0.5504 | +0.6602 | +0.2488 | 0.00007 |
| `all_7_arms` | `v_contrast_log` | +0.6509 | +0.6718 | +0.4738 | 0.00000 |
| `all_7_arms` | `v_spatial_entropy_4x4` | +0.4196 | +0.5119 | +0.2422 | 0.00010 |
| `all_7_arms` | `i_opt_density_iqr` | -0.1971 | -0.3844 | +0.1539 | 0.01446 |
| `all_7_arms` | `b_stroke_continuity` | +0.3494 | +0.0370 | +0.4337 | 0.00000 |
| `all_7_arms` | `b_dir_anisotropy` | -0.3337 | -0.2025 | -0.4546 | 0.00000 |
| `all_7_arms` | `a1_struct_s` | -0.6172 | -0.7019 | -0.2834 | 0.00000 |
| `all_7_arms` | `a1_highfreq_r` | -0.5737 | -0.6971 | -0.2863 | 0.00000 |
| `qwen_Q0_Q3` | `v_ratio` | +0.1690 | +0.1413 | +0.1456 | 0.08164 |
| `qwen_Q0_Q3` | `v_contrast_log` | +0.5546 | +0.2469 | +0.5498 | 0.00000 |
| `qwen_Q0_Q3` | `v_spatial_entropy_4x4` | +0.2943 | +0.1203 | +0.2709 | 0.00102 |
| `qwen_Q0_Q3` | `i_opt_density_iqr` | +0.5056 | +0.2011 | +0.4380 | 0.00000 |
| `qwen_Q0_Q3` | `b_stroke_continuity` | +0.6361 | +0.0883 | +0.5700 | 0.00000 |
| `qwen_Q0_Q3` | `b_dir_anisotropy` | -0.6627 | -0.0805 | -0.6479 | 0.00000 |
| `qwen_Q0_Q3` | `a1_struct_s` | -0.1043 | -0.1758 | -0.0355 | 0.67247 |
| `qwen_Q0_Q3` | `a1_highfreq_r` | -0.0381 | -0.0722 | +0.0006 | 0.99385 |

## Leave-One-Arm-Out Pairwise Accuracy (M1 Priors)

| Held-Out Arm | N Pairs | Pair Acc | ROC-AUC |
|---|---:|---:|---:|
| `H0` | 129 | 0.9535 | 1.0000 |
| `Q0` | 139 | 0.8705 | 0.9619 |
| `Q1` | 141 | 0.8511 | 0.9213 |
| `Q1_S1` | 117 | 0.9231 | 0.9769 |
| `Q1_S2` | 123 | 1.0000 | 1.0000 |
| `Q2` | 132 | 0.8258 | 0.9172 |
| `Q3` | 121 | 0.8678 | 0.9439 |
