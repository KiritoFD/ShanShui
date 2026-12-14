# Shanshui P0.1 G0 Measurability & Stability Report

- **Sampled Real Paintings**: 60
- **Valid Mask Rate**: 100.00%
- **Mean Coverage**: M=0.998, V=0.240, F=0.744
- **G0 Stable Features (JPEG-80 nMAE < 0.35 & Resize-0.75 nMAE < 0.45)**: 33/39

| Feature | Mean | Std | JPEG-80 nMAE | Resize-0.75 nMAE | G0 Stable |
|---|---:|---:|---:|---:|:---:|
| `m_coverage` | 0.9976 | 0.0086 | 0.0865 | 0.2145 | PASS |
| `v_coverage` | 0.2397 | 0.0747 | 0.0577 | 0.1435 | PASS |
| `f_coverage` | 0.7444 | 0.0790 | 0.0591 | 0.1382 | PASS |
| `y_paper` | 0.7185 | 0.1953 | 0.0019 | 0.0095 | PASS |
| `paper_uncertainty` | 0.1032 | 0.0656 | 0.0113 | 0.0435 | PASS |
| `mask_valid` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | PASS |
| `v_ratio` | 0.2397 | 0.0747 | 0.0577 | 0.1435 | PASS |
| `v_largest_cc_ratio` | 0.1451 | 0.0980 | 0.0672 | 0.1194 | PASS |
| `v_cc_count` | 65.0667 | 53.0733 | 0.0716 | 0.1564 | PASS |
| `v_boundary_density` | 0.0310 | 0.0142 | 0.0464 | 0.1307 | PASS |
| `v_spatial_entropy_4x4` | 0.8109 | 0.0772 | 0.0308 | 0.0864 | PASS |
| `v_e_f` | 0.2149 | 0.1139 | 0.0394 | 0.3440 | PASS |
| `v_e_v` | 0.0614 | 0.0332 | 0.0874 | 0.4129 | PASS |
| `v_contrast_log` | 1.2857 | 0.8246 | 0.0563 | 0.0933 | PASS |
| `b_coherence_fine` | 0.5266 | 0.0618 | 0.1552 | 0.7994 | WARN |
| `b_coherence_coarse` | 0.4248 | 0.0693 | 0.1241 | 0.5422 | WARN |
| `b_orient_entropy` | 0.9922 | 0.0090 | 0.0639 | 0.1623 | PASS |
| `b_xdog_density` | 0.1545 | 0.0813 | 0.0078 | 0.1829 | PASS |
| `b_stroke_continuity` | 0.8354 | 0.1123 | 0.0347 | 0.1718 | PASS |
| `b_dir_anisotropy` | 0.1699 | 0.0162 | 0.0138 | 0.4482 | PASS |
| `i_opt_density_mean` | 0.3373 | 0.1896 | 0.0071 | 0.0487 | PASS |
| `i_opt_density_std` | 0.3212 | 0.1673 | 0.0117 | 0.1254 | PASS |
| `i_opt_density_iqr` | 0.4124 | 0.2361 | 0.0074 | 0.0482 | PASS |
| `i_opt_density_q90_q10` | 0.7663 | 0.4194 | 0.0049 | 0.0833 | PASS |
| `i_wash_transition_width` | 0.2799 | 0.0805 | 0.1054 | 1.4213 | WARN |
| `i_dry_wet_ratio` | 0.7801 | 0.1315 | 0.0780 | 1.2982 | WARN |
| `c_ink_com_x` | 0.5064 | 0.0599 | 0.0072 | 0.0167 | PASS |
| `c_ink_com_y` | 0.5665 | 0.0752 | 0.0091 | 0.0214 | PASS |
| `c_com_offset` | 0.1012 | 0.0581 | 0.0117 | 0.0280 | PASS |
| `c_vertical_layering` | 0.1743 | 0.2209 | 0.0056 | 0.0275 | PASS |
| `c_local_symmetry` | 0.3115 | 0.3025 | 0.0008 | 0.0011 | PASS |
| `c_focus_concentration` | 0.3728 | 0.1590 | 0.0383 | 0.1135 | PASS |
| `p_chroma_mean` | 0.0465 | 0.0212 | 0.0059 | 0.0042 | PASS |
| `p_chroma_q90` | 0.0717 | 0.0266 | 0.0143 | 0.0082 | PASS |
| `p_ochre_frac` | 0.1761 | 0.2171 | 0.0114 | 0.0153 | PASS |
| `p_blue_green_frac` | 0.2875 | 0.2170 | 0.0145 | 0.0114 | PASS |
| `p_color_ink_edge_align` | -0.0043 | 0.0175 | 0.0114 | 0.0350 | PASS |
| `a_highfreq_ratio` | 5.3750 | 1.3965 | 0.1678 | 1.1864 | WARN |
| `a_micro_noise_v` | 0.0748 | 0.0507 | 0.1128 | 0.5419 | WARN |
