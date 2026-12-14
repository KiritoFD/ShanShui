# Shanshui Prior Atlas (`PRIOR_ATLAS.md`)

Comprehensive G0 (stability) + E1 (R vs N & anti-shortcut) + E3 (VLM perception correlation) summary across all 39 L0 features.

| Feature | G0 Stable | AUC(R vs N) | Cliff's δ | AUC(R vs Gray) | E3 ρ (VLM) |
|---|:---:|---:|---:|---:|---:|
| `m_coverage` | PASS | 0.5265 | +0.0529 | 0.5096 | -0.5853 |
| `v_coverage` | PASS | 0.7189 | +0.4377 | 0.7115 | +0.7461 |
| `f_coverage` | PASS | 0.7381 | -0.4761 | 0.7509 | -0.7429 |
| `y_paper` | PASS | 0.5367 | +0.0733 | 0.5289 | +0.6432 |
| `paper_uncertainty` | PASS | 0.8256 | -0.6512 | 0.8306 | -0.7200 |
| `mask_valid` | PASS | 0.5000 | +0.0000 | 0.5000 | - |
| `v_ratio` | PASS | 0.7189 | +0.4377 | 0.7115 | +0.7461 |
| `v_largest_cc_ratio` | PASS | 0.5199 | +0.0398 | 0.5084 | - |
| `v_cc_count` | PASS | 0.7403 | +0.4806 | 0.7378 | - |
| `v_boundary_density` | PASS | 0.8488 | +0.6976 | 0.8442 | - |
| `v_spatial_entropy_4x4` | PASS | 0.8355 | +0.6711 | 0.8150 | +0.5896 |
| `v_e_f` | PASS | 0.5283 | -0.0566 | 0.5519 | - |
| `v_e_v` | PASS | 0.5775 | +0.1551 | 0.5651 | -0.6939 |
| `v_contrast_log` | PASS | 0.5797 | -0.1594 | 0.5745 | +0.6727 |
| `b_coherence_fine` | WARN | 0.5071 | +0.0142 | 0.5014 | - |
| `b_coherence_coarse` | WARN | 0.5021 | -0.0041 | 0.5095 | - |
| `b_orient_entropy` | PASS | 0.5559 | +0.1118 | 0.5372 | - |
| `b_xdog_density` | PASS | 0.5872 | -0.1744 | 0.6085 | - |
| `b_stroke_continuity` | PASS | 0.5144 | +0.0288 | 0.5023 | - |
| `b_dir_anisotropy` | PASS | 0.7114 | +0.4229 | 0.7100 | - |
| `i_opt_density_mean` | PASS | 0.8387 | -0.6774 | 0.8524 | -0.5524 |
| `i_opt_density_std` | PASS | 0.8419 | -0.6838 | 0.8546 | - |
| `i_opt_density_iqr` | PASS | 0.8535 | -0.7069 | 0.8671 | -0.4995 |
| `i_opt_density_q90_q10` | PASS | 0.8413 | -0.6826 | 0.8568 | - |
| `i_wash_transition_width` | WARN | 0.5111 | -0.0222 | 0.5052 | -0.6170 |
| `i_dry_wet_ratio` | WARN | 0.5054 | +0.0107 | 0.5029 | +0.6125 |
| `c_ink_com_x` | PASS | 0.5176 | -0.0353 | 0.5272 | - |
| `c_ink_com_y` | PASS | 0.6570 | -0.3141 | 0.6457 | - |
| `c_com_offset` | PASS | 0.7028 | -0.4056 | 0.6855 | - |
| `c_vertical_layering` | PASS | 0.7369 | -0.4739 | 0.7332 | - |
| `c_local_symmetry` | PASS | 0.6506 | -0.3011 | 0.6377 | - |
| `c_focus_concentration` | PASS | 0.6209 | -0.2418 | 0.5984 | +0.5329 |
| `p_chroma_mean` | PASS | 0.5936 | +0.1872 | 0.9980 | - |
| `p_chroma_q90` | PASS | 0.5606 | -0.1212 | 0.9980 | - |
| `p_ochre_frac` | PASS | 0.6838 | +0.3675 | 0.9799 | - |
| `p_blue_green_frac` | PASS | 0.7111 | -0.4222 | 0.9218 | - |
| `p_color_ink_edge_align` | PASS | 0.5480 | -0.0961 | 0.5952 | - |
| `a_highfreq_ratio` | WARN | 0.5370 | +0.0739 | 0.5372 | +0.6468 |
| `a_micro_noise_v` | WARN | 0.6156 | +0.2313 | 0.6021 | - |
