# Shanshui P0.3 E1 Distribution & Anti-Shortcut Report

- **Total Feature Rows (`feature_table.parquet`)**: 2520 (R=1470, N=450, anti-shortcut controls=600)
- **GroupKFold (5-fold, group=work_id) Linear Probe ROC-AUC (`R vs N`)**: 0.9854 ± 0.0054
- **Leave-One-Source-Out (`clpd` held out) ROC-AUC**: 0.9817
- **G1-passing individual features (AUC_RN >= 0.65, AUC_RN_gray >= 0.60, AUC_Rstd >= 0.65)**: 15/39

## Top Discriminative Features (Sorted by AUC R vs N)

| Feature | R mean | N mean | AUC(R vs N) | Cliff's δ | AUC(R vs Gray) | AUC(R vs Fog) | AUC(R_std vs N) | G1 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `i_opt_density_iqr` | 0.4121 | 0.8757 | 0.8535 | -0.7069 | 0.8671 | 0.6896 | 0.8594 | PASS |
| `v_boundary_density` | 0.0324 | 0.0145 | 0.8488 | +0.6976 | 0.8442 | 0.8018 | 0.8305 | PASS |
| `i_opt_density_std` | 0.3342 | 0.5847 | 0.8419 | -0.6838 | 0.8546 | 0.6229 | 0.8480 | PASS |
| `i_opt_density_q90_q10` | 0.7964 | 1.4735 | 0.8413 | -0.6826 | 0.8568 | 0.6504 | 0.8485 | PASS |
| `i_opt_density_mean` | 0.3427 | 0.6635 | 0.8387 | -0.6774 | 0.8524 | 0.6622 | 0.8359 | PASS |
| `v_spatial_entropy_4x4` | 0.8189 | 0.6849 | 0.8355 | +0.6711 | 0.8150 | 0.8280 | 0.8140 | PASS |
| `paper_uncertainty` | 0.1015 | 0.2095 | 0.8256 | -0.6512 | 0.8306 | 0.7558 | 0.8367 | PASS |
| `v_cc_count` | 64.6673 | 30.7289 | 0.7403 | +0.4806 | 0.7378 | 0.7096 | 0.7371 | PASS |
| `f_coverage` | 0.7438 | 0.8146 | 0.7381 | -0.4761 | 0.7509 | 0.6265 | 0.7214 | PASS |
| `c_vertical_layering` | 0.1587 | 0.5168 | 0.7369 | -0.4739 | 0.7332 | 0.8855 | 0.7185 | PASS |
| `v_coverage` | 0.2423 | 0.1779 | 0.7189 | +0.4377 | 0.7115 | 0.5863 | 0.7158 | PASS |
| `v_ratio` | 0.2423 | 0.1779 | 0.7189 | +0.4377 | 0.7115 | 0.5863 | 0.7158 | PASS |
| `b_dir_anisotropy` | 0.1674 | 0.1529 | 0.7114 | +0.4229 | 0.7100 | 0.6249 | 0.7307 | PASS |
| `p_blue_green_frac` | 0.1440 | 0.2628 | 0.7111 | -0.4222 | 0.9218 | 0.5841 | 0.5674 | - |
| `c_com_offset` | 0.0960 | 0.1420 | 0.7028 | -0.4056 | 0.6855 | 0.8670 | 0.6906 | PASS |
| `p_ochre_frac` | 0.1622 | 0.0472 | 0.6838 | +0.3675 | 0.9799 | 0.7969 | 0.6859 | PASS |
| `c_ink_com_y` | 0.5584 | 0.6016 | 0.6570 | -0.3141 | 0.6457 | 0.8911 | 0.6186 | - |
| `c_local_symmetry` | 0.2793 | 0.4444 | 0.6506 | -0.3011 | 0.6377 | 0.7821 | 0.6428 | - |
| `c_focus_concentration` | 0.3815 | 0.4716 | 0.6209 | -0.2418 | 0.5984 | 0.6775 | 0.6299 | - |
| `a_micro_noise_v` | 0.0774 | 0.0674 | 0.6156 | +0.2313 | 0.6021 | 0.6797 | 0.6040 | - |
