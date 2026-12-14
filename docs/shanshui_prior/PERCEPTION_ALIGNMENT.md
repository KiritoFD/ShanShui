# Shanshui P0.4 E3 Perception Alignment Report (`PERCEPTION_ALIGNMENT.md`)

> **Scope Note**: Labels in this round are **G3-VLM pre-screening** (`Qwen3VL-8B-Instruct` blind AB/BA). Professional & lay human pilot validation remains pending and is not claimed here.

- **Total Pairs**: 756 (Decided A/B: 451, Tie rate: 40.34%)
- **M0 (Baseline image/structure stats)**: Pair Acc = 0.8780 [0.8461, 0.9052], AUC = 0.9607
- **M1 (L0 Shanshui Priors)**: Pair Acc = 0.8869 [0.8493, 0.9212], AUC = 0.9591
- **M2 (M0 + M1 Combined)**: Pair Acc = 0.8891 [0.8508, 0.9209], AUC = 0.9629
- **Δ(M2 − M0)**: +0.0111 (95% cluster-bootstrap CI: [-0.011, 0.0342])

## Top Single-Feature Correlations (ΔFeature vs Winner)

| Feature | Spearman ρ | p-value |
|---|---:|---:|
| `v_coverage` | +0.7461 | 0.00000 |
| `v_ratio` | +0.7461 | 0.00000 |
| `f_coverage` | -0.7429 | 0.00000 |
| `paper_uncertainty` | -0.7200 | 0.00000 |
| `v_e_v` | -0.6939 | 0.00000 |
| `v_contrast_log` | +0.6727 | 0.00000 |
| `a_highfreq_ratio` | +0.6468 | 0.00000 |
| `y_paper` | +0.6432 | 0.00000 |
| `i_wash_transition_width` | -0.6170 | 0.00000 |
| `i_dry_wet_ratio` | +0.6125 | 0.00000 |
| `v_spatial_entropy_4x4` | +0.5896 | 0.00000 |
| `m_coverage` | -0.5853 | 0.00000 |
| `i_opt_density_mean` | -0.5524 | 0.00000 |
| `c_focus_concentration` | +0.5329 | 0.00000 |
| `i_opt_density_iqr` | -0.4995 | 0.00000 |
