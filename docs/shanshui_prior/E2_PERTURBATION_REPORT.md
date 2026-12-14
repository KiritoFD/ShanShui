# Shanshui P0.3 E2 Counterfactual Perturbation Report

- **Evaluated Images**: 69 (45 real paintings + 24 dev photos)
- **Total Perturbation Runs**: 1449 (7 perturbations × 3 strengths)

## Mean ΔFeature at Strength = 1.00

| Perturbation | Δv_contrast_log | Δb_coh_fine | Δb_stroke_cont | Δi_std | Δp_chroma | Δa_micro_noise_v |
|---|---:|---:|---:|---:|---:|---:|
| `void_texture_inject` | -0.8673 | -0.0459 | -0.0618 | -0.0493 | +0.0060 | +0.1680 |
| `void_rearrange` | +0.0037 | +0.0337 | +0.0497 | +0.0011 | -0.0001 | +0.0119 |
| `solid_stroke_blur` | -0.4806 | +0.2564 | -0.6886 | -0.1358 | -0.0010 | -0.0670 |
| `solid_orient_scramble` | +0.1015 | -0.0188 | +0.0244 | +0.0018 | -0.0000 | +0.0070 |
| `ink_compress` | -0.1562 | -0.0053 | -0.4555 | -0.3296 | -0.0086 | -0.0565 |
| `nuisance_jpeg` | +0.0959 | +0.0019 | -0.0104 | +0.0021 | -0.0000 | -0.0084 |
| `nuisance_tint` | +0.0126 | +0.0003 | +0.0004 | +0.0016 | +0.0068 | -0.0004 |
