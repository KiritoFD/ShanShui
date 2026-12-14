# Shanshui Perceptual Prior Discovery & Validation (P0)

Independent P0 research stage prior to Foundation Model Adaptation (`SHANSHUI_PRIOR_DISCOVERY_AND_VALIDATION.md`), executed on `4090` under `/root/Workspace/ShanShui/runs/shanshui_prior/p0_20261213/`.

## Completed Artifacts

- `DATA_AUDIT.md` & `audit_summary.json` (P0.0): Audited 1,470 real paintings (`R`) + 450 natural photos (`N`), resolved raw RGB originals (avoiding 396 artificially grayed `curated_v2` ink-wash files), eliminated 51 work-group leaks between `R_train` and `R_val/R_test`, and froze `G_dev=24` / `T_test=60`.
- `G0_MEASURABILITY.md` & `g0_stability.csv` (P0.1): Verified 100% mask validity (`M=0.998`, `V=0.240`, `F=0.744`) and JPEG-80 / Resize-0.75 stability (`33/39` features pass G0; 6 high-frequency/transition features flagged as resolution-sensitive).
- `E1_DISTRIBUTION_REPORT.md` & `e1_metrics.csv` (P0.3 E1): Computed 2,520 feature rows (`R`, `N`, `N_grayscale`, `N_fog_sim`, `R_std_jpg80`, `R_tint_shift`). GroupKFold 5-fold CV `R vs N` ROC-AUC = `0.9854 ± 0.0054`; Leave-One-Source-Out (`clpd` held out) AUC = `0.9817`; `15/39` individual features pass all G1 anti-shortcut gates.
- `E2_PERTURBATION_REPORT.md` & `e2_summary.csv` (P0.3 E2): Executed 1,449 controlled counterfactual perturbations across 69 images (7 perturbations × 3 strengths). Confirmed specificity (`void_texture_inject` drops `v_contrast_log` by `-0.8673`, `solid_stroke_blur` drops `b_stroke_continuity` by `-0.6886`, nuisance JPEG/tint drift `<= 0.01`).

## Running / Queued on `4090`

- **P0.2 Qwen-Image-2.1 (`panel24` + `struct12`)**: 6-image smoke completed (`mean 37.95s/img`, `peak VRAM 17.54 GB`). Fixed aspect-ratio drift and `artron.net` watermark leakage caught in smoke inspection (`CLPD` museum refs + explicit `height/width`). Full `24×3×4` + `12×3×2` generation is running in background on `4090`.
- **P0.2 `H0` (`studio_v3`) + P0.4 `G3-VLM` + E3/E4 + `PRIOR_ATLAS.md` / `PRIOR_DECISION.md`**: Modules implemented in `src/shanshui_prior/{baselines/studio_h0.py,judge/,reports/}` and synced to `4090`, ready to execute as soon as `panel24` completes.

## Reproducible Entrypoints

```bash
PYTHONPATH=. python -m src.shanshui_prior.data.audit --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.features.g0_check --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.features.e1_extract --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.perturb.counterfactuals --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.baselines.qwen_runner --config configs/shanshui_prior/p0_20261213.json --mode panel24
PYTHONPATH=. python -m src.shanshui_prior.baselines.studio_h0 --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.judge.vlm_prescreen --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.judge.align_e3 --config configs/shanshui_prior/p0_20261213.json
PYTHONPATH=. python -m src.shanshui_prior.reports.atlas_and_decision --config configs/shanshui_prior/p0_20261213.json
```
