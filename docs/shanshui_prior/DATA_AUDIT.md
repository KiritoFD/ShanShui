# Shanshui P0.0 Data Audit (`DATA_AUDIT.md`)

- **Run ID**: `p0_20261213`
- **Manifest**: `/root/Workspace/ShanShui/runs/shanshui_prior/p0_20261213/manifests/asset_manifest.jsonl` (1920 records)
- **Real Paintings (R)**: 1470 audited (raw RGB resolved: 1470, v2-grayed flagged: 396, naturally grayscale raw: 8, RGB duplicates dropped: 0)
- **Work-group leakage (`R_train` vs `R_val/R_test`)**: 0

## R Style × Split Counts

| Style | R_train | R_val | R_test |
|---|---:|---:|---:|
| ink_wash | 400 | 40 | 50 |
| light_crimson | 400 | 40 | 50 |
| blue_green | 400 | 40 | 50 |

## R Source Breakdown

| Source | Count |
|---|---:|
| clap | 1006 |
| clpd | 390 |
| wash_trainB | 67 |
| art_style | 7 |

## Natural Photos (N) & Frozen G/T Splits

| Split | Count | Purpose |
|---|---:|---|
| G_dev | 24 | Qwen P0.2 24×3 panel & E3 dev |
| T_test | 60 | Locked blind test (untouched during tuning) |
| N_test_reserve | 66 | Held-out photo reserve |
| N_train | 300 | E1 natural photo distribution & negative controls |

## Additional Local Sources (Unmerged Reserve)

- `CLPD`: 2202 image files
- `CUC`: 497 image files
- `L2I`: 2560 image files

## Critical Data Findings

1. **V2 Grayscale Preprocessing Trap**: 396/1470 `ink_wash` items in `curated_v2` were artificially grayed (`bw_ink_grayed`). Our audit resolves `raw_path` RGB originals (1470/1470) so V/P/I statistics are never biased by artificial desaturation.
2. **Aspect Ratio & Cropping**: `CLPD` / `wash_trainB` are predominantly 512×512 square crops; full-scroll empty-space ratio (V1) and Three-Distances (C2) conclusions must note this square-crop constraint.
3. **Minimum Sample Threshold**: Each of the 3 styles exceeds the 200+ independent works target in `R_train` (`ink_wash`, `light_crimson`, `blue_green`), so no external web scraping is needed to begin P0.1–P0.5.
