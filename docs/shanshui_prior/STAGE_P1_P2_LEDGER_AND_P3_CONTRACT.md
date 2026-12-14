# ShanShui Prior Discovery: Stage P1–P2 Ledger & P3 Pre-Registered Contract

> **Role**: Frozen Scientific Claims Ledger, Root-Cause Attribution, and Pre-Registered Contract for P3 (12h Final Closed-Loop Campaign on RTX 4090).

---

## 1. Locked Scientific Claims Ledger (Do Not Re-Run)

| ID | Paper Claim | Verified P1/P2 Quantitative Evidence | Artifact Source | Status |
|---|---|---|---|---|
| **C1** | **Draft-Level Causal Falsification**: HELIOS + A3 high-frequency release (`ep_g2`) performs cross-modal HF replacement rather than low-pass blur; structured void carving outperforms equal-area random carving | `ep_g0` (`Q_art=3.097`) / `ep_g2` (`3.028`) >> `cheap_freq` (`2.542`); `R_inherit` drops `0.9246 -> 0.3092`; `ep_g2_void` (`2.644`) > `ep_g2_sham` (`2.331`); `neg_blur` collapses boundary jump (`0.0093`) | `docs/shanshui_prior/p1_24h/draft_intervention_summary.csv`, `docs/shanshui_prior/p2_12h/p2_1_negative_controls.csv` | **FROZEN** |
| **C2** | **First-Principles Physical Mechanism**: What governs perceived ShanShui repainting quality is **HF Source Separation (4D)** + **Regional Info Density (7D)**, NOT **Real-Painting Manifold Distance (2D)** | `P2_Probe2_HFSep` (4D): Within-arm ρ=`0.8294`, LOAO ρ=`0.8339`, LSO ρ=`0.8171`; `P2_Probe1_Regional` (7D): `0.7501 / 0.7340 / 0.6981`; `P2_Probe3_Manifold` (2D): `0.2065 / 0.3953 / 0.2202` | `docs/shanshui_prior/p2_12h/five_gate_leaderboard.csv` | **FROZEN** |
| **C3** | **Positive Draft-Conditioning Gain**: On both Dev-36 and Holdout-96, HELIOS target-domain drafts outperform raw-photo conditioning (`D00`) and cheap priors (`prior_cheap`) | Dev: `Q_EP_G2` (`3.889`) vs `Q_D00` (`3.694`, **+0.195**); Holdout-96: `H_fixed_g0` (`3.844 [3.785, 3.910]`) > `H_D00` (`3.781`) & `H_prior_cheap` (`3.771`) | `docs/shanshui_prior/p1_24h/FINAL_DECISION.md` | **FROZEN** |

---

## 2. Root-Cause Diagnosis of Open Gaps (Motivation for P3)

1. **Gap A — 20-Step Terminal Attractor Overwrite**:
   - The `+0.95` draft-level `Q_art` advantage shrinks to `+0.063` after 20 full Qwen denoising steps, and `S_rel` converges tightly to `0.772–0.775` across all arms.
   - **Root Cause**: Running Qwen from pure noise ($\sigma=1.0$) for 20 full steps lets Qwen's strong internal attractor overwrite fine void-carving structure and wastes ~40–50% of steps on low-frequency transport already solved by the 0.2s HELIOS draft.
2. **Gap B — Late Fork (`step=4`) & Router v1 Feature Mismatch**:
   - In P2.4, forking at `step=4` (20% of trajectory) showed `F0–F3` convergence (`S_rel=0.764–0.769`) because global composition is already locked by step 4. Spatial decoupling must start at **Step 0 ($\tau_0^*$)**.
   - In P1, `H_prior_helios` (`3.823`) slightly trailed `H_fixed_g0` (`3.844`) because Router v1 used global `q10–q90` bands instead of the P2 11D golden probes and lacked a source-clutter safety floor for clean-sky/water inputs.
3. **Gap C — Single-Image Discrete Ceiling Saturation**:
   - In P2.5, both strong 20-step Qwen arms hit `q_cont_auth = 1.0` on the single-image 3-class A/B/C probe.
   - **Root Cause**: Absolute 3-tier grading saturates once outputs clear the "C" threshold; strong-arm comparison requires **Order-Swapped Pairwise Logit Probing** ($W(A \succ B) = \frac{1}{2}[p_A(A,B) + p_B(B,A)]$) plus continuous 11D physical probe scoring.

---

## 3. Data Hygiene & Evaluation Contract

- **Strict Split Isolation**:
  - `dev_12` (12 sources × 3 styles = 36 tasks): Used ONLY for fitting the 11D Ridge weights, Router v2, trajectory bridging $(N^*, \tau_0^*)$, and Step-0 spatiotemporal policy `ST*`.
  - `holdout_24` (24 sources × 3 styles + 8 second-seed = 96 tasks): Frozen final evaluation ONLY. Zero hyperparameter tuning.
  - `indep_val_12` (12 unseen sources × 3 styles = 36 tasks from `P2_PROTOCOL_LOCK.json`): Cross-split independent validation.
- **Frozen 11D Physical Probe**:
  - StandardScaler + Ridge weights over the 11 features (`P2_Probe2_HFSep` 4D + `P2_Probe1_Regional` 7D) are fit **exclusively** on P1/P2 Dev data (`p2_1_explicit_probes.csv` + `vlm_abc_probes.jsonl`), then frozen to `router_v2_weights.json`.
- **De-Saturated Primary Metrics**:
  - Continuous physical probe score $\hat{q}_{\text{phys}}$ (unbounded, zero ceiling)
  - Order-swapped pairwise VLM logit win-rate $W(A \succ B)$ across `art`, `rel`, `overall`
  - Relation-graph topology fidelity $S_{\text{rel}}$ and HF inheritance $R_{\text{inherit}}$

---

## 4. Cached Artifact Registry (Zero Redundant Baseline GPU Cost)

- P1 Holdout-96 baseline images (`H_D00`, `H_fixed_g0`) in `runs/shanshui_prior/p1_24h_20261213/holdout/qwen/{H_D00,H_fixed_g0}/` are reused directly in P3 Stage 4 (0s GPU cost).
- P1 Dev drafts (`ep_g0`, `ep_g2`, `ep_g2_void`) and `_qwen_prompt_cache/` are reused directly.
- Frozen `studio_v3` checkpoints are NEVER modified; P3 Stage 5 fine-tunes a separate copy at `runs/shanshui_prior/p3_12h_final/distill/pcore_v2.pt`.

---

## 5. Pre-Registered Gating Thresholds

- **Gate 0 (`p3_0_router_v2_offline`)**: Offline counterfactual 11D probe score of `Router v2` > `fixed_g0` and > `Router v1`.
- **Gate 1 (`p3_1_trajectory_bridging`)**: Select $(N^*, \tau_0^*)$ with $N^* \le 12$ steps ($\le 60\%$ runtime of 20-step) and $\hat{q}_{\text{phys}}$ >= 20-step `D00`.
- **Gate 2 (`p3_2_step0_spatiotemporal`)**: Select `ST*` maximizing combined $\hat{q}_{\text{phys}} + S_{\text{rel}}$ and beating inverted negative control `ST4_Inverted_Sham`.
- **Gate 3 (`p3_3_pairwise_and_human`)**: Pairwise logit probe shows position-swap consistency and positive rank correlation with human blind review & 11D physical probe.
- **Gate 4 (`p3_4_holdout_final_lock`)**: `H_P3_Champion` achieves $> 55\%$ pairwise win-rate vs `H_D00_20step` and `H_fixed_g0_20step` at $\le 60\%$ Qwen latency.
- **Gate 5 (`p3_5_pcore_distill_loop`)**: Distilled 250ms `HELIOS-v2` improves `Probe2_HFSep` / `R_inherit` / pairwise win-rate over frozen `H0` (`ep_g0`) on Holdout-96 without calling Qwen.
