# Step-Level Predictors

This folder holds the code behind the router lens and Section 5 of the paper: the signal families, the linear predictor (ridge regression over all signal families, `stack_all`), the streaming MLP and the streaming Transformer, the searched Transformer, the distilled students, and the reports that turn their predictions into the published captured shares.

A predictor (a "head") reads everything available at decode step t and outputs, for every MoE layer and expert, the probability that the expert is selected at step t+N. Every head is trained with binary cross-entropy on actual routes and scored on the held-out forks of the ceiling measurement. Each TEST fork state has 8 sampled branches.

## Captured Share

Let q8 be the per-expert branch frequency at a fork state and W the trace of the within-state branch variance. Then:

- B = trace Var(q8) - W/8 (between-state signal)
- D = mean ||p - q8||^2 - W/8 (noise-corrected error of prediction p)
- rho_matched = B / (B + W) (the ceiling on the same states)
- kappa = (B - D) / (B + W) (column `kappa`)
- captured share = kappa / rho_matched = (B - D) / B (column `kappa_over_rho_matched`)

The κ quoted in the paper is the captured share, so it is the `kappa_over_rho_matched` column. The `kappa` column is the R² that Figure 6 draws in coral. Confidence intervals come from 2,000 shared outer draws of TEST prompts, with fork points resampled inside each drawn prompt. Every candidate, model and horizon shares the same draws, so paired differences are exact. Macro rows are the equal-weight mean over the five chat models (Qwen3-30B-A3B Instruct and Thinking, Moonlight-16B-A3B-Instruct, Instella-MoE-16B-A3B SFT and Think).

## Data Layout

All scripts read and write under one data root (`--root`, default `data` relative to the working directory). The layout is:

| Path | Content | Produced By |
|---|---|---|
| `clean/split.json` | prompt-level TRAIN/TEST assignment (`assignments`) | Not shipped. Any split that keeps whole prompts on one side works. |
| `gen/<model>/*.jsonl`, `clean/<model>/sequences.parquet` | sampled training decoding paths and the subset kept for training | Not shipped. The training-path sampler of the original run is not part of this release. |
| `tf/<model>/` | teacher-forced routing capture of those paths | Not shipped. |
| `inputs/inputs.jsonl` | raw prompt texts | `collect/build_prompts.py pool` |
| `fork/<checkpoint>/` | fork captures with 8 branches per fork point | `collect/fork_capture.py` |
| `fork/analysis10/<model>.npz` | per-fork branch statistics of the ceiling run | Not shipped. `measure_ceiling.py` computes the same statistics into its own `stats.npz`. |
| `step/...` | everything in this folder | the scripts below |

The ceiling table `rho.csv` of `measure_ceiling.py` (columns `model, N, layer, cohort, rho`, with short model names) is passed to every report with `--rho`. Model weights are passed with `--checkpoint` (a Hugging Face id or a local folder).

## Pipeline

GPU marks the steps that run the frozen MoE model on a GPU. Everything else runs on CPU.

**Cohorts and Features.**

1. `cohort_select.py base`, then `cohort_select.py extend`: 400 and 2,000 sequences per model (seeds 20261105 and 20261107 + model index).
2. `capture_step_features.py` (GPU), once on `step/inputs/<model>.jsonl` into `step/feat/<model>` and once on `step/feat2/inputs/<model>.jsonl` into `step/feat2/<model>`. It captures causal compact features: router row-space projection and RMS, router lenses, attention-weighted routes, next-token embedding score, top-50 next-token distribution, router logits and actual routes.
3. `router_geometry.py`, `hidden_cache.py`, `token_table.py`, `route_dynamics.py`: router geometry, the 16-position step cache, the TRAIN-only token-to-route table, and the joint route-subspace dynamics A^N.
4. `fork_prefix_inputs.py`, then `replay_fork_prefixes.py` (GPU): replay prompt + trunk up to each fork point and record the actual routes.

**Linear Stack.**

5. `linear_stack.py prepare|fit|report`: fork-matched features for every fork state. The script fits per-layer ridge probes and family mixes on TRAIN folds, then a meta stack (`stack_all`) over the history, router score, transition, hidden, next-token and attention families, and writes `scores.csv` under the linear-stack output folder (`step/fork11/<model>/`).
6. `linear_stack_multimodel.py`: the same families and stack on the N=1 forks of the six further models. It writes `linear.csv`.

**Nonlinear Heads.**

7. `nonlinear_inputs.py`: packs the cohort, the fork index and labels, and the literal 8-branch targets into the nonlinear input folder (`step/nl-v1/inputs/<model>/`).
8. `stream_heads.py` (GPU): streaming MLP and one-layer Transformer (TF1). It trains the two jointly for N in {1, 2, 4, 16} with BCE, AdamW (lr 2e-4, weight decay 0.01), 32 positions per sequence, context 32, width 256, 8 passes and seed 20261107. It runs a 400-sequence pilot phase, then the full phase (1,400 TRAIN sequences, 11,200 updates). By default it also trains a two-layer variant (TF2). That variant leaves the MLP and TF1 initial weights unchanged, and `--arches mlp tf1` skips it.
9. `equal_updates.py` (GPU): continues the pilot phase to 11,200 updates.
10. `report_updates.py`: scores the pilot heads, the pilot heads continued to 11,200 updates, and the full heads (groups `small_original`, `small_equal`, `full`).
11. `data_curve_inputs.py`, `data_curve.py` (GPU, one job per model and cohort size), `report_data_curve.py`: the 7k / 14k / 18.9k data curve.
12. `arch_search.py` (GPU, one job per model and N), `arch_baseline.py` (GPU), `report_arch.py`: the four-stage architecture search, its streaming-Transformer baseline on all 600 TEST sequences, the paired report, and `best_arch.json`.
13. `distill.py prepare|capture|train|test` (CPU only), then `report_distill.py`. The distill step chooses the N=2/4/16 teacher (MLP or TF1) by held-out validation Brier, distills six student families and scores them next to their teachers. The report writes `best_predictor.json`, which lists the frozen best head per model and N.

Shared code: `common.py` (paths, model table, seeded positions, cache shim), `scorer.py` (frozen Brier/recall scorer), `head_stats.py` (B/W/D decomposition and nested bootstrap).

## Which Script Produces Which Number of the Paper

| Number | Value | Script | Row |
|---|---|---|---|
| Best nonlinear predictor per lead (Section 5.1, Figures 6 and 7) | κ = 0.553 / 0.386 / 0.263 / 0.298 at N = 1 / 2 / 4 / 16 | `report_distill.py` | `fork_scores.csv`, model `macro`, name `teacher`, column `kappa_over_rho_matched` (N=1 is the searched architecture, N=2/4/16 the validation-selected full-phase MLP or TF1) |
| R² bars of Figure 6 | 0.509 / 0.330 / 0.198 / 0.131 | `report_distill.py` | same rows, column `kappa` |
| Per-model best head | Figure 7 | `report_arch.py` (N=1, `arch`) and `report_updates.py` (N=2/4/16, group `full`) | per-model rows of `fork_scores.csv` |
| More updates on 400 sequences | -0.03 at N=1, -0.35 at N=16 | `report_updates.py` | `paired_deltas.csv`, model `macro`, arch `tf1`, effect `extra_updates` |
| Data 400 to 1,400 at equal updates | +0.09 at N=1, +0.39 at N=16 | `report_updates.py` | `paired_deltas.csv`, model `macro`, arch `tf1`, effect `extra_data_equal_updates` |
| Data 7k to 14k and 14k to 18.9k | about 0 and slightly negative | `report_data_curve.py` | `paired_deltas.csv`, model `macro`, arch `tf1`, effect `adjacent_data`, candidates `14k_equal` and `max_equal` |
| Architecture search | winners at N=1 are 2 or 4 layers, width 512 or 1024 | `arch_search.py`, `report_arch.py` | `paired_deltas.csv`, model `macro`, with `search.csv` and `best_arch.json` for the winners |
| Linear predictor, the best predictor at N=16 (Section 5.1) | κ = 0.35 at N = 16 (mean of the five per-model values, 0.3455) | `linear_stack.py` | `scores.csv`, predictor `stack_all`, exported as `results/predictors/linear_stack_scores.csv` |
| Linear captured share per model | Figure 4, last panel | `linear_stack.py` (five fully analyzed checkpoints) and `linear_stack_multimodel.py` (six further models) | predictor `stack_all`, N=1, layer `all`, column `capture` |
| Distilled 8-wide student | κ ≈ 0.23 at N=1, 0.27 at N=16 | `distill.py`, `report_distill.py` | `fork_scores.csv`, model `macro`, name `mlp8` |
| Signal-family drops | Figure 9 | `linear_stack.py` and `linear_stack_multimodel.py` (refit without one family) | `results/predictors/signal_family_drops.csv` |
| Denoised labels + averaging, linear + nonlinear merge, per-head attention signals | Figure 8 points | not in this folder (see below) | |

The best-head point estimates from `report_distill.py` match the frozen-head rows that the figures read. The confidence intervals differ slightly because each report draws its own bootstrap seed.

## Intentionally Left Out

- **Superseded versions.** These are the earlier feature-cache nonlinear probes, a larger data-scale run that was stopped before it produced any number of the paper, the first chain ladder, and the step-history search rounds that the hidden cache replaced. The calibration, GPU-batch and cost-model side studies are also out. No number of the paper depends on them.
- **Cluster plumbing.** Job launchers, watchers, collectors, reservation and GPU-identity checks, cross-process RAM admission, and the CPU subprocess sharding of the distillation are gone. They did not change the math. Each script now runs one job in one process, and resumable checkpoints are kept where the original had them.
- **GPU latency timing of the students and the Pareto registry.** The paper quotes the students' accuracy only.
- **The signal-trick ablations (denoised labels and output averaging, the linear + nonlinear merge, per-head attention probes).** They are CPU post-processing of the stored predictions of the heads above and the linear stack. They are not ported here yet. Figure 8 of the paper shows them as point estimates.
- **Frozen-scorer SHA pins.** The research scripts asserted the SHA-256 of the scorer file. `scorer.py` keeps the same logic without the pin.

## Status

These scripts are the final research versions with cluster-specific plumbing removed. Folder names under `step/` (`fork11`, `nl-v1` and similar) are the original run names, kept so the scripts' defaults still line up. They expect the intermediate artifacts their `prepare` stages write (prefix replays, router geometry, token tables, fork extras) under one `--root`, and have not yet been run end to end from a fresh `collect/` capture outside the original environment. The numbers they produced are in `results/predictors/` and redraw with `figures/make_all.py`.
