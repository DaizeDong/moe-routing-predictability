# Aggregated Results

These are the small aggregated tables behind the numbers of the paper "How Predictable Is Expert Routing in MoE Models?" (2026-12-08). `python figures/make_all.py` redraws all 13 figures of the paper from this folder alone, and `python -m moerp.summary` prints Table 2. The per-model values of all sixteen chat MoE models and the two non-chat DeepSeek checkpoints are in `models/all_models_summary.csv`.

Raw routing traces, fork captures, predictor weights and bootstrap arrays are not included. Each file here is the final aggregated output of the analysis scripts in this repository, with infrastructure details removed.

## Paper Number → File → Row

| Paper Item | File | Row |
|---|---|---|
| Fig. 1 (b) | `models/all_models_rho.csv`, `models/expert_consistency.csv` | ρ: all 16 models; return lift: the 11 models whose decoding path was saved, `metric == trunk_lift` |
| Fig. 3 | `models/all_models_rho.csv` | one model per curve, N = 1 to 64 |
| Fig. 4, Table 2 | `models/all_models_summary.csv` | `rho1`, `rho64`, `tau`, `linear_capture_N1`, `linear_recall_N1` |
| Fig. 5 | `models/expert_consistency.csv` | `trunk_lift`, `branch_all8_union_fraction`, `window64_working_set_fraction` |
| Section 4.1 (perfect recall) | `ceiling/recall_layer_all.csv` | `N == 1`, `budget_over_k == 1`, `cohort == horizon_complete` |
| Section 4.4 (window ceiling) | `ceiling/rho.csv` | `N == window64`, `layer == all` |
| Fig. 6 | `predictors/head_scores.csv`, `predictors/linear_stack_scores.csv`, `ceiling/rho.csv` | `model == macro_mean`, `predictor == head` at N = 1, 2, 4; per-model `capture` at N = 16 |
| Fig. 7 | `predictors/head_scores.csv`, `predictors/linear_stack_scores.csv` | per model, `predictor == head`; `stack_all` at N = 16 |
| Fig. 8 | `predictors/training_budget_deltas.csv`, `data_curve_deltas.csv`, `architecture_deltas.csv`, four macro tables | see the predictors section |
| Fig. 9 | `predictors/signal_family_drops.csv` | `N == 1` |
| Fig. 10 | `ladder/ladder_scores.csv`, `predictors/head_scores.csv` | `model == macro5`, `scope == gt4`, `N == 16`; `macro_mean` `head` and `merged_4` |
| Fig. 11 | `models/post_training_representative.csv`, `models/post_training_transfer.csv` | every stage; `W == 256` |
| Section 5.5 (stage shifts) | `models/post_training_stage_deltas.csv` | neighboring stages |
| Fig. 12 | `cache/net_speedup.csv` | per model, `batch == 1`, `profile == mi250x_host25`, heads `N1` and `H16` |
| Fig. 13 | `cache/net_speedup.csv` | `model == macro5`, `head == N1`, batch 1 and 8 |
| Section 6.1 (Belady, κ against bytes) | `cache/belady_bounds.csv`, `cache/kappa_vs_capture.csv` | see the cache section |
| Section 6.3 (batching) | `composition/sim_results_late_w256.csv`, `composition/scaling_slopes.csv` | `B == 32`, `objective == z2326`, `method == prefill` |
| Router lens (Section 4) | `ladder/cascade_scores.csv` | `model == macro5_pooled`, `d == 1`, `variant == full_lens` |

Table 1 is the model list (its parameter, layer and expert counts are columns of `models/all_models_summary.csv`). The per-step values of Table 3 for base and intermediate training stages are not in this folder.

## Conventions

- `model` uses short keys for the five fully analyzed checkpoints (`Instella-SFT`, `Instella-Think`, `Moonlight-Instruct`, `Qwen3-Instruct-2507`, `Qwen3-Thinking-2507` for Instella-MoE-16B-A3B-SFT, Instella-MoE-16B-A3B-Think, Moonlight-16B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507 and Qwen3-30B-A3B-Thinking-2507). Rows named `macro`, `macro5`, `macro_mean`, `macro_model_mean` or `macro_pooled` are averages over these five checkpoints, as defined by the producing script. The `all_models_*` and `expert_consistency.csv` tables in `models/` use the official model names.
- The six further models in `models/newer_models*.csv` use the short names `deepseek-v2-lite`, `ling-mini`, `gpt-oss-20b`, `olmoe`, `kimi-linear` and `inkling-mini` for DeepSeek-V2-Lite-Chat, Ling-mini-2.0, gpt-oss-20b, OLMoE-1B-7B-0125-Instruct, Kimi-Linear-48B-A3B-Instruct and Inkling-2-Mini.
- `layer` is `all`, a layer group (`early`, `middle`, `late`) or a MoE-layer index. Inkling-2-Mini runs some layers more than once per token, so its per-layer rows are named `<index>:pass<p>`.
- `N` is the lead, the number of steps ahead. `N = 0` is the fork point itself. `N = window64` is the expert usage over a 64-token window, which gives the window ceiling.
- `rho` is the ceiling ρ(N), the share of routing variance fixed by the past. `kappa` is the share of routing variance a predictor explains (R² in the paper), and `kappa_over_rho` (or `capture`) is the captured share κ.
- Intervals are 95% bootstrap intervals over prompts. They are named `ci_low`/`ci_high`, `_lo95`/`_hi95`, `_low`/`_high` or `_lo`/`_hi`, depending on the producing script.
- `rho_matched` and `*_matched` columns use the ceiling on the scored fork states, and `rho_exp10` and `*_exp10` columns use the ceiling of `ceiling/rho.csv` over all fork points. The paper quotes the matched values.
- `B`, `W` and `D` in predictor tables are the between-prompt, within-prompt and residual variance components that κ and ρ are built from.

## ceiling/

Ceiling, routing memory and perfect-predictor recall for the five fully analyzed checkpoints (14,104 fork points, 8 branches each).

| File | Columns | Used By |
|---|---|---|
| `rho.csv` | model, cohort, N, layer, states, prompts, sigma_b2, sigma_w2, naive_mean_variance, rho, ci_low, ci_high | Fig. 6 (cohort `horizon_complete`, layer `all`). Text: the window ceiling over a 64-token window is 0.89 to 0.95 (`N = window64`). |
| `memory.csv` | model, cohort, layer, fit, estimator, I_definition, I0, I_inf, lambda_per_step, memory_steps, ci_low, ci_high, rmse, grid_boundary, bootstrap_boundary_fraction | Routing memory τ (`memory_steps`, layer `all`, fit `including_N0`, estimator `jackknife`) of the five fully analyzed checkpoints, 10.8 to 13.6 steps. These are the τ values of `models/all_models_summary.csv` for these checkpoints. |
| `recall_layer_all.csv` | model, cohort, N, layer, budget_over_k, recall_star_plugin, ci_low, ci_high, recall_lobo, lobo_ci_low, lobo_ci_high, plugin_minus_lobo, states, prompts | Layer `all` rows of the perfect-predictor recall. Text: about 95% at N = 1, bracketed by 94.3% to 96.4% (plug-in) and 93.2% to 95.7% (leave one branch out), budget_over_k 1, cohort `horizon_complete`. |
| `validation.json` | status, fork and branch counts, row counts, estimator identity checks | Fork point and branch counts quoted in the setup. |
| `method.json` | seed, bootstraps, bootstrap unit, interval type, cohorts, targets, memory fit definition, and per model the forks, branches, k, E and layers | Method description for the three tables above. |

## predictors/

Step-level predictors: the best predictor, continuation averaging, and the ablations. The best predictor at a lead is the best of the linear predictor, the streaming MLP, the streaming Transformer and the searched Transformer. At N = 16 it is the linear predictor.

| File | Columns | Used By |
|---|---|---|
| `head_scores.csv` | model, N, predictor, head, weight, states, prompts, B/W/D, rho_matched, kappa, kappa_over_rho_matched, kappa_over_rho_exp10, brier, recall_1k to recall_8k (each with `_lo95`, `_hi95`) | Trained nonlinear predictors (`head` is the frozen best of the streaming MLP, streaming Transformer and searched Transformer). Fig. 7 at N = 1, 2, 4: `predictor == head` per model. Fig. 10 (b): `model == macro_mean`, predictors `head` and `merged_4`. Fig. 6 and Fig. 8 use its `macro_mean` head rows at N = 1, 2, 4 (0.5530, 0.3856, 0.2634). Text: κ = 0.98 at N = 1 when four other branches are averaged in, and 0.77 against 0.30 at N = 16. |
| `linear_stack_scores.csv` | model, N, predictor, states, prompts, rho, kappa, capture, brier, recall_1k (with intervals) | The linear predictor (`stack_all`, ridge regression over all signal families) on the five fully analyzed checkpoints, per model and `macro5`, N = 1 to 64. At N = 16 it is the best predictor. The paper's κ = 0.35 at N = 16 is the mean of the five per-model `capture` values (0.3455), and Fig. 6, Fig. 8 and Fig. 7 use these rows at N = 16. |
| `training_budget_deltas.csv` | model, arch, N, candidate, baseline, effect, then the same metric columns as `head_scores.csv` as paired differences | Fig. 8 rows "More Updates on 400 Sequences" (`effect == extra_updates`) and "Data 400 → 1,400" (`extra_data_equal_updates`), `model == macro`, `arch == tf1`. |
| `data_curve_deltas.csv` | same layout as `training_budget_deltas.csv` | Fig. 8 rows "Data 7k → 14k" (`candidate == 14k_equal`) and "Data 14k → 18.9k" (`max_equal`), `effect == adjacent_data`, `arch == tf1`, `model == macro`. |
| `architecture_deltas.csv` | model, N, then paired-difference metric columns | Fig. 8 row "Architecture Search" (`model == macro`). |
| `denoise_ensemble_macro.csv` | model, N, predictor, states, prompts, B/W/D, rho, kappa, kappa_over_rho, brier, recall columns, macro_policy | Macro rows only. Fig. 8 point "Output Averaging": kappa_over_rho 0.5755 (N = 1, `validation_stream`) and 0.3527 (N = 16, `equal_all`), `model == macro`. |
| `linear_nonlinear_merge_macro.csv` | model, N, predictor, states, prompts, B/W/D, rho, kappa, capture, brier, recall columns, target | Macro rows only. Fig. 8 point "Linear + Nonlinear Merge": capture 0.57621 (N = 1) and 0.35511 (N = 16), `model == macro_model_mean`, `predictor == linear_nonlinear`. |
| `attention_signals_macro.csv` | model, N, predictor, states, prompts, rho, kappa, kappa_over_rho, brier, recall columns | Macro rows only. Fig. 8 point "Attention-Head Signals": kappa_over_rho 0.5620 (N = 1, `fixed_best_merge`) and 0.3050 (N = 16, `fixed_tf1_merge`), `model == macro`. |
| `signal_family_drops.csv` | model, N, family, captured_share_lost | Captured share lost when one signal family (`next_token`, `hidden`, `attention`) is dropped and the linear predictor is refit, at N = 1 and 16, for the five fully analyzed checkpoints and the six further models. Fig. 9 (`N == 1`). Text: 0.03 to 0.10 for the next-token distribution, at most 0.05 for hidden states, under 0.005 for attention, and at most about 0.02 for any family at N = 16. Point estimates. |
| `distilled_students.csv` | model, name, N, states, rho_exp10, B/W/D, rho_matched, kappa, kappa_over_rho_matched, kappa_over_rho_exp10, brier, recall columns | Fig. 8 point "Distilled Width-8 Student": `model == macro`, `name == mlp8`, kappa_over_rho_matched 0.2323 (N = 1) and 0.2707 (N = 16). |

The four point estimates in Fig. 8 are written into `figures/make_all.py` as constants, exactly as in the original figure script. The rows above are where they come from.

## ladder/

Information ladder and oracle signals.

| File | Columns | Used By |
|---|---|---|
| `ladder_scores.csv` | model, scope, N, stage, layers, test_positions, brier, recall_k, recall_2k, recall_4k, ece | Fig. 10 (a): `model == macro5`, `scope == gt4`, `N == 16`, stages `1`, `2`, `4_all_full`, `5_full` (39.7, 56.3, 83.4 and 99.4% recall). |
| `cascade_scores.csv` | model, N, d, variant, segment, kappa, kappa_over_rho, rho, brier, recall_k to recall_8k, variance (each with `_ci_low`, `_ci_high`) | Text: the training-free router lens picks about 83% of the next layer's experts (`model == macro5_pooled`, `d == 1`, `variant == full_lens`, 82.81%) and the two-layer cascade about 80% (`d == 2`, `variant == cascade_prior`, 80.33%; plain `cascade` is 79.56%). |

## cache/

Expert-cache replay and kernel cost.

| File | Columns | Used By |
|---|---|---|
| `net_speedup.csv` | model, batch, cache_over_k, head, profile, condition, batch_step_ms, lru_ms, lfu_ms, saved_vs_best_pct, saved_vs_lru_pct, net_reduction_ms, speedup (each with `_lo`, `_hi`) | Fig. 13: `model == macro5`, `condition == clean`, `cache_over_k == 4`, `head == N1`, batch 1 and 8. Fig. 12: per model, batch 1, profile `mi250x_host25`, next-step predictor `N1` and 16-step predictor `H16`. Text: 12% (`N1`) and 14% (`H16`) of modeled decode time saved at batch size 1 over a 25 GB/s link, 2% and 5% at 200 GB/s, 1.6% to 2.3% (`N1`) and 0.7% to 1.4% (`H16`) at batch size 8. |
| `belady_bounds.csv` | replay counters (tokens, bytes, hits, hit_rate), timing means, model, batch, profile, cache_over_k, policy, bytes_saved_vs_lru_pct, byte_bound_saved_pct, latency savings | Text: Belady's offline optimum moves 52% fewer bytes than LRU at a cache of 4k experts per layer and batch size 1, 35% to 52% than LRU across cache sizes at B = 1 and 41 to 62% across B = 1, 8, 32 (`bytes_saved_vs_lru_pct`). |
| `kappa_vs_capture.csv` | line, model, batch, cache_over_k, N, kappa_over_rho, oracle_gap_capture_ratio, bytes_per_token | Text: of 66 comparisons where one predictor had a higher κ than another, only 28 also moved fewer bytes. |
| `kernel_curves.csv` | width, n, split, gpu_median_us, gpu_p90_us, wall_median_us, affine_pred_us, eager_gpu_median_us | Measured expert kernel time against token count n. |
| `kernel_summary.json` | seed, bootstrap count, per width: alpha_us, beta_us_per_token, n_star with intervals, validation error | Text: kernel time stays flat until about 280 to 450 tokens (`n_star` = 284.7 at width 1408 and 445.8 at width 768). |

## composition/

Batch composition and expert-parallel load.

| File | Columns | Used By |
|---|---|---|
| `scaling_slopes.csv` | model, W, segment, method, metric, slope, ci_low, ci_high, bootstrap_valid, bootstrap_total, repetitions, values | Text: busiest-rank excess falls with batch size at a log-log slope of -0.50 to -0.53 (`metric == rankmax_random_excess`, `segment == late`, `W == 256`). `values` lists the per-batch-size points, separated by `;`. |
| `sim_results_late_w256.csv` | model, segment, W, B, E, m, per_card, objective, method, repetitions, n_test, rho_kappa, variance decomposition, raw/centered load statistics, eplb_* columns, each with intervals | Subset of the full simulation table: `segment == late`, `W == 256`, `per_card == 1`. Text: at B = 32 the busiest-rank load drops by 1.2 to 1.5% (`eplb_mean_reduction`, `objective == z2326`, `method == prefill`) and ρ·κ is 68 to 78% (`rho_kappa`). |

## models/

Every model measured, the DeepSeek-V3-Base and DeepSeek-R1-Zero runs, and the training-stage comparison.

| File | Columns | Used By |
|---|---|---|
| `all_models_summary.csv` | model, lab, total_params_b, active_params_b, moe_layers, experts, active_experts, chat, fully_analyzed, rho1, rho64, tau, linear_capture_N1, linear_recall_N1 | One row per model in Table 1 order, the sixteen chat MoE models plus DeepSeek-V3-Base and DeepSeek-R1-Zero (`chat == 0`). `rho1` and `rho64` are cohort `horizon_complete`, layer `all`, over every fork point. Table 2 of the paper and Fig. 4. Text: median ρ(1) about 0.90 (0.86 to 0.95), median ρ(64) about 0.18 (0.12 to 0.33), routing memory 6.9 to 15.5 steps over the sixteen chat MoE models. |
| `all_models_rho.csv` | model, N, rho, low, high | Ceiling ρ(N) at N = 1 to 64 for each of the sixteen chat MoE models, cohort `horizon_complete`, layer `all`. Fig. 1 (b) and Fig. 3. |
| `expert_consistency.csv` | model, N, metric, value, low, high, states, prompts | Expert recurrence per model, Fig. 1 (b) and Fig. 5. `trunk_lift` is the return lift along the decoding path (median about 7 at N = 1 and 3.9 at N = 64 over the eleven models whose decoding path was saved), `branch_all8_union_fraction` is branch agreement (69% to 85% at N = 1), and `window64_working_set_fraction` is the share of a layer's experts one branch uses within a 64-token window. |
| `chat_and_deepseek_comparison.csv` | group, model, N, rho, kappa, capture, brier, recall_1k | ρ(1), ρ(64) and linear captured share for the five fully analyzed checkpoints and DeepSeek-V3-Base and DeepSeek-R1-Zero. Its `rho` is the ceiling on the linear predictor's test-prompt forks, the denominator matched to `capture`, not the ρ of Table 2. Text: linear captured share 0.15 to 0.17 on the two DeepSeek checkpoints. |
| `deepseek_rho.csv` | model, N, layer, cohort, states, prompts, rho, rho_low, rho_high | DeepSeek-V3-Base and DeepSeek-R1-Zero ceiling per lead and layer, with intervals. |
| `newer_models.csv` | model, rho1, rho64, tau, linear_kappa, linear_capture (each with `_low`, `_high`), state, prompt and prefix counts, linear_rho | Rows of the six further models (`rho1`, `rho64`, `tau`, `linear_capture`), with intervals. `rho1` and `rho64` are cohort `horizon_complete`, layer `all`. `tau` is the jackknife fit on layer `all` without the positive-only restriction. The linear columns are predictor `stack_all`, N = 1, layer `all`. Numeric fields only, exported from the per-model reports. |
| `newer_models_rho.csv` | model, cohort, N, layer, states, prompts, rho, low, high, B, W | Ceiling ρ(N) of the six further models for N = 0, 1, 2, 4, 8, 16, 32, 64, every cohort (`horizon_complete`, `complete64`, and the fork-position cohorts `t16`, `t64`, `t256`) and every layer, with 95% intervals (`low`, `high`) and the between-state (`B`) and within-state (`W`) variance traces. `rho1` and `rho64` in `newer_models.csv` are rows of this table. |
| `newer_models_memory.csv` | model, layer, information_estimator, positive_only, tau, low, high, plateau, initial, rmse, bootstrap_boundary_fraction | Routing memory τ of the six further models per layer: the exponential fit of the per-expert mutual information with the plug-in or jackknife estimator, with or without the positive-only restriction. `plateau` and `initial` are the fitted I(∞) and I(0). `tau` in `newer_models.csv` is the row `layer == all`, `information_estimator == jackknife`, `positive_only == False`. |
| `newer_models_linear.csv` | model, N, predictor, layer, prompts, prefixes, rho, kappa, capture, brier, recall_1k to recall_8k (each with `_low`, `_high`) | Linear signal families and stacks of `predictors/linear_stack_multimodel.py` on the N = 1 forks of the six further models, per layer and layer group. `capture` is the captured share κ. The `stack_all` rows with layer `all` are the linear columns of `newer_models.csv`. |
| `post_training_stage_deltas.csv` | left, right, test_prompts, delta_kappa, ci_low, ci_high, delta_rho, rho_ci_low, rho_ci_high | Text: request-level captured share shifts by at most about 0.02 between neighboring training stages, with no consistent direction. |
| `post_training_representative.csv` | model, candidate, segment, W, granularity, window_start, normalization, train/test prompts, eligible_fraction, feature_dim, kappa, rho, variance components, shuffled_kappa, intervals, status | Request-level κ and ρ per training stage over a 64-token window. Fig. 11 (a). |
| `post_training_transfer.csv` | source, target, W, segment, granularity, kappa, kappa_low, kappa_high, rho, rho_low, rho_high, source_alpha, test_prompts, refit | Fig. 11 (b). Text: a predictor fitted on one stage transfers to another only within post-training. |

- `ceiling/information.csv`: per-expert mutual information I(N) between the decoding state at a fork point and the expert activation N steps later (plug-in and leave-one-branch jackknife, 95% intervals), by model, cohort, lead and layer. `memory.csv` is the exponential fit to these values, so tau can be refit from this file with `moerp.ceiling`.
