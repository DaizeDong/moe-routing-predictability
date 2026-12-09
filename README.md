<div align="center">

# How Predictable Is Expert Routing in MoE Models?

Code, results and trained predictors for a measurement study of expert routing in 16 Mixture-of-Experts (MoE) language models.

[![Paper](https://img.shields.io/badge/Paper-Blog-0d6b5d?style=for-the-badge&logo=readthedocs&logoColor=white)](https://daizedong.github.io/posts/2026/12/moe-routing-predictability/)
[![PDF](https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://daizedong.github.io/posts/2026/12/moe-routing-predictability/moe-routing-predictability.pdf)
<!-- ARXIV: add link and badge when the ID is announced -->
[![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-moe--routing--predictors-yellow?style=for-the-badge)](https://huggingface.co/DaizeDong/moe-routing-predictors)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-moe--routing--predictor--prompts-yellow?style=for-the-badge)](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)

<p align="center">
  <b><a href="https://daizedong.github.io/">Daize Dong</a></b>,
  <b>Ximeng Sun</b>,
  <b><a href="https://shwai-he.github.io/">Shwai He</a></b>,
  <b>Huanwei Di</b>,
  <b><a href="https://www.ang-li.com/">Ang Li</a></b>,
  <b>Hongyi Wang</b>,
  <b>Jiang Liu</b>
  <br>
  <i>AMD &nbsp;•&nbsp; Rutgers University &nbsp;•&nbsp; University of Maryland</i>
</p>

<p align="center">
  <a href="https://daizedong.github.io/posts/2026/12/moe-routing-predictability/">📝 <b>Paper</b></a> •
  <a href="#-news">📰 <b>News</b></a> •
  <a href="#-key-findings">🌟 <b>Findings</b></a> •
  <a href="#-quick-start">🚀 <b>Quick Start</b></a> •
  <a href="#-key-results">📊 <b>Results</b></a> •
  <a href="#-reproduce-the-paper">🔁 <b>Reproduce</b></a> •
  <a href="#-use-the-trained-predictors">🤗 <b>Predictors</b></a> •
  <a href="#-measure-a-new-model">🔬 <b>New Model</b></a> •
  <a href="#-faq">❓ <b>FAQ</b></a> •
  <a href="#-citation">📄 <b>Citation</b></a>
</p>

</div>

---

<p align="center">
  <img src="assets/teaser.png" width="800" alt="Two panels. Left, a schematic of one decoding path forking into sampled branches. Right, the ceiling ρ(N) against steps ahead for 16 MoE models, falling from about 0.90 at the next token to about 0.18 at 64 tokens, and the return lift for 11 models, about 7 at the next token and 3.9 at 64 tokens.">
  <br>
  <em>Figure 1 of the paper. (a) One decoding path forks into K = 8 sampled branches (four drawn), which share their history and differ only in what they sample. (b) Ceiling ρ(N) for the 16 MoE models, and return lift (how many times more likely than chance an expert selected at one step is selected again N steps later on the decoding path) for the 11 models with a saved decoding path. Single models are in gray and their median in color.</em>
</p>

> [!NOTE]
> **TL;DR.** In 16 MoE models, the generated prefix fixes about 90% of the variance in which experts the next token selects, but only about 18% at 64 tokens ahead. A trained predictor recovers about half of the next-token part, and prediction-driven expert caching saves 12% to 14% of modeled decode time at batch size 1.

---

## 📰 News

- **2026/12** Paper, code, results, trained predictors and prompts released. Frozen at the paper version. Issues welcome.

---

## 🌟 Key Findings

- 📈 **Ceiling.** The median next-token ceiling ρ(1) is about 0.90, with all 16 models between 0.86 and 0.95. The median ρ(64) is 0.176.
- ⏳ **Routing Memory.** τ ranges from 6.9 to 15.5 steps. Within a family, larger models have longer τ, and post-training lengthens τ in all 6 families that release several training stages.
- 🎯 **Predictors.** On the 5 fully analyzed checkpoints, the best predictor captures κ = 0.55 of the ceiling at N = 1, falling to 0.26 at N = 4. A linear predictor does better at long range (0.35 at N = 16). At N = 1 the best predictor identifies about 70% of selected experts, compared with about 95% for a perfect predictor. The remaining gap comes almost entirely from tokens not yet sampled.
- ⚡ **Systems.** At batch size 1 on a 25 GB/s link, prediction-driven expert caching saves 12% of modeled decode time with a next-step predictor and 14% with a 16-step predictor, against the better of LRU and LFU. At batch size 8 the saving falls to 1.6% to 2.3% with the next-step predictor. Under expert parallelism, composing batches by predicted demand cuts the busiest rank's load by 1.2% to 1.5%.

### Measures

| Measure | Meaning |
| :--- | :--- |
| **Ceiling ρ(N)** | The share of the variance in expert selection N tokens ahead that the generated prefix fixes. No predictor can explain more. |
| **Routing Memory τ** | The number of steps over which the prefix's information about future routing falls by a factor of e. |
| **Captured Share κ** | The fraction of the ceiling a predictor reaches, so its explained variance is R² = ρ·κ. |
| **Return Lift** | How many times more likely than chance an expert selected at one step is selected again N steps later on the decoding path. |

---

## 🚀 Quick Start

Reproduce a figure in 1 minute. CPU only, no download beyond the Python packages. Python 3.10 or newer.

```bash
git clone https://github.com/DaizeDong/moe-routing-predictability && cd moe-routing-predictability
pip install -e .
python figures/make_all.py --only fig03_ceiling --png   # ~5 s; writes figures/out/fig03_ceiling.{svg,pdf,png}
python -m moerp.summary                                 # ~2 s; prints Table 2 and the medians
```

Tested on Python 3.13. The summary ends with:

```text
Over the 16 MoE chat models:
  rho(1): median 0.899, range 0.862 to 0.946 (middle values 0.899 and 0.899)
  rho(64): median 0.176, range 0.120 to 0.330 (middle values 0.175 and 0.177)
  tau: median 10.445, range 6.935 to 15.548 (middle values 10.214 and 10.675)
```

and `figures/out/fig03_ceiling.png` looks like this:

<p align="center"><img src="assets/fig03_ceiling.png" width="480" alt="Ceiling ρ(N) against steps ahead N for each of the 16 MoE models, one line per model colored by lab."></p>

`python figures/make_all.py --png` redraws all 13 figures in about 12 s.

---

## 📊 Key Results

### Headline Claims

<details>
<summary>Each headline number with its source file and row in <code>results/</code></summary>

| Claim | Value | Scope | Source File and Row (in `results/`) | Paper Item |
|---|---|---|---|---|
| Next-token ceiling ρ(1) | median 0.90 (0.86 to 0.95) | 16 MoE models | `models/all_models_summary.csv`, `rho1`, rows `chat == 1` | Fig. 3, Fig. 4, Table 2 |
| Ceiling 64 steps ahead ρ(64) | median 0.176 (0.12 to 0.33) | 16 MoE models | same file, `rho64` | Fig. 3, Fig. 4, Table 2 |
| Routing memory τ | 6.9 to 15.5 steps | 16 MoE models | same file, `tau` | Fig. 4, Table 2 |
| Captured share κ of the best predictor at N = 1, 2, 4 | 0.55, 0.39, 0.26 | 5 fully analyzed checkpoints | `predictors/head_scores.csv`, `model == macro_mean`, `predictor == head`, `kappa_over_rho_matched` | Fig. 6 |
| Captured share κ at N = 16 (linear predictor) | 0.35 | 5 fully analyzed checkpoints | `predictors/linear_stack_scores.csv`, mean of the five per-model `capture` values at N = 16 | Fig. 6, Fig. 7 |
| Perfect-predictor recall at N = 1 | about 95% (94.3% to 96.4% plug-in) | 5 fully analyzed checkpoints | `ceiling/recall_layer_all.csv`, `cohort == horizon_complete`, `N == 1`, `budget_over_k == 1`, `recall_star_plugin` | Section 4.1 |
| Modeled decode time saved by caching | 12% (next-step), 14% (16-step) | batch 1, 25 GB/s, cache 4k | `cache/net_speedup.csv`, `model == macro5`, `batch == 1`, `profile == mi250x_host25`, `cache_over_k == 4`, `condition == clean`, `head == N1` (12.30) or `head == H16` (13.92), `saved_vs_best_pct` | Fig. 12, Fig. 13 |

</details>

`results/README.md` maps every other number of the paper to its file and row.

### Per-Model Results (Table 2)

Generated by `python -m moerp.summary --markdown`. κ and recall are the linear predictor's at N = 1.

<details>
<summary>ρ(1), ρ(64), τ and linear κ and recall for all 18 models</summary>

| Model | Lab | Total / Active (B) | ρ(1) | ρ(64) | τ (Steps) | Linear κ (N = 1) | Linear Recall (N = 1) |
|---|---|---:|---:|---:|---:|---:|---:|
| OLMoE-1B-7B-0125-Instruct | Ai2 | 6.9 / 1.3 | 0.90 | 0.18 | 7.2 | 0.46 | 0.66 |
| DeepSeek-V2-Lite-Chat | DeepSeek | 15.7 / 2.4 | 0.86 | 0.12 | 7.4 | 0.33 | 0.53 |
| Instella-MoE-16B-A3B-SFT | AMD | 16 / 2.8 | 0.90 | 0.17 | 10.8 | 0.40 | 0.60 |
| Instella-MoE-16B-A3B-Think | AMD | 16 / 2.8 | 0.92 | 0.18 | 13.5 | 0.39 | 0.61 |
| Moonlight-16B-A3B-Instruct | Moonshot AI | 16 / 3 | 0.91 | 0.27 | 10.8 | 0.52 | 0.69 |
| Kimi-Linear-48B-A3B-Instruct | Moonshot AI | 48 / 3 | 0.89 | 0.18 | 8.7 | 0.23 | 0.42 |
| Ling-mini-2.0 | inclusionAI | 16.3 / 1.4 | 0.94 | 0.25 | 13.8 | 0.27 | 0.46 |
| gpt-oss-20b | OpenAI | 21 / 3.6 | 0.87 | 0.16 | 6.9 | 0.51 | 0.70 |
| gpt-oss-120b | OpenAI | 117 / 5.1 | 0.90 | 0.15 | 9.2 | 0.33 | 0.53 |
| Inkling-2-Mini | Thinking Machines | 26.4 / 3.4 | 0.88 | 0.17 | 7.7 | 0.36 | 0.60 |
| Qwen3-30B-A3B-Instruct-2507 | Qwen | 30.5 / 3.3 | 0.94 | 0.33 | 13.6 | 0.46 | 0.65 |
| Qwen3-30B-A3B-Thinking-2507 | Qwen | 30.5 / 3.3 | 0.93 | 0.22 | 12.1 | 0.49 | 0.67 |
| Qwen3-Next-80B-A3B-Instruct | Qwen | 80 / 3 | 0.95 | 0.30 | 15.5 | 0.30 | 0.49 |
| GLM-4.5-Air | Z.ai | 106 / 12 | 0.89 | 0.12 | 10.2 | 0.25 | 0.46 |
| GLM-4.5 | Z.ai | 355 / 32 | 0.90 | 0.12 | 10.7 | 0.24 | 0.45 |
| MiMo-V2.6-Flash | Xiaomi | 309 / 15 | 0.91 | 0.17 | 10.2 | 0.27 | 0.48 |
| *Non-chat, earlier collection* | | | | | | | |
| DeepSeek-V3-Base | DeepSeek | 671 / 37 | 0.79 | 0.10 | 4.4 | 0.17 | 0.33 |
| DeepSeek-R1-Zero | DeepSeek | 671 / 37 | 0.87 | 0.10 | 8.6 | 0.15 | 0.34 |

</details>

---

## 🔁 Reproduce the Paper

Every command runs on CPU from the repository root and reads only `results/`.

| Paper Item | Command | Input in `results/` | Status |
|---|---|---|---|
| Fig. 1 | `python figures/make_all.py --only fig01_hero` | `models/all_models_rho.csv`, `models/expert_consistency.csv` | Redrawn |
| Fig. 2 | `python figures/make_all.py --only fig02_fork` | none | Redrawn (schematic) |
| Fig. 3 | `python figures/make_all.py --only fig03_ceiling` | `models/all_models_rho.csv`, `models/all_models_summary.csv` | Redrawn |
| Fig. 4 | `python figures/make_all.py --only fig04_overview` | `models/all_models_summary.csv` | Redrawn |
| Fig. 5 | `python figures/make_all.py --only fig05_experts` | `models/expert_consistency.csv` | Redrawn |
| Fig. 6 | `python figures/make_all.py --only fig06_captured` | `ceiling/rho.csv`, `predictors/head_scores.csv`, `predictors/linear_stack_scores.csv` | Redrawn |
| Fig. 7 | `python figures/make_all.py --only fig07_models_kappa` | `predictors/head_scores.csv`, `predictors/linear_stack_scores.csv` | Redrawn |
| Fig. 8 | `python figures/make_all.py --only fig08_ablation` | `predictors/*_deltas.csv` and four point estimates | Redrawn (four points are constants in the script) |
| Fig. 9 | `python figures/make_all.py --only fig09_signals` | `predictors/signal_family_drops.csv` | Redrawn |
| Fig. 10 | `python figures/make_all.py --only fig10_ladder` | `ladder/ladder_scores.csv`, `predictors/head_scores.csv` | Redrawn |
| Fig. 11 | `python figures/make_all.py --only fig11_stages` | `models/post_training_representative.csv`, `models/post_training_transfer.csv` | Redrawn |
| Fig. 12 | `python figures/make_all.py --only fig12_models_cache` | `cache/net_speedup.csv` | Redrawn |
| Fig. 13 | `python figures/make_all.py --only fig13_cache` | `cache/net_speedup.csv` | Redrawn |
| Table 1 | none | `models/all_models_summary.csv` (lab, parameters, layers, experts) | Hand-made model list |
| Table 2 | `python -m moerp.summary` | `models/all_models_summary.csv` | Printed |
| Table 3 | none | per-step values of the base and intermediate stages are not in `results/` | Missing |

Figures are written to `figures/out/` as SVG and PDF, and as PNG with `--png`.

### Coverage: What Reproduces from Scratch

| Part | From Scratch | Notes |
|---|---|---|
| Ceiling ρ(N) and routing memory τ from new captures | Yes, for the 11 models in `collect/models.yaml` | gpt-oss-120b, GLM-4.5, GLM-4.5-Air, Qwen3-Next-80B-A3B-Instruct and MiMo-V2.6-Flash have no config yet. Needs GPUs. |
| Predictor training | Scripts shipped | `predictors/` has not been rerun end to end from a fresh capture outside the original environment, and the sampler of its training decoding paths is not shipped. |
| Signal-trick points in Fig. 8 | Partly | Output averaging, the linear and nonlinear merge and per-head attention signals have no producing script here. The distilled student is produced by `predictors/distill.py` and `predictors/report_distill.py`, though its value is still a constant in the Fig. 8 script. |
| Raw routing traces and fork captures | Not released | Tens of GB per model. `collect/` regenerates them. |

---

## 🤗 Use the Trained Predictors

The trained predictors live in [DaizeDong/moe-routing-predictors](https://huggingface.co/DaizeDong/moe-routing-predictors), one folder per predictor under `heads/<model>/<predictor>-N<N>/`, with a small runtime under `code/`. The model card lists every source model with its pinned revision, the held-out results and the exact feature capture. Install the extras with `pip install -e ".[predict]"`.

Shape check (CPU, downloads about 45 MB):

```python
from huggingface_hub import snapshot_download
import sys, torch

root = snapshot_download("DaizeDong/moe-routing-predictors", allow_patterns=["code/*", "heads/Instella-SFT/arch-v1-N1/*"])
sys.path.insert(0, f"{root}/code")
from release_runtime import Head

head = Head(f"{root}/heads/Instella-SFT/arch-v1-N1")
shape = head.config["input_features"]["shape"]                  # ["batch", 128, 12288]
features = torch.randn(1, shape[1], shape[2], dtype=torch.float16)
probabilities = head.predict(features)                          # [1, 26, 64] = [batch, L, E]
expert_ids = head.select(probabilities, budget_multiplier=1)    # [1, 26, 6]  = [batch, L, k]
```

To predict experts on a real model, the neural predictors read the residual stream entering each MoE layer. `release_features.FeatureCapture` in the same `code/` folder holds the capture hooks and the feature order, and the [How to Use](https://huggingface.co/DaizeDong/moe-routing-predictors#how-to-use) section of the model card covers both the neural and the linear predictors. The source model itself needs a GPU (Instella-MoE-16B-A3B in BF16 takes about 32 GB of weights).

---

## 🔬 Measure a New Model

The ceiling and the routing memory need only fork captures. No predictor has to be trained. Steps 2 and 3 need GPUs. Install with `pip install -e ".[gpu]"`.

```bash
# 1. Prompts (CPU, downloads public datasets). Or reuse an existing inputs.jsonl and prompt_ids.json.
python collect/build_prompts.py pool
python collect/build_prompts.py select

# 2. Decoding path and 8 branches at fork points t = 16, 64, 256 (GPU, vLLM).
python collect/fork_generate.py --model <hf-repo-or-local-dir>

# 3. Teacher-forced replay with router hooks (GPU, Transformers).
python collect/fork_capture.py --model <hf-repo-or-local-dir> \
    --data data/fork/<name>/shard-00.gen.jsonl --validate

# 4. Ceiling, perfect-predictor recall, information and routing memory (CPU).
python measure_ceiling.py --captures data/fork/<name> --model <name> --prompts data/fork/prompt_ids.json
```

Step 4 writes `results_new/<name>/` (change with `--out`) and prints ρ(N) for all layers and τ. Run steps 2 and 3 with `--limit 3` first as a smoke test. The full run costs about 0.3 to 0.6 GPU-hours of generation and 2 to 4 GPU-hours of replay per 3B-active model and 1,000 prompts, with 2 to 5 GB of captures. `collect/README.md` covers sharding, multi-GPU models and per-model notes.

The N = 0 target is recomputed from the stored raw router logits. Softmax routers (Qwen3, OLMoE, DeepSeek-V2, gpt-oss) need nothing more. Sigmoid routers with a score-correction bias (DeepSeek-V3 style, such as Moonlight, Instella, Ling and Kimi-Linear) also need that bias as an `[L, E]` array and the group-limited routing settings from the model config.

```python
import numpy as np, torch
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained('<hf-repo-or-local-dir>', torch_dtype=torch.bfloat16, trust_remote_code=True)
bias = [g.e_score_correction_bias.float().numpy() for _, g in m.named_modules()
        if getattr(g, 'e_score_correction_bias', None) is not None]
np.save('router_bias.npy', np.stack(bias))  # one row per MoE layer, in layer order
```

```bash
python measure_ceiling.py --captures data/fork/<name> --model <name> \
    --bias router_bias.npy --n-group <n_group> --topk-group <topk_group>
```

### Output Formats

`measure_ceiling.py` writes these files to `results_new/<name>/`. Every interval is a 95% bootstrap interval over prompts. `layer` is a MoE-layer index, `early`, `middle`, `late` or `all`. `cohort` is `horizon_complete` (forks whose branches reach the lead) or `complete64` (forks with all 64 steps).

| File | Column | Type | Meaning |
|---|---|---|---|
| `rho.csv` | `model`, `cohort`, `N`, `layer` | str, str, int, str | Row key. `N` is the lead in steps, 0 to 64. |
| | `states`, `prompts` | int | Fork points and prompts behind the row. |
| | `sigma_b2`, `sigma_w2` | float | Between-fork and within-fork variance of expert selection, summed over experts. |
| | `naive_mean_variance` | float | `sigma_b2 + sigma_w2 / 8`, the variance of the 8-branch mean. |
| | `rho`, `ci_low`, `ci_high` | float | Ceiling ρ(N) = `sigma_b2 / (sigma_b2 + sigma_w2)` with its interval. |
| `recall.csv` | `model`, `cohort`, `N`, `layer`, `budget_over_k` | str, str, int, str, int | Row key. `budget_over_k` is the number of experts allowed, in multiples of k (1, 2, 4, 8). |
| | `recall_star_plugin`, `ci_low`, `ci_high` | float | Perfect-predictor recall, plug-in estimate (biased up). |
| | `recall_lobo`, `lobo_ci_low`, `lobo_ci_high` | float | Leave-one-branch-out estimate (biased down). |
| | `plugin_minus_lobo`, `states`, `prompts` | float, int, int | Gap between the two, and counts. |
| `information.csv` | `model`, `cohort`, `N`, `layer` | str, str, int, str | Row key. |
| | `I_plugin_nats`, `ci_low`, `ci_high` | float | Mutual information I(N) between the fork state and each expert's activation, summed over experts, plug-in. |
| | `I_jackknife_nats`, `jackknife_ci_low`, `jackknife_ci_high` | float | The same with a jackknife bias correction. |
| | `marginal_entropy_nats`, `states`, `prompts` | float, int, int | Upper bound on I(N), and counts. |
| `memory.csv` | `model`, `cohort`, `layer`, `fit`, `estimator` | str | Row key. The paper's τ is `cohort == complete64`, `fit == including_N0`, `estimator == jackknife`, `layer == all`. |
| | `I0`, `I_inf`, `lambda_per_step` | float | Fit of I(N) ≈ I_inf + (I0 − I_inf) e^(−N/τ). |
| | `memory_steps`, `ci_low`, `ci_high` | float | Routing memory τ in steps. |
| | `rmse`, `grid_boundary`, `bootstrap_boundary_fraction` | float, bool, float | Fit diagnostics. |

It also writes `rho_memory.csv` (an exponential fit of ρ(N)) and `stats.npz` (per-fork statistics, reused on the next run unless `--reextract`). `results/README.md` documents every file in `results/`.

---

## 📦 Repository Layout

| Path | Purpose | Code or Released Data |
|---|---|---|
| `moerp/` | Library: fork estimator, routing memory and recall (`ceiling`), captured share and bootstraps (`scoring`), router lens (`router`), expert-cache replay (`cache`), cost model (`cost_model`), batch composition (`composition`), predictor loader (`predict`), Table 2 (`summary`) | Code |
| `measure_ceiling.py` | Fork captures of one model to `rho.csv`, `recall.csv`, `information.csv` and `memory.csv` (CPU) | Code |
| `collect/` | Prompt sample, fork generation with vLLM and teacher-forced replay with router hooks (GPU). See `collect/README.md` | Code |
| `predictors/` | Feature capture, linear predictor, streaming MLP and Transformer, searched Transformer, distilled students and their reports. See `predictors/README.md` | Code |
| `results/` | Aggregated tables behind every number of the paper. See `results/README.md` | Released data |
| `figures/` | `make_all.py` redraws Figs. 1 to 13, `make_assets.py` redraws the images in `assets/` | Code |
| `assets/` | README teaser, quick-start thumbnail and social preview | Released data |
| `hf/` | Hugging Face model and dataset card sources and the predictor upload script | Code |

`tests/test_ceiling.py` checks the fork estimators on synthetic arrays (`python tests/test_ceiling.py`, under a second).

---

## ❓ FAQ

**Can you predict which experts an MoE model will activate for the next token?**
Mostly. The past fixes a median of about 90% of next-token routing variance across 16 MoE models. A trained predictor captures κ = 0.55 of that ceiling and names about 70% of the selected experts, where a perfect predictor would name about 95%.

**How many tokens ahead can MoE expert routing be predicted?**
A few dozen. The median ceiling falls from about 0.90 at the next token to about 0.18 at 64 tokens, and routing memory τ is 6.9 to 15.5 steps. Expert usage over a whole 64-token window stays about as predictable as the next token on the five fully analyzed checkpoints (Section 4.4).

**Does expert prefetching or offloading with a routing predictor speed up MoE inference?**
Yes at batch size 1 on slow links. Prediction-driven caching saves 12% to 14% of modeled decode time at 25 GB/s against the better of LRU and LFU. At batch size 8 the saving is 1.6% to 2.3% with the next-step predictor.

**Does routing prediction help batched serving or expert-parallel load balancing?**
Little. Composing batches of 32 requests by predicted demand cuts the busiest rank's load by 1.2% to 1.5% against random batches.

**Why does a bigger predictor not help?**
No change to data volume, architecture or input signals raises κ by more than about 0.02 past a minimum amount of data. Tokens not yet sampled hold the missing part, and averaging four hindsight branches with the predictor reaches κ = 0.98 at N = 1.

**Does post-training change routing predictability?**
Per step, post-training lengthens routing memory in all 6 families that release several stages, and ρ(1) rises from the base model to the first post-trained stage and then holds. Request-level captured share moves by at most about 0.02 between neighboring stages, and a fitted predictor transfers only within post-training.

**Do I need a GPU to reproduce the paper?**
No for figures and tables, which redraw on CPU from `results/` in about 12 s. Yes for new fork captures and predictor training.

**Which models are covered?**
OLMoE-1B-7B-0125-Instruct, DeepSeek-V2-Lite-Chat, Instella-MoE-16B-A3B-SFT and -Think, Moonlight-16B-A3B-Instruct, Kimi-Linear-48B-A3B-Instruct, Ling-mini-2.0, gpt-oss-20b and -120b, Inkling-2-Mini, Qwen3-30B-A3B-Instruct-2507 and -Thinking-2507, Qwen3-Next-80B-A3B-Instruct, GLM-4.5-Air, GLM-4.5 and MiMo-V2.6-Flash, from 6.9B to 355B parameters. DeepSeek-V3-Base and DeepSeek-R1-Zero (671B) extend the ceiling and linear-predictor results.

**Is there an arXiv version?**
Pending. The blog post and PDF above are the paper of record until the arXiv ID is announced.

---

## ⚠️ Known Issues

- NumPy 2.0 or newer is required, since `moerp.composition` uses `np.bitwise_count`.
- Numba writes its compilation cache next to `moerp/cache.py`. On a read-only install, set `NUMBA_CACHE_DIR` to a writable folder.
- On Windows, run the commands without a `PYTHONPATH=.` prefix, which `pip install -e .` makes unnecessary.
- Newer models need a recent `transformers` release, and Inkling-2-Mini needs a specific build. `collect/models.yaml` gives the details per model.

---

## 📄 Citation

If you find this work, code or results useful, please cite:

```bibtex
@misc{dong2026moeroutingpredictability,
  title  = {How Predictable Is Expert Routing in {MoE} Models?},
  author = {Dong, Daize and Sun, Ximeng and He, Shwai and Di, Huanwei and Li, Ang and Wang, Hongyi and Liu, Jiang},
  year   = {2026},
  month  = dec,
  note   = {Technical report},
  url    = {https://daizedong.github.io/posts/2026/12/moe-routing-predictability/}
}
```

`CITATION.cff` drives the "Cite this repository" button on GitHub.

---

## ⚖️ License

The code is under the MIT License (see `LICENSE`). The prompts and the trained predictors carry the terms on their Hugging Face cards, and the licenses of the upstream datasets and source models apply.
