---
license: mit
library_name: pytorch
pipeline_tag: other
tags:
  - arxiv:2612.13265
  - mixture-of-experts
  - moe
  - expert-routing
  - routing-prediction
  - expert-prefetching
  - expert-caching
  - expert-offloading
  - llm-inference
base_model:
  - allenai/OLMoE-1B-7B-0125-Instruct
  - deepseek-ai/DeepSeek-V2-Lite-Chat
  - deepseek-ai/DeepSeek-V3-Base
  - deepseek-ai/DeepSeek-R1-Zero
  - amd/Instella-MoE-16B-A3B-SFT
  - amd/Instella-MoE-16B-A3B-Think
  - moonshotai/Moonlight-16B-A3B-Instruct
  - moonshotai/Kimi-Linear-48B-A3B-Instruct
  - inclusionAI/Ling-mini-2.0
  - openai/gpt-oss-20b
  - thinkingmachines/Inkling-2-Mini
  - Qwen/Qwen3-30B-A3B-Instruct-2507
  - Qwen/Qwen3-30B-A3B-Thinking-2507
base_model_relation: adapter
datasets:
  - DaizeDong/moe-routing-predictor-prompts
---

# MoE Routing Predictors

Trained expert routing predictors from **"How Predictable Is Expert Routing in MoE Models?"** by Daize Dong, Ximeng Sun, Shwai He, Huanwei Di, Ang Li, Hongyi Wang, and Jiang Liu (AMD, Rutgers University, and University of Maryland).

- Paper: [arXiv:2612.13265](https://arxiv.org/abs/2612.13265)
- Blog post: [How Predictable Is Expert Routing in MoE Models?](https://daizedong.github.io/posts/2026/12/moe-routing-predictability/)
- Code: [DaizeDong/moe-routing-predictability](https://github.com/DaizeDong/moe-routing-predictability)
- Prompts: [DaizeDong/moe-routing-predictor-prompts](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts)

A Mixture-of-Experts (MoE) model selects $k$ of its $E$ experts in every MoE layer for every token. Each predictor in this repository reads what a frozen MoE model has computed up to decoding step $t$ and gives, for every MoE layer and every expert, the probability that the expert is selected at step $t+N$, which we call lead $N$. The probabilities are multi-label inclusion probabilities, not a softmax. The predictors never change the MoE model and run beside it on CPU.

## Repository Layout

| Path | Contents |
|---|---|
| `heads/<model>/<predictor>-N<N>/` | One predictor per folder, with `config.json` and `model.safetensors`. There are 551 predictors in all. |
| `pipelines/<model>/` | The complete frozen parameters of the linear predictor for each model (`parameters.safetensors` and `config.json`), which turn raw signals into the inputs of `linear-stack` predictors. |
| `code/` | The CPU runtime (`release_runtime.py`, `release_linear.py`) and feature capture (`release_features.py`, `release_linear_features.py`, `release_source_capture.py`). Runtime dependencies are PyTorch and safetensors. |
| `prompts/` | A copy of the prompt dataset, identical to [DaizeDong/moe-routing-predictor-prompts](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts). |
| `results/e14_small_models/` | Per-layer ceiling (`rho.csv`), routing memory (`memory.csv`) and linear predictor scores (`linear.csv`) of the six further models. |
| `EVALUATION.md`, `LINEAR_VALIDATION.json` | The definition of every held-out field in `config.json`, and an independent replay of every linear predictor. |
| `MANIFEST.json`, `SHA256SUMS` | Byte counts and SHA256 hashes of every file. |

No decoding paths, sampled branches or base-model weights are included.

## Predictors

The folder name of a predictor gives its type and lead. Each type is one of the four predictors of the paper, a distilled student, or an ablation of the paper's data study.

| Folder Name | Predictor in the Paper | Input |
|---|---|---|
| `linear-stack-N<N>` | Linear predictor (ridge regression over all signal families) | Fitted probability vectors of the signal families, in the order history, router score, transition, hidden, next-token, attention |
| `nonlinear-scale-full-mlp-N<N>` | Streaming MLP | The current state and a window of recent routing |
| `nonlinear-scale-full-tf1-N<N>` | Streaming Transformer | One layer attending over the history of hidden states and their routing |
| `arch-v1-N<N>` | Searched Transformer | Input layers, window length and the next-token distribution as chosen by the search for each model and lead |
| `distill-linear`, `distill-mlp8`, `distill-mlp16`, `distill-tf32`, `distill-last32`, `distill-last64` | Distilled students | Past routes with moving averages, and for `last32` and `last64` a fixed 64-dimensional projection of the final hidden state |
| `nonlinear-scale-small_*`, `nonlinear-data-curve-*` | Data ablations of the streaming MLP and streaming Transformer | As above. `data-curve-7k`, `14k` and `max` train on 7k, 14k and 18.9k decoding paths, `native` after one pass and `equal` with the update count of the largest set. |

The best predictor of the paper is the searched Transformer at $N = 1$, the better of the streaming MLP and streaming Transformer at $N = 2$ and $4$, and the linear predictor at $N = 16$. `config.json` marks the selected neural predictor at each lead with the role `best`.

## Source Models

Every predictor belongs to one source model at one revision. Load that model at the revision recorded in `config.json` under `source_model`, because another revision changes the states the predictor reads.

| Folder | Source Model | Predictors |
|---|---|---|
| `olmoe` | OLMoE-1B-7B-0125-Instruct | Linear predictor at $N = 1$ |
| `deepseek-v2-lite` | DeepSeek-V2-Lite-Chat | Linear predictor at $N = 1$ |
| `DeepSeek-V3-Base` | DeepSeek-V3-Base | Linear predictor at $N = 1, 2, 4, 16$ |
| `DeepSeek-R1-Zero` | DeepSeek-R1-Zero | Linear predictor at $N = 1, 2, 4, 16$ |
| `Instella-SFT` | Instella-MoE-16B-A3B-SFT | All types |
| `Instella-Think` | Instella-MoE-16B-A3B-Think | All types |
| `Moonlight-Instruct` | Moonlight-16B-A3B-Instruct | All types |
| `kimi-linear` | Kimi-Linear-48B-A3B-Instruct | Linear predictor at $N = 1$ |
| `ling-mini` | Ling-mini-2.0 | Linear predictor at $N = 1$ |
| `gpt-oss-20b` | gpt-oss-20b | Linear predictor at $N = 1$ |
| `inkling-mini` | Inkling-2-Mini | Linear predictor at $N = 1$ |
| `Qwen3-Instruct-2507` | Qwen3-30B-A3B-Instruct-2507 | All types |
| `Qwen3-Thinking-2507` | Qwen3-30B-A3B-Thinking-2507 | All types |

"All types" covers the five fully analyzed checkpoints of the paper. There, the linear predictor is available at $N = 1, 2, 4, 8, 16, 32, 64$ and the neural predictors at $N = 1, 2, 4, 16$.

## How to Use

```python
import sys, torch
sys.path.insert(0, "code")
from release_runtime import Head

head = Head("heads/Instella-SFT/arch-v1-N1")
shape = head.config["input_features"]["shape"]
features = torch.randn(1, shape[1], shape[2], dtype=torch.float16)
probabilities = head.predict(features)                          # [batch, L, E]
expert_ids = head.select(probabilities, budget_multiplier=1)    # [batch, L, k]
```

The neural predictors read the residual stream entering each MoE layer, after the attention residual addition and before the post-attention norm. `release_features.FeatureCapture` shows the hooks at that point, the feature order, the top-50 next-token embedding, and the route history of the students. `select` returns the experts with the highest probabilities, at a budget of $\min(mk, E)$ per layer.

```python
from release_linear import LinearPipeline

pipeline = LinearPipeline("pipelines/Instella-SFT")
# signals = release_linear_features.observations(pipeline, ...), see its docstring
family_vectors = pipeline.families(signals, N=1)
probabilities = Head("heads/Instella-SFT/linear-stack-N1").predict(family_vectors)
```

The linear predictor reads raw signals of the source model, namely router logits and routes, attention over the prefix, projected hidden states, the top-50 next-token probabilities and the input embedding. `release_linear_features` and `release_source_capture` capture these signals with hooks. The Qwen3 linear predictors also read greedy draft tokens from Qwen/Qwen3-0.6B, as recorded under `auxiliary_models` in their `pipelines` config.

## Held-Out Results

Results are measured on held-out forks, where each fork point is sampled into eight branches. The **ceiling** $\rho(N)$ is the share of routing variance at lead $N$ that the past fixes. The **captured share** $\kappa$ of a predictor is the fraction of the ceiling it reaches, and the share of routing variance it explains is $R^2 = \rho\kappa$. **Top-$k$ recall** is the fraction of the router's $k$ experts among the predictor's $k$ highest-scoring experts.

On the five fully analyzed checkpoints, the best predictor reaches $\kappa = 0.55$ at $N = 1$, 0.39 at $N = 2$, 0.26 at $N = 4$, and 0.35 at $N = 16$. One step ahead it names about 70% of the selected experts, where a perfect predictor would name about 95%.

**Linear Predictor One Step Ahead.** Values from the paper for every source model in this repository.

| Source Model | Captured Share κ (Linear, N = 1) | Top-$k$ Recall (Linear, N = 1) |
|---|---:|---:|
| OLMoE-1B-7B-0125-Instruct | 0.46 | 66% |
| DeepSeek-V2-Lite-Chat | 0.33 | 53% |
| DeepSeek-V3-Base | 0.17 | 33% |
| DeepSeek-R1-Zero | 0.15 | 34% |
| Instella-MoE-16B-A3B-SFT | 0.40 | 60% |
| Instella-MoE-16B-A3B-Think | 0.39 | 61% |
| Moonlight-16B-A3B-Instruct | 0.52 | 69% |
| Kimi-Linear-48B-A3B-Instruct | 0.23 | 42% |
| Ling-mini-2.0 | 0.27 | 46% |
| gpt-oss-20b | 0.51 | 70% |
| Inkling-2-Mini | 0.36 | 60% |
| Qwen3-30B-A3B-Instruct-2507 | 0.46 | 65% |
| Qwen3-30B-A3B-Thinking-2507 | 0.49 | 67% |

**Fields in `config.json`.** The field `held_out.kappa` is the share of routing variance the predictor explains, which is $R^2 = \rho\kappa$ in the paper's notation. Dividing it by the ceiling $\rho(N)$ gives the captured share $\kappa$. The `held_out.recall` fields give top-$k$ recall at budgets of $k$, $2k$, $4k$ and $8k$. In `results/e14_small_models/linear.csv` the same quantity is the column `kappa`, and the column `capture` is the captured share $\kappa$. `EVALUATION.md` gives the exact estimators.

## Training

Predictors learn from full decoding paths of the training prompts, kept separate from the forks. Train and test are split by whole prompts. The main runs train on 1,400 decoding paths per model, hyperparameters are fixed on a validation split of the training prompts, and each configuration is trained once with a single seed. The neural predictors use binary cross-entropy. The linear predictor is ridge regression with no training randomness. The students are distilled from the best neural predictors. `config.json` records the seed of every trained predictor.

## Scope of Use

Each predictor belongs to one checkpoint at one revision. A predictor fitted before post-training transfers poorly to the post-trained checkpoint, even within one model family. The ceiling falls from about 0.9 at $N = 1$ to about 0.18 at $N = 64$, so no predictor is accurate far ahead. The predictors learned from the prompt mix of the companion dataset, and other domains, languages or system prompts can shift their probabilities.

## Integrity

`MANIFEST.json` lists the path, byte count and SHA256 of every file in the release, and `SHA256SUMS` covers the same files plus `MANIFEST.json`. Check a download with `sha256sum -c SHA256SUMS`.

## License

The predictors and the bundled code are released under the MIT License. Each source model keeps its own license, which governs the use of that model.

## Citation

```bibtex
@article{dong2026moeroutingpredictability,
  title         = {How Predictable Is Expert Routing in {MoE} Models?},
  author        = {Dong, Daize and Sun, Ximeng and He, Shwai and Di, Huanwei and Li, Ang and Wang, Hongyi and Liu, Jiang},
  journal       = {arXiv preprint arXiv:2612.13265},
  year          = {2026},
  url           = {https://arxiv.org/abs/2612.13265},
  eprint        = {2612.13265},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```
