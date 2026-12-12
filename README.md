<div align="center">

# How Predictable Is Expert Routing in MoE Models?

[![arXiv](https://img.shields.io/badge/arXiv-2612.13265-b31b1b.svg)](https://arxiv.org/abs/2612.13265) [![Paper](https://img.shields.io/badge/Paper-Blog-0d6b5d.svg)](https://daizedong.github.io/posts/2026/12/moe-routing-predictability/) [![PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://daizedong.github.io/posts/2026/12/moe-routing-predictability/moe-routing-predictability.pdf) [![HF Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Predictors-yellow.svg)](https://huggingface.co/DaizeDong/moe-routing-predictors) [![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Prompts-yellow.svg)](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Daize Dong](https://daizedong.github.io/), [Ximeng Sun](https://sunxm2357.github.io/), [Shwai He](https://shwai-he.github.io/), [Huanwei Di](https://openreview.net/profile?id=~Huanwei_Di1), [Ang Li](https://www.ang-li.com/), [Hongyi Wang](https://hwang595.github.io/), [Jiang Liu](https://joellliu.github.io/)**

*AMD &nbsp;•&nbsp; Rutgers University &nbsp;•&nbsp; University of Maryland*

</div>

<p align="center">
  <img src="assets/teaser.png" width="800" alt="Left, one decoding path forking into sampled branches. Right, the ceiling of routing predictability for 16 chat MoE models, falling from about 0.90 at the next token to about 0.18 at 64 tokens.">
</p>

## Introduction

How much of a model's future computation is already decided by its past? We measure it on expert routing in 16 Mixture-of-Experts (MoE) models. At a decoding step we fork 8 sampled branches that share their history, so the spread between branches is what sampling decides and the rest is fixed by the past. The share fixed by the past is the **ceiling** of any predictor that only sees the past.

- About 90% of expert activation is predictable for the next token, and about 18% after 64 steps.
- A trained predictor recovers about half of the next-token ceiling. The remainder depends on tokens not yet sampled.
- The same experts keep returning, so expert usage over a 64-token window stays about as predictable as the next token.
- For a single user on a slow link, caching experts with predicted routes saves 12% to 14% of modeled decode time. Batched serving gains little.

## News

- **2026/12** Paper, code, results, trained predictors and prompts released.

## Installation

```bash
git clone https://github.com/DaizeDong/moe-routing-predictability && cd moe-routing-predictability
pip install -e .            # CPU: figures, tables, analysis
pip install -e ".[gpu]"     # GPU: new fork captures and predictor training
```

## Quickstart

Redraw a paper figure and print the per-model table from the released results, on CPU in a few seconds:

```bash
python figures/make_all.py --only fig03_ceiling --png   # writes figures/out/fig03_ceiling.{svg,pdf,png}
python -m moerp.summary                                 # prints Table 2 and the medians
python figures/make_all.py --png                        # all 13 figures, about 12 s
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) maps every figure, table and headline number to its command and file in `results/`.

## Trained Predictors

All predictors are in [DaizeDong/moe-routing-predictors](https://huggingface.co/DaizeDong/moe-routing-predictors), one folder per source model, predictor and lead `N`:

- **Linear predictor** (`linear-stack-N<N>`). Ridge regression over all signal families, for all 13 source models.
- **Streaming MLP** (`nonlinear-scale-full-mlp-N<N>`). Reads the current state and a window of recent routing.
- **Streaming Transformer** (`nonlinear-scale-full-tf1-N<N>`). One layer attending over the history of hidden states and their routing.
- **Searched Transformer** (`arch-v1-N<N>`). Shape searched for each model and lead, the best predictor at `N = 1`.
- **Distilled students** (`distill-*`). Low-latency predictors distilled from the best neural predictor.

The three neural predictors and the students cover the five fully analyzed checkpoints (Instella-MoE-16B-A3B SFT and Think, Moonlight-16B-A3B-Instruct, Qwen3-30B-A3B Instruct and Thinking 2507). The [model card](https://huggingface.co/DaizeDong/moe-routing-predictors) lists every folder, the data ablations and the source-model revisions.

```python
from huggingface_hub import snapshot_download
import sys, torch

root = snapshot_download("DaizeDong/moe-routing-predictors", allow_patterns=["code/*", "heads/Instella-SFT/arch-v1-N1/*"])
sys.path.insert(0, f"{root}/code")
from release_runtime import Head

head = Head(f"{root}/heads/Instella-SFT/arch-v1-N1")
probabilities = head.predict(torch.randn(1, 128, 12288, dtype=torch.float16))  # [batch, layers, experts]
expert_ids = head.select(probabilities, budget_multiplier=1)                   # [batch, layers, k]
```

The [model card](https://huggingface.co/DaizeDong/moe-routing-predictors#how-to-use) shows how to capture real features from the source model.

## Measure a New Model

The ceiling and the routing memory need only fork captures, with no predictor training. Steps 2 and 3 need GPUs.

```bash
python collect/build_prompts.py pool && python collect/build_prompts.py select      # 1. prompts
python collect/fork_generate.py --model <hf-repo>                                      # 2. decode and fork (vLLM)
python collect/fork_capture.py --model <hf-repo> --data data/fork/<name>/shard-00.gen.jsonl   # 3. replay with router hooks
python measure_ceiling.py --captures data/fork/<name> --model <name> --prompts data/fork/prompt_ids.json  # 4. ceiling and routing memory
```

[collect/README.md](collect/README.md) covers sharding, multi-GPU models and routers with a score-correction bias.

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

## License

The code is under the MIT License. The prompts and the trained predictors carry the terms on their Hugging Face cards.
