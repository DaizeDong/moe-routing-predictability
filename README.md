# How Predictable Is Expert Routing in MoE Models?

Code, aggregated results, and trained predictors for the paper **"How Predictable Is Expert Routing in MoE Models?"** by Daize Dong<sup>1,2</sup>, Ximeng Sun<sup>1</sup>, Shwai He<sup>3</sup>, Huanwei Di<sup>2</sup>, Ang Li<sup>3</sup>, Hongyi Wang<sup>2</sup>, and Jiang Liu<sup>1</sup> (<sup>1</sup>AMD, <sup>2</sup>Rutgers University, <sup>3</sup>University of Maryland), published on 2026-12-08.

Blog post: <https://daizedong.github.io/posts/2026/12/moe-routing-predictability/>

Trained predictors: [DaizeDong/moe-routing-predictors](https://huggingface.co/DaizeDong/moe-routing-predictors). Prompts: [DaizeDong/moe-routing-predictor-prompts](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts).

Many parts of a Mixture-of-Experts (MoE) system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. The paper asks how much of a model's future computation is already decided by its past. This repository holds the estimators, the predictors, the aggregated results behind the numbers of the paper, and the code that measures a new model.

## Findings

Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the remainder depends on tokens not yet sampled; and (3) prediction pays off on the edge and when planned over windows of tokens, saving 12% to 14% of modeled decode time when caching experts for a single user over a slow link.

## Measures

- **Ceiling ρ(N).** The share of routing variance N steps ahead that the past fixes. We decode a prompt to a fork point and sample K = 8 branches from that state. Spread within a fork measures sampling noise, and spread across fork means, corrected for that noise, sets the ceiling. At N = 0 the ceiling equals one. The median next-token ceiling ρ(1) across the sixteen MoE models is about 0.90, with every one of them between 0.86 and 0.95, and the median ρ(64) is 0.175.
- **Routing Memory τ.** The number of steps for the mutual information between the decoding state at a fork point and each expert's activation to fall by a factor of e above its floor. It ranges from 6.9 to 15.5 steps across the sixteen MoE models.
- **Captured Share κ.** The fraction of the ceiling a concrete predictor reaches, κ = 1 − E‖q − q̂‖² / σ_b², with the sampling noise of the branch mean removed from the error. The share of routing variance a predictor explains is R² = ρκ. On the five fully analyzed checkpoints the best predictor reaches κ = 0.55 at N = 1, 0.39 at N = 2, 0.26 at N = 4, and 0.35 at N = 16, where the linear predictor leads.
- **Modeled Decode Time.** The time per decode step from an event-level replay of a per-layer expert cache under a roofline cost model, with the predictor's own cost charged against the savings. At batch size one on a 25 GB/s link, prediction-driven eviction saves 12% of modeled decode time with a next-step predictor and 14% with a 16-step predictor, against the better of LRU and LFU.

Intervals are 95% bootstrap intervals over prompts. Every fork of a prompt stays on one side of the train and test split.

## Repository Layout

| Path | Contents |
|---|---|
| `moerp/` | The library. It holds the fork estimator for the ceiling ρ(N), perfect-predictor recall and routing memory (`ceiling`), the frozen scorer and captured share with bootstraps over prompts (`scoring`), router reconstruction and the router lens (`router`), expert-cache replay (`cache`, needs numba), the cost model (`cost_model`), batch composition and the B^(-1/2) slope fit (`composition`), and the loader and inference API for trained predictors (`predict`, needs torch). |
| `measure_ceiling.py` | One command from fork captures of one model to `rho.csv`, `recall.csv`, `information.csv` and `memory.csv` (CPU). |
| `collect/` | Prompt pool and sample, fork generation with vLLM, and teacher-forced replay with router hooks. The only GPU steps of the ceiling measurement. See `collect/README.md`. |
| `predictors/` | Step-level predictors. It holds feature capture, the linear predictor (ridge regression over all signal families), the streaming MLP and streaming Transformer, the searched Transformer, the distilled students, and the reports that score them on held-out forks. See `predictors/README.md`. |
| `results/` | The small aggregated tables behind the numbers of the paper, including per-model values for all sixteen MoE models. See `results/README.md`. |
| `figures/make_all.py` | Redraws the main figures from `results/`. |
| `release/` | Release scripts. These are the one-click `publish.py`, the Google Scholar and JSON-LD head tags (`site_meta.py`), the crawler check (`robots_check.py`), the cross-posting files (`crosspost.py`), and the Zenodo steps (`zenodo.md`). See `release/README.md`. |
| `release/hf/` | Hugging Face model and dataset cards (`MODEL_CARD.md`, `DATASET_CARD.md`), the upload script for the trained predictors (`upload_hf.py`) and the Collection script (`hf_collection.py`). |
| `tests/test_ceiling.py` | The estimator checks of the original analysis (CPU, seconds). |

Raw routing traces and fork captures are not in the repository. They take tens of gigabytes per model and can be regenerated with `collect/` and `predictors/`. The trained predictor weights are on the Hugging Face Hub (see below).

## Install

Python 3.10 or newer.

```bash
pip install -e .                 # moerp with numpy, scipy, pandas, matplotlib, numba
pip install -r requirements.txt  # adds torch, transformers and vllm for the GPU steps
```

NumPy 2.0 or newer is required (`moerp.composition` uses `np.bitwise_count`). Numba writes its compilation cache next to `moerp/cache.py` unless `NUMBA_CACHE_DIR` is set.

## Redraw the Main Figures

From the repository root, on CPU, in under a minute:

```bash
python figures/make_all.py                  # writes figures/out/*.svg and *.pdf
python figures/make_all.py --png --only fig_ceiling
```

`--results` (default `results`) and `--out` (default `figures/out`) change the input and output folders. The estimator checks run with:

```bash
PYTHONPATH=. python tests/test_ceiling.py
```

## Measure a New Model

The ceiling and the routing memory need only the fork captures. No predictor has to be trained.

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

Step 4 writes `results_new/<name>/` (change with `--out`) and prints ρ(N) for all layers and the routing memory τ. Run `--limit 3` on steps 2 and 3 first as a smoke test. `collect/README.md` covers sharding, multi-GPU models and per-model notes.

The N = 0 target is recomputed from the stored raw router logits. Softmax routers (Qwen3, OLMoE, DeepSeek-V2, gpt-oss) need nothing more. Sigmoid routers with a score-correction bias (DeepSeek-V3 style, such as Moonlight, Instella, Ling and Kimi-Linear) also need that bias as an `[L, E]` array and the group-limited routing settings from the model config:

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

The captured share of a predictor needs the predictor code in `predictors/`. The cache and batching results use `moerp.cache` and `moerp.composition` on the predictor outputs. `predictors/README.md` maps each number of the paper to the script and table row that produces it.

## Use the Trained Predictors

The trained predictors are in the Hugging Face model repository [DaizeDong/moe-routing-predictors](https://huggingface.co/DaizeDong/moe-routing-predictors), with one folder per predictor under `heads/<model>/<predictor>-N<N>/` and a small runtime under `code/`. Its model card lists every source model with its pinned revision, the held-out results of each predictor, and the exact feature capture. The prompts are in the Hugging Face dataset [DaizeDong/moe-routing-predictor-prompts](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts).

```python
from huggingface_hub import snapshot_download
import sys, torch

root = snapshot_download("DaizeDong/moe-routing-predictors", allow_patterns=["code/*", "heads/Instella-SFT/arch-v1-N1/*"])
sys.path.insert(0, f"{root}/code")
from release_runtime import Head

head = Head(f"{root}/heads/Instella-SFT/arch-v1-N1")
shape = head.config["input_features"]["shape"]
features = torch.randn(1, shape[1], shape[2], dtype=torch.float16)
probabilities = head.predict(features)                          # [batch, L, E]
expert_ids = head.select(probabilities, budget_multiplier=1)    # [batch, L, k]
```

The neural predictors read the residual stream entering each MoE layer. `release_features.FeatureCapture` in the same `code/` folder shows the capture hooks and the feature order, and the model card describes the inputs of the linear predictor.

## Citation

```bibtex
@misc{dong2026moeroutingpredictability,
  title  = {How Predictable Is Expert Routing in {MoE} Models?},
  author = {Dong, Daize and Sun, Ximeng and He, Shwai and Di, Huanwei and Li, Ang and Wang, Hongyi and Liu, Jiang},
  year   = {2026},
  month  = dec,
  howpublished = {Blog post},
  url    = {https://daizedong.github.io/posts/2026/12/moe-routing-predictability/}
}
```

See also `CITATION.cff`.

## License

MIT. See `LICENSE`.
