# Fork Data Collection

These scripts produce the raw routing data behind the ceiling and routing-memory results: for each prompt, one sampled decoding path (the trunk), eight sampled branches at three fork points, and the experts every branch token was routed to. They are the only GPU steps in the release. Everything downstream runs on CPU from the files written here.

| File | Purpose |
| --- | --- |
| `build_prompts.py` | Builds the prompt pool from public datasets (`pool`) and draws the stratified 1,000-prompt sample (`select`). CPU only. |
| `fork_generate.py` | Samples the decoding path and the branches with vLLM. |
| `fork_capture.py` | Replays each branch in Hugging Face Transformers with router hooks and saves routes, candidate scores and fork states. |
| `integrity.py` | Per-file checks used by the capture, and a CPU audit of a finished model folder. |
| `models.yaml` | Eleven of the sixteen chat MoE models (the five fully analyzed checkpoints and the six further models) with Hugging Face repo ids and the pinned revisions of the original run. gpt-oss-120b, GLM-4.5, GLM-4.5-Air, Qwen3-Next-80B-A3B-Instruct and MiMo-V2.6-Flash have no entry yet. |
| `models.py` | Resolves a `models.yaml` key to its repo id and revision. |
| `instella_vllm.py` | vLLM registration shim for Instella-MoE, which vLLM does not support natively. Loaded automatically. |

## Design

- **Prompts.** Each prompt is a single user turn rendered with the model's own chat template.
- **Trunk.** Temperature 0.8, top-p 0.95, up to 256 tokens.
- **Forks.** At t in {16, 64, 256}, K = 8 branches of up to 64 tokens each start after exactly t trunk tokens. EOS ends a sequence. A fork is skipped when the trunk is shorter than t, or has exactly t tokens and ended with EOS.
- **Seeds.** Each prompt has a stable seed sha256(`20261105|<id>`), and the branches at fork t use seed + t. Draws therefore do not depend on sharding or batch composition, and an interrupted run resumes where it stopped. `--engine-seed` restores the single engine seed of the first collection pass.
- **Replay.** Every branch is replayed in one teacher-forced forward pass over `prompt_ids + trunk_ids[:t] + branch` with no KV cache. Hooks on each MoE router recompute the selection the way the model does it. They store the top-k experts, the k+4 best candidates with their scores, and, at the fork state, the router input, raw router logits and the pre-FFN residual stream.
- **Dispatch Check.** The recomputed top-k is compared with the experts the model actually selected, read from the router output and, where the experts module receives them, from the dispatch call. Softmax routers that return logits are also compared bit for bit. The counts are written to `manifest.json`, and `--validate` stops at the first mismatch. The original collection had zero mismatches.

## Requirements

- Python 3.10 or newer with `pip install -e ".[gpu]"` from the repository root, which installs PyTorch, Transformers, vLLM, PyYAML and `datasets` (only for `build_prompts.py pool`).
- The original run used vLLM 0.10.1 with Transformers 4.x. Instella needs the bundled shim, tensor parallel size 1, and eager mode (both set automatically).
- Model weights are downloaded from the Hugging Face Hub at the pinned revision, or read from a local directory passed as `--model`.

## Run One Model End to End

All paths below are defaults relative to the working directory. Run the commands from `collect/`, or pass explicit paths.

```bash
# 1. Prompt pool and sample (CPU, needs network access to the Hugging Face Hub).
python build_prompts.py pool                      # writes data/inputs/inputs.jsonl
python build_prompts.py select                    # writes data/fork/prompt_ids.json

# 2. Trunk and branches (GPU).
python fork_generate.py --model Moonlight-16B-A3B-Instruct
#   writes data/fork/Moonlight-16B-A3B-Instruct/shard-00.gen.jsonl

# 3. Teacher-forced replay with router hooks (GPU).
python fork_capture.py --model Moonlight-16B-A3B-Instruct \
    --data data/fork/Moonlight-16B-A3B-Instruct/shard-00.gen.jsonl --validate
#   writes data/fork/Moonlight-16B-A3B-Instruct/shard-00/<id>.npz and manifest.json

# 4. Audit (CPU).
python integrity.py --model-dir data/fork/Moonlight-16B-A3B-Instruct
```

Add `--limit 3` to steps 2 and 3 for a smoke test. To split one model over several GPUs, run steps 2 and 3 once per shard with `--shard i/n` and a separate `CUDA_VISIBLE_DEVICES`; each shard writes its own `shard-XX` folder, and the audit reads them all. For models that do not fit on one GPU, pass `--tp 2` to `fork_generate.py` and expose two GPUs to `fork_capture.py`, which spreads layers with `device_map="auto"`.

`--model` accepts a `models.yaml` key, a Hugging Face repo id, or a local directory. Any MoE model with a per-layer router module (`mlp.gate`, `mlp.router` or `block_sparse_moe.gate`) should work. If the router is of a kind the recorder does not know, the dispatch check reports mismatches or unobserved rows rather than silently storing wrong routes.

## Prompt Sample

The pool is built from GSM8K, MBPP, CodeSearchNet, WikiText-103, UltraChat 200k, Alpaca-zh, arXiv summarization, CNN/DailyMail, LexGLUE ECtHR, PubMedQA, FLORES-200 (13 languages), PG-19, and derived structured and tool-call formats, with seed 20261104 and 32 to 8,000 tokens per prompt under the Qwen3 tokenizer. Synthetic control rows are added but never sampled for forks.

The sample draws 1,000 prompts with quotas proportional to (domain, language) and seed 20261105. The original draw used a fixed list of candidate IDs (non-control prompts) that is not rebuilt here; a list like it can be passed with `--eligible`. Without it, every non-control row is a candidate. The source datasets are not pinned to revisions, so a rebuilt pool can differ from the original. The 1,000 prompts of the original run, with their IDs, are in the Hugging Face dataset [DaizeDong/moe-routing-predictor-prompts](https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts).

## Output Layout

```
data/
  inputs/inputs.jsonl, summary.json          prompt pool
  fork/prompt_ids.json                       the 1,000 sampled IDs
  fork/<model>/shard-XX.gen.jsonl            one line per prompt: prompt_ids, trunk_ids, trunk_finish,
                                             branches {t: [{token_ids, finish}] x 8}, skipped, seed
  fork/<model>/shard-XX/<id>.npz             one file per prompt (arrays below)
  fork/<model>/shard-XX/manifest.json        layers, experts, top_k, router kind, files, validation counts
  fork/<model>/audit.json                    coverage, errors, SHA-256 per file
```

Arrays in `<id>.npz`, with L MoE layers, E experts, top-k k, hidden size d, branch length n:

| Key | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `prompt_ids`, `trunk_ids` | (P,), (T,) | int32 | Chat-templated prompt and sampled trunk. |
| `fork_<t>_hidden` | (L, d) | float16 | Router input at the fork state (the t-th trunk token). |
| `fork_<t>_logits` | (L, E) | float32 | Raw router logits at the fork state. |
| `fork_<t>_residual` | (L, d) | float16 | Pre-FFN residual stream at the fork state. |
| `b<t>_<b>_tokens` | (n,) | int32 | Branch tokens; index 0 is token t+1. |
| `b<t>_<b>_topk` | (n, L, k) | uint8 | Selected experts. |
| `b<t>_<b>_indices` | (n, L, k+4) | uint8 | The k+4 best candidates by router score. |
| `b<t>_<b>_scores` | (n, L, k+4) | float16 | Their router scores, descending. |

Router scores are the softmax for softmax routers (Qwen3, OLMoE, DeepSeek-V2), the group-masked sigmoid plus correction bias for DeepSeek-V3-style routers (Moonlight, Instella, Ling, Kimi-Linear), sigmoid plus bias for Inkling, and the softmax of the affine router logits for gpt-oss. For looped models (Inkling) L counts layer visits, not physical layers.

## Approximate Cost

Per model and 1,000 prompts, about 1.8 million tokens are sampled (256 trunk plus 3 x 8 x 64 branch tokens per prompt, fewer when forks are skipped). On one data-center GPU vLLM generates roughly 900 to 1,800 tokens per second for these 3B-active models, so generation takes about 0.3 to 0.6 GPU-hours. The replay reads every branch with its full prefix, about 24 forward passes per prompt, which is roughly 30 million tokens at a mean prompt length near 1,000. At a few thousand tokens per second it takes about 2 to 4 GPU-hours, and it dominates the cost. In the original study the six newer models took between 0.4 and 4.7 GPU-hours each with their own sampler. Storage is about 2 to 5 GB of NPZ files per model.

Memory: the 16B models fit on one 64 GB-class GPU. The 30B Qwen3 models need about 61 GB of BF16 weights, so use one 80 GB GPU or two smaller ones. Kimi-Linear-48B needs two 80 GB GPUs.

## Notes on the Eleven Models

The other five models of the paper (gpt-oss-120b, GLM-4.5, GLM-4.5-Air, Qwen3-Next-80B-A3B-Instruct and MiMo-V2.6-Flash) were collected with the same design but have no `models.yaml` entry yet. Pass their Hugging Face repo id to `--model` to try them.


- The five fully analyzed checkpoints (group `fork10` in `models.yaml`) were collected with exactly these scripts.
- The six further models (group `newer`) were originally collected by a separate Hugging Face sampler with the same design: the same prompts, forks, branch count, horizon, temperature, top-p and per-prompt seeds. Running them here measures the same quantities, but the random draws differ.
- gpt-oss-20b ships MXFP4 experts. The original replay used BF16 weights dequantized on CPU, and Transformers also dequantizes when no MXFP4 kernel is available.
- Inkling-2-Mini needs a Transformers build that contains its model code and BF16 weights converted from the native checkpoint. See the note in `models.yaml`.
