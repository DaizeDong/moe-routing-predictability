---
pretty_name: MoE Routing Predictor Prompts
license: other
license_name: mixed-source-licenses
license_link: https://huggingface.co/datasets/DaizeDong/moe-routing-predictor-prompts/blob/main/licenses.md
task_categories:
  - text-generation
language:
  - en
  - zh
size_categories:
  - 1K<n<10K
source_datasets:
  - openai/gsm8k
  - google-research-datasets/mbpp
  - code-search-net/code_search_net
  - HuggingFaceH4/ultrachat_200k
  - shibing624/alpaca-zh
  - qiaojin/PubMedQA
tags:
  - arxiv:2612.13265
  - mixture-of-experts
  - moe
  - expert-routing
  - routing-prediction
  - llm-inference
configs:
  - config_name: default
    data_files:
      - split: train
        path: prompts.parquet
---

# MoE Routing Predictor Prompts

The 1,000 prompts of the five fully analyzed checkpoints in **"How Predictable Is Expert Routing in MoE Models?"** by Daize Dong, Ximeng Sun, Shwai He, Huanwei Di, Ang Li, Hongyi Wang, and Jiang Liu (AMD, Rutgers University, and University of Maryland).

- Paper: [arXiv:2612.13265](https://arxiv.org/abs/2612.13265)
- Blog post: [How Predictable Is Expert Routing in MoE Models?](https://daizedong.github.io/posts/2026/12/moe-routing-predictability/)
- Code: [DaizeDong/moe-routing-predictability](https://github.com/DaizeDong/moe-routing-predictability)
- Trained predictors: [DaizeDong/moe-routing-predictors](https://huggingface.co/DaizeDong/moe-routing-predictors)

## What the Prompts Are For

The paper measures how much of a Mixture-of-Experts (MoE) model's future expert routing its past already fixes. Each prompt is passed through the chat template of Instella-MoE-16B-A3B-SFT, Instella-MoE-16B-A3B-Think, Moonlight-16B-A3B-Instruct, Qwen3-30B-A3B-Instruct-2507 and Qwen3-30B-A3B-Thinking-2507, and decoded at temperature 0.8 with top-p 0.95. At decoding steps 16, 64 and 256, the decoding path is forked into eight branches of up to 64 steps. The spread of expert routes across the branches of one fork point is the part decided by future sampling, and the spread across fork points is the part the past fixes. Train and test are split by whole prompts. The predictors in [DaizeDong/moe-routing-predictors](https://huggingface.co/DaizeDong/moe-routing-predictors) learn from decoding paths of the training prompts and are scored on forks of the test prompts.

The rows are in the original experiment order. The split named `train` is only the loading label of the file and does not mark the training prompts of the experiments. The dataset holds prompts only, with no decoding paths, routes or prediction labels.

## Composition

| Source | Domain | Rows | Text Included |
|---|---|---:|---|
| GSM8K (`openai/gsm8k`, main, train) | math | 207 | Yes |
| GSM8K rewritten as a JSON function call | structured | 34 | Yes |
| MBPP (`google-research-datasets/mbpp`, full, train) | code | 84 | Yes |
| CodeSearchNet (`code-search-net/code_search_net`, Java, JavaScript and Go, train) | code | 155 | No, ID and hash only |
| UltraChat 200k (`HuggingFaceH4/ultrachat_200k`, test_sft) | conversation | 208 | No, ID and hash only |
| Alpaca-zh (`shibing624/alpaca-zh`, train), in Chinese | instruction | 208 | No, ID and hash only |
| PubMedQA (`qiaojin/PubMedQA`, pqa_labeled, train) | medical | 104 | No, ID and hash only |

The text of 325 rows is included. For the other 675 rows, `text` is null because the source terms do not clearly allow redistribution, and `retrieve.py` rebuilds the text from the original source.

## Fields

| Field | Meaning |
|---|---|
| `id` | Prompt ID, for example `input-00234`. `prompt_ids.json` lists all IDs in order. |
| `text` | The user turn before any chat template, or null when the source text is not redistributed. |
| `domain`, `lang` | Domain of the prompt and its ISO 639-1 language code. |
| `source_dataset`, `source_config`, `source_split`, `source_index`, `source_file` | The source record the prompt was taken from. |
| `original_license`, `redistributable` | The source license and whether its text is included here. |
| `text_sha256` | SHA256 of the UTF-8 prompt text, given for every row. |
| `verified_retrieval_revision`, `source_revision_status` | A source revision checked against every prompt hash. The original collection did not pin revisions. |
| `transform`, `parent_prompt_id` | The rewrite applied to a derived GSM8K row and the ID of its parent row. |

## Text Construction

GSM8K rows join the question and answer with a newline, MBPP rows join the task text and the reference code, and both are stripped at the outer boundary. The 34 structured rows wrap such a GSM8K text and the ID of its parent row as the arguments of a `solve_math` JSON function call. The included text is byte-for-byte the text the models saw, with no redaction or normalization.

To rebuild the text of every row from the pinned sources, install pyarrow and run

```bash
python retrieve.py --cache ./source-cache --output ./retrieved.jsonl
```

The script checks each recovered prompt against `text_sha256`. The terms of each original source apply to retrieved text.

## Licenses

Each row keeps the license of its source, so there is no single license for the whole dataset. Text is included only for the two sources whose licenses allow redistribution. `licenses.md` and `licenses.csv` give the full table with pinned evidence links, and `ATTRIBUTION.md` gives the attribution of each included source.

| Source | License | Text Included |
|---|---|---|
| GSM8K and derived rows | MIT. The notice is kept in `GSM8K-LICENSE.txt`. | Yes |
| MBPP | CC-BY-4.0. Credit Google Research and Austin et al. (2021). | Yes |
| CodeSearchNet | Licenses of the original code repositories, not given per example | No |
| UltraChat 200k | MIT label with an upstream statement of research and educational use only | No |
| Alpaca-zh | Conflicting declarations of CC-BY-4.0 and CC-BY-NC-4.0 for research only | No |
| PubMedQA | MIT label with the rights of the underlying abstracts unspecified | No |

These license decisions are conservative and grant no rights beyond those of the original sources. Prompts from public sources can contain personal information or arbitrary code, so review them for your intended use.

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
