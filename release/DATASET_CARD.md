---
license: [cc0-1.0, odc-by]
task_categories: [text-generation]
language: [en]
tags: [code, llmlang]
size_categories: [1K<n<10K]
configs:
- config_name: default
  data_files:
  - {split: train, path: train.jsonl}
  - {split: validation, path: val.jsonl}
---

# llmlang instruction data

Little public llmlang code exists, so code models cannot write it. This set pairs plain-English requests with [llmlang](https://github.com/paulprogrammer/llmlang) answers: 2,736 for training and 33 for validation. It trained the Qwen2.5-Coder 7B adapter at [aviancer/qwen2.5-coder-7b-llmlang-lora](https://huggingface.co/aviancer/qwen2.5-coder-7b-llmlang-lora).

## Fields

- `messages`: system prompt, request, and answer
- `family`: the kind of example (see below)
- `source`: the file or generator it came from (`pepperminto-enhanced` is the local folder name for [spearmint](https://github.com/paulprogrammer/spearmint))
- `license`: the terms for that row

| Family | Training rows | What it is |
|---|---|---|
| `function`, `module`, `program` | 1,265 | Code from llmlang, llmlang-docs, and the spearmint services |
| `translated` | 806 | Python functions translated to llmlang and checked against the original |
| `targeted` | 280 | Hand-written, 140 examples each included twice |
| `loops` | 240 | Generated integer loops |
| `repair` | 136 | Broken code and its compiler error, with a minimal fix |
| `port` | 9 | Programs ported from another language |

## Quality and limits

- Answers were compiled before inclusion. Translated, targeted, and loop examples also passed tests.
- Some requests were written by a 7B model describing the code. In a reviewed sample of 26, about three quarters were accurate.
- It covers llmlang at commit `9710ed9`.

## Do not train on the benchmark

The test tasks are in the [GitHub repository](https://github.com/paulprogrammer/qwen-coder-llmlang-lora), in `eval/`. They are not in this set, and training functions that matched or closely resembled them were removed. Keep them out of anything built from this data, or its scores will mean nothing.

## License

- Rows marked `CC0-1.0` are the work of Paul Williams and are dedicated to the public domain. They include the `.llm` files under `services/` in spearmint, which are new code and not translated from the project it was forked from. The rest of spearmint remains under AGPLv3.
- Rows marked `ODC-BY-1.0` are derived from [self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) by BigCode, licensed under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Keep that credit if you reuse them.
