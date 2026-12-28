# qwen-coder-llmlang-lora

Fine-tuning Qwen2.5-Coder to write [llmlang](https://github.com/paulprogrammer/llmlang), with a compiler-graded benchmark and everything needed to repeat the work.

## Problem

Code models do not know llmlang. Untrained Qwen2.5-Coder 7B solves none of the tasks here from memory. Putting the 10,900-token language specification in the prompt barely helps, and it takes context away from the actual work. There is also little llmlang to learn from: the public code in three repositories comes to about 275,000 tokens.

This repository tests whether direct training on that small corpus fixes the problem, and measures how far the results can be trusted.

## Results

Percent of tasks where the model's first answer compiles and passes hidden tests:

| Model | Holdout A (55 functions) | Holdout B (30 programs) | Final set (36 functions) |
|---|---|---|---|
| Untrained 7B | 0 | 0 | 0 |
| Untrained 7B, spec in the prompt | 4 | 3 | not tested |
| Trained 7B v3, no spec, mean of three seeds | 59 | 40 | 40 |
| Trained 7B v3, no spec, range over seeds | 53 to 69 | 40 to 40 | 36 to 42 |

Every run is in [results/REPORT.md](results/REPORT.md). The reasoning behind each round, including the mistakes, is in [HISTORY.md](HISTORY.md).

What the evidence supports:

- Training works, by a margin far beyond run-to-run noise.
- The 7B beats the 1.5B on the same recipe, and two epochs beat one.
- A trained model scores better on Holdout A without the specification in its prompt than with it.

What it does not support:

- Differences of a few tasks between runs. Three seeds of one recipe differ by up to 9 of 55 on Holdout A, so the gains from v1 to v2 to v3 are unproven, and so is the choice between two and three epochs.
- Claims about large models. Only Qwen2.5-Coder 1.5B and 7B were tested.
- Claims about large programs. The tasks are single functions and small programs.
- Independence. The language, the tasks, and the training data share an author, and Holdouts A and B guided the choice of training data. The final set did not, and is reported only as totals.

The model behind these results is at [aviancer/qwen2.5-coder-7b-llmlang-lora](https://huggingface.co/aviancer/qwen2.5-coder-7b-llmlang-lora), and its training data is at [aviancer/llmlang-instruct](https://huggingface.co/datasets/aviancer/llmlang-instruct).

### Token cost

`scripts/token_density.py` compares nine equivalent programs in six languages. llmlang takes more tokens than every other language tested: 1.37 times Go, 1.67 times Python. Existing tokenizers were not trained on it, and it is also longer in characters.

`scripts/service_context.py` looks at working sets instead. The spearmint tickets service needs 14,000 tokens of llmlang in context, against 17,100 across 18 files for the Node.js backend it replaced. A model that needs the specification loses that advantage. This compares single-file services with a layered monolith, and the feature sets differ.

## Approach

```mermaid
flowchart LR
    A[llmlang, llmlang-docs, spearmint] --> B[build_units.py<br/>slices that compile]
    N[Negative compiler tests] --> R[build_repairs.py<br/>verified fixes]
    P[Public Python functions] --> T[translate_pool.py<br/>verified translations]
    H[Hand-written and generated] --> W[targeted.py, loops.py]
    B --> F[build_sft.py]
    R --> F
    T --> F
    W --> F
    F --> G[train_lora.py<br/>4-bit QLoRA]
    G --> I[eval/run_all.sh]
```

The 7B v3 training set has 2,736 examples:

| Source | Examples | How it is checked |
|---|---|---|
| Functions, modules, and programs from the three repositories | 1,265 | Each slice compiles |
| Python functions translated to llmlang | 806 | Compiles, passes the original asserts, matches the Python on generated inputs |
| Hand-written, for weak areas (140, each used twice) | 280 | Compiles and passes tests |
| Generated integer loops | 240 | Same checks as the translations |
| Compiler error and minimal fix | 136 | The original fails with the expected code, the fix compiles |
| Ports from the rosetta programs | 9 | Taken from working programs |

- Prompts: most repository examples use the `// Prompt:` comments in the source. The local 7B described the rest (`scripts/describe_units.py`). Answers contain no prompt comments.
- Isolation: a training function is dropped if it shares a name with a holdout function, or is at least 85% similar to one. Anything that depends on it goes too.
- Training: rank 32 on all seven linear projections, micro-batch 1 with 16 accumulation steps, sequence length 2048, loss on the answers only. Prompts never include the specification.

## Benchmarks

| Benchmark | What it measures | Source |
|---|---|---|
| Holdout A | 55 hand-written functions with hidden tests | `eval/llmlang/tasks.yaml` |
| Holdout B | 30 programs: the model writes the functions, the original `main` runs them, and output must match exactly | `eval/programs/` |
| Final set | 36 sealed functions. Look at totals only, and never tune against it | `eval/final/tasks.yaml` |
| Held-out perplexity | Prediction of real llmlang left out of training | `data/heldout/` |
| Python benchmarks | Optional, with `--general`. Not a goal | evalplus, LiveCodeBench |

Reference solutions are verified against their own tests. Some wrong function bodies still pass Holdout B, so treat a pass there as evidence for the whole program and weaker evidence for each function. All models run through one llama.cpp server, and a base model and its fine-tune share a quantization (1.5B: Q8_0, 7B: Q4_K_M).

## Reproducing it

You need Linux, an NVIDIA GPU with 8 GB, podman with GPU access, [uv](https://docs.astral.sh/uv/), and whatever llmlang needs to build. Check out the sources as siblings of this repository, at the commits behind the 7B v3 results:

```bash
git clone https://github.com/paulprogrammer/llmlang ../llmlang
git clone https://github.com/paulprogrammer/llmlang-docs ../llmlang-docs
git clone https://github.com/paulprogrammer/spearmint ../pepperminto-enhanced   # the scripts expect this name
git -C ../llmlang-docs checkout ceb85b4
git -C ../pepperminto-enhanced checkout 5ff808b60
```

The llmlang commit is pinned in `data_src/llmlang.commit`, and the scripts build it in `work/` without touching your checkout.

```bash
scripts/setup.sh                      # Python environment, tools, base models, datasets, compiler
# --published needs the compiler pin of commit f0c419d: check that commit out first
scripts/build_data.sh --published     # about 90 seconds; prints the checksums to compare
eval "$(scripts/build_compiler.sh)"   # put the pinned compiler on PATH

# Untrained baseline
B=models/Qwen2.5-Coder-7B-Instruct
scripts/to_gguf.sh $B models/gguf/base.Q4_K_M.gguf Q4_K_M
eval/run_all.sh my-base models/gguf/base.Q4_K_M.gguf $B --4bit

# Train (about 75 minutes on an RTX 5070 Laptop), then benchmark (about 16 minutes)
uv run python train/train_lora.py --model $B --out runs/my-run --epochs 2 --save-steps 40
scripts/to_gguf.sh runs/my-run/merged models/gguf/my-run.Q4_K_M.gguf Q4_K_M
eval/run_all.sh my-run models/gguf/my-run.Q4_K_M.gguf runs/my-run/merged --4bit
uv run python scripts/report.py
```

Expect scores within the seed range above; training is not deterministic across machines. `scripts/compare_seeds.py` compares repeat runs. Without `--published`, `build_data.sh` adds four translations that a since-fixed quoting bug in the harness had rejected.

`scripts/round*.sh` are the exact commands of past rounds, kept as a record. `distill/` holds an early self-distillation pilot that solved 5 of 46 tasks. None of its output is in the training data.

### Environment notes

- Some distributions package a `llama-server` built for AMD GPUs, which ignores the NVIDIA card. `scripts/serve.sh` uses the official CUDA container instead.
- PyTorch does not support the newest Python versions, so the project pins 3.12 through uv.
- 8 GB of VRAM holds one model at a time. Stop the server (`podman rm -f llm-serve`) before training.

## Training on Modal

`cloud/modal_train.py` trains on a rented GPU and brings back only the adapter. Everything else stays local. It needs the Modal CLI (`uv tool install modal`), a logged-in account with a payment method, and a spending limit set in Modal, since usage beyond the included credits is billed.

```
modal run cloud/modal_train.py --run timing --max-steps 10       # about 5 cents
modal run --detach cloud/modal_train.py --run my-run --epochs 2
modal volume get qwen-coder-lora runs/my-run/adapter runs/my-run/
uv run python train/merge_adapter.py runs/my-run/adapter models/Qwen2.5-Coder-7B-Instruct runs/my-run/merged
```

After a detached run, check `modal container list`. An idle container keeps billing until it exits. `modal app stop <app-id>` ends it.

## Licensing

The code here is licensed under WTFPL or 0BSD, at your option (see [LICENSE](LICENSE)). The copyright holder of llmlang offers the copied test programs under the same terms. Material from elsewhere:

| Material | Origin | Upstream license |
|---|---|---|
| Holdout B programs (`eval/programs/tasks.json`), and the negative tests behind `data_src/negative_fixes.yaml` | llmlang | GPLv3 with a runtime exception |
| One Holdout B program | llmlang-docs | CC0 |
| Training data built locally | llmlang, llmlang-docs, spearmint, self-oss-instruct | GPLv3, CC0, AGPLv3, and the dataset's own terms |
| Base models | Qwen2.5-Coder | See each model card |

The training set and the model weights are not in this repository.
