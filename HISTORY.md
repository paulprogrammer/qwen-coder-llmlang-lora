# Project history

A running log of what changed, why, and what it did to the scores, so a later reader can tell which changes earned their keep. Entries are oldest first. Commits are on `paul/llmlang-lora-harness`; use `git log --grep` with the subject if a rebase has changed the hashes. Generated numbers live in [results/REPORT.md](results/REPORT.md).

How to read the scores: greedy pass@1, no language spec in the prompt, unless a line says otherwise.

- **Final (36 tasks)** is sealed. Only totals are ever inspected, so it is the number to trust.
- **A (55 functions)** started as a holdout. Training data has been designed around its failures since round 2, so it is a development set and flatters every run after v1.
- **B (30 programs)** is real llmlang test programs graded by output.

## Scoreboard

| Run | Examples | llmlang graded with | Final | A | B | HumanEval+ | MBPP+ | LCB | Val loss |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B untrained | - | 2.0.3 | 0/36 | 0/55 | 0/30 | 59.1 | 55.8 | 18.9 | - |
| 1.5B v1 | 817 | 1.1.1 | - | 6/55 | 6/30 | 57.9 | 57.7 | 16.8 | 0.504 |
| 1.5B v2-corpus | 852 | 2.0.3 | 0/36 | 4/55 | 7/30 | - | - | - | 0.516 |
| 1.5B v2-full | 1,938 | 2.0.3 | 6/36 | 18/55 | 9/30 | 63.4 | 57.9 | 15.8 | 0.460 |
| 1.5B v3-order | 1,938 | 2.0.3 | 2/36 | 21/55 | 8/30 | - | - | - | 0.461 |
| 1.5B v3-loops | 2,178 | 2.0.3 | 6/36 | 25/55 | 9/30 | 63.4 | 59.8 | 16.8 | 0.465 |

## 2026-12-22: Harness and baselines

**Problem.** Qwen2.5-Coder has never seen llmlang, and there was no way to measure that.

- Built the eval harness (hidden tests run through the real compiler), Python regression benchmarks, the data pipeline, and the trainer. `0c69bd2` `b729a35` `14ead69` `7678dd8`
- Baselines: both the 1.5B and the 7B solve nothing without the spec. With the full spec in the prompt the 7B solves 2 of 55. `6f563e4` `a3201bd`
- Distilling from the untrained 7B was abandoned after a 46-task pilot solved 5.

## 2026-12-22: Round 1, real code only (1.5B v1)

- Added Holdout B and rebuilt training data from compile-verified pieces of real code, plus repair examples from the negative compiler tests. `a27bfd1` `dd4765b` `ba25d30`
- Result: A 0 to 6 of 55, B 0 to 6 of 30. `d8e9e0d`
- Lesson: most failures were things the data never taught (modulo, strings, money, stdlib names). Adding the spec to the prompt made the trained model worse.
- Incident: test timeouts left 19 orphaned processes spinning. Timeouts now kill the process group. `6d03894`

## 2026-12-22 to 12-23: Round 2, llmlang 2.0 and synthetic data (v2-corpus, v2-full)

- llmlang 2.0 made `%` modulo and moved money to `💰`, turning the model's strongest wrong habit into the right answer. The project now pins and builds its own compiler. `ea9c7ab` `a9085ca`
- Wrote the sealed final set. `4f7d775`
- Added 806 Python functions translated mechanically to llmlang, each checked against the original, and 140 hand-written targeted examples. `e0c01e5`
- Result: synthetic data did the work. Same recipe without it scored 0 of 36 on the final set, with it 6 of 36. `ef9e19c`
- Found upstream: `💰19.99` compiled to 19.9899 (fixed in 2.0.1); test functions named `t0`, `tname`, `stdout`, or `stderr` broke `llmlang test` (llmlang #34, fixed in 2.0.2).
- Incident: the charger was negotiating 50 W and the battery ran flat mid-run. Runs are now resumable and a guard stops them at 25%. `3957bc9`

## 2026-12-23: Round 3, helper order and integer loops (v3-order, v3-loops)

- Problem: 58 of 159 answers with a helper called it with the wrong number of arguments, and none of those passed. The translated examples defined the caller first, so the model had to commit to a count before writing the parameters. Real llmlang code defines helpers first.
- Reordered synthetic examples helpers-first and added 240 verified integer loops. `6053fe3`
- Result: wrong counts fell from 58 of 159 to 15 of 133, and A rose from 18 to 25. The final set stayed at 6 of 36, so the A gain is at least partly teaching to the test. `f13b080`
- Found upstream: the compiler accepted calls with the wrong argument count and read undefined memory (llmlang #35, fixed in 2.0.3). That fix exposed a real bug in the spearmint identity service, also fixed.
- All v2 and v3 runs were regraded on 2.0.3. `e15abd7`

## 2026-12-23: Round 4, first 7B (7b v1)

- Same recipe as v3-loops, on data rebuilt after the identity fix (2,186 examples). Checkpoints every 40 steps, validation set pinned. `de8d076` `a8e692a`
- Training: 58 minutes, 6.3 GiB peak VRAM, validation loss 0.401 (best 1.5B: 0.465).
- Incident avoided: the perplexity step would have loaded 15 GB of 16-bit weights on an 8 GB card. It now falls back to 4-bit. `5a3bcb3`
- Incident: `llmlang test` caches every test binary and never evicts, which filled the 18 GB `/tmp` quota during this round's benchmarks. The harness now disables that cache. Results are checked for disk errors before they are reported.
- Results: pending.

## 2026-12-23: Source annotations, ahead of round 5

- Problem: the untrained 7B wrote our task descriptions, and about a quarter of those sampled were vague or wrong.
- llmlang, llmlang-docs, and spearmint now carry `// Prompt:` hints per file and per function. The data builder prefers them; in a trial build they describe 701 of 737 real-code training examples. `95356c3` `dc4da8c`
- Sampled hints matched the code in every case checked. No hint text reaches an answer, and no Holdout B file reaches training.
- llmlang-docs moved to the 2.0 syntax at the source, so `lib/syntax.py` now only rewrites the hand-written `mod` helpers in rosetta 02, 05, 06, and 08 to `%`. Held-out text is unchanged by either edit.
- The newest llmlang rejects unterminated strings, which exposed badly escaped failure messages in our harness. Fixed; grades are unaffected.
