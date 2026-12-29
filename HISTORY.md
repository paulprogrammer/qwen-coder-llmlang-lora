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
| 1.5B v3-loops | 2,178 | 92a7e9e | 6/36 | 25/55 | 9/30 | 63.4 | 59.8 | 16.8 | 0.465 |
| 7B untrained | - | 92a7e9e | 0/36 | 0/55 | 0/30 | 83.5 | 67.7 | 36.8 | - |
| 7B v1 | 2,186 | 92a7e9e | **11/36** | 26/55 | 11/30 | 78.7 | 66.7 | 30.5 | 0.401 |
| 7B v2 (source prompts) | 2,217 | 92a7e9e | **13/36** | 31/55 | 9/30 | - | - | - | 0.413 |
| 7B v2, one epoch | 2,217 | 92a7e9e | 8/36 | 22/55 | 9/30 | - | - | - | 0.408 |
| 7B v3 (string, `sf`, money examples) | 2,736 | 8086005 | **15/36** | 38/55 | 12/30 | - | - | - | 0.376 |
| 7B v3, three epochs (Modal) | 2,736 | 8086005 | 8/36 | 34/55 | 13/30 | - | - | - | 0.458 |
| 7B v3, seed 1 (Modal) | 2,736 | 8086005 | 15/36 | 31/55 | 12/30 | - | - | - | 0.388 |
| 7B v3, seed 2 (Modal) | 2,736 | 8086005 | 13/36 | 29/55 | 12/30 | - | - | - | 0.377 |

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
- Result: the final set went from 6 of 36 (best 1.5B) to 11 of 36, and from 16 to 41 of 180 on sampled answers. Holdout A barely moved (25 to 26), which fits the view that the 1.5B's A score was inflated by data aimed at it. `d662713`
- Wrong helper argument counts are nearly gone: 8 of 175 answers.
- Cost: Python scores fell for the first time (HumanEval+ 83.5 to 78.7, LiveCodeBench 36.8 to 30.5). Validation loss bottomed at 0.381 near the end of epoch 1 and drifted up to 0.401, so a one-epoch run is worth testing.
- The test cache fix and the upstream report: `dbd8bba`, llmlang #65. One of 1,872 saved answers across both 7B runs was hit by the full disk; it was regraded.

## 2026-12-23: Source annotations, ahead of round 5

- Problem: the untrained 7B wrote our task descriptions, and about a quarter of those sampled were vague or wrong.
- llmlang, llmlang-docs, and spearmint now carry `// Prompt:` hints per file and per function. The data builder prefers them; in a trial build they describe 701 of 737 real-code training examples. `95356c3` `dc4da8c`
- Sampled hints matched the code in every case checked. No hint text reaches an answer, and no Holdout B file reaches training.
- llmlang-docs moved to the 2.0 syntax at the source, so `lib/syntax.py` now only rewrites the hand-written `mod` helpers in rosetta 02, 05, 06, and 08 to `%`. Held-out text is unchanged by either edit.
- The newest llmlang rejects unterminated strings, which exposed badly escaped failure messages in our harness. Fixed; grades are unaffected.

## 2026-12-23: Round 5, 7B with source prompts (7b v2)

- Question: how much do accurate task descriptions help? The model, recipe, and epochs match round 4. The data differs in three ways: descriptions come from the source hints, nine units and nine repair fixes are new, and llmlang moved to 92a7e9e.
- Built from llmlang 92a7e9e, llmlang-docs ceb85b4, spearmint 5ff808b60. 2,217 examples, 772 of them (training and validation, before length filtering) described by source hints. `0396f93`
- Every translated, loop, targeted, and corpus example and every reference answer was rechecked on 92a7e9e. No earlier pass count changed when 7B v1, the untrained 7B, and 1.5B v3-loops were regraded on it.
- Caught before training: the filter for `^0`-style variables was reading comments, so a prompt that mentioned `^` dropped all 22 functions of the quantum simulator. It now looks at code only.
- The validation examples also changed descriptions, so validation loss is not comparable with round 4.

### Goal clarified: llmlang only

- Paul's direction: Python scores are not a goal. The Python benchmarks are now opt-in (`eval/run_all.sh --general`), starting with round 5's evaluation. Earlier Python numbers stay in the scoreboard as history and should not steer decisions.
- 7B v1 failures on Holdout A, for planning the next data pass: of 55 functions, 20 were never solved in six tries and 17 were solved only sometimes. String scanning and building, loop logic, and invented stdlib names account for most of them.

### Round 5 results

- Final set: 11 to 13 of 36 greedy, 41 to 55 of 180 sampled. Holdout A: 26 to 31 of 55 greedy, 134 to 150 of 275 sampled. Holdout B: 11 to 9 of 30 (3 gained, 5 lost).
- Wrong helper argument counts fell from 8 of 175 answers to 1 of 160 on Holdout A.
- Per-task sign-flip permutation test, v1 against v2 (sampled answers for the final set and A, greedy for B):
  - final net 14 tasks up 13 down 4 two-sided p 0.106
  - llmlang net 16 tasks up 18 down 10 two-sided p 0.301
  - holdout_b net -2 tasks up 3 down 5 two-sided p 0.724
  - final+A net 30 tasks up 31 down 14 two-sided p 0.073
- One training run per arm, and the data also gained a few units and repairs, so the change cannot be credited to the prompts alone.
- Validation loss was again lowest at the end of epoch 1 (0.379 at step 140) and ended at 0.413. Two rounds now show the same shape, so one epoch is the next recipe change to test.

## 2026-12-23: Round 6, one epoch (7b v2-1ep)

- Question: does the second epoch overfit? Both 7B runs had their lowest validation loss at the end of epoch 1. Same model, data (`data/sft/train.jsonl`, 2,217 examples), compiler pin, and seed as round 5. Only `--epochs` changed, which also shortens the learning-rate schedule.

### Queued for the data pass after it: llmlang `1995ab2`

- 16 new example programs covering string parsing and building, and money. All compile and run on the pinned compiler, and the compiler source is unchanged since 92a7e9e.
- Trial build: 175 functions and 166 modules, all 175 functions described by source prompts. Three functions that overlap test tasks, and everything that calls them, are filtered out.
- None of the 16 becomes a whole-program example: 13 exceed the 1,300-token code limit and the other 3 contain an overlapping function.
- llmlang `315b14b` adds 13 shorter programs (about 100 lines each) and money multiplication and division: 97 functions, all with prompts, 21 of them using `💰*` or `💰/`. All compile, run, and assert their own results.
- The whole-program limit was 1,300 tokens, which rejected every one of these programs even though they fit the 2,048-token training window. It is now 1,850. Functions and modules keep the old limit.
- Before the next training run: repeat the 7B memory test, since the longest examples will be longer than in round 5.
- llmlang `f6bc279` adds 4 programs that split text with `sf` (passwd, HTTP headers, INI, Java properties): 28 functions before removing repeated helpers, all with prompts, no overlap with test tasks. 12 are recursive functions that slice strings. 3 of the 4 fit as whole programs.

### Round 6 results: one epoch is clearly worse

- Final set 13 to 8 of 36 greedy, 55 to 30 of 180 sampled (per-task permutation test p = 0.003). Holdout A 31 to 22 of 55. Holdout B unchanged at 9 of 30.
- Final-set compile rate fell from 69% to 50%, and wrong helper argument counts on Holdout A rose from 1 of 160 to 16 of 174.
- Lesson: validation loss does not predict llmlang skill here. One epoch had the slightly lower loss (0.408 against 0.413) and much worse code. Choose recipes by compiled and tested output. The rise in loss during epoch 2 was misread as overfitting.
- Decision: keep two epochs. Three is worth testing.

## 2026-12-23: Cloud training on Modal

- Problem: one 7B run occupies the laptop for an hour, and 14B does not fit in 8 GB.
- `cloud/modal_train.py` runs the unchanged trainer on a rented GPU with the locked packages and returns only the adapter (319 MB). `train/merge_adapter.py` merges it locally. Remerging round 6's adapter that way reproduced all 339 tensors exactly, so cloud and local runs share the same path to the benchmarks.
- Two 10-step tests on an A10 (24 GB): about 4.9 s per optimizer step, against about 13 s on the laptop. Metered cost of all setup and both tests: $0.16, covered by the monthly credit.
- Peak VRAM was 18.8 GiB against 6.1 locally. Unsloth keeps activations in memory instead of recomputing them when the card has room. It can also swap the 4-bit base for int8 on larger cards, which would change the recipe, so the trainer now pins 4-bit. The A10 results were the same with and without the pin, and rounds 4 to 7 all logged 4-bit.
- Projected cost on today's data: roughly $0.75 to $1.00 for two epochs, $1.10 to $1.45 for three.

## 2026-12-23: Round 7, new source examples (7b v3)

- Question: do the 33 new llmlang example programs fix the string, splitting, and money failures? Same recipe as round 5 (two epochs).
- Built from llmlang 8086005, llmlang-docs ceb85b4, spearmint 5ff808b60. 2,736 training examples (up from 2,217) and 38% more answer tokens. Validation set size unchanged at 33.
- All corpus, translated, loop, and targeted examples and all reference answers pass on 8086005, whose compiler source matches 92a7e9e. No held-out task names, Holdout B files, or hint text in training answers.
- Memory test on the 32 longest examples: 6.1 GiB peak.
- Caveat: the new examples were requested after reading Holdout A failures, so A will flatter this run. Judge it on the final set and Holdout B.

## 2026-12-23: Round 8, three epochs, first full Modal run (7b v3-3ep)

- Question: two epochs beat one by a wide margin, so does a third help? Same data files, seed, and 4-bit recipe as round 7. Only `--epochs` differs, apart from the hardware (A10 instead of the laptop GPU).
- Benchmarks run locally after round 7 finishes. The job is limited to 2 hours per attempt with two retries, about $9 at worst.
- Trained in 42 minutes on the A10 (about 4.9 s per step, 18.8 GiB peak) for about $1.10. The container was still up, and billable, shortly after the job ended, so it was stopped by hand and the script now asks Modal to release an idle GPU after 5 seconds.
- Validation loss was lowest at step 140 (0.352) and jumped from 0.379 to 0.481 at the start of epoch 3, ending at 0.458. Round 6 showed that loss is a poor guide to llmlang skill, so the benchmarks decide.

### Round 7 results

- Best run so far on every llmlang test. Against 7B v2: final set 13 to 15 of 36 greedy and 55 to 64 of 180 sampled, Holdout A 31 to 38 of 55, Holdout B 9 to 12 of 30.
- None of the gains is significant alone (per-task permutation p: final 0.35, A 0.29, B 0.55). They all point the same way.
- Final-set tasks solved at least once in five samples rose from 58% to 72%.
- Holdout A string tasks rose from 6 to 9 of 13 greedy, but A was the source of the request for those examples. Money slipped from 5 to 3 of 6.
- Wrong helper argument counts crept up on Holdout A, from 1 of 160 answers to 10 of 182.

### Round 8 results: no benefit from a third epoch

- Against two epochs on the same data: final set 15 to 8 of 36 greedy (1 gained, 8 lost) and 64 to 55 of 180 sampled. Holdout A 38 to 34 of 55 greedy, 163 of 275 sampled for both. Holdout B 12 to 13 of 30.
- The sampled differences are not significant (per-task permutation p: final 0.44, A 1.0), so the fair reading is no better, possibly worse, for 50% more compute. Hardware also differed (A10 against the laptop GPU).
- Decision: two epochs stays the default. 7B v3 is the current best model.
- Individual tasks swing widely between runs (`rev_str` went 6, 1, 0 of 6 across v2, v3, and v3-3ep; `fizzbuzz` 6, 6, 0). No recipe has been trained with more than one seed, so run-to-run noise is unmeasured and may be as large as the recent gains.
- Persistent failures in all three: `csv_field`, `word_count`, dividing money by an integer with `💰/`, and the invented `num to_str`.

## 2026-12-23: Round 9, how noisy is a training run? (7b v3-s1 and v3-s2)

- Question: single tasks swing between runs, and every recipe so far was trained once. How much do scores move when only the seed changes?
- Same data, two epochs, and 4-bit recipe as 7B v3 (seed 3407). Seeds 1 and 2 train in parallel on Modal A10s, and are merged and benchmarked locally.
- The spread across the three seeds is the yardstick for judging earlier and later gains.
- Also filed llmlang #66, a proposal for `///` doc comments carried into `.llmi` interfaces. If adopted, `scripts/repo_prompts.py` must accept both styles.

### Round 9 results: seed noise is large

| 7B v3, two epochs | seed 3407 | seed 1 | seed 2 | mean | std dev | v2 (one run) |
|---|---|---|---|---|---|---|
| Final, greedy (36) | 15 | 15 | 13 | 14.3 | 1.2 | 13 |
| Final, sampled (180) | 64 | 73 | 51 | 62.7 | 11.1 | 55 |
| Holdout A, greedy (55) | 38 | 31 | 29 | 32.7 | 4.7 | 31 |
| Holdout A, sampled (275) | 163 | 141 | 143 | 149.0 | 12.2 | 150 |
| Holdout B (30) | 12 | 12 | 12 | 12.0 | 0 | 9 |

- The round 7 jump on Holdout A (31 to 38) was mostly a lucky seed. Averaged over seeds, the new examples show no gain on A, a small unproven one on the final set (p = 0.33), and a consistent 12 against 9 on Holdout B, where v2 has only one run.
- Yardstick: two single runs need to differ by roughly 30 of 180 on the final sampled score before the gap is clearly more than seed noise. This rests on a spread estimated from three runs, so treat it as rough. Smaller effects need several seeds per recipe.
- Conclusions that survive: 7B beats 1.5B by a wide margin, and one epoch is worse than two (87 against 150 of 275 on A). Doubtful: v1 to v2, v2 to v3, and two against three epochs.
- Eight Holdout A tasks were never solved by any seed in the sampled answers: `isqrt`, `is_pal_num`, `modpow`, `csv_field`, `word_count`, `sum_csv`, `user_age`, `double_qty`.
- Modal cost for both runs: about $1.41. Month to date: $2.70. Hardware also differs between seed 3407 (laptop) and seeds 1 and 2 (A10).

## 2026-12-23: Is llmlang denser than mainstream languages?

- Question: the case for llmlang rests partly on token cost, so the write-up needs a measurement. `scripts/token_density.py` compares the nine rosetta programs in six languages, with comments and blank lines removed.
- Result: llmlang uses more tokens than every other language in the set. With the Qwen2.5 tokenizer it takes 1.67x Python, 1.65x Node.js, 1.50x C#, 1.41x Java, and 1.37x Go. OpenAI's o200k and cl100k tokenizers agree within a few hundredths. It is the smaller version in 2 to 4 of 9 programs, depending on the language.
- Part of the cause is the tokenizer: llmlang averages 2.7 characters per token against 3.6 for Python, because no tokenizer was trained on it. It is also longer in characters (1.05x Java to 1.41x Python), so the tokenizer is only part of it.
- Removing every borrow mark would save 8%, and every `@N` 6%.
- Limits: nine small programs, source files only, no manifests, and no measure of retries or failed attempts. Total tokens to a working program is the comparison that matters, and it has not been run.

### Follow-up: isolation, measured on spearmint

- Argument: a llmlang service sits in one file, so unrelated services can leave the context window. `scripts/service_context.py` checks this against the Node.js backend the services replaced (last present at `775b7c182^` in pepperminto-enhanced).
- Isolation holds. Seven of the eight files are services of 4.0k to 14.3k tokens, and none imports another. Each needs only `spearmint_common`, whose exported signatures take 108 tokens.
- Tickets: 14.0k tokens for the llmlang service plus those signatures, against 17.1k across 18 TypeScript files, or 21.4k with the Prisma schema.
- Total size is about equal: 61.0k tokens of llmlang against 58.5k of TypeScript, with 29 npm dependencies on the Node side. The feature sets differ (129 Node routes, and new multi-tenant features in llmlang), so totals are only indicative.
- An untrained model also needs the 10.9k-token spec, which raises the tickets working set to 24.9k and cancels the saving. Teaching the model the language is what makes the isolation pay.
- Caveat: one service per file is an architectural choice available in any language. Built-in HTTP, SQL, and auth make it natural here, but the comparison is one-file services against a layered monolith.

## 2026-12-23: Cleanup before publication

- README rewritten. It still said synthetic data was unused, and its steps left out the scripts that make 1,326 of the 2,736 training examples, so nobody could have rebuilt the current model from it.
- `scripts/build_data.sh` builds the training data in one command, in about 90 seconds. With `--published` the result matches the 7B v3 file byte for byte.
- A plain rebuild has four more examples. They contain double quotes, and a quoting bug in the harness, fixed since, had rejected them.
- Local paths removed from result files, and the scripts no longer record them. `REPORT.md` now includes the final set. Removed `data/corpus_manifest.json`, left over from a deleted script.
- `LICENSE` now covers the llmlang test programs copied into Holdout B, with their copyright holder's agreement.
- Still open: whether to publish the training data and model.

## 2026-12-23: llmlang pin moved to 9710ed9

- The last four llmlang commits were rewritten to correct the author address, so `8086005` became `9710ed9`. The files are identical. Provenance files from earlier runs keep the old ID.
- Checked by rebuilding: the compiler builds from the new pin, and `build_data.sh --published` still matches the 7B v3 data byte for byte.

## 2026-12-23: Release packages, and a checksum nobody else could match

- Nine training rows recorded an absolute local path in their `source` field, so the published checksum depended on where the repository was checked out. The path is now relative. Prompts, answers, and order are unchanged, so the trained models are unaffected. The 7B v3 training file is now sha256 `1810431d919bf6d4` (was `16011f4d95725e05`).
- `scripts/make_release.py` assembles the model and dataset folders, with cards from `release/`. Each data row carries its license: 806 rows derived from self-oss-instruct are ODC-By, the rest CC0.
- The adapter recorded a local folder as its base model. The release copy names the public one. Checked by loading it: it runs and writes code that compiles.

## 2026-12-23: Fresh-clone test

- Followed the README in an empty folder, with the sources cloned from GitHub. Setup worked, and the 7B v3 training file rebuilt byte for byte once the local path was fixed.
- The untrained 7B scored the same as the published baseline: 0 on every set from memory, 2 of 55 and 1 of 30 with the specification, and identical held-out perplexity (3.463). Compile rates with the specification moved by one task.
- Training was only smoke-tested (3 steps). The test machine already had the system packages and some cached downloads, so a missing system dependency would not have shown up.

## 2026-12-26: Release names and links

- Hugging Face names: model `aviancer/qwen2.5-coder-7b-llmlang-lora`, dataset `aviancer/llmlang-instruct`. The cards and README now link to them and to `https://github.com/paulprogrammer/qwen-coder-llmlang-lora`.
- `scripts/upload_release.py` uploads both as private. Making them public is a separate, manual step.
- Confirmed by the author: the spearmint services under `services/` are new code, with nothing translated from the original Node backend. The 225 training rows taken from them stay CC0.
- The first model upload failed on a dropped connection. The dataset arrived intact, and the model upload was restarted.
- Both Hugging Face repositories are uploaded and private. Every file matches the local package by checksum.

## 2026-12-27: Published

- The GitHub repository and both Hugging Face repositories are public. Checked without logging in: all three pages load, their links work, and the downloaded training file matches the local package by checksum.

## 2026-12-27: Round 10, two larger models (started)

- Question: how much of the 7B's failure rate is model capability? Candidates: Qwen3-Coder-30B-A3B-Instruct and Qwen4-35B-A3B, trained in parallel on Modal RTX PRO 6000 cards. Data, rank (32), learning rate, and epochs match 7B v3.
- Budget: $27.31 of the December credit remained at the start. Self-imposed stop at $25 of new spend. Every job has a time limit and no automatic retries.
- Both are mixture-of-experts models, so the LoRA covers the expert weights too. Qwen4 also gets its linear-attention layers. Thinking is off in training and in benchmarks, and its empty think tags are excluded from the loss.
- Qwen4 trains from Unsloth's prequantized build, where only the experts are 4-bit. The 7B quantized every linear layer.
- Benchmarks run on the laptop with experts in system RAM (`eval/run_moe.sh`), greedy only, with the adapter applied at load time instead of merged. The 7B scores used a merged GGUF.
- These runs change architecture, size, and training vintage together, so they can show how good a result is without isolating why.
- First step: a 10-step paid test of each, plus untrained baselines with and without the specification.
- Qwen3-Coder 30B test: 4.5 s per step, 37.4 GiB peak, under 5 minutes of GPU time. Validation loss went from 2.96 to 1.30 in 10 steps. The LoRA has 1.29 billion trainable weights because it covers every expert (the 7B's has about 80 million). The GGUF adapter loads in llama.cpp and changes the output. The full run was started with a 60-minute limit.
- Qwen4 test: the first attempt failed before training because the locked `transformers` 5.18 does not know the architecture. Its Modal image now uses `transformers` 5.27.0, `trl` 1.15.0, and pinned Unsloth development commits, so the two models are trained with different library versions.
- Untrained Qwen3-Coder 30B: 0 of 55, 0 of 30, and 0 of 36 from memory, with nothing compiling. With the specification: 8 of 55 and 6 of 30, against 2 and 1 for the untrained 7B.
- Qwen4 test: about 5 s per step once compiled, 51.2 GiB peak, 1.88 billion trainable weights, validation loss 1.80 to 1.01 in 10 steps. The adapter loads in llama.cpp and changes the output.
- Full runs started for both models with seeds 3407, 1, and 2. Limits: 60 minutes each for Qwen3-Coder, 75 for Qwen4.
- `provenance.json` records only the first shard's hash for the Qwen4 GGUF, which comes in two files. Both are pinned by `unsloth/Qwen4-35B-A3B-GGUF` revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. Qwen3-Coder uses `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` revision `b17cb02dd882d5b6ab62fc777ad2995f19668350`.
- Untrained Qwen4 35B: 0 of 55, 0 of 30, and 0 of 36 from memory. With the specification: 17 of 55 and 10 of 30. The gain from reading the specification grows with the model (7B: 2 and 1, Qwen3-Coder 30B: 8 and 6), so the case for training over prompting is weaker for stronger models. No frontier model has been tested.
- The three Qwen3-Coder runs finished in 22 to 26 minutes each. For seed 3407, validation loss flattened near 0.35 about halfway through.
- All six runs finished without preemption or failure. Final validation loss: Qwen3-Coder 0.350, 0.351, 0.355 and Qwen4 0.299, 0.332, 0.310 (seeds 3407, 1, 2). The two models tokenize differently, so these are not comparable with each other.
- Qwen3-Coder 30B, seed 3407, from memory: 41 of 55, 19 of 30, 18 of 36. The 7B's three seeds scored 29 to 38, 12, and 13 to 15. The programs gain is far outside the 7B's seed spread. The other two gains need the repeat seeds.
- Adding the specification to the trained model's prompt lowered functions to 32 of 55 and left programs at 19 of 30. The model never saw the specification in training.
- Qwen3-Coder 30B, seed 1: 39 of 55, 19 of 30, 20 of 36.

## 2026-12-27: Compile-and-retry benchmark (built, queued)

- Reason: of the 52 Holdout A and B failures from the first two trained 30B seeds, 32 do not compile, 11 of those from a wrong operand count. Single-attempt scores ignore that a user would see the error and try again.
- `eval/run_retry.py` starts from the saved greedy answers and allows up to three retries, using the prompt format of the training repair examples. A control arm withholds the compiler's message, to separate its value from that of another attempt.
- Only errors from compiling the model's own code are shown, and an answer that compiles is final even if hidden tests fail. One exception for Holdout B: a call to a helper the prompt says is defined below the code is checked against the whole file, because compiling it alone reports a false "unknown function". That can reveal the helper's parameter types.
- Queued: all three seeds of the 7B, Qwen3-Coder 30B, and Qwen4 35B from memory, plus both larger untrained models with the specification. Retry scores are reported separately from the single-attempt headline scores.
- The sealed set is included, totals only. Its failures were not read when deciding to build this.

## 2026-12-27: Qwen3-Coder 30B, three seeds

| From memory, seeds 3407 / 1 / 2 | 55 functions | 30 programs | 36 sealed |
|---|---|---|---|
| Qwen2.5-Coder 7B v3 | 38 / 31 / 29 (mean 32.7) | 12 / 12 / 12 (12) | 15 / 15 / 13 (14.3) |
| Qwen3-Coder 30B | 41 / 39 / 33 (37.7) | 19 / 19 / 19 (19) | 18 / 20 / 15 (17.7) |

- The programs gain is clear: every seed scored 19 against 12. On the other two sets the means are higher but the ranges overlap (functions) or touch (sealed), so with three seeds those gains are likely rather than established.
- With the specification in the prompt the 30B averages 31 of 55 and 16.3 of 30, below its scores from memory.

## 2026-12-27: Qwen4 35B, three seeds

| From memory, seeds 3407 / 1 / 2 | 55 functions | 30 programs | 36 sealed |
|---|---|---|---|
| Qwen2.5-Coder 7B v3 | 38 / 31 / 29 (mean 32.7) | 12 / 12 / 12 (12) | 15 / 15 / 13 (14.3) |
| Qwen3-Coder 30B | 41 / 39 / 33 (37.7) | 19 / 19 / 19 (19) | 18 / 20 / 15 (17.7) |
| Qwen4 35B | 36 / 39 / 39 (38) | 14 / 18 / 20 (17.3) | 23 / 20 / 19 (20.7) |

- Qwen4 beats the 7B on programs and the sealed set at every seed. Against Qwen3-Coder it is ahead on the sealed set and behind on programs, with overlapping ranges, so the two larger models are not separated by this data.
- With the specification in the prompt Qwen4 averages 36 of 55 and 18.3 of 30, about the same as from memory.

## 2026-12-27: llmlang 2.0.4 adds arguments and directory reads

- Ports of command-line tools were blocked by missing arguments and directory listing. Commit `5825d2f` adds an `args` module and directory and entry functions in `io`.
- Checked in a separate build: both new test programs pass, all 55 reference solutions pass, and a small file lister with short and long options works on a 20,000-file directory.
- The pin stays at `9710ed9` until the retry runs finish, so every round 10 score uses one compiler.

## 2026-12-28: retry loop results

Up to three retries, only on answers that fail to compile. The error arm shows the model the compiler message; the control arm only says the answer failed. Totals are over 363 attempts per trained model (three seeds, 121 tasks) and 85 for untrained models with the specification.

| Model | Retried | First try | With compiler error | Control |
|---|---|---|---|---|
| Qwen2.5-Coder 7B, trained | 97 | 177 | 181 | 178 |
| Qwen3-Coder 30B, trained | 70 | 223 | 232 | 226 |
| Qwen4 35B, trained | 80 | 228 | 237 | 233 |
| Qwen3-Coder 30B, untrained, spec | 66 | 14 | 18 | 17 |
| Qwen4 35B, untrained, spec | 48 | 27 | 38 | 33 |

- Trained models: the compiler message fixed 22 of 247 failed compiles (9%), against 9 for the control. Real but small, and nearly all of it lands on the first or second retry.
- Untrained Qwen4 with the specification gained most: programs went from 10 to 18 of 30, against 13 for the control.
- Only 136 of 2,736 training rows (5%) are repairs from a compiler error, so weak use of diagnostics is a plausible cause. That is untested.

## 2026-12-28: compiler pin moved to v2.0.4

- `data_src/llmlang.commit` is now `v2.0.4` (`5825d2f`), which is tagged and public.
- All 121 reference solutions pass, and regrading 1,089 saved answers from the nine trained runs changed no result. Round 10 scores stand under both compilers.
- The training data predates 2.0.4, so no model has seen the `args` module or the directory functions.

## 2026-12-28: three tools ported to llmlang

- `ports/` holds `tsort`, `go-mod-outdated`, and the balance report of `ledger`, checked against the originals on stdout, stderr, and exit status with fixed cases plus random inputs: 1,819, 2,016, and 2,037 cases, no differences left. `ports/README.md` lists what was left out.
- No port ever failed to compile, so the plan to harvest repair examples from the work produced none. The mistakes were all in programs that compiled: an operand missing its `=`, an error message cleared by a call to `program`, and doubled dashes from `opt`.
- Language findings: extra tokens after a complete function body are ignored without a diagnostic (`+ $ n 1 7 8 $ n` compiles and returns `n + 1`); `ju` reads only column-style JSON and returns 0 with no error for a plain object; the `json` module cannot read booleans.
- The ports are not in the training data yet. That needs a choice of which to hold out, and separate license labels.
- Size, in Qwen2.5-Coder tokens without comments: the `tsort` port takes 2,119 against 1,202 for the C file, and `go-mod-outdated` 3,112 against 1,175 for the Go files. The originals lean on helper and table libraries that are not counted, so this overstates the gap, but these ports do not support a claim that llmlang is denser for this kind of tool.
- Speed: on 20,000 transactions the ledger port takes 0.75 s against 0.01 s. On 3,000 modules the `go-mod-outdated` port takes 0.03 s against 0.12 s.

## 2026-12-28: compiler pin moved to v2.0.5

- 2.0.5 (`e51a7c9`) completes the `json` module: `get_bool`, `get_money`, `has`, `is_null`, `get`, `type_of`, the `as_*` extractors, and key iteration with `obj_len` and `obj_key`. Getters now set 404 for a missing key.
- All 121 reference solutions pass, none of the 1,089 regraded answers changed, and the 2,414 distinct training answers give the same compiler result as under 2.0.4.
- The `go-mod-outdated` port now uses `get_bool` in place of its regular expression, which removes one known difference. It matches the original on 2,000 more random inputs, including flags in nested objects.
- Still open: `ju` returns 0 without an error for a plain object, and tokens after a complete function body are ignored without a diagnostic.

## 2026-12-28: llmlang v2.0.6 rejects stray tokens

- 2.0.6 (`ac08b8a`) reports tokens left over after a function body, and `ju` reads plain objects and arrays of objects. The pin is now 2.0.6.
- The new check found hidden mistakes. In llmlang's own tests, 11 files no longer compile. In four of them a check without its leading `.` ended the function early, so every later check was dropped and had never run: `structured_fan_pmap_test`, `structured_par_test`, `typed_channels_test`, and `leak/structured_concurrency_leak`. Repaired copies of those four and of `str_eq_test`, `float_ffi_money_test`, and `typed_params_test` pass, so the features work. The four HTTP files were only compiled. Two llmlang-docs servers have a stray `0` after `rt`.
- Two of our program tasks carried a stray number from those files. It was removed from the hidden harness; prompts and references are unchanged. All 121 references pass.
- Regrading the nine trained runs changed five answers from pass to fail. Qwen2.5-Coder 7B: programs 12/12/12 to 11/11/11, sealed 15/15/13 to 14/15/13. Qwen3-Coder 30B: sealed 18/20/15 to 18/20/14. Qwen4 35B: none. The saved result files keep their original grades, which are the published ones.
- The next dataset is in `data/sft_next`: 2,796 rows against 2,736. It gains 111 rows from the `tsort` and `ledger-balance` ports, 15 from new llmlang tests, and 8 repairs, and loses 74 whose sources no longer compile. Two validation files are among those, so validation falls to 9 rows until llmlang's tests are repaired.
- No model has been trained on it.

## 2026-12-28: 600 repair examples in the retry loop's format

- The pin is now llmlang v2.0.7 (`f7c87a0`), whose test files all compile again. References and regrades match 2.0.6. The stray `0` in the llmlang-docs `03-httpbin` server is still there; `build_units.py` removes it while reading.
- Under 2.0.7, 200 of the answers that the nine trained runs got wrong on sets A and B do not compile. 70 leave extra tokens after a function body and 49 run out of operands, so operand counting is 60% of compile failures.
- The 144 existing repair rows show only broken code and an error. The retry loop also shows the original task, so the models were never trained on its format. That may be part of why retries helped little.
- `synth/break_code.py` makes repairs by breaking verified training answers: 600 rows, weighted like the real failures, with the compiler's own output and the loop's exact prompt. Leftover tokens, dropped operators, and dropped `.` make up 252; missing operands 144; imports, types, argument counts, and others the rest.
- Checked: every fix compiles, every break fails, no row comes from a validation file, and no function shares a name with or is a near copy of a benchmark function, the sealed set included. The build is repeatable.
- `eval/run_retry.py` showed two different line numbers for the 2.0.6 stray-token message on program tasks. Fixed. The recorded retry results predate that message.
- `data/sft_next` now has 3,470 training rows and the full 33 validation rows. Repairs are 21% of it, up from 5%. No model has been trained on it.

## 2026-12-28: llmlang v2.1.0

- The pin is now v2.1.0 (`696ff4b`). All 121 references pass, 1,089 saved model answers grade as they did under 2.0.7, 2,110 training answers compile exactly as before, and the three ports match their originals on all recorded cases.
- Speed, best of five runs with the same source: the ledger port goes from 0.765 s to 0.060 s, and `tsort` from 2.273 s to 0.030 s on its long-chain input. The source did not change; 2.0.8 stopped reference-counting read-only arguments.
- Tokens: rewriting the ports with bare names, optional `@N`, `x.f`, `?!`, and grouped imports cuts them by 20 to 21% (`tsort` 2,119 to 1,696, ledger 5,145 to 4,102, go-mod-outdated 3,083 to 2,434), and all recorded cases still match. A sample of 648 training answers shrinks by 11.8%. The rewrites are a measurement only; ports and training data keep the old style.
- The core spec is 7,961 tokens, down from 11,633 (7,099 as plain text). HTTP, databases, and concurrency are now separate files. Scores recorded "with spec" used the old single file, so a rerun is not comparable to them, and tasks that need HTTP would have to load that part too.
- Two data tools did not cope with the new style. Slicing lost every symbol after the first on a grouped import. The benchmark overlap check compared raw tokens, so 7 of 122 benchmark functions rewritten in the new style passed as new code. Both are fixed, and all 122 are caught. Data built earlier is unaffected, since none of it uses the new style.
- `scripts/build_compiler.sh` named the build after the tag object when given an annotated tag. It now uses the commit.
- The `03-httpbin` workaround is gone; llmlang-docs fixed the file.
- `data/sft_next`: 3,488 training rows and 33 validation rows, audited, untrained.

## 2026-12-28: training data in the 2.1 style, with and without `@N`

- Decision: training answers drop `$` and use the 2.1 forms (`x.f`, `?!`, `ge`/`le`/`ne`, grouped imports). Whether calls should keep their argument count is an open question, because operand counting is the most common failure, so there are two versions to compare: `data/sft_count` keeps `@N`, `data/sft_bare` drops it. Build with `scripts/build_sft.py --style count|bare --out <dir>`.
- `synth/restyle.py` keeps a rewrite only if the old and new code compile to byte-identical object files. Every ordinary answer converted. One repair example, used twice, did not and is left out of both.
- `$` and `@N` remain where a function body starts with a name or call, because the grammar requires them there. In the last inspected build that was nearly all of the 833 `@N` left in the bare version, against 9,353 in the other.
- Prompts still show surrounding declarations as the benchmarks do. Broken code inside repair prompts is converted too. Where dropping the count would have removed the mistake, the broken code keeps its counts.
- `synth/break_code.py` now handles bare names and grouped imports, and adds two mistakes that only exist in 2.1: a body that starts with a bare name or call, and `?` mixed up with `?!`. No model has been observed making these yet, so their share (3% each) is a guess.
- Each version has 3,490 training rows and 33 validation rows, with no benchmark overlap. Answers total 449,236 tokens with counts and 434,704 without.
- Gap: the new library functions barely appear. `dict`, `cmp`, `trim`, padding, and `A` each occur in a handful of answers, so a model trained on this will rarely use them.
- Neither version has been trained on.

## 2026-12-28: Qwen3-Coder 30B on the 2.1-style data, with and without `@N` (running)

- Six runs on Modal: `sft_count` and `sft_bare`, seeds 3407, 1, and 2. Budget ceiling for new spend: $14.18, set by the author. The rate is $4.09 per hour (RTX PRO 6000, 4 cores, 64 GiB). Each job has a 33-minute limit and no retries, so the worst case is about $13.50.
- 1.5 epochs instead of 2, to fit three seeds of each version in the budget. That is 329 steps, against 342 for the v3 runs on their smaller dataset. In the v3 runs, validation loss had flattened by about halfway.
- The question is `count` against `bare`. A difference from v3 would not isolate one cause, because the style, the repair examples, and the training length all changed.
- Scored from memory and with compile-and-retry, by `scripts/round11.sh`. No pass with the specification: 2.1.0 has a different one, so it could not be compared with earlier results.
- Modal prints a warning about kernel 4.19 on every run. It is the kernel their sandbox reports, the three v3 runs had it too, and they finished normally.
- All six runs finished in 24 to 28 minutes each, without failures. New spend: $10.88 of the $14.18 ceiling, leaving about $3.30 of December credit. One launch was refused by Modal's app-creation rate limit and was repeated; starting four at once is too many.
- Final validation loss, seeds 3407, 1, 2: `count` 0.370, 0.402, 0.373; `bare` 0.382, 0.403, 0.388. The answers contain different tokens, so these do not rank the versions.
- A finished detached job can keep its GPU container alive. `cloud/stop_finished.sh` now stops each app once its log reports the job done.

## 2026-12-28: round 11 results, `@N` is worth keeping (Qwen3-Coder 30B)

- Problem: 2.1 makes the argument count on calls optional, and operand counting is the most common compile failure. The question was whether training without `@N` costs accuracy. It does.
- Tasks passed from memory, one attempt, seeds 3407, 1, 2:

| Training data | Functions (55) | Programs (30) | Sealed (36) | Total (121) |
|---|---|---|---|---|
| v3, old style | 41, 39, 33 | 19, 19, 19 | 18, 20, 15 | 78, 78, 67 |
| v4 with `@N` | 38, 38, 35 | 18, 16, 15 | 22, 21, 19 | 78, 75, 69 |
| v4 without `@N` | 34, 39, 31 | 15, 15, 11 | 17, 15, 15 | 66, 69, 57 |

- With `@N` beats without on every seed: 222 against 192 passes in 363 attempts. By task, 37 are better and 14 worse (sign-flip permutation test, p = 0.0008; 95% interval for the gap, resampling tasks, 13 to 48 passes). The gap in answers that compile is also 30. The test covers variation between tasks, and three seeds is a small sample of training runs.
- The count costs 3.3% more answer tokens in the training data. Keep it.
- v4 with `@N` ties v3 (222 against 223), so the 2.1 style, the 600 repairs, and the shorter training brought no measurable gain together. v3 answers compiled slightly more often (290 against 279, p = 0.15). The parts cannot be separated.
- New failure in the 2.1 style: a function body that starts with a bare name or call is read as another parameter (E022). On sets A and B it cost 9 answers with `@N` and 13 without, against 1 in v3. The training answers are correct on this point, and break examples for it were included, so the models are following the general rule into its exception.
- Compile-and-retry, three retries, summed over all six runs: 414 passes at first, 436 with the error shown, 433 when told only that the code does not compile. The 600 repair examples did not make the compiler message useful to the model.

## 2026-12-28: the AMD GPU alone serves the 30B model fastest

- Problem: the 30B model does not fit in 8 GB of VRAM, so its experts run on the CPU and the NVIDIA card sits about half idle. `scripts/time_moe_split.py` timed other splits: four prompts, two at a time, greedy, answers capped at 160 tokens, same model and adapter.

| Setup (Qwen3-Coder 30B Q4_K_M) | Seconds | Writing, tokens/s per request | Reading, tokens/s | Answers matching current |
|---|---|---|---|---|
| Current: CUDA, experts on CPU (run twice) | 16.6, 16.3 | 8.7, 8.8 | 186, 188 | 4/4, 4/4 |
| 8 expert layers moved to NVIDIA | 14.3 | 10.1 | 209 | 3/4 |
| Expert cache on NVIDIA | 27.6 | 4.8 | 226 | 3/4 |
| Expert cache, CPU helps | 27.1 | 4.9 | 184 | 3/4 |
| Vulkan, NVIDIA and CPU | 36.7 | 7.0 | 31 | 4/4 |
| Vulkan, NVIDIA with experts on AMD | 26.0 | 11.5 | 38 | 4/4 |
| Vulkan, AMD Radeon 860M only | 11.8 | 13.7 | 178 | 4/4 |

- AMD alone takes 28% less time than the current setup and leaves the NVIDIA card free. The model already lives in system memory, which the AMD GPU shares, so nothing crosses the PCIe bus.
- One short run per setup, except the current one. Four matching answers do not prove identical scores. Before switching, rerun one saved benchmark on AMD and compare it task by task. Use one setup for all runs in a comparison.
- `scripts/serve_moe.sh` is unchanged.

## 2026-12-29: training examples for rarely shown features

- Problem: of 2,563 distinct training answers, the built-in `map` appears in 7, `flt` in 6, `ju` in 6, `dict` in 5, and `fan` in 3. In round 11 the tasks that need `map`, `flt`, or `ju` failed on every seed with `@N`.
- `synth/coverage.py` adds 288 checked examples: 20 kinds of function over 12 record types, less 9 dropped for overlap with benchmark helpers, and 57 written by hand (`synth/coverage_singles.txt`: strings, money, traps, JSON, dictionaries, `par`, `fan`, channels, small multi-function programs).
- Expected values come from Python or were written by hand. Replacing each of the 529 expected values with a wrong one made its test fail every time.
- `data/sft_v5` is `sft_count` plus two copies of each: 4,066 training rows, 494,688 answer tokens, same 33 validation rows. No existing row changed, so v5 against v4 with `@N` measures the new data alone. Build with `scripts/build_sft.py --style count --coverage 2 --out data/sft_v5`.
- Distinct answers after the change: `map` 49, `flt` 51, `ju` 54, `dict` 32, `fan` 17, `par` 11, `pmap` 11, channels 12.
- The gaps were chosen from failures on the function and program tasks, so gains there are partly by design. The sealed set is the fair test. Its tasks were used only by the automatic overlap filter.
- No model has been trained on it.
- `scripts/serve_moe.sh` now accepts several adapters, applied together at equal strength, and `DEVICE=amd`. `scripts/round12_local.sh` uses both: the average of the three `@N` seeds, then seed 3407 on the AMD GPU.

## 2026-12-29: round 12, averaging adapters does not help, and the AMD GPU is usable

- No training. Qwen3-Coder 30B, one attempt from memory, on functions (55), programs (30), sealed (36):

| Run | Functions | Programs | Sealed | Total (121) |
|---|---|---|---|---|
| v4 with `@N`, seeds 3407, 1, 2 | 38, 38, 35 | 18, 16, 15 | 22, 21, 19 | 78, 75, 69 |
| Those three adapters averaged | 37 | 16 | 18 | 71 |
| Seed 3407 served from the AMD GPU | 37 | 19 | 22 | 78 |

- Averaging lands below the mean of the three seeds (74), within seed variation. Dropped.
- AMD Radeon 860M through Vulkan: same total as NVIDIA plus CPU, about 6 minutes against 10, and 17.1 against 9.6 tokens per second per request. Its load was up to 98% with the NVIDIA card at 0%, measured in a separate short run with the same settings.
- The two setups are not interchangeable task by task. 38 of 121 answers differ in wording, and 8 tasks change result, 4 in each direction. Serve every run in a comparison the same way. The same 8 flips also show how little a difference of a few tasks between two single runs means.
- Next full round: serve all runs on AMD, including a rerun of the v4 `@N` seeds as the baseline.
- `scripts/provenance.sh` always recorded the CUDA image. It now records the device and image in use, and the AMD run's file is corrected.
- Approved for the start of the next full round: remove the note in the `modpow` prompt that llmlang has no modulo operator. It has been false since 2.0.

## 2026-12-29: round 13, training on the rare-feature data (running)

- Question: does `data/sft_v5` (the v4 `@N` data plus 288 new examples, twice each) improve Qwen3-Coder 30B? One Modal run, `coder30b-lora-v5`: seed 3407, 1.5 epochs, same settings as v4.
- Cost: about $2 expected at $4.09 per hour. A 42-minute limit without retries caps it below $3, within the $3.30 left under the author's ceiling.
- The `modpow` prompt no longer says that llmlang has no modulo operator. The benchmark therefore differs from rounds up to 12 on that one task.
- Because of that change and the move to the AMD GPU, the three v4 `@N` seeds are scored again. Runs of this round end in `-r13` and are comparable only with each other. Script: `scripts/round13.sh`.
- One seed can only show a large effect: the three v4 seeds ranged from 69 to 78 of 121 in round 11.

### Round 13 results

- Qwen3-Coder 30B, one attempt from memory, all served from the AMD GPU:

| Run | Functions (55) | Programs (30) | Sealed (36) | Total (121) | Compiles (121) |
|---|---|---|---|---|---|
| v4 with `@N`, seed 3407 | 37 | 19 | 21 | 77 | 92 |
| v4 with `@N`, seed 1 | 38 | 14 | 19 | 71 | 87 |
| v4 with `@N`, seed 2 | 34 | 16 | 21 | 71 | 89 |
| v5, rare-feature data, seed 3407 | 46 | 14 | 21 | 81 | 95 |

- Functions improve: 46 against 34 to 38, and above every earlier 30B run (best 41). Programs sit at the bottom of the baseline range and the sealed set is level with its top. The total is 4 above the same seed and 8 above the baseline mean (p = 0.13), so this is not proof of a general gain.
- The gain is on the set whose failures chose the examples. `user_age` (`ju`), `count_out_of_stock` (`flt`), `modpow`, `parse_sum`, `sum_csv`, and `trap_risky` pass, all of which failed on all three baseline seeds. The sealed set does not confirm that it carries over.
- Still failing: `double_qty` has the right structure but calls the invented `map_col` instead of `map`; `make_squares` writes out rows one by one until the token limit instead of looping; `binom` recurses without advancing its counter. Programs still fail mostly on operand counts and on bodies that start with a bare name.
- Training took 1,550 s of container time and $1.78. About $1.50 of the author's ceiling is left, less than one more run. No containers are running.
- Next: more multi-function programs in the data, since 57 hand-written singles and the generated reports did not move that set. Then three seeds of the final dataset.
