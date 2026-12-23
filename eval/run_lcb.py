"""LiveCodeBench code-generation subset against an OpenAI-compatible endpoint.

Uses LCB's own CodeQwenInstruct prompt text, code extraction, and graded
execution harness (tools/LiveCodeBench) so numbers are comparable in spirit to
the official runner. The slice is release v6 (test6.jsonl: contests from
2025-01-04 to 2025-04-06), after Qwen2.5-Coder's Sep 2024 cutoff, so
contamination should be minimal. Default: easy + medium only, greedy, n=1.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
LCB = ROOT / "tools" / "LiveCodeBench"
sys.path.insert(0, str(LCB))
os.chdir(LCB)  # lcb_runner opens its few-shot files with cwd-relative paths
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem  # noqa: E402
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics  # noqa: E402
from lcb_runner.lm_styles import LMStyle  # noqa: E402
from lcb_runner.utils.extraction_utils import extract_code  # noqa: E402

DATA = ROOT / "data" / "external" / "lcb" / "test6.jsonl"


class PromptConstants:
    # Verbatim from lcb_runner/prompts/code_generation.py. Importing that
    # package fails: its __init__ pulls in test_output_prediction.py, which
    # imports HUMAN_PROMPT/AI_PROMPT that the current anthropic SDK removed.
    FORMATTING_MESSAGE_WITH_STARTER_CODE = (
        "You will use the following starter code to write the solution to the problem "
        "and enclose your code within delimiters.")
    FORMATTING_WITHOUT_STARTER_CODE = (
        "Read the inputs from stdin solve the problem and write the answer to stdout "
        "(do not directly test on the sample inputs). Enclose your code within delimiters "
        "as follows. Ensure that when the python program runs, it reads the inputs, runs "
        "the algorithm and writes output to STDOUT.")


def user_prompt(q: CodeGenerationProblem) -> str:
    # Body of LCB's get_codeqwen_question_template_answer, minus the raw
    # <|im_*|> tokens: the server's chat template supplies those.
    p = ("You will be given a question (problem specification) and will generate a correct "
         "Python program that matches the specification and passes all tests. You will NOT "
         "return anything except for the program.\n\n")
    p += f"Question: {q.question_content}\n\n"
    if q.starter_code:
        p += f"{PromptConstants.FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        p += f"```python\n{q.starter_code}\n```\n\n"
    else:
        p += f"{PromptConstants.FORMATTING_WITHOUT_STARTER_CODE}\n"
        p += "```python\n# YOUR CODE HERE\n```\n\n"
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--difficulties", default="easy,medium")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    wanted = set(args.difficulties.split(","))
    problems = []
    with open(DATA) as f:
        for line in f:
            row = json.loads(line)
            if row["difficulty"] in wanted:
                problems.append(CodeGenerationProblem(**row))
    problems.sort(key=lambda q: q.question_id)
    if args.limit:
        problems = problems[: args.limit]

    client = OpenAI(base_url=args.base_url, api_key="none", timeout=900)

    def gen(q):
        r = client.chat.completions.create(
            model="model",
            messages=[{"role": "system", "content": "You are a helpful assistant."},
                      {"role": "user", "content": user_prompt(q)}],
            temperature=0.0, max_tokens=args.max_tokens, seed=0)
        return r.choices[0].message.content or ""

    with ThreadPoolExecutor(args.workers) as ex:
        outputs = list(tqdm(ex.map(gen, problems), total=len(problems), desc=f"{args.run}:lcb"))
    codes = [extract_code(o, LMStyle.CodeQwenInstruct) for o in outputs]

    metrics, results, _ = codegen_metrics(
        [q.get_evaluation_sample() for q in problems], [[c] for c in codes],
        k_list=[1], num_process_evaluate=8, timeout=6)

    graded = {i: all(r == True for r in results[i][0]) for i in range(len(problems))}  # noqa: E712
    by_diff = collections.defaultdict(lambda: [0, 0])
    for i, q in enumerate(problems):
        by_diff[q.difficulty.value][0] += int(graded[i])
        by_diff[q.difficulty.value][1] += 1

    out_dir = ROOT / "results" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "lcb_generations.jsonl", "w") as f:
        for i, q in enumerate(problems):
            f.write(json.dumps({"question_id": q.question_id, "difficulty": q.difficulty.value,
                                "passed": graded[i], "output": outputs[i]}) + "\n")
    summary = {
        "slice": "release_v6 (2025-01-04..2025-04-06)",
        "difficulties": sorted(wanted),
        "problems": len(problems),
        "pass@1": metrics["pass@1"] / 100.0 if metrics["pass@1"] > 1 else metrics["pass@1"],
        "per_difficulty": {d: f"{ok}/{n}" for d, (ok, n) in sorted(by_diff.items())},
    }
    (out_dir / "lcb_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
