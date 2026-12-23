"""Holdout B: program-level llmlang tasks scored by the real compiler.

Greedy decoding, no spec in the prompt by default. Reports the two headline
numbers separately: compile pass@1 and test pass@1 (exit 0 + golden stdout).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "eval"))
from llmharness import extract_code, run_program  # noqa: E402
from run_llmlang_eval import system_prompt  # noqa: E402

RULES = {
    "harness": "Reply with exactly one ```llm fenced code block containing only those functions "
               "and any private helpers they need. Do not write a main function and do not write tests.",
    "program": "Reply with exactly one ```llm fenced code block containing the complete program.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--conditions", default="zero,spec")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    tasks = json.loads((ROOT / "eval" / "programs" / "tasks.json").read_text())
    client = OpenAI(base_url=args.base_url, api_key="none", timeout=900)
    out_dir = ROOT / "results" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for cond in args.conditions.split(","):
        system = system_prompt(cond)

        def work(t):
            r = client.chat.completions.create(
                model="model", temperature=0.0, max_tokens=args.max_tokens, seed=0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": t["prompt"] + "\n\n" + RULES[t["mode"]]}])
            text = r.choices[0].message.content or ""
            res = run_program(extract_code(text), t)
            return {"task": t["id"], "mode": t["mode"], "finish": r.choices[0].finish_reason,
                    "response": text, **res.to_dict()}

        with ThreadPoolExecutor(args.workers) as ex:
            rows = list(tqdm(ex.map(work, tasks), total=len(tasks), desc=f"{args.run}:B:{cond}"))
        with open(out_dir / f"holdout_b_{cond}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = len(rows)
        summary[cond] = {
            "tasks": n,
            "compile_pass@1": sum(r["compiled"] for r in rows) / n,
            "test_pass@1": sum(r["passed"] for r in rows) / n,
            "passed": sorted(r["task"] for r in rows if r["passed"]),
            "failure_diagnostics": dict(collections.Counter(
                r["diagnostic"] or ("runtime/test" if r["compiled"] else "other")
                for r in rows if not r["passed"]).most_common()),
        }
    (out_dir / "holdout_b_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
