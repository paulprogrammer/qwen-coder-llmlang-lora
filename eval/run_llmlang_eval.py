"""llmlang functional benchmark against an OpenAI-compatible endpoint.

Conditions:
  zero  - task prompt only; measures what the weights know.
  spec  - LLM_SPEC.md in the system prompt; the in-context baseline a LoRA
          has to beat to justify itself.

Metrics per condition: greedy pass@1, sampled pass@1 / pass@k (unbiased
estimator, Chen et al. 2021), compile rate, per-category pass rate, and a
histogram of compiler diagnostics for failures.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
from llmharness import FINAL_PATH, TASKS_PATH, extract_code, load_tasks, run_task  # noqa: E402

SPEC_PATH = ROOT / "work" / "llmlang" / "LLM_SPEC.md"

SYSTEM_BASE = (
    "You are an expert programmer writing llmlang, a statically typed, "
    "prefix-arity language compiled with LLVM. Source files use the .llm extension."
)
FORMAT_RULES = (
    "Reply with exactly one ```llm fenced code block containing the complete module: "
    "every shape, import, and helper function it needs. Do not write a main function "
    "and do not write tests."
)


def system_prompt(condition: str) -> str:
    if condition == "spec":
        return SYSTEM_BASE + "\n\nLanguage specification:\n\n" + SPEC_PATH.read_text()
    return SYSTEM_BASE


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def generate(client: OpenAI, system: str, prompt: str, temperature: float,
             seed: int, max_tokens: int) -> str:
    r = client.chat.completions.create(
        model="model",
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt + "\n" + FORMAT_RULES}],
        temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
        max_tokens=max_tokens, seed=seed,
    )
    return r.choices[0].message.content or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/<run>/ output directory name")
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--conditions", default="zero,spec")
    ap.add_argument("--samples", type=int, default=5, help="sampled completions per task")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--final", action="store_true",
                    help="score the sealed final set; prints totals only")
    args = ap.parse_args()
    prefix = "final" if args.final else "llmlang"

    client = OpenAI(base_url=args.base_url, api_key="none", timeout=600)
    tasks = load_tasks(FINAL_PATH if args.final else TASKS_PATH)
    if args.limit:
        tasks = tasks[: args.limit]
    out_dir = ROOT / "results" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for cond in args.conditions.split(","):
        system = system_prompt(cond)
        # Job = (task, sample_idx); sample_idx -1 is the greedy decode.
        jobs = [(t, s) for t in tasks for s in range(-1, args.samples)]

        def work(job):
            t, s = job
            temp = 0.0 if s < 0 else args.temperature
            text = generate(client, system, t["prompt"], temp, 1000 + s, args.max_tokens)
            res = run_task(extract_code(text), t)
            return {"task": t["id"], "category": t["category"], "sample": s,
                    "response": text, **res.to_dict()}

        with ThreadPoolExecutor(args.workers) as ex:
            rows = list(tqdm(ex.map(work, jobs), total=len(jobs), desc=f"{args.run}:{cond}"))

        with open(out_dir / f"{prefix}_{cond}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        by_task = collections.defaultdict(list)
        for r in rows:
            by_task[r["task"]].append(r)
        greedy = {tid: next(r for r in rs if r["sample"] < 0) for tid, rs in by_task.items()}
        sampled = {tid: [r for r in rs if r["sample"] >= 0] for tid, rs in by_task.items()}

        cat_tot, cat_ok = collections.Counter(), collections.Counter()
        for tid, g in greedy.items():
            cat_tot[g["category"]] += 1
            cat_ok[g["category"]] += int(g["passed"])
        diags = collections.Counter(r["diagnostic"] or "runtime/test" for r in rows
                                    if not r["passed"])
        n_tasks = len(by_task)
        summary[cond] = {
            "tasks": n_tasks,
            "greedy_pass@1": sum(g["passed"] for g in greedy.values()) / n_tasks,
            "greedy_compile_rate": sum(g["compiled"] for g in greedy.values()) / n_tasks,
            "sampled_compile_rate": sum(r["compiled"] for rs in sampled.values() for r in rs)
                                    / max(1, sum(len(rs) for rs in sampled.values())),
            "per_category_greedy": {c: f"{cat_ok[c]}/{cat_tot[c]}" for c in sorted(cat_tot)},
            "failure_diagnostics": dict(diags.most_common()),
            "passed_tasks_greedy": sorted(t for t, g in greedy.items() if g["passed"]),
        }
        if args.samples:
            for k in sorted({1, args.k}):
                if k <= args.samples:
                    summary[cond][f"pass@{k}"] = sum(
                        pass_at_k(len(rs), sum(r["passed"] for r in rs), k)
                        for rs in sampled.values()) / n_tasks
        print(json.dumps({cond: {k: v for k, v in summary[cond].items()
                                 if k not in (("passed_tasks_greedy", "per_category_greedy", "failure_diagnostics")
                                               if args.final else ("passed_tasks_greedy",))}}, indent=2))

    (out_dir / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
