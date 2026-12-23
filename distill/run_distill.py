"""Self-distillation by rejection sampling against the real compiler.

Teacher = whatever model is served at --base-url, prompted with the llmlang
spec plus verified few-shot exemplars (or, with --condition zero, prompt only:
use that for later rounds where a LoRA'd model is the teacher). Each pool task
gets --samples completions; every completion is compiled and run against the
task's hidden tests. All attempts are recorded, so build_sft.py can emit both
solutions (passing code) and repair pairs (failing code + diagnostic -> fix).

Resumable: tasks already present in the output file are skipped.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from openai import OpenAI
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "eval"))
from llmharness import extract_code, run_task  # noqa: E402
from run_llmlang_eval import FORMAT_RULES, system_prompt  # noqa: E402


def fewshot_messages() -> list[dict]:
    msgs = []
    for ex in yaml.safe_load(open(ROOT / "distill" / "fewshot.yaml")):
        msgs.append({"role": "user", "content": ex["prompt"] + "\n" + FORMAT_RULES})
        msgs.append({"role": "assistant", "content": f"```llm\n{ex['solution'].rstrip()}\n```"})
    return msgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data" / "task_pool.jsonl"))
    ap.add_argument("--out", required=True, help="attempts JSONL (appended, resumable)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--condition", default="spec", choices=["spec", "zero"])
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-unsolved", default="", help="earlier attempts file: skip tasks it solved")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.pool)]
    random.Random(0).shuffle(tasks)
    if args.only_unsolved:
        solved = {json.loads(l)["task"] for l in open(args.only_unsolved) if json.loads(l)["passed"]}
        tasks = [t for t in tasks if t["id"] not in solved]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["task"] for l in open(out)} if out.exists() else set()
    tasks = [t for t in tasks if t["id"] not in done]
    if args.limit:
        tasks = tasks[: args.limit]

    client = OpenAI(base_url=args.base_url, api_key="none", timeout=600)
    prefix = [{"role": "system", "content": system_prompt(args.condition)}]
    if args.condition == "spec":
        prefix += fewshot_messages()
    lock = threading.Lock()
    stats = {"tasks": 0, "solved": 0, "attempts": 0, "passed": 0}

    def work(t):
        rows = []
        for s in range(args.samples):
            r = client.chat.completions.create(
                model="model", temperature=args.temperature, top_p=0.95, seed=s,
                max_tokens=args.max_tokens,
                messages=prefix + [{"role": "user", "content": t["prompt"] + "\n" + FORMAT_RULES}])
            text = r.choices[0].message.content or ""
            code = extract_code(text)
            res = run_task(code, t)
            rows.append({"task": t["id"], "sample": s, "code": code,
                         "finish": r.choices[0].finish_reason, **res.to_dict()})
        with lock:
            with open(out, "a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            stats["tasks"] += 1
            stats["attempts"] += len(rows)
            stats["passed"] += sum(r["passed"] for r in rows)
            stats["solved"] += int(any(r["passed"] for r in rows))
        return stats["solved"]

    with ThreadPoolExecutor(args.workers) as ex:
        bar = tqdm(ex.map(work, tasks), total=len(tasks), desc="distill")
        for _ in bar:
            bar.set_postfix(solved=stats["solved"], pass_rate=f"{stats['passed'] / max(1, stats['attempts']):.2f}")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
