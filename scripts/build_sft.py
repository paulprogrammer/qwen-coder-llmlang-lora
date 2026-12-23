"""Assemble the SFT mixture: real-corpus families + distilled solutions + repairs.

Prompts for distilled examples carry the same FORMAT_RULES suffix as the
benchmark, and never the spec: the point is to move in-context knowledge into
the weights. Output: data/sft/train.jsonl, data/sft/val.jsonl, mix report.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "lib"))
from llmharness import load_tasks  # noqa: E402
from run_llmlang_eval import FORMAT_RULES, SYSTEM_BASE  # noqa: E402


def norm(code: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//.*", "", code)).strip()


def chat(user: str, assistant: str, family: str, source: str) -> dict:
    return {"family": family, "source": source,
            "messages": [{"role": "system", "content": SYSTEM_BASE},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", nargs="*", default=sorted(glob.glob(str(ROOT / "data/distill/*.jsonl"))))
    ap.add_argument("--pool", default=str(ROOT / "data" / "task_pool.jsonl"))
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--repair-ratio", type=float, default=0.35)
    ap.add_argument("--upsample", default="translate=3,diagnose=2,program=2,continue=1,docs=1")
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--out", default=str(ROOT / "data" / "sft"))
    args = ap.parse_args()

    eval_ids = {t["id"] for t in load_tasks()}
    pool = {t["id"]: t for t in map(json.loads, open(args.pool))}
    attempts = collections.defaultdict(list)
    for path in args.attempts:
        for row in map(json.loads, open(path)):
            attempts[row["task"]].append(row)

    rng = random.Random(0)
    solutions, repairs = [], []
    for tid, rows in attempts.items():
        task = pool.get(tid)
        if not task or task.get("fname") in eval_ids:
            continue
        passing, seen = [], set()
        for r in rows:
            if r["passed"] and norm(r["code"]) not in seen:
                seen.add(norm(r["code"]))
                passing.append(r)
        if not passing:
            continue
        user = task["prompt"] + "\n" + FORMAT_RULES
        for r in passing[: args.per_task]:
            solutions.append(chat(user, f"```llm\n{r['code'].rstrip()}\n```", "solution", tid))
        # Prefer real repair trajectories: the failed turn immediately before a
        # passing turn of the same sample, paired with that pass. Fall back to
        # any failed attempt paired with a passing solution.
        bad, fix = None, passing[0]
        for r in rows:
            if r["passed"] and r.get("turn", 0) > 0:
                prev = [x for x in rows if x["sample"] == r["sample"]
                        and x.get("turn", 0) == r["turn"] - 1 and not x["passed"]]
                if prev and prev[0]["error"]:
                    bad, fix = prev[0], r
                    break
        failing = [r for r in rows if not r["passed"] and r["error"] and r["finish"] == "stop"]
        if bad is None and failing:
            bad = rng.choice(failing)
        if bad is not None:
            what = (f"fails to compile:\n{bad['error']}" if not bad["compiled"]
                    else f"compiles but fails tests:\n{bad['error']}")
            fix_user = (f"{task['prompt']}\n\nThis llmlang attempt {what}\n\n"
                        f"```llm\n{bad['code'].rstrip()}\n```\n\nFix it. {FORMAT_RULES}")
            repairs.append(chat(fix_user, f"```llm\n{fix['code'].rstrip()}\n```", "repair", tid))

    rng.shuffle(repairs)
    repairs = repairs[: int(len(solutions) * args.repair_ratio)]

    ups = dict((k, int(v)) for k, v in (kv.split("=") for kv in args.upsample.split(",")))
    corpus = []
    for path in sorted(glob.glob(str(ROOT / "data/sft/corpus_*.jsonl"))):
        for ex in map(json.loads, open(path)):
            corpus.extend([ex] * ups.get(ex["family"], 1))

    # Validation: held-out distinct sources so val loss is not memorization.
    everything = solutions + repairs + corpus
    sources = sorted({ex["source"] for ex in everything})
    rng.shuffle(sources)
    val_sources = set(sources[: max(1, int(len(sources) * args.val_frac))])
    train = [ex for ex in everything if ex["source"] not in val_sources]
    val_seen, val = set(), []
    for ex in everything:
        if ex["source"] in val_sources and (ex["source"], ex["family"]) not in val_seen:
            val_seen.add((ex["source"], ex["family"]))
            val.append(ex)
    rng.shuffle(train)

    out = Path(args.out)
    for name, rows in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w") as f:
            for ex in rows:
                f.write(json.dumps(ex) + "\n")
    mix = collections.Counter(ex["family"] for ex in train)
    report = {"train": len(train), "val": len(val), "mix": dict(mix.most_common()),
              "tasks_solved": len({ex["source"] for ex in solutions}),
              "attempt_files": args.attempts}
    (ROOT / "data" / "sft_mix.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
