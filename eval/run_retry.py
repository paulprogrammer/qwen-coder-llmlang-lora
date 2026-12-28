"""Compile-and-retry benchmark: what the model scores when it can see compiler errors.

Starts from the saved greedy answers of a finished run, so the score before any retry
is that run's headline score. An answer that does not compile goes back to the model
with the compiler's message, in the format of the training repair examples.

Feedback comes from compiling the model's own code, plus the declarations a Holdout B
prompt shows above it (see compile_error for the one exception). Hidden tests are used only for scoring, and an answer that compiles is
final even if it fails them.

Arms:
  error   - the retry includes the compiler's message
  control - the retry only says the code does not compile, which separates the value
            of the message from the value of another attempt

Usage: uv run python eval/run_retry.py --run <finished run> [--condition zero|spec]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "eval"))
from llmharness import (FINAL_PATH, diagnostic_of, extract_code, load_tasks,  # noqa: E402
                        run_program, run_task, strip_main)
from run_holdout_b import RULES  # noqa: E402
from run_llmlang_eval import FORMAT_RULES, system_prompt  # noqa: E402

ARMS = ("error", "control")
_WHERE = re.compile(r"\((?:[^()\s]*/)?[\w.-]+\.llm:(\d+)\)")


def compile_error(code: str, prelude: str = "", postlude: str = "") -> str:
    """The compiler's message for the model's code, or "" when there is none to show.

    Line numbers are made relative to the model's code, and paths are dropped, which
    is how the training examples show them.

    Holdout B prompts name functions defined below the model's code. Compiled alone,
    a call to one is reported as unknown, which is false, so that case is compiled
    with the rest of the file. The message is shown only if it points at the model's
    own lines. It can reveal a named helper's parameter types, as a real build would,
    and never the harness's code or expected output.
    """
    head = prelude + "\n\n" if prelude else ""
    offset, end = head.count("\n"), (head + code).count("\n") + 1
    _, msg = diagnostic_of(head + code)
    unknown = re.search(r"unknown (?:function|identifier) '(\w+)'", msg)
    if unknown and re.search(rf"^: {unknown[1]}:", postlude, re.M):
        _, msg = diagnostic_of(f"{head}{code}\n\n{postlude}\n")
        at = _WHERE.search(msg)
        if not at or not offset < int(at[1]) <= end:
            return ""
    if not msg:
        return ""
    lines = [_WHERE.sub(lambda m: f"(line {int(m.group(1)) - offset})", l) for l in msg.splitlines()]
    # Some messages from 2.0.6 on repeat the line number in their text.
    lines = [re.sub(r"\bat line (\d+)", lambda m: f"at line {int(m[1]) - offset}", l) for l in lines]
    lines = [l for l in lines if "/tmp/" not in l]
    return "\n".join(lines) or "the module does not compile"


def retry_prompt(task_text: str, code: str, error: str, arm: str) -> str:
    out = f"{task_text}\n\nThis llmlang code does not compile:\n\n```llm\n{code.strip()}\n```\n\n"
    if arm == "error":
        out += f"Compiler output:\n{error}\n\n"
    return out + "Fix it. Reply with exactly one ```llm fenced code block containing the corrected module."


def load_set(name: str, run_dir: Path, cond: str) -> list[dict]:
    """Tasks with their prompt text, grader, visible prelude, and saved first answer."""
    if name == "b":
        tasks = json.loads((ROOT / "eval/programs/tasks.json").read_text())
        saved = run_dir / f"holdout_b_{cond}.jsonl"
    else:
        tasks = load_tasks(FINAL_PATH) if name == "final" else load_tasks()
        saved = run_dir / f"{'final' if name == 'final' else 'llmlang'}_{cond}.jsonl"
    if not saved.exists():
        return []
    first = {r["task"]: r for r in map(json.loads, open(saved)) if r.get("sample", -1) < 0}
    out = []
    for t in tasks:
        b = name == "b"
        out.append({
            "id": t["id"], "task": t, "first": first[t["id"]],
            "text": t["prompt"] + ("\n\n" + RULES[t["mode"]] if b else "\n" + FORMAT_RULES),
            "prelude": t["prelude"] if b and t["mode"] == "harness" else "",
            "postlude": t["postlude"] if b and t["mode"] == "harness" else "",
            "strip": b and t["mode"] == "harness",
            "grade": run_program if b else run_task})
    return out


def attempt(client: OpenAI, item: dict, system: str, arm: str, rounds: int, max_tokens: int) -> dict:
    code = extract_code(item["first"]["response"])
    visible = lambda c: strip_main(c) if item["strip"] else c  # noqa: E731
    trail, passed_after = [], [item["first"]["passed"]]
    for _ in range(rounds):
        error = "" if passed_after[-1] else compile_error(visible(code), item["prelude"], item["postlude"])
        if not error:
            break
        r = client.chat.completions.create(
            model="model", temperature=0.0, max_tokens=max_tokens, seed=0,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": retry_prompt(item["text"], code, error, arm)}])
        new = extract_code(r.choices[0].message.content or "")
        res = item["grade"](new, item["task"])
        trail.append({"error_shown": error if arm == "error" else "", "code": new,
                      "passed": res.passed, "compiled": res.compiled, "diagnostic": res.diagnostic})
        passed_after.append(res.passed)
        if new == code:  # greedy decoding would repeat this forever
            break
        code = new
    passed_after += [passed_after[-1]] * (rounds + 1 - len(passed_after))
    return {"task": item["id"], "arm": arm, "passed_after": passed_after, "trail": trail}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a finished run in results/")
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--condition", default="zero", choices=("zero", "spec"))
    ap.add_argument("--sets", default="a,b,final")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="none", timeout=900)
    run_dir = ROOT / "results" / args.run
    system = system_prompt(args.condition)
    path = run_dir / f"retry_{args.condition}_summary.json"
    summary = {}
    for name in args.sets.split(","):
        items = load_set(name, run_dir, args.condition)
        if not items:
            print(f"{args.run} {name}: no saved answers for {args.condition}, skipped")
            continue
        jobs = [(i, arm) for i in items for arm in ARMS]
        with ThreadPoolExecutor(args.workers) as ex:
            rows = list(ex.map(lambda j: attempt(client, j[0], system, j[1], args.rounds, args.max_tokens), jobs))
        with open(run_dir / f"retry_{args.condition}_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        summary[name] = {"tasks": len(items)}
        for arm in ARMS:
            mine = [r for r in rows if r["arm"] == arm]
            summary[name][arm] = {
                "passed_after_retry": [sum(r["passed_after"][k] for r in mine) for k in range(args.rounds + 1)],
                "tasks_retried": sum(bool(r["trail"]) for r in mine)}
        print(args.run, args.condition, name, json.dumps(summary[name]), flush=True)
    path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
