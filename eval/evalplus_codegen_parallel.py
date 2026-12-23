"""Thread-pooled drop-in for `evalplus.codegen --backend openai --greedy`.

evalplus's OpenAI provider sends one request at a time, which leaves 3 of 4
llama.cpp slots idle (about 35 min per model for HumanEval+ and MBPP+ on the
1.5B). This reproduces its request exactly (system message, instruction
prefix, message layout, max_tokens 768, top_p 0.95, temperature 0) and its
post-processing (evalplus.sanitize with the task entry point), then writes the
same samples JSONL that `evalplus.evaluate` consumes.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.sanitize import sanitize
from openai import OpenAI
from tqdm import tqdm

SYSTEM = "You are a helpful assistant good at coding."
PREFIX = ("Please provide a self-contained Python script that solves the following problem "
          "in a markdown code block:")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["humaneval", "mbpp"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data = get_human_eval_plus() if args.dataset == "humaneval" else get_mbpp_plus()
    client = OpenAI(base_url=args.base_url, api_key="none", timeout=600)

    def gen(item):
        task_id, task = item
        prompt = task["prompt"].strip() + "\n"
        message = PREFIX + f"\n```python\n{prompt.strip()}\n```"
        r = client.chat.completions.create(
            model="model", max_tokens=768, temperature=0.0, top_p=0.95, n=1,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": message}])
        impl = r.choices[0].message.content or ""
        return {"task_id": task_id, "solution": sanitize(impl, entrypoint=task["entry_point"]),
                "raw": impl}

    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(tqdm(ex.map(gen, data.items()), total=len(data), desc=args.dataset))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps({"task_id": r["task_id"], "solution": r["solution"]}) + "\n")
    with open(out.with_suffix(".raw.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({"task_id": r["task_id"], "solution": r["raw"]}) + "\n")


if __name__ == "__main__":
    main()
