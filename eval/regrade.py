"""Re-score saved model answers with the current compiler, without a GPU.

Use after a compiler change that leaves the prompts (tasks and spec) alone:
the answers do not depend on the compiler, only the grades do. Rewrites the
result files and summaries in place and prints every grade that changed.
Usage: eval/regrade.py <run>
"""
import collections
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "eval")]
from llmharness import FINAL_PATH, extract_code, load_tasks, run_program, run_task  # noqa: E402
from run_llmlang_eval import pass_at_k  # noqa: E402

out = ROOT / "results" / sys.argv[1]
SUITES = {"llmlang": (load_tasks(), run_task), "final": (load_tasks(FINAL_PATH), run_task),
          "holdout_b": (json.loads((ROOT / "eval/programs/tasks.json").read_text()), run_program)}
for suite, (tasks, run) in SUITES.items():
    spath = out / f"{suite}_summary.json"
    if not spath.exists():
        continue
    by_id, summary = {t["id"]: t for t in tasks}, json.loads(spath.read_text())
    for cond, s in summary.items():
        path = out / f"{suite}_{cond}.jsonl"
        rows = [json.loads(l) for l in open(path)]
        with ThreadPoolExecutor(6) as ex:
            res = list(ex.map(lambda r: run(extract_code(r["response"]), by_id[r["task"]]).to_dict(), rows))
        flips = collections.Counter()
        for r, new in zip(rows, res):
            for k in ("compiled", "passed"):
                if r[k] != new[k]:
                    flips[f"{k} {r[k]}->{new[k]}"] += 1
            r.update(new)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        greedy = [r for r in rows if r.get("sample", -1) < 0]
        rate = lambda k: sum(r[k] for r in greedy) / len(greedy)  # noqa: E731
        diag = collections.Counter(r["diagnostic"] or "runtime/test" for r in rows if not r["passed"])
        s["failure_diagnostics"] = dict(diag.most_common())
        if suite == "holdout_b":
            s |= {"compile_pass@1": rate("compiled"), "test_pass@1": rate("passed"),
                  "passed": sorted(r["task"] for r in greedy if r["passed"])}
        else:
            samp = collections.defaultdict(list)
            for r in rows:
                if r["sample"] >= 0:
                    samp[r["task"]].append(r["passed"])
            tot, ok = collections.Counter(), collections.Counter()
            for r in greedy:
                tot[r["category"]] += 1
                ok[r["category"]] += r["passed"]
            s |= {"greedy_pass@1": rate("passed"), "greedy_compile_rate": rate("compiled"),
                  "sampled_compile_rate": sum(r["compiled"] for r in rows if r["sample"] >= 0)
                  / max(1, sum(map(len, samp.values()))),
                  "per_category_greedy": {c: f"{ok[c]}/{tot[c]}" for c in sorted(tot)},
                  "passed_tasks_greedy": sorted(r["task"] for r in greedy if r["passed"])}
            for k in (1, 5):
                if f"pass@{k}" in s:
                    s[f"pass@{k}"] = sum(pass_at_k(len(v), sum(v), k) for v in samp.values()) / len(samp)
        print(f"{suite}/{cond}: {len(rows)} answers, compile {rate('compiled'):.3f}, "
              f"pass {rate('passed'):.3f}, changed: {dict(flips) or 'none'}", flush=True)
    spath.write_text(json.dumps(summary, indent=2))

# Answers were generated under one compiler and graded under another: record both.
prov = out / "provenance.json"
if prov.exists():
    d = json.loads(prov.read_text())
    now = (ROOT / "data_src" / "llmlang.commit").read_text().strip()
    if d["llmlang_commit"] != now:
        d.setdefault("generated_with_llmlang_commit", d["llmlang_commit"])
        d["llmlang_commit"] = now
        d["llmlang_version"] = subprocess.run(["llmlang", "--help"], capture_output=True, text=True).stdout.split("\n")[0]
        prov.write_text(json.dumps(d, indent=2) + "\n")
