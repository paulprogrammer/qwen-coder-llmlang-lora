"""Build Holdout B (program-level tasks) from llmlang positive tests and rosetta.

Harness mode (positive tests): the reference file is split into
  prelude   imports + shape declarations          (hidden, before model code)
  units     functions listed in descriptions.yaml (the model writes these)
  postlude  every other function + `main`          (hidden, after model code)
The program built from prelude + model code + postlude must exit 0 and print
exactly the reference's stdout.

Program mode (rosetta 08): the model writes the whole program from the
service contract; stdout must equal spec/expected_stdout.txt.

Verification (run by this script, results in tasks.json):
  - the reference units pass their own harness;
  - per-unit type-correct stubs are caught (mutation check), so a model that
    writes placeholder code cannot pass.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "scripts"))
from llmharness import run_program  # noqa: E402
from mutation_score import stub_body  # noqa: E402
from survey_positive_tests import LLMLANG  # noqa: E402
from syntax import migrate  # noqa: E402

DOCS = ROOT.parent / "llmlang-docs"
HERE = ROOT / "eval" / "programs"
DEF_RE = re.compile(r"^(?:M .*)?: ([a-z_]\w*):(\S+)")


def top_blocks(src: str) -> list[str]:
    """Split a module into top-level blocks (a header line plus its indented body)."""
    blocks, cur = [], []
    for line in src.splitlines():
        if line and not line[0].isspace() and cur:
            blocks.append("\n".join(cur).rstrip())
            cur = []
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur).rstrip())
    return [b for b in blocks if b.strip()]


def split_reference(src: str, units: list[str]):
    prelude, unit_blocks, post = [], {}, []
    for b in top_blocks(src):
        head = b.splitlines()[0]
        if head.startswith("//"):
            # A comment block may be followed by code on later lines; keep the code.
            body = "\n".join(l for l in b.splitlines() if not l.startswith("//")).strip()
            if not body:
                continue
            b, head = body, body.splitlines()[0]
        m = DEF_RE.match(head)
        if m and m.group(1) in units:
            unit_blocks[m.group(1)] = b
        elif m:
            post.append(b)
        else:
            prelude.append(b)  # imports, shapes, other declarations
    return "\n".join(prelude), unit_blocks, "\n\n".join(post)


def harness_prompt(prelude: str, hidden: list[str], units: dict[str, str], descs: dict) -> str:
    lines = ["Write llmlang functions for an existing module.", ""]
    if prelude.strip():
        lines += ["Already declared above your code (do not repeat these):", "```llm", prelude, "```", ""]
    if hidden:
        lines += [f"Already defined below your code (do not define): {', '.join(hidden)}.", ""]
    lines += ["Write these functions, using exactly these signature lines:", ""]
    for name, block in units.items():
        lines += [f"`{block.splitlines()[0].strip()}`", f"  {descs[name]}", ""]
    return "\n".join(lines).rstrip()


def program_prompt_08() -> str:
    readme = (DOCS / "rosetta" / "08-bounded-channel" / "README.md").read_text()
    contract = readme.split("## Pipeline Contract", 1)[1].split("## ", 1)[0]
    keep = [l for l in contract.splitlines()
            if not re.match(r"\s*- (Go|Python|Node\.js|C#|Java):", l)]
    expected = (DOCS / "rosetta" / "08-bounded-channel" / "spec" / "expected_stdout.txt").read_text()
    fields = " ".join(f"{kv.split('=')[0]}=<n>" for kv in expected.split())
    return ("Write a complete llmlang program (including `: main:int`, returning 0) that implements "
            "this concurrent pipeline:\n" + "\n".join(keep).strip() +
            f"\n\nWhen finished, print exactly one line to stdout: `{fields}` where produced is "
            "the number of jobs sent, consumed the number of results received, and the sums are "
            "over the consumed results.")


def main() -> None:
    sel = json.loads((HERE / "selection.json").read_text())
    descs = yaml.safe_load((HERE / "descriptions.yaml").read_text())
    survey = {r["path"]: r for r in json.loads((ROOT / "data" / "positive_survey.json").read_text())}
    tasks = []
    for rel, spec in descs.items():
        src = (LLMLANG / rel).read_text()
        units = list(spec["units"])
        prelude, unit_blocks, post = split_reference(src, units)
        missing = set(units) - set(unit_blocks)
        assert not missing, f"{rel}: units not found {missing}"
        hidden = [DEF_RE.match(b.splitlines()[0]).group(1) for b in top_blocks(post)
                  if DEF_RE.match(b.splitlines()[0])]
        golden = survey[rel]["stdout"]
        ref_code = "\n\n".join(unit_blocks.values())
        task = {"id": "prog-" + Path(rel).stem, "mode": "harness", "source": rel,
                "prompt": harness_prompt(prelude, hidden, unit_blocks, spec["units"]),
                "prelude": prelude, "postlude": post, "golden_stdout": golden,
                "reference": ref_code, "units": units, "hidden": hidden}
        ref = run_program(ref_code, task)
        n = caught = 0
        for name, block in unit_blocks.items():
            ret = DEF_RE.match(block.splitlines()[0]).group(2)
            body = stub_body(ret)
            if body is None:
                continue
            stubbed = ref_code.replace(block, block.splitlines()[0] + f"\n    {body}")
            r = run_program(stubbed, task)
            if r.compiled:
                n += 1
                caught += int(not r.passed)
        task["verify"] = {"reference_passes": ref.passed, "stubs": n, "stubs_caught": caught,
                          "reference_error": ref.error}
        tasks.append(task)
        print(f"{'ok ' if ref.passed else 'BAD'} stubs {caught}/{n}  {task['id']} {ref.error[:120]}")

    for prog in sel.get("program", []):
        svc = DOCS / prog
        ref_code = migrate((svc / "llmlang" / "main.llm").read_text())
        task = {"id": "prog-" + svc.name, "mode": "program", "source": f"llmlang-docs/{prog}",
                "prompt": program_prompt_08(), "prelude": "", "postlude": "",
                "golden_stdout": (svc / "spec" / "expected_stdout.txt").read_text(),
                "reference": ref_code, "units": [], "hidden": []}
        ref = run_program(ref_code, task)
        task["verify"] = {"reference_passes": ref.passed, "stubs": 0, "stubs_caught": 0,
                          "reference_error": ref.error}
        tasks.append(task)
        print(f"{'ok ' if ref.passed else 'BAD'} program  {task['id']} {ref.error[:120]}")

    (HERE / "tasks.json").write_text(json.dumps(tasks, indent=2))
    good = [t for t in tasks if t["verify"]["reference_passes"]]
    print(f"\n{len(good)}/{len(tasks)} references pass")


if __name__ == "__main__":
    main()
