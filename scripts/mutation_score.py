"""Measure how well each positive test's own `main` catches wrong code.

For every function in a test's definitions, replace its body with a
type-correct stub (0, "", %0, 0.0, an empty instance), rebuild against the
untouched `main`, and run it. A mutant is caught when the program exits
non-zero, panics, or prints different stdout than the reference. Mutants
that fail to compile are not counted either way.

A test whose harness catches few stubs would pass a model that writes
nothing useful, so it cannot be a held-out task without a stronger harness.
Updates data/positive_survey.json with mutants/caught per test.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from survey_positive_tests import CLEAN_ENV, LLMLANG, split_main  # noqa: E402

DEF_RE = re.compile(r"^((?:M .*)?: ([a-z_]\w*):(\S+)(?: [^\n]*)?)$", re.M)
STUB = {"int": "0", "bool": "0", "money": "%0", "str": '""', "f64": "0.0",
        "json": '"{}"', "bytes": "0", "handle": "0"}


def stub_body(ret: str) -> str | None:
    if ret in STUB:
        return STUB[ret]
    if re.fullmatch(r"[A-Z]\w*", ret):
        return f"N {ret} 0"
    return None


def mutants(defs: str):
    lines = defs.splitlines()
    for i, line in enumerate(lines):
        m = DEF_RE.match(line)
        if not m or m.group(2) == "main":
            continue
        body = stub_body(m.group(3))
        if body is None:
            continue
        j = i + 1
        while j < len(lines) and (not lines[j].strip() or lines[j][:1].isspace()):
            j += 1
        yield m.group(2), "\n".join(lines[:i + 1] + [f"    {body}", ""] + lines[j:])


def build_run(src: str) -> tuple[bool, int, str]:
    with tempfile.TemporaryDirectory() as td:
        f, b = Path(td) / "m.llm", Path(td) / "m"
        f.write_text(src)
        p = subprocess.run(["llm-clang", str(f), "-o", str(b), "-I", str(LLMLANG / "lib")],
                           capture_output=True, text=True, cwd=td)
        if p.returncode or not b.exists():
            return False, 0, ""
        try:
            r = subprocess.run([str(b)], capture_output=True, text=True, timeout=10,
                               cwd=td, env=CLEAN_ENV)
            return True, r.returncode, r.stdout
        except subprocess.TimeoutExpired:
            return True, -9, ""


def main() -> None:
    path = ROOT / "data" / "positive_survey.json"
    rows = json.loads(path.read_text())
    for r in rows:
        if r["status"] != "ok":
            continue
        defs, main_blk = split_main((LLMLANG / r["path"]).read_text())
        n = caught = 0
        for name, mdefs in mutants(defs):
            ok, code, out = build_run(mdefs + "\n\n" + main_blk + "\n")
            if not ok:
                continue
            n += 1
            caught += int(code != 0 or out != r["stdout"])
        r["mutants"], r["caught"] = n, caught
        print(f"{caught}/{n}\t{r['path'].split('/')[-1]}")
    path.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
