"""Classify llmlang positive compiler tests for program-level holdout use.

A test qualifies as a stdout-graded task when it builds with llm-clang,
exits 0 within the timeout, prints non-empty stdout, prints identical stdout
on two runs, and avoids time/env/network/stdin builtins. Writes
data/positive_survey.json.
"""
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLMLANG = ROOT / "work" / "llmlang"
# Network, stdin, file I/O, wall-clock time, and Postgres are excluded.
# In-memory SQLite and env reads are deterministic under a clean environment.
NONDET = re.compile(r"(^|\s)(tn|tns|tz|tn\+|tn-|http|srv|rt|hdr|fo|\()(?=\s|$)|I io stdin|I http|"
                    r"I file|I pg|I fetch|read_file|write_file|\"postgres", re.M)
CLEAN_ENV = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}


def split_main(src: str) -> tuple[str, str]:
    """Split a module into (definitions, main block). The main block runs
    from `: main:` to the next non-indented, non-blank line."""
    lines = src.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(": main:")), None)
    if start is None:
        return src, ""
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][:1].isspace()):
        end += 1
    return "\n".join(lines[:start] + lines[end:]), "\n".join(lines[start:end])


def run(binary: Path, cwd: str) -> tuple[int, str]:
    try:
        p = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10, cwd=cwd,
                           env=CLEAN_ENV)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -9, ""


def main() -> None:
    files = sorted((LLMLANG / "tests" / "lang").glob("*.llm")) + \
        sorted((LLMLANG / "tests" / "lang" / "leak").glob("*.llm"))
    out = []
    for f in files:
        src = f.read_text()
        defs, main_blk = split_main(src)
        rec = {"path": str(f.relative_to(LLMLANG)), "lines": src.count("\n"),
               "n_defs": len(re.findall(r"^(?:M .*)?: [a-z_]\w*:", defs, re.M)),
               "n_shapes": len(re.findall(r"^# [A-Z]", defs, re.M)),
               "def_lines": defs.count("\n"), "main_lines": main_blk.count("\n")}
        if NONDET.search(src):
            rec["status"] = "nondeterministic_io"
        elif ": main:" not in src:
            rec["status"] = "no_main"
        else:
            with tempfile.TemporaryDirectory() as td:
                b = Path(td) / "prog"
                p = subprocess.run(["llm-clang", str(f), "-o", str(b), "-I", str(LLMLANG / "lib")],
                                   capture_output=True, text=True, cwd=td)
                if p.returncode != 0 or not b.exists():
                    rec["status"] = "build_failed"
                    rec["error"] = (p.stderr or p.stdout)[-300:]
                else:
                    c1, o1 = run(b, td)
                    c2, o2 = run(b, td)
                    if c1 != 0:
                        rec["status"] = f"exit_{c1}"
                    elif o1 != o2:
                        rec["status"] = "unstable_stdout"
                    else:
                        rec["status"] = "ok"
                        rec["stdout"] = o1
                        rec["silent"] = not o1.strip()
        out.append(rec)
    (ROOT / "data" / "positive_survey.json").write_text(json.dumps(out, indent=2).replace(f"{ROOT}/", ""))
    from collections import Counter
    print(Counter(r["status"] for r in out))


if __name__ == "__main__":
    main()
