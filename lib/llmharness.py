"""Shared llmlang task harness: load tasks, build hidden tests, execute and score.

Used by the task verifier, the benchmark runner, and the self-distillation
filter, so every stage agrees on what "passes" means.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# `llmlang test` keeps every compiled test binary (about 2 MB each) under $TMPDIR and
# never evicts them. A day of benchmarks filled an 18 GB /tmp quota, which turns
# correct answers into link failures. Every generated answer is unique, so caching is useless here.
os.environ.setdefault("LLM_TEST_CACHE_DIR", "off")

ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = ROOT / "eval" / "llmlang" / "tasks.yaml"
LLMLANG = os.environ.get("LLMLANG_BIN", "llmlang")
RUN_TIMEOUT_S = 20

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)
_DIAG_RE = re.compile(r"\b(E\d{3})\b")


def load_tasks(path: Path = TASKS_PATH) -> list[dict]:
    with open(path) as f:
        return yaml.safe_load(f)


FINAL_PATH = ROOT / "eval" / "final" / "tasks.yaml"


def holdout_tasks() -> list[dict]:
    """Development (Holdout A) plus sealed final tasks: everything training must avoid."""
    return load_tasks() + load_tasks(FINAL_PATH)


def build_tests(task: dict) -> str:
    """Render the hidden test block for a task."""
    parts = []
    for i, (call, expect) in enumerate(task.get("cases") or []):
        parts.append(
            f'M "test" "case {i}" : zz_hidden_{i}:int\n'
            f"    ? = {call} {expect}\n"
            f"        0\n"
            f'        ! "case {i} failed: {re.sub(chr(91) + chr(92) * 2 + chr(34) + chr(93), "", call)}"\n'
        )
    if task.get("tests_raw"):
        parts.append(task["tests_raw"])
    return "\n".join(parts)


def extract_code(text: str) -> str:
    """Pull llmlang source out of a model response.

    Prefers the longest fenced block (models often add a short usage snippet);
    falls back to the raw text. Strips any `M "test"` definitions the model
    wrote itself so they cannot collide with or mask the hidden tests.
    """
    blocks = _FENCE_RE.findall(text)
    code = max(blocks, key=len) if blocks else text
    return strip_model_tests(code).strip() + "\n"


def strip_model_tests(code: str) -> str:
    out, skipping = [], False
    for line in code.splitlines():
        if line.startswith('M "test"'):
            skipping = True
            continue
        if skipping:
            # A test body is the indented block that follows the header.
            if line.strip() == "" or line[:1] in (" ", "\t"):
                continue
            skipping = False
        out.append(line)
    return "\n".join(out)


@dataclass
class RunResult:
    compiled: bool
    passed: bool
    n_tests: int = 0
    n_passed: int = 0
    diagnostic: str = ""        # E0xx code when compilation failed
    error: str = ""             # first lines of compiler stderr or panic messages
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def run_group(cmd: list[str], timeout: float, **kw) -> subprocess.CompletedProcess:
    """subprocess.run, but a timeout kills the whole process group.

    `llmlang test` runs the compiled test binary as a child. Killing only the
    compiler would orphan a binary stuck in an infinite loop, which then holds
    a CPU core indefinitely.
    """
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True, **kw) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def run_task(code: str, task: dict) -> RunResult:
    return run_source(code + "\n\n" + build_tests(task))


def run_source(source: str, timeout: int = RUN_TIMEOUT_S) -> RunResult:
    """Run `llmlang test` on a complete module in an isolated temp dir."""
    with tempfile.TemporaryDirectory(prefix="llmeval-") as td:
        src = Path(td) / "candidate.llm"
        src.write_text(source)
        try:
            proc = run_group(
                [LLMLANG, "test", str(src), "--format", "json"], timeout, cwd=td,
                env={**os.environ, "TEST_DATA_DIR": td},
            )
        except subprocess.TimeoutExpired:
            return RunResult(compiled=True, passed=False, error="timeout")

    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError:
        err = (proc.stderr or proc.stdout).strip()
        m = _DIAG_RE.search(err)
        return RunResult(compiled=False, passed=False,
                         diagnostic=m.group(1) if m else "",
                         error="\n".join(err.splitlines()[:6]).replace(f"{ROOT}/", ""))

    failures = []
    for f in report.get("files", []):
        for r in f.get("results", []):
            if not r.get("passed"):
                failures.append(f'{r["name"]}: {r.get("panic_message", "failed")}')
    total, ok = report.get("total", 0), report.get("passed", 0)
    return RunResult(compiled=True, passed=(total > 0 and ok == total),
                     n_tests=total, n_passed=ok, failures=failures,
                     error="; ".join(failures[:3]))


def diagnostic_of(source: str) -> tuple[str, str]:
    """Compile-only check: return (code, message) or ("", "") when clean."""
    with tempfile.TemporaryDirectory(prefix="llmdiag-") as td:
        src = Path(td) / "c.llm"
        src.write_text(source)
        proc = subprocess.run([LLMLANG, str(src), "-o", str(Path(td) / "c.o")],
                              capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    if proc.returncode == 0:
        return "", ""
    err = (proc.stderr or proc.stdout).strip()
    m = _DIAG_RE.search(err)
    return (m.group(1) if m else "EUNK"), "\n".join(err.splitlines()[:6])


# ---------------------------------------------------------------------------
# Program-level tasks (Holdout B): build an executable and compare stdout.

_MAIN_BLOCK_RE = re.compile(r"^: main:[^\n]*\n(?:(?:[ \t][^\n]*|)\n)*", re.M)


def strip_main(code: str) -> str:
    """Remove a model-written `main` (the hidden harness supplies its own)."""
    return _MAIN_BLOCK_RE.sub("", code + "\n")


def run_program(code: str, task: dict, timeout: int = RUN_TIMEOUT_S) -> RunResult:
    """Build prelude + code + postlude with llm-clang, run it, and require
    exit 0 plus stdout identical to task["golden_stdout"]."""
    if task["mode"] == "harness":
        code = strip_main(code)
        source = f"{task['prelude']}\n\n{code}\n\n{task['postlude']}\n"
    else:
        source = code
    lib = Path(os.environ.get("LLMLANG_LIB", ROOT / "work" / "llmlang" / "lib"))
    with tempfile.TemporaryDirectory(prefix="llmprog-") as td:
        src, binary = Path(td) / "prog.llm", Path(td) / "prog"
        src.write_text(source)
        b = subprocess.run(["llm-clang", str(src), "-o", str(binary), "-I", str(lib)],
                           capture_output=True, text=True, cwd=td, timeout=120)
        if b.returncode != 0 or not binary.exists():
            err = (b.stderr or b.stdout).strip()
            m = _DIAG_RE.search(err)
            return RunResult(compiled=False, passed=False, diagnostic=m.group(1) if m else "",
                             error="\n".join(err.splitlines()[:6]).replace(f"{ROOT}/", ""))
        try:
            r = run_group([str(binary)], timeout, cwd=td, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"})
        except subprocess.TimeoutExpired:
            return RunResult(compiled=True, passed=False, error="timeout")
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-2:]
        return RunResult(compiled=True, passed=False, error=f"exit {r.returncode}: {' | '.join(tail)}")
    if r.stdout != task["golden_stdout"]:
        return RunResult(compiled=True, passed=False,
                         error=f"stdout mismatch: got {r.stdout[:120]!r}")
    return RunResult(compiled=True, passed=True)
