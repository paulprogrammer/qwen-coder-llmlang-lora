"""Shared llmlang task harness: load tasks, build hidden tests, execute and score.

Used by the task verifier, the benchmark runner, and the self-distillation
filter, so every stage agrees on what "passes" means.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TASKS_PATH = ROOT / "eval" / "llmlang" / "tasks.yaml"
LLMLANG = os.environ.get("LLMLANG_BIN", "llmlang")
RUN_TIMEOUT_S = 20

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)
_DIAG_RE = re.compile(r"\b(E\d{3})\b")


def load_tasks(path: Path = TASKS_PATH) -> list[dict]:
    with open(path) as f:
        return yaml.safe_load(f)


def build_tests(task: dict) -> str:
    """Render the hidden test block for a task."""
    parts = []
    for i, (call, expect) in enumerate(task.get("cases") or []):
        parts.append(
            f'M "test" "case {i}" : zz_hidden_{i}:int\n'
            f"    ? = {call} {expect}\n"
            f"        0\n"
            f'        ! "case {i} failed: {call.replace(chr(34), "")}"\n'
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


def run_task(code: str, task: dict) -> RunResult:
    return run_source(code + "\n\n" + build_tests(task))


def run_source(source: str, timeout: int = RUN_TIMEOUT_S) -> RunResult:
    """Run `llmlang test` on a complete module in an isolated temp dir."""
    with tempfile.TemporaryDirectory(prefix="llmeval-") as td:
        src = Path(td) / "candidate.llm"
        src.write_text(source)
        try:
            proc = subprocess.run(
                [LLMLANG, "test", str(src), "--format", "json"],
                cwd=td, capture_output=True, text=True, timeout=timeout,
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
                         error="\n".join(err.splitlines()[:6]))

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
