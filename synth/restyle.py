"""Rewrite llmlang into the style the 2.1 spec prefers, without changing what it does.

A rewrite is kept only if the compiler produces a byte-identical object file for
the old and the new text. A step that fails for a whole answer is retried line by
line, so one odd line does not block the rest.

Two styles are used for training: "count" keeps the argument count on calls
(`@2 f a b`), and "bare" drops it wherever the grammar allows (`f a b`). A function
body cannot start with a bare name or call, so the marker always stays there.
"""
from __future__ import annotations

import collections
import functools
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "eval"), str(ROOT / "lib")]
from build_units import INC_ARGS  # noqa: E402
from llmharness import extract_code  # noqa: E402
from run_retry import compile_error  # noqa: E402

STYLES = ("count", "bare")
LITERAL = re.compile(r'("""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|//[^\n]*)')
IMPORT = re.compile(r"(?m)^I (\w+) ([\w ]+)\n")
START = r"(?m)^((?::|X :) [^\n]*\n\s+)"  # a signature line and the indent of its body
VALUE = r'(?:\$ \w+|G \$ \w+ \w+ (?:\$ \w+|\d+)|💰?-?\d[\d.]*|sl \$ \w+)'


def outside_literals(f):
    return lambda s: "".join(x if i % 2 else f(x) for i, x in enumerate(LITERAL.split(s)))


def group_imports(s: str) -> str:
    groups = collections.OrderedDict()
    for mod, syms in IMPORT.findall(s):
        groups.setdefault(mod, []).extend(syms.split())
    if not groups:
        return s
    at = IMPORT.search(s).start()
    lines = "".join(f"I {m} {' '.join(dict.fromkeys(v))}\n" for m, v in groups.items())
    return s[:at] + lines + IMPORT.sub("", s[at:])


def comparisons(s: str) -> str:
    for old, new in (("=", "ne"), ("lt", "ge"), ("gt", "le")):
        s = re.sub(rf"= {old} ({VALUE}) ({VALUE}) 0\b(?!\.)", rf"{new} \1 \2", s)
    return s


def row_zero(s: str) -> str:
    s = re.sub(r"\bS \$ ([a-z]\w*) (\w+) 0 ", r"S \1.\2 ", s)
    return re.sub(r"\bG \$ ([a-z]\w*) (\w+) 0(?![\w.])", r"\1.\2", s)


def guards(s: str) -> str:
    return re.sub(r"(?m)^(\s+\. )\? (.*\b[R!] .*\S) 0$", r"\1?! \2", s)


def dropper(marker: str):
    """Remove marker before a name, except where a function body starts with it."""
    def f(s: str) -> str:
        s = re.sub(START + rf"({marker})(?=[a-z_])", lambda m: m[1] + "\0" + m[2] + "\1", s)
        s = re.sub(rf"\0({marker})\1", lambda m: "\2" + m[1].replace("$", "\3").replace("@", "\4"), s)
        s = re.sub(rf"(?<![\w$@]){marker}(?=[a-z_])", "", s)
        return s.replace("\2", "").replace("\3", "$").replace("\4", "@")
    return outside_literals(f)


STEPS = [group_imports, outside_literals(comparisons), outside_literals(row_zero), guards, dropper(r"\$ ")]
DROP_COUNT = dropper(r"@\d* ?")


def steps(style: str) -> list:
    return STEPS + ([DROP_COUNT] if style == "bare" else [])


def object_hash(code: str) -> str:
    with tempfile.TemporaryDirectory(prefix="llmstyle-") as td:
        Path(td, "c.llm").write_text(code)
        r = subprocess.run(["llmlang", "c.llm", "-o", "c.o", *INC_ARGS], cwd=td, capture_output=True, timeout=60)
        return "" if r.returncode else hashlib.sha256(Path(td, "c.o").read_bytes()).hexdigest()


@functools.lru_cache(maxsize=None)
def restyle(code: str, style: str, before: str = "", after: str = "") -> str | None:
    """code in the given style, or None if the original does not compile in context."""
    whole = lambda c: "\n".join(p.strip("\n") for p in (before, c, after) if p.strip()) + "\n"  # noqa: E731
    want = object_hash(whole(code))
    if not want:
        return None
    code = code.strip("\n") + "\n"
    for step in steps(style):
        new = step(code)
        if new == code or object_hash(whole(new)) == want:
            code = new
            continue
        old, new = code.split("\n"), new.split("\n")
        if len(old) != len(new):
            continue
        for i, line in enumerate(new):
            if line != old[i]:
                trial = old[:i] + [line] + old[i + 1:]
                if object_hash(whole("\n".join(trial))) == want:
                    old = trial
        code = "\n".join(old)
    return code.strip("\n")


def restyle_row(row: dict, style: str) -> dict | None:
    """A training row with its answer, and any broken code it shows, in the given style."""
    system, user, answer = row["messages"]
    code, text = extract_code(answer["content"]), user["content"]
    row = dict(row)
    module = row.pop("module", "")
    broken = re.search(r"does not compile:\n\n```llm\n(.*?)\n```\n\nCompiler output:\n(.*?)\n\nFix it", text, re.S)
    if module:
        before, found, after = module.partition(code.strip())
        new = restyle(code, style, before, after) if found else None
    else:
        new = restyle(code, style)
    if new is None:
        return None
    if broken:
        # The rewrite must leave the same mistake in place. A wrong `@N` disappears
        # with the count, so the bare style then shows the broken code with counts.
        for shown in (style, "count"):
            bad = broken[1]
            for step in steps(shown):
                bad = step(bad + "\n").strip("\n")
            msg = compile_error(bad)
            if msg[:4] == broken[2][:4] and bad.strip() != new.strip():
                break
        else:
            return None
        text = text[:broken.start(1)] + bad + text[broken.end(1):broken.start(2)] + msg + text[broken.end(2):]
    return row | {"messages": [system, {**user, "content": text},
                               {**answer, "content": f"```llm\n{new}\n```"}]}
