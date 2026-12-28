"""Make repair examples by breaking training answers that are known to work.

Each example is one training row whose answer got one small mistake (sometimes
two), the compiler's real output for it, and the original answer as the fix.
The prompt is built by eval/run_retry.py, so it is exactly what a model sees
in the retry loop. A break that still compiles is thrown away.

The mix follows what the nine trained v3 runs got wrong on sets A and B: of 200
answers that did not compile, 70 left extra tokens after a function body and 49
ran out of operands. Only training rows are used, so no benchmark task or
held-out file can enter through here.
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "eval")]
from llmharness import extract_code  # noqa: E402
from run_retry import compile_error, retry_prompt  # noqa: E402

FAMILIES = {"module", "function", "program", "translated", "targeted", "loops"}
TOKEN = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|//[^\n]*|[$>~] ?\^?\w+|[a-z]\w*\.[a-z]\w*|@\d* ?\w+|💰?-?\d[\d.]*|💰\S?|\w+|\S')
OPERAND = re.compile(r'[$>~] ?\^?\w+|[a-z]\w*\.[a-z]\w*|-?\d[\d.]*|"[\s\S]*"')
MODULES = ["io", "str", "num", "bytes", "json", "err", "file", "http", "args"]
WRONG_TYPE = {"int": ["i64", "integer"], "str": ["string", "text"], "f64": ["float"], "bool": ["boolean"], "money": ["decimal"]}


def body_tokens(code: str) -> list[re.Match]:
    """Tokens inside function bodies, leaving out imports, shapes and signatures."""
    out, pos = [], 0
    for m in TOKEN.finditer(code):
        start = code.rfind("\n", 0, m.start()) + 1
        if code[start:start + 1] in (" ", "\t") and not m[0].startswith("//"):
            out.append(m)
    return out


def operands(code: str) -> list[re.Match]:
    """Body tokens that are values: literals, marked names, and bare names of parameters and locals."""
    names = set(re.findall(r"(?<= )([a-z]\w*):\w", code)) | set(re.findall(r"\bL ([a-z]\w*) ", code))
    return [t for t in body_tokens(code) if OPERAND.fullmatch(t[0])
            or t[0] in names and not re.search(r"\bL $|[GS] \S+( \S+)? $", code[max(0, t.start() - 40):t.start()])]


def cut(code: str, m: re.Match) -> str:
    """Remove a token and the space after it, or its whole line if it stood alone."""
    a, b = m.span()
    ls, le = code.rfind("\n", 0, a) + 1, code.find("\n", b)
    le = len(code) if le < 0 else le
    if code[ls:le].strip() == m[0]:
        return code[:ls] + code[le + 1:]
    if code[b:b + 1] == " ":
        return code[:a] + code[b + 1:]
    return code[:a].rstrip(" ") + code[b:]


def pick(rng, items):
    items = list(items)
    return rng.choice(items) if items else None


def extra_operand(code, rng):
    m = pick(rng, operands(code))
    if not m:
        return None
    if rng.random() < 0.5:  # a leftover value at the end of a line or on its own line
        le = code.find("\n", m.end())
        le = len(code) if le < 0 else le
        line = code[code.rfind("\n", 0, m.start()) + 1:le]
        pad = re.match(r"\s*", line)[0]
        v = rng.choice(["0", "0", "1", m[0]])
        return code[:le] + (f"\n{pad}{v}" if rng.random() < 0.6 else f" {v}") + code[le:]
    return code[:m.end()] + f" {rng.choice(['0', '1', m[0]])}" + code[m.end():]


def missing_operator(code, rng):  # its operands become leftovers
    m = pick(rng, (t for t in body_tokens(code) if t[0] in {"=", "+", "-", "*", "&", "|", "sc", "gt", "lt", "<"}))
    return m and cut(code, m)


def missing_dot(code, rng):  # ends the function at what was meant to be one step
    m = pick(rng, re.finditer(r"(?m)^(\s+)\. (?=\S)", code))
    return m and code[:m.end(1)] + code[m.end():]


def missing_operand(code, rng):
    m = pick(rng, operands(code))
    return m and cut(code, m)


def missing_import(code, rng):
    m = pick(rng, re.finditer(r"(?m)^I \w+( \w+)+\n", code))
    if not m:
        return None
    _, mod, *syms = m[0].split()
    syms.remove(rng.choice(syms))
    return code[:m.start()] + (f"I {mod} {' '.join(syms)}\n" if syms else "") + code[m.end():]


def wrong_module(code, rng):
    m = pick(rng, re.finditer(r"(?m)^I (\w+)(?: \w+)+$", code))
    return m and code[:m.start(1)] + rng.choice([x for x in MODULES if x != m[1]]) + code[m.end(1):]


def bad_type(code, rng):
    m = pick(rng, re.finditer(r"(?<=\w):(int|str|f64|bool|money)\b(?=[^\n]*)", code))
    if not m:
        return None
    return code[:m.start()] + (":" + rng.choice(WRONG_TYPE[m[1]]) if rng.random() < 0.5 else "") + code[m.end():]


def wrong_arity(code, rng):
    m = pick(rng, re.finditer(r"@(\d) ?(?=\w)", code))
    if not m:
        return None
    n = int(m[1]) + rng.choice([-1, 1])
    return None if n < 0 else code[:m.start(1)] + str(n) + code[m.end(1):]


def missing_str(code, rng):
    m = pick(rng, re.finditer(r"(?<![:\w])💰?str (?=\S)", code)) or pick(rng, re.finditer(r"💰str (?=\S)", code))
    return m and code[:m.start()] + code[m.end():]


def early_move(code, rng):
    m = pick(rng, (t for t in operands(code) if re.fullmatch(r"(\$ ?)?[a-z]\w*", t[0])))
    return m and code[:m.start()] + "> " + m[0].lstrip("$ ") + code[m.end():]


def foreign_operator(code, rng):
    m = pick(rng, re.finditer(r"(?<= )(gt|lt|=|&|\|)(?= )", code))
    swap = {"gt": [">=", ">"], "lt": ["<=", "<="], "=": ["==", "!="], "&": ["&&", "and"], "|": ["||", "or"]}
    return m and code[:m.start()] + rng.choice(swap[m[1]]) + code[m.end():]


def typed_let(code, rng):
    m = pick(rng, re.finditer(r"(?<=\bL )[a-z]\w*(?= )", code))
    return m and code[:m.end()] + ":" + rng.choice(["int", "str"]) + code[m.end():]


def bare_start(code, rng):  # a body that starts with a bare name reads as another parameter
    m = pick(rng, re.finditer(r"(?m)^: [^\n]*\n\s+(\$ |@\d? ?)(?=[a-z])", code))
    return m and code[:m.start(1)] + code[m.end(1):]


def guard_mixup(code, rng):  # `?` without its else value, or `?!` with one
    m = pick(rng, re.finditer(r"(?m)(?<=\. )\?!?(?= )", code))
    return m and code[:m.start()] + ("?" if m[0] == "?!" else "?!") + code[m.end():]


# The last two only exist since 2.1, so their share is a guess.
BREAKS = [(extra_operand, 18), (missing_operator, 9), (missing_dot, 12), (missing_operand, 21), (missing_import, 7),
          (wrong_module, 4), (bad_type, 6), (wrong_arity, 6), (missing_str, 4), (early_move, 3),
          (foreign_operator, 2), (typed_let, 2), (bare_start, 3), (guard_mixup, 3)]


def usable(row: dict) -> tuple[str, str] | None:
    """The answer's code and the declarations it needs above it, or None."""
    user = row["messages"][1]["content"]
    if row["family"] not in FAMILIES or "Already defined below your code" in user:
        return None
    m = re.search(r"Already declared above your code.*?```llm\n(.*?)```", user, re.S)
    return extract_code(row["messages"][2]["content"]), (m[1].rstrip() if m else "")


def make_repairs(rows: list[dict], count: int, fits, seed: int = 0) -> list[dict]:
    """Return count repair rows made from distinct answers in rows."""
    rng = random.Random(seed)
    pool = {}
    for r in rows:
        u = usable(r)
        if u and u not in pool:
            pool[u] = r
    items = list(pool.items())
    rng.shuffle(items)
    quota = {f: round(count * w / 100) for f, w in BREAKS}
    # Plan several breaks per answer up front, so the result does not depend on
    # thread timing, then compile them all.
    plan, per_break = [], collections.Counter()
    for f, _ in BREAKS:
        for (code, prelude), r in rng.sample(items, len(items)):
            if per_break[f] >= quota[f] * 3:
                break
            broken = f(code, rng)
            if broken and rng.random() < 0.08:
                broken = rng.choice(BREAKS)[0](broken, rng) or broken
            if broken and broken != code:
                per_break[f] += 1
                plan.append((f, code, prelude, r, broken))
    with ThreadPoolExecutor(8) as ex:
        errors = list(ex.map(lambda p: compile_error(p[4], p[2]), plan))
        bases = list(ex.map(lambda c: compile_error(*c), [(p[1], p[2]) for p in plan]))
    out, used, got, taken = [], collections.Counter(), collections.Counter(), set()
    # The second pass fills up when a break has too few candidates, as wrong_arity
    # does once calls carry no count.
    for spare, i in [(False, i) for i in range(len(plan))] + [(True, i) for i in range(len(plan))]:
        (f, code, prelude, r, broken), err, base = plan[i], errors[i], bases[i]
        if spare and (len(out) >= count or i in taken or f not in (missing_operand, extra_operand, missing_dot)):
            continue
        # Two examples per answer at most, and never one whose fix fails to compile.
        if not err or base or (not spare and got[f] >= quota[f]) or used[code] >= 2 or len(err) > 900:
            continue
        head, user, answer = r["messages"]
        row = {"family": "repair_made", "source": r["source"], "messages": [
            head, {"role": "user", "content": retry_prompt(user["content"], broken, err, "error")}, answer]}
        if not fits(row):
            continue
        got[f] += 1
        taken.add(i)
        used[code] += 1
        out.append(row | {"break": f.__name__})
    return out


if __name__ == "__main__":  # preview: synth/break_code.py <train.jsonl> [count]
    rows = [json.loads(l) for l in open(sys.argv[1])]
    made = make_repairs(rows, int(sys.argv[2]) if len(sys.argv) > 2 else 60, lambda r: True)
    print(collections.Counter(r["break"] for r in made))
    for r in random.Random(1).sample(made, min(6, len(made))):
        print("=" * 30, r["break"], r["source"])
        print(r["messages"][1]["content"][-900:])
