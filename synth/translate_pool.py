"""Run py2llm over self-oss-instruct and keep only verified translations.

A translation is admitted when it compiles, passes the dataset's own asserts,
and matches the Python original on generated inputs (including negatives and
empty strings). The Python is executed only after py2llm accepted it, which
limits it to pure int/str/bool code.

Isolation from the holdouts: a function is dropped if it shares a name with a
holdout target, is a near copy of a holdout function, or simply solves any
Holdout A task (its Python passes every hidden case), whatever it is called.

Output: data/synth/translated.jsonl, data/synth_stats.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import random
import re
import signal
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
for d in ("lib", "scripts", "synth"):
    sys.path.insert(0, str(ROOT / d))
from build_units import holdout_functions, is_near_copy  # noqa: E402
from llmharness import holdout_tasks, run_task  # noqa: E402
from make_task_pool import CODE_RE, llm_lit, lit_type  # noqa: E402
from py2llm import RESERVED, Unsupported, lit, translate  # noqa: E402

SRC = ROOT / "data" / "external" / "soi" / "train.parquet"
OUT = ROOT / "data" / "synth" / "translated.jsonl"
MAX_LINES, MAX_WIDTH = 45, 110
WORDS = ["", "a", "abc", "Hello World", "racecar", "test123", "a,b,c", "  x y ", "ZZtop", "42", "foo bar baz", "aAbB"]
# Prompt sentences that only make sense for Python.
PY_ONLY = re.compile(r"\b(comprehension|exception|import|lambda|generator|iterator|decorator|docstring|type hint|"
                     r"annotation|list|dict|dictionary|tuple|set|loop|recursion|recursive|recursively|built-in|class|"
                     r"library|module|ternary|conditional expression|f-string|assert|assertions|following code|"
                     r"example|instance|documentation|comments?|Python)\b", re.I)


NOISE = re.compile(r"should pass|^(Output|Input|Example)s?:|^\W*$|without using", re.I)


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout


def lit_or_none(tree) -> object:
    try:
        return ast.literal_eval(tree)
    except Exception:
        return None


def clean_prompt(instr: str) -> str:
    text = re.sub(r"```.*?(```|$)", " ", instr, flags=re.S)
    text = re.sub(r"\bPython (function|program|script|code|method)\b", r"function", text)
    text = re.sub(r"\ba function\b", "a function", text)
    text = re.sub(r"\s*\b(in|using) Python\b|\bPython\b\s*", " ", text)
    keep, first = [], True
    for para in text.split("\n"):
        sents = []
        for s in re.split(r"(?<=[.!?])\s+", para.strip()):
            # The opening sentence states the task, so it always stays.
            if s and (first or not PY_ONLY.search(s)) and not NOISE.search(s):
                sents.append(re.sub(r" {2,}", " ", s))
                first = False
        if sents:
            keep.append(" ".join(sents))
    return re.sub(r"\n{2,}", "\n", "\n".join(keep)).strip()


def candidate(row) -> dict | str:
    rid, instr, resp = row
    code = "\n".join(CODE_RE.findall(resp))
    if len(instr) > 1200 or len(code) > 2500:
        return "too_long"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return "no_parse"
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1:
        return "not_one_function"
    f = fns[0]
    a = f.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.defaults or f.decorator_list or not 1 <= len(a.args) <= 4:
        return "signature"
    names = {"int": "int", "str": "str", "bool": "bool"}
    ptypes = [names.get(getattr(x.annotation, "id", "")) for x in a.args]
    ret = names.get(getattr(f.returns, "id", ""))
    cases = []
    src = "\n".join(l.strip() for l in (instr + "\n" + code).splitlines() if l.strip().startswith("assert "))
    try:
        asserts = [n.test for n in ast.parse(src).body if isinstance(n, ast.Assert)]
    except (SyntaxError, ValueError):
        asserts = []
    for t in asserts:
        if not (isinstance(t, ast.Compare) and isinstance(t.left, ast.Call) and len(t.ops) == 1
                and getattr(t.left.func, "id", "") == f.name and len(t.left.args) == len(a.args)
                and not t.left.keywords):
            continue
        ts = [lit_type(x) for x in t.left.args]
        r = lit_type(t.comparators[0])
        if any(x[0] is None for x in ts) or r[0] is None:
            return "assert_types"
        for i, (ty, _) in enumerate(ts):
            ptypes[i] = ptypes[i] or ty
            if ptypes[i] != ty:
                return "assert_types"
        ret = ret or r[0]
        if ret != r[0]:
            return "assert_types"
        cases.append(([x[1] for x in ts], r[1]))
    if None in ptypes or ret is None:
        return "unknown_types"
    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            v = lit_or_none(n.value)
            if isinstance(v, (int, str)):
                consts[n.targets[0].id] = v
    return {"id": f"py-{rid}", "f": f, "ptypes": ptypes, "ret": ret, "cases": cases, "consts": consts, "instr": instr}


def generate(rng: random.Random, ptypes: list[str], strings: list[str]) -> list:
    out = []
    for t in ptypes:
        if t == "int":
            out.append(rng.choice([rng.randint(-20, 20), rng.randint(0, 12), rng.randint(0, 300), rng.randint(-500, 5000)]))
        elif t == "bool":
            out.append(rng.random() < 0.5)
        else:
            out.append(rng.choice(strings))
    return out


HELD = None


def held():
    global HELD
    if HELD is None:
        names, bodies = holdout_functions()
        solved = []
        for t in holdout_tasks():
            m = re.search(r"`: \w+:(\w+)((?: \w+:\w+)*)`", t["prompt"])
            cases = t.get("cases") or []
            if not m or not cases:
                continue
            types = [p.split(":")[1] for p in m[2].split()]
            rows = []
            for call, want in cases:
                toks = re.findall(r'"(?:\\.|[^"\\])*"|\S+', call)[2:]
                vals = [lit_or_none(ast.parse(x, mode="eval").body) if re.match(r'^(".*"|-?\d+)$', x, re.S) else None
                        for x in [*toks, str(want)]]
                if None in vals or len(toks) != len(types):
                    rows = None
                    break
                rows.append((vals[:-1], vals[-1]))
            if rows:
                solved.append((t["id"], types, m[1], rows))
        HELD = names, bodies, solved
    return HELD


def process(row) -> tuple[str, dict | None]:
    warnings.simplefilter("ignore")
    try:
        c = candidate(row)
    except (RecursionError, MemoryError):
        return "no_parse", None
    if isinstance(c, str):
        return c, None
    f = c["f"]
    names, bodies, solved = held()
    if f.name in names:
        return "holdout_name", None
    name = f.name.lower() if re.fullmatch(r"[A-Za-z_]\w*", f.name) else "solve"
    name = name.strip("_") or "solve"
    if name in RESERVED or len(name) < 2:
        name += "_fn"
    py_src = ast.unparse(f)
    try:
        code, sig, pnames = translate(ast.parse(py_src).body[0], name, c["ptypes"], c["ret"], c["consts"])
    except Unsupported as e:
        return "unsupported:" + re.sub(r"[^a-zA-Z ].*", "", str(e)).strip(), None
    except (RecursionError, KeyError, AttributeError, IndexError, TypeError, ValueError) as e:
        return f"translator_error:{type(e).__name__}", None
    if code.count("\n") > MAX_LINES or max(map(len, code.splitlines())) > MAX_WIDTH:
        return "too_big", None

    ns: dict = dict(c["consts"])
    exec(compile(ast.parse(py_src), "<py>", "exec"), ns)
    fn = ns[f.name]
    typ = {"int": int, "str": str, "bool": bool}[c["ret"]]

    def call(args):
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        try:
            r = fn(*args)
        except (Exception, Timeout):
            return None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if type(r) is not typ or typ is int and abs(r) >= 2 ** 62:
            return None
        return r

    for tid, types, rt, rows in solved:
        if types == c["ptypes"] and (rt == c["ret"] or {rt, c["ret"]} == {"int", "bool"}):
            if all(call(a) == w for a, w in rows):
                return "holdout_solves", None
    if is_near_copy(code, bodies) or any(is_near_copy(b, bodies) for b in code.split("\n\n")):
        return "holdout_near_copy", None

    if any(call(a) != w for a, w in c["cases"]):
        return "python_fails_own_asserts", None
    rng = random.Random(c["id"])
    consts = re.findall(r"'([^'\n]{1,20})'", py_src)
    strings = WORDS + [x for x in consts if x.isascii() and x.isprintable()] + \
        [v for a, _ in c["cases"] for v in a if isinstance(v, str)]
    checks, seen = list(c["cases"][:6]), {repr(a) for a, _ in c["cases"]}
    for _ in range(120):
        if len(checks) >= 16:
            break
        args = generate(rng, c["ptypes"], strings)
        if repr(args) in seen:
            continue
        seen.add(repr(args))
        r = call(args)
        if r is None:
            continue
        try:
            for v in [*args, r]:
                lit(v)
        except Unsupported:
            continue
        checks.append((args, r))
    if len(checks) < 5 or len({repr(r) for _, r in checks}) < 2:
        return "weak_tests", None
    cases = [[f"@{len(a)} {name} " + " ".join(llm_lit(t, v) for t, v in zip(c["ptypes"], a)), llm_lit(c["ret"], r)]
             for a, r in checks]
    res = run_task(code, {"cases": cases})
    if not res.compiled:
        return f"compile_fail:{res.diagnostic}", {"id": c["id"], "code": code, "error": res.error, "py": py_src}
    if not res.passed:
        return "test_fail", {"id": c["id"], "code": code, "error": res.error, "py": py_src}

    prompt = clean_prompt(c["instr"])
    for old, new in [(f.name, name)] + list(zip([x.arg for x in f.args.args], pnames)):
        if old != new:
            prompt = re.sub(rf"`{re.escape(old)}\b", f"`{new}", prompt)
    if len(prompt) < 40:
        return "prompt_too_thin", None
    return "ok", {"id": c["id"], "name": name, "signature": sig.strip(), "prompt": prompt, "code": code,
                  "cases": cases, "py": py_src}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    q = f"select id, instruction, response from '{SRC}'" + (f" limit {args.limit}" if args.limit else "")
    rows = duckdb.sql(q).fetchall()
    stats, kept, bad, seen = collections.Counter(), [], [], set()
    with ProcessPoolExecutor(args.workers) as ex:
        for status, r in ex.map(process, rows, chunksize=64):
            if status == "ok":
                key = re.sub(rf"\b{re.escape(r['name'])}", "F", r["code"])
                if key in seen:
                    status = "duplicate"
                else:
                    seen.add(key)
                    kept.append(r)
            elif r:
                bad.append({"status": status, **r})
            stats[status] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in kept))
    (OUT.parent / "rejects.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    (ROOT / "data" / "synth_stats.json").write_text(json.dumps(dict(stats.most_common()), indent=1))
    print(json.dumps(dict(stats.most_common(45)), indent=1))


if __name__ == "__main__":
    main()
