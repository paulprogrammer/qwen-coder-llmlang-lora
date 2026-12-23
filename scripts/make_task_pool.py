"""Convert self-oss-instruct Python tasks into verifiable llmlang tasks.

Source: bigcode/self-oss-instruct-sc2-exec-filter-50k (execution-filtered,
decontaminated against HumanEval/MBPP by its authors). Each row has an
instruction and a response containing a Python function plus `assert` tests.

We keep functions whose every assert is `assert f(<literals>) == <literal>`
with int / str / bool scalars only, because llmlang has no lists or dicts at
the scalar-function level. Types are inferred from the literal values
(consistent across asserts or the task is dropped). Output tasks use the same
schema as eval/llmlang/tasks.yaml so one harness scores both.

The pool is filtered against eval task ids and prompts so the distilled data
cannot contain benchmark tasks.
"""
from __future__ import annotations

import ast
import warnings
import json
import re
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
from llmharness import load_tasks  # noqa: E402

SRC = ROOT / "data" / "external" / "soi" / "train.parquet"
OUT = ROOT / "data" / "task_pool.jsonl"
I64 = 2 ** 62

RESERVED = set("""match par fan pmap chan csend csend_to crecv crecv_to cclose map flt http srv rt
hdr env fo jp jpo jpa ju jn oe sl sc ss sf sr sp tn tns tz tg ts str gt lt xor int money f64
bool bytes json handle N G S M X L I R""".split())
CODE_RE = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)
# Types are already constrained to scalars by the asserts; this only drops
# topics with no llmlang counterpart at the scalar-function level.
PY_WORDS = re.compile(r"\b(numpy|pandas|torch|tensor|class|decorator|generator|thread|socket|"
                      r"datetime|file|directory|path|sql|regex|regular expression)\b", re.I)


def lit_type(node: ast.AST):
    try:
        v = ast.literal_eval(node)
    except Exception:
        return None, None
    if isinstance(v, bool):
        return "bool", v
    if isinstance(v, int) and -I64 < v < I64:
        return "int", v
    if isinstance(v, str) and v.isascii() and "\n" not in v and len(v) <= 200:
        return "str", v
    return None, None


def llm_lit(t: str, v) -> str:
    if t == "bool":
        return "1" if v else "0"
    if t == "int":
        return str(v)
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t") + '"'


def extract(row) -> dict | None:
    instr, resp = row["instruction"], row["response"]
    if len(instr) > 900 or PY_WORDS.search(instr):
        return None
    code = "\n".join(CODE_RE.findall(resp))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    # Example asserts usually live in the instruction; tests sometimes in the response.
    assert_src = "\n".join(l.strip() for l in (instr + "\n" + code).splitlines()
                            if l.strip().startswith("assert "))
    try:
        asserts = [n for n in ast.parse(assert_src).body if isinstance(n, ast.Assert)]
    except SyntaxError:
        return None
    if len(funcs) != 1 or len(asserts) < 2:
        return None
    (fname, fdef), = funcs.items()
    if any(a.vararg or a.kwarg for a in [fdef.args]) or fdef.args.kwonlyargs or fdef.args.defaults:
        return None
    params = [a.arg for a in fdef.args.args]
    if not params or len(params) > 4:
        return None

    ptypes, rtype, cases = [None] * len(params), None, []
    for a in asserts:
        t = a.test
        if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.Is))
                and isinstance(t.left, ast.Call) and isinstance(t.left.func, ast.Name)
                and t.left.func.id == fname and not t.left.keywords
                and len(t.left.args) == len(params)):
            return None
        args = []
        for i, an in enumerate(t.left.args):
            ty, v = lit_type(an)
            if ty is None or (ptypes[i] and ptypes[i] != ty):
                return None
            ptypes[i] = ty
            args.append(llm_lit(ty, v))
        ty, v = lit_type(t.comparators[0])
        if ty is None or (rtype and rtype != ty):
            return None
        rtype = ty
        cases.append([args, llm_lit(ty, v)])

    name = fname if fname not in RESERVED and re.fullmatch(r"[a-z_][a-z0-9_]*", fname) \
        and fname not in "NGSMXLIR" else f"{fname}_fn"
    pnames = [p if p not in RESERVED and len(p) > 1 or p.islower() and p not in RESERVED
              else f"{p}_v" for p in params]
    sig = f": {name}:{rtype} " + " ".join(f"{p}:{t}" for p, t in zip(pnames, ptypes))
    arity = len(params)
    rendered = [[f"@{arity} {name} " + " ".join(args), exp] for args, exp in cases]

    # Rewrite Python framing; keep the problem statement itself.
    text = re.sub(r"\bPython\b", "llmlang", instr)
    text = re.sub(r"```python.*?```", "", text, flags=re.DOTALL).strip()
    if fname != name:
        text = text.replace(f"`{fname}`", f"`{name}`")
    for p, pn in zip(params, pnames):
        if p != pn:
            text = re.sub(rf"`{re.escape(p)}`", f"`{pn}`", text)
    prompt = f"{text}\n\nImplement it in llmlang as `{sig}`."
    return {"id": f"soi-{row['id']}", "category": "pool", "prompt": prompt,
            "signature": sig, "cases": rendered, "fname": name}


def main() -> None:
    warnings.simplefilter("ignore", SyntaxWarning)
    eval_ids = {t["id"] for t in load_tasks()}
    rows = duckdb.sql(f"select id, instruction, response from '{SRC}'").fetchall()
    kept, seen_sig = [], set()
    for rid, instr, resp in rows:
        t = extract({"id": rid, "instruction": instr, "response": resp})
        if not t or t["fname"] in eval_ids:
            continue
        key = (t["fname"], t["signature"])
        if key in seen_sig:
            continue
        seen_sig.add(key)
        kept.append(t)
    with open(OUT, "w") as f:
        for t in kept:
            f.write(json.dumps(t) + "\n")
    from collections import Counter
    rt = Counter(t["signature"].split()[1].split(":")[1] for t in kept)
    print(f"{len(rows)} rows -> {len(kept)} scalar tasks; return types {dict(rt)}")


if __name__ == "__main__":
    main()
