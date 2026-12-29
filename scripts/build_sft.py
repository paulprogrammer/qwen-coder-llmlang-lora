"""Assemble the SFT set: (task -> valid llmlang) pairs plus compiler-repair traces.

Prompts use the exact wording of the two holdout formats, and never contain the
language spec, matching the primary (spec-free) evaluation condition. The
validation split holds out whole source files so its loss is not memorization.
It is a training diagnostic only; Holdouts A and B are separate.

Inputs: data/units.jsonl, data_src/unit_descriptions.json, data/sft/repairs.jsonl,
rosetta Python/Go/Node sources for the port-to-llmlang pairs.
Output: data/sft/{train,val}.jsonl, data/sft_mix.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "synth"))
from build_units import DOCS, PROJ, blocks_of, holdout_functions, is_near_copy, ntok  # noqa: E402
from break_code import make_repairs  # noqa: E402
from repo_prompts import RepoPrompts  # noqa: E402
from restyle import STYLES, restyle_row  # noqa: E402
from order import helpers_first  # noqa: E402
from describe_units import clean, key, load  # noqa: E402
from run_holdout_b import RULES  # noqa: E402
from run_llmlang_eval import FORMAT_RULES, SYSTEM_BASE  # noqa: E402

MAX_SEQ = 2048
MAX_HELPERS = 3        # more unnamed helpers than this and the prompt underspecifies the answer
REPAIR_REPEAT = 2


def chat(user: str, code: str, family: str, source: str) -> dict:
    return {"family": family, "source": source,
            "messages": [{"role": "system", "content": SYSTEM_BASE},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": f"```llm\n{code.strip()}\n```"}]}


def clean_sig(sig: str) -> str:
    return sig.strip()


def module_prompt(u: dict, desc: str) -> str:
    shapes = [s for s in u["shapes"]]
    head = ""
    if len(shapes) == 1:
        head = f"Declare the shape `{shapes[0]}` exactly as written, then write "
    elif shapes:
        head = "Declare these shapes exactly as written: " + ", ".join(f"`{s}`" for s in shapes) + ". Then write "
    else:
        head = "Write "
    out = f"{head}`{clean_sig(u['sig'])}`. {desc}"
    if u["local_imports"]:
        out += " Available from other project modules: " + ", ".join(f"`{i}`" for i in u["local_imports"]) + "."
    return out + "\n" + FORMAT_RULES


def function_prompt(u: dict, desc: str) -> str:
    lines = ["Write llmlang functions for an existing module.", ""]
    if u["prelude"].strip():
        lines += ["Already declared above your code (do not repeat these):", "```llm", u["prelude"], "```", ""]
    if u["helpers"]:
        lines += ["Already defined below your code (do not define): "
                  + ", ".join(f"`{h.strip()}`" for h in u["helpers"]) + ".", ""]
    lines += ["Write these functions, using exactly these signature lines:", "",
              f"`{clean_sig(u['sig'])}`", f"  {desc}"]
    return "\n".join(lines) + "\n\n" + RULES["harness"]


def program_prompt(desc: str, hint: str = "") -> str:
    if hint:
        return f"{hint}\n\n{RULES['program']}"
    desc = desc[:1].lower() + desc[1:]
    return f"Write a complete llmlang program (including `: main:int`) that {desc}\n\n{RULES['program']}"


def port_examples() -> list[dict]:
    out = []
    names, bodies = holdout_functions()
    for svc in sorted((DOCS / "rosetta").glob("0[1-7]*")):
        target = svc / "llmlang" / "main.llm"
        if not target.exists():
            continue
        fns = [b for b in blocks_of(target.read_text()) if b["kind"] == "fn" and b["name"] != "main"]
        if any(b["name"] in names or is_near_copy(b["text"], bodies) for b in fns):
            continue  # contains a function that overlaps a holdout task
        code = "\n".join(l for l in target.read_text().splitlines() if not l.startswith("//"))
        for lang, glob, fence in (("Python", "python/*.py", "python"), ("Go", "go/*.go", "go"),
                                  ("Node.js", "nodejs/*.js", "javascript")):
            srcs = sorted(svc.glob(glob))
            if len(srcs) == 1:
                user = (f"Port this {lang} program to llmlang with identical behavior.\n\n"
                        f"```{fence}\n{srcs[0].read_text().strip()}\n```\n\n{RULES['program']}")
                out.append(chat(user, code, "port", str(target.relative_to(PROJ))))
    return out


# Admitted only after a quoting bug in the test harness was fixed.
ADDED_SINCE = {"py-65598", "py-66745", "py-269561", "py-485230"}


def synth_examples(targeted_repeat: int, loops: bool, order) -> list[dict]:
    rows = []
    for r in map(json.loads, open(ROOT / "data" / "synth" / "translated.jsonl")):
        user = f"{r['prompt']}\nUse exactly this signature: `{r['signature']}`.\n{FORMAT_RULES}"
        rows.append(chat(user, order(r["code"]), "translated", r["id"]))
    for r in map(json.loads, open(ROOT / "data" / "synth" / "targeted.jsonl")):
        rows += [chat(r["prompt"] + "\n" + FORMAT_RULES, order(r["code"]), "targeted", r["id"])] * targeted_repeat
    if loops:
        for r in map(json.loads, open(ROOT / "data" / "synth" / "loops.jsonl")):
            rows.append(chat(r["prompt"] + "\n" + FORMAT_RULES, order(r["code"]), "loops", r["id"]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-only", action="store_true", help="leave out translated and targeted data")
    ap.add_argument("--llmlang-src", type=Path, default=ROOT / "work" / "llmlang",
                    help="tree to read // Prompt: hints from")
    ap.add_argument("--no-loops", action="store_true", help="leave out synth/loops.py data")
    ap.add_argument("--callers-first", action="store_true", help="round 2 behavior: keep the original function order")
    ap.add_argument("--published", action="store_true",
                    help="leave out four translations the published 7B v3 data did not have")
    ap.add_argument("--repairs", type=int, default=600,
                    help="repair examples to make by breaking training answers (synth/break_code.py)")
    ap.add_argument("--style", choices=("old", *STYLES), default="old",
                    help="rewrite answers in the 2.1 style, keeping (count) or dropping (bare) `@N` on calls")
    ap.add_argument("--targeted-repeat", type=int, default=2)
    ap.add_argument("--coverage", type=int, default=0, metavar="N",
                    help="add N copies of the rare-feature examples from synth/coverage.py (2.1 syntax, so use with --style)")
    ap.add_argument("--out", default=str(ROOT / "data" / "sft"))
    args = ap.parse_args()
    order = (lambda c: c) if args.callers_first else helpers_first
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    units = [json.loads(l) for l in open(ROOT / "data" / "units.jsonl")]
    descs = {k: {**v, "text": v["text"] if v["reviewed"] else clean(v["text"])} for k, v in load().items()}
    hints = RepoPrompts({"llmlang": args.llmlang_src, "llmlang-docs": PROJ / "llmlang-docs",
                         "pepperminto-enhanced": PROJ / "pepperminto-enhanced", "ports": ROOT / "ports"})
    fn_desc = {(u["source"], u["name"]): hints.function(u["source"], u["name"]) or descs.get(key(u), {}).get("text", "")
               for u in units if u["kind"] == "function"}
    rows, seen, skipped = [], set(), collections.Counter()
    from_hint = collections.Counter()
    for u in units:
        hint = hints.file(u["source"]) if u["kind"] == "program" else hints.function(u["source"], u["name"])
        desc = hint or descs.get(key(u), {}).get("text", "") if u["kind"] == "program" \
            else fn_desc.get((u["source"], u["name"]), "")
        if "PRIVATE KEY" in u["code"]:
            skipped["embedded_key"] += 1
            continue
        if not desc:
            skipped["no_description"] += 1
            continue
        dedupe = (u["kind"], hashlib.sha256(u["code"].encode()).hexdigest())
        if dedupe in seen:
            skipped["duplicate_code"] += 1
            continue
        seen.add(dedupe)
        from_hint[u["kind"]] += bool(hint)
        if u["kind"] == "module":
            if u["code"].count("\n: ") > MAX_HELPERS:
                skipped["too_many_helpers"] += 1
                continue
            rows.append(chat(module_prompt(u, desc), order(u["code"]), "module", u["source"]))
        elif u["kind"] == "function":
            rows.append(chat(function_prompt(u, desc), u["code"], "function", u["source"]) | {"module": u["module"]})
        else:
            rows.append(chat(program_prompt(desc, hint), u["code"], "program", u["source"]))
    rows += port_examples()
    repairs = [json.loads(l) for l in open(ROOT / "data" / "sft" / "repairs.jsonl")]

    fits = [r for r in rows + repairs
            if sum(ntok(m["content"]) for m in r["messages"]) + 30 <= MAX_SEQ]
    skipped["over_max_seq"] = len(rows) + len(repairs) - len(fits)

    rng = random.Random(0)
    # Fixed list, so adding a source file cannot reshuffle validation between rounds.
    val_src = set(json.loads((ROOT / "data_src" / "val_sources.json").read_text()))
    val = [r for r in fits if r["source"] in val_src]
    train = [r for r in fits if r["source"] not in val_src]
    train += [r for r in train if r["family"] == "repair"] * (REPAIR_REPEAT - 1)
    if not args.corpus_only:  # after the split, so validation is identical across variants
        train += synth_examples(args.targeted_repeat, not args.no_loops, order)
        if args.published:
            train = [r for r in train if r["source"] not in ADDED_SINCE]
    if args.style != "old":
        with ThreadPoolExecutor(8) as ex:
            train, val = [list(ex.map(lambda r: restyle_row(r, args.style), part)) for part in (train, val)]
        skipped["not_restyled"] = sum(r is None for r in train + val)
        train, val = [[r for r in part if r] for part in (train, val)]
    for r in train + val:
        r.pop("module", None)
    if args.repairs and not args.published and not args.corpus_only:
        made = make_repairs(train, args.repairs, lambda r: sum(ntok(m["content"]) for m in r["messages"]) + 30 <= MAX_SEQ)
        breaks = collections.Counter(r.pop("break") for r in made)
        train += made
    else:
        breaks = {}
    # Last, so every other row matches a build without them and the two can be compared.
    if args.coverage:
        for r in map(json.loads, open(ROOT / "data" / "synth" / "coverage.jsonl")):
            row = chat(r["prompt"] + "\n" + FORMAT_RULES, order(r["code"]), "coverage", r["id"])
            row = row if args.style == "old" else restyle_row(row, args.style)
            if row and sum(ntok(m["content"]) for m in row["messages"]) + 30 <= MAX_SEQ:
                train += [row] * args.coverage
            else:
                skipped["coverage_dropped"] += 1
    rng.shuffle(train)
    rng.shuffle(val)
    for name, part in (("train", train), ("val", val)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))
    report = {"train": len(train), "val": len(val),
              "train_mix": dict(collections.Counter(r["family"] for r in train).most_common()),
              "val_mix": dict(collections.Counter(r["family"] for r in val).most_common()),
              "train_answer_tokens": sum(ntok(r["messages"][2]["content"]) for r in train),
              "made_repairs": dict(breaks), "described_by_repo_hint": dict(from_hint), "skipped": dict(skipped), "val_sources": sorted(val_src)}
    (ROOT / "data" / "sft_mix.json" if out == ROOT / "data" / "sft" else out / "mix.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
