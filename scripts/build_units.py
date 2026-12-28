"""Slice the real llmlang corpus into (signature, code) training units.

Three unit kinds, matching the formats used at evaluation time:
  module    one function plus the transitive closure of helpers, shapes, and
            imports it needs; the slice must compile on its own (Holdout A format)
  function  one function to add to an existing module, whose imports and shapes
            are given in the prompt (Holdout B format)
  program   a whole small file with `main`

Isolation: held-out files are dropped by path and content hash. Any function
that shares a name with a holdout target, or is a near copy of any holdout
function, is dropped together with every unit that would contain it.

Output: data/units.jsonl, data/units_manifest.json, data/heldout/*.llm
"""
from __future__ import annotations

import collections
import difflib
import functools
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
from llmharness import holdout_tasks  # noqa: E402
from repo_prompts import strip_prompts  # noqa: E402
from syntax import migrate  # noqa: E402

PROJ = ROOT.parent
# The compiler repo is read from the pinned build, not the live checkout.
LLMLANG, DOCS = (ROOT / "work" / "llmlang").resolve(), PROJ / "llmlang-docs"
PEPPER = PROJ / "pepperminto-enhanced" / "services"
PORTS = ROOT / "ports"  # MIT and ISC, not CC0: see ports/README.md
PORTS_HELDOUT = {"ports/go-mod-outdated/go-mod-outdated.llm"}
PPL_HELDOUT = [PEPPER / "knowledge/knowledge.llm",
               DOCS / "rosetta/08-bounded-channel/llmlang/main.llm",
               DOCS / "rosetta/09-auth-guards/llmlang/main.llm"]
SKIP_DIRS = {"target", ".git", "node_modules", "editors", "negative", "harness"}
MAX_CODE_TOKENS = 1300
MAX_PROGRAM_TOKENS = 1850  # programs carry no context, so more of the 2048-token window is free
MAX_CONTEXT_TOKENS = 500
SIMILAR = 0.85

WORD = re.compile(r"[A-Za-z_]\w*")
SIG = re.compile(r"^(?:X )?: ([A-Za-z_]\w*):(\S+)(.*)$")
SHAPE = re.compile(r"^(?:X )?# ([A-Za-z_]\w*)\b")
IMPORT = re.compile(r"^I (\w+) (\w+(?: +\w+)*)")
TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\w+|\S')

tok = AutoTokenizer.from_pretrained(ROOT / "models" / "Qwen2.5-Coder-1.5B-Instruct")


def ntok(s: str) -> int:
    return len(tok(s, add_special_tokens=False).input_ids)


def norm_hash(s: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", s).strip().encode()).hexdigest()


def blocks_of(src: str) -> list[dict]:
    """Top-level blocks, comments stripped, `M` tags attached to what follows."""
    raw, cur, in_raw = [], [], False
    for line in src.splitlines():
        if not in_raw and line.lstrip().startswith("//"):
            continue
        starts = not in_raw and line and not line[0].isspace()
        if starts and cur and not all(l.startswith("M ") for l in cur if l.strip()):
            raw.append("\n".join(cur).strip("\n"))
            cur = []
        if line.count('"""') % 2:
            in_raw = not in_raw
        if line.strip() or in_raw:
            cur.append(line.rstrip() if not in_raw else line)
    if cur:
        raw.append("\n".join(cur).strip("\n"))
    out = []
    for text in filter(str.strip, raw):
        head = next((l for l in text.splitlines() if not l.startswith("M ")), "")
        inline_test = re.match(r'M "test"', text) is not None
        if inline_test:
            out.append({"kind": "test", "name": "", "text": text})
        elif m := SIG.match(head):
            out.append({"kind": "fn", "name": m.group(1), "sig": head, "text": text})
        elif m := SHAPE.match(head):
            out.append({"kind": "shape", "name": m.group(1), "text": text})
        elif m := IMPORT.match(head):
            # `I mod a b` is one block per symbol, so a slice keeps only what it uses.
            out += [{"kind": "import", "name": sym, "mod": m.group(1), "text": f"I {m.group(1)} {sym}"}
                    for sym in m.group(2).split()]
        else:
            out.append({"kind": "other", "name": "", "text": text})
    return out


IFACE = ROOT / "work" / "interfaces"
INCLUDES = [IFACE, LLMLANG / "lib", *sorted(p.parent for p in (LLMLANG / "lib").glob("*/*.llmi"))]
INC_ARGS = [a for d in INCLUDES for a in ("-I", str(d))]


def build_interfaces() -> None:
    """Compile the corpus's own library modules so their importers type-check."""
    IFACE.mkdir(parents=True, exist_ok=True)
    for lib in [PEPPER / "common/spearmint_common.llm", *sorted((LLMLANG / "tests/lang").glob("lib_*.llm"))]:
        subprocess.run(["llmlang", str(lib), "-o", str(IFACE / f"{lib.stem}.o"), *INC_ARGS],
                       check=True, capture_output=True, text=True)


def compiles(code: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="llmunit-") as td:
        src = Path(td) / "c.llm"
        src.write_text(code)
        r = subprocess.run(["llmlang", str(src), "-o", str(Path(td) / "c.o"), *INC_ARGS],
                           capture_output=True, text=True, timeout=60)
    return r.returncode == 0


def closure(target: dict, blocks: list[dict]) -> list[dict]:
    fns = {b["name"]: b for b in blocks if b["kind"] == "fn"}
    shapes = {b["name"]: b for b in blocks if b["kind"] == "shape"}
    need, todo = {target["name"]}, [target]
    while todo:
        text = todo.pop()["text"]
        for w in set(WORD.findall(text)):  # strings too: shape names and guards live there
            if w in need:
                continue
            if w in shapes or (w in fns and w != "main"):
                need.add(w)
                todo.append(shapes.get(w) or fns[w])
    body = "\n".join(b["text"] for b in blocks if b["kind"] == "fn" and b["name"] in need)
    words = set(WORD.findall(re.sub(r'"(?:\\.|[^"\\])*"', '""', body))) | \
        set(re.findall(r'^M "\w+" "(\w+)', body, re.M))
    return [b for b in blocks if (b["kind"] in ("fn", "shape") and b["name"] in need)
            or (b["kind"] == "import" and b["name"] in words)]


def join(blocks: list[dict]) -> str:
    imports = [b["text"] for b in blocks if b["kind"] == "import"]
    shapes = [b["text"] for b in blocks if b["kind"] in ("shape", "other")]
    fns = [b["text"] for b in blocks if b["kind"] == "fn"]
    parts = ["\n".join(imports)] * bool(imports) + ["\n".join(shapes)] * bool(shapes) + fns
    return "\n\n".join(parts)


def holdout_functions() -> tuple[set[str], list[str]]:
    names, bodies = set(), []
    for t in holdout_tasks():
        names.add(t["id"])
        code = t.get("reference") or t.get("solution") or ""
        bodies += [b["text"] for b in blocks_of(code) if b["kind"] == "fn"]
    for t in json.loads((ROOT / "eval/programs/tasks.json").read_text()):
        names |= set(t["units"])
        bodies += [b["text"] for b in blocks_of(t["reference"] + "\n" + t["postlude"])
                   if b["kind"] == "fn" and b["name"] != "main"]
    return names, bodies


@functools.lru_cache(maxsize=4096)
def spellings(text: str) -> tuple[list[str], list[str]]:
    """Tokens as written, and with everything optional since 2.1 removed, so that
    `@2 f $ a G $ b n 0` and `f a b.n` compare as equal."""
    bare = re.sub(r'("(?:\\.|[^"\\])*")|\b([a-z]\w*)\.([a-z]\w*)',
                  lambda m: m[1] or f"G {m[2]} {m[3]} 0", text)
    bare = re.sub(r'("(?:\\.|[^"\\])*")|@\d*|[$\[\]]', lambda m: m[1] or " ", bare)
    return TOKEN.findall(text), TOKEN.findall(bare)


def is_near_copy(text: str, held: list[str]) -> bool:
    for h in held:
        for a, b in zip(spellings(text), spellings(h)):
            if min(len(a), len(b)) < 0.7 * max(len(a), len(b)):
                continue
            if difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= SIMILAR:
                return True
    return False


def label(p: Path) -> str:
    if p.is_relative_to(PORTS):
        return f"ports/{p.relative_to(PORTS)}"
    return f"llmlang/{p.relative_to(LLMLANG)}" if p.is_relative_to(LLMLANG) else str(p.relative_to(PROJ))


def corpus_files() -> list[tuple[Path, str]]:
    held_paths = {str(p.relative_to(PROJ)) for p in PPL_HELDOUT} | PORTS_HELDOUT
    held_hash = {norm_hash(migrate(p.read_text())) for p in PPL_HELDOUT}
    for t in json.loads((ROOT / "eval/programs/tasks.json").read_text()):
        if t["mode"] == "harness":
            p = LLMLANG / t["source"]
            held_paths.add(f"llmlang/{t['source']}")
            held_hash.add(norm_hash(migrate(p.read_text())))
    out, seen = [], set()
    for base in (LLMLANG, DOCS, PEPPER, PORTS):
        for p in sorted(base.rglob("*.llm")):
            if SKIP_DIRS & set(p.relative_to(base).parts):
                continue
            src = migrate(p.read_text(errors="replace"))
            rel = label(p)
            h = norm_hash(src)
            if h in seen or rel in held_paths or h in held_hash:
                continue
            seen.add(h)
            out.append((p, src))
    return out


def main() -> None:
    build_interfaces()
    held_names, held_bodies = holdout_functions()
    units, stats, dropped = [], collections.Counter(), []
    for path, src in corpus_files():
        rel = label(path)
        # De Bruijn-index style is not idiomatic. Ignore comments and strings, which may mention ^0.
        if re.search(r"\^\d", re.sub(r'"(?:\\.|[^"\\\n])*"|//[^\n]*', "", src)):
            stats["skip_file:debruijn"] += 1
            continue
        blocks = blocks_of(src)
        if not compiles(join(blocks)):
            stats["skip_file:no_compile"] += 1
            print("does not compile after slicing:", rel)
            continue
        bad = {b["name"] for b in blocks if b["kind"] == "fn" and b["name"] != "main"
               and (b["name"] in held_names or is_near_copy(b["text"], held_bodies))}
        dropped += [f"{rel}:{n}" for n in sorted(bad)]
        local = {p.stem for p in path.parent.glob("*.llm")} | {"spearmint_common"}

        def add(kind: str, target: dict | None, code: str, used: list[dict], context: str, **extra) -> None:
            limit = MAX_PROGRAM_TOKENS if kind == "program" else MAX_CODE_TOKENS
            if ntok(code) > limit or ntok(context) > MAX_CONTEXT_TOKENS:
                stats[f"too_long:{kind}"] += 1
                return
            units.append({
                "id": f"{rel}#{target['name'] if target else 'main'}:{kind}", "kind": kind,
                "source": rel, "name": target["name"] if target else "main",
                "sig": target["sig"] if target else "", "code": code, "context": context,
                "shapes": [b["text"] for b in used if b["kind"] == "shape"],
                "local_imports": [b["text"] for b in used
                                  if b["kind"] == "import" and b["mod"] in local], **extra})
            stats[f"unit:{kind}"] += 1

        for b in blocks:
            if b["kind"] != "fn" or b["name"] == "main":
                continue
            used = closure(b, blocks)
            if any(u["kind"] == "fn" and u["name"] in bad for u in used):
                stats["dropped:holdout_overlap"] += 1
                continue
            code = join(used)
            if compiles(code):
                add("module", b, code, used, "")
            else:
                stats["slice_no_compile"] += 1
            ctx = [u for u in used if u["kind"] != "fn"]
            sigs = [u["sig"] for u in used if u["kind"] == "fn" and u["name"] != b["name"]]
            add("function", b, b["text"], used, join(ctx) + "".join(f"\n{s}" for s in sigs),
                helpers=sigs, prelude=join(ctx), module=code)
        mains = [b for b in blocks if b["kind"] == "fn" and b["name"] == "main"]
        if mains and not bad:
            keep = [b for b in blocks if b["kind"] != "test"]
            add("program", None, join(keep), keep, "")

    heldout_dir = ROOT / "data" / "heldout"
    heldout_dir.mkdir(parents=True, exist_ok=True)
    for p in PPL_HELDOUT:
        (heldout_dir / f"{p.parent.parent.name}__{p.parent.name}__{p.name}").write_text(strip_prompts(migrate(p.read_text())))
    (ROOT / "data" / "units.jsonl").write_text("".join(json.dumps(u) + "\n" for u in units))
    manifest = {"stats": dict(stats), "files": len({u["source"] for u in units}),
                "code_tokens": sum(ntok(u["code"]) for u in units),
                "dropped_for_holdout_overlap": dropped}
    (ROOT / "data" / "units_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
