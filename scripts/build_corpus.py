"""Build SFT examples from the real llmlang corpus.

Sources (read-only): ../llmlang, ../llmlang-docs, ../pepperminto-enhanced/services.
Output: data/sft/corpus_*.jsonl (chat-format) and data/heldout/ (raw files for
the perplexity eval), plus data/corpus_manifest.json describing the split.

Example families:
  program    - "write a program that ..." -> whole file (files that fit)
  continue   - module prefix -> next top-level definitions (large files)
  translate  - rosetta Python/Go/Node.js -> llmlang, and llmlang -> Python
  diagnose   - negative tests: code -> expected diagnostic + explanation
  docs       - documentation sections, so the model absorbs the reference

Held out entirely (never in any family): the HELDOUT files below. They feed
the held-out perplexity eval, which needs real code the model has not seen.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
from llmharness import diagnostic_of, load_tasks  # noqa: E402

PROJ = ROOT.parent
LLMLANG = PROJ / "llmlang"
DOCS = PROJ / "llmlang-docs"
PEPPER = PROJ / "pepperminto-enhanced" / "services"
TOKENIZER = ROOT / "models" / "Qwen2.5-Coder-1.5B-Instruct"
MAX_TOKENS = 2048          # per example, prompt + answer; fits the 7B QLoRA budget
CONT_PREFIX_TOKENS = 900   # context shown before a continuation
CONT_TARGET_TOKENS = 800   # continuation length

HELDOUT = [
    PEPPER / "knowledge" / "knowledge.llm",
    DOCS / "rosetta" / "08-bounded-channel" / "llmlang" / "main.llm",
    DOCS / "rosetta" / "09-auth-guards" / "llmlang" / "main.llm",
]
HELDOUT_ROSETTA = {"08-bounded-channel", "09-auth-guards"}

SYSTEM = ("You are an expert programmer writing llmlang, a statically typed, prefix-arity "
          "language compiled with LLVM. Source files use the .llm extension.")

tok = AutoTokenizer.from_pretrained(TOKENIZER)


def ntok(s: str) -> int:
    return len(tok(s, add_special_tokens=False).input_ids)


def chat(user: str, assistant: str, source: str, family: str) -> dict:
    return {"family": family, "source": source,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


def fence(code: str, lang: str = "llm") -> str:
    return f"```{lang}\n{code.rstrip()}\n```"


def fits(ex: dict) -> bool:
    return sum(ntok(m["content"]) for m in ex["messages"]) + 40 <= MAX_TOKENS


def header_comment(code: str) -> str:
    lines = []
    for line in code.splitlines():
        if line.startswith("//"):
            lines.append(line[2:].strip())
        elif line.strip() == "" and not lines:
            continue
        else:
            break
    return " ".join(x for x in lines if x).strip()


def top_level_blocks(code: str) -> list[str]:
    """Split a module at blank lines that precede a non-indented line."""
    blocks, cur = [], []
    lines = code.splitlines()
    for i, line in enumerate(lines):
        cur.append(line)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() == "" and nxt and not nxt[:1].isspace():
            blocks.append("\n".join(cur))
            cur = []
    if cur:
        blocks.append("\n".join(cur))
    return [b for b in blocks if b.strip()]


def collect_llm_files() -> list[Path]:
    files = []
    for base in (LLMLANG, DOCS, PEPPER):
        for p in sorted(base.rglob("*.llm")):
            # editors/zed/grammars/llmlang is a nested checkout of llmlang-docs:
            # pure duplication, including the held-out rosetta programs.
            if any(part in {"target", ".git", "node_modules", "editors"} for part in p.parts):
                continue
            files.append(p)
    return files


def rel(p: Path) -> str:
    return str(p.relative_to(PROJ))


def program_examples(files: list[Path], seen: set[str]) -> list[dict]:
    out = []
    for p in files:
        code = p.read_text(errors="replace")
        if "/negative/" in str(p) or not code.strip():
            continue
        h = hashlib.sha256(code.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        desc = header_comment(code)
        name = p.stem.replace("_", " ")
        parent = p.parent.name
        if desc:
            user = f"Write an llmlang program ({p.name}). {desc}"
        else:
            user = f"Write the llmlang module `{parent}/{p.name}` ({name})."
        ex = chat(user, fence(code), rel(p), "program")
        if fits(ex):
            out.append(ex)
            continue
        # Too large: emit sliding prefix -> continuation pairs at top-level boundaries.
        blocks = top_level_blocks(code)
        i = 0
        while i < len(blocks):
            prefix, j = [], i
            while j > 0 and ntok("\n".join([blocks[j - 1]] + prefix)) < CONT_PREFIX_TOKENS:
                j -= 1
                prefix.insert(0, blocks[j])
            target, k = [], i
            while k < len(blocks) and (not target or
                                       ntok("\n".join(target + [blocks[k]])) < CONT_TARGET_TOKENS):
                target.append(blocks[k])
                k += 1
            what = f"the llmlang module {p.parent.name}/{p.name}"
            if prefix:
                user = (f"Continue {what}. Here is the code so far:\n\n"
                        f"{fence(chr(10).join(prefix))}\n\nWrite the next definitions.")
            else:
                user = f"Write the beginning of {what}" + (f" ({desc})" if desc else "") + "."
            ex = chat(user, fence("\n".join(target)), f"{rel(p)}#{i}", "continue")
            if fits(ex):
                out.append(ex)
            i = k
    return out


def translate_examples() -> list[dict]:
    out = []
    for svc in sorted((DOCS / "rosetta").glob("0*")):
        if svc.name in HELDOUT_ROSETTA:
            continue
        llm = svc / "llmlang" / "main.llm"
        if not llm.exists():
            continue
        target = llm.read_text()
        readme = (svc / "README.md").read_text() if (svc / "README.md").exists() else ""
        summary = readme.split("\n\n")[1].strip() if readme.count("\n\n") > 1 else ""
        for lang, glob, fence_lang in (("Python", "python/*.py", "python"),
                                       ("Go", "go/**/*.go", "go"),
                                       ("Node.js", "nodejs/**/*.js", "javascript")):
            srcs = [p for p in sorted(svc.glob(glob)) if "node_modules" not in p.parts]
            if not srcs:
                continue
            src = "\n\n".join(f"// file: {p.name}\n{p.read_text()}" if len(srcs) > 1
                              else p.read_text() for p in srcs)
            user = (f"Port this {lang} program to idiomatic llmlang with identical behavior."
                    + (f" Context: {summary}" if summary else "") + f"\n\n{fence(src, fence_lang)}")
            ex = chat(user, fence(target), f"{rel(svc)}:{lang}", "translate")
            if fits(ex):
                out.append(ex)
        py = sorted(svc.glob("python/*.py"))
        if len(py) == 1:
            ex = chat(f"Translate this llmlang program to Python 3.\n\n{fence(target)}",
                      fence(py[0].read_text(), "python"), f"{rel(svc)}:to-python", "translate")
            if fits(ex):
                out.append(ex)
    return out


def diagnose_examples() -> list[dict]:
    out = []
    for p in sorted((LLMLANG / "tests" / "lang" / "negative").glob("*.llm")):
        code = p.read_text()
        m = re.match(r"//\s*expect:\s*(E\d{3})", code)
        expl, body = [], []
        in_header = True
        for line in code.splitlines():
            if in_header and line.startswith("//"):
                if not line.lower().lstrip("/ ").startswith("expect"):
                    expl.append(line[2:].strip())
                continue
            in_header = False
            body.append(line)
        body_src = "\n".join(body).strip() + "\n"
        code_id, msg = diagnostic_of(body_src)
        if not code_id:
            continue  # compiles now (spec drifted); not a valid negative example
        expected = m.group(1) if m else code_id
        msg_line = re.sub(r"\([^)]*candidate[^)]*\)|\(/tmp/[^)]*\)|\([^)]*c\.llm:(\d+)\)",
                          lambda g: f"(line {g.group(1)})" if g.group(1) else "", msg.splitlines()[0])
        why = " ".join(x for x in expl if x)
        answer = f"No. It fails to compile with {expected}: {msg_line.strip()}"
        if why:
            answer += f"\n\nWhy: {why}"
        user = ("Will this llmlang code compile? If not, name the diagnostic and explain the "
                f"problem.\n\n{fence(body_src)}")
        out.append(chat(user, answer, rel(p), "diagnose"))
    return out


def docs_examples() -> list[dict]:
    out, seen = [], set()
    paths = [DOCS / "LLM_SPEC.md", DOCS / "README.md"] + sorted((DOCS / "docs").rglob("*.md")) \
        + sorted((LLMLANG / "docs").rglob("*.md"))
    for p in paths:
        text = p.read_text(errors="replace")
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        sections = re.split(r"\n(?=## )", text)
        for sec in sections:
            title = sec.strip().splitlines()[0].lstrip("# ").strip() if sec.strip() else ""
            if not title or ntok(sec) < 60:
                continue
            # Long sections are cut at paragraph boundaries.
            chunk, chunks = "", []
            for para in sec.split("\n\n"):
                if chunk and ntok(chunk + para) > MAX_TOKENS - 250:
                    chunks.append(chunk)
                    chunk = ""
                chunk += para + "\n\n"
            chunks.append(chunk)
            for i, c in enumerate(chunks):
                part = f" (part {i + 1})" if len(chunks) > 1 else ""
                user = f"Explain \"{title}\"{part} from the llmlang documentation ({p.name})."
                ex = chat(user, c.strip(), f"{rel(p)}#{title}{part}", "docs")
                if fits(ex):
                    out.append(ex)
    return out


def main() -> None:
    eval_names = {t["id"] for t in load_tasks()}
    # Exclude held-out content by hash as well as by path, so a copy of a
    # held-out file elsewhere in the tree cannot leak into training.
    def norm_hash(t: str) -> str:
        return hashlib.sha256(re.sub(r"\s+", " ", t).strip().encode()).hexdigest()
    held = {norm_hash(p.read_text()) for p in HELDOUT}
    files = [p for p in collect_llm_files()
             if p not in HELDOUT and norm_hash(p.read_text(errors="replace")) not in held]
    heldout_dir = ROOT / "data" / "heldout"
    heldout_dir.mkdir(parents=True, exist_ok=True)
    for p in HELDOUT:
        (heldout_dir / f"{p.parent.parent.name}__{p.parent.name}__{p.name}").write_text(p.read_text())

    seen: set[str] = set()
    families = {
        "program": program_examples(files, seen),
        "translate": translate_examples(),
        "diagnose": diagnose_examples(),
        "docs": docs_examples(),
    }

    # Contamination report: corpus functions sharing a name with an eval task.
    overlap = set()
    for exs in families.values():
        for ex in exs:
            for m in re.finditer(r"^: ([a-zA-Z_][\w]*):", ex["messages"][2]["content"], re.M):
                if m.group(1) in eval_names:
                    overlap.add((m.group(1), ex["source"]))

    out_dir = ROOT / "data" / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"max_tokens": MAX_TOKENS, "heldout": [rel(p) for p in HELDOUT], "families": {},
                "eval_name_overlap": sorted(f"{n} in {s}" for n, s in overlap)}
    for fam, exs in families.items():
        with open(out_dir / f"corpus_{fam}.jsonl", "w") as f:
            for ex in exs:
                f.write(json.dumps(ex) + "\n")
        toks = sum(sum(ntok(m["content"]) for m in ex["messages"][1:]) for ex in exs)
        manifest["families"][fam] = {"examples": len(exs), "tokens": toks}
    (ROOT / "data" / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
