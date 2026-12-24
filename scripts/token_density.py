"""Compare the size of llmlang and mainstream versions of the same rosetta programs.

Every program meets one behavioral contract in six languages (llmlang-docs/rosetta).
Comments and blank lines are removed first. Counts source files only, no manifests.
Usage: uv run --with tiktoken python scripts/token_density.py
"""
import re
from pathlib import Path

import tiktoken
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
ROSETTA = ROOT.parent / "llmlang-docs" / "rosetta"
LANGS = {"llmlang": ".llm", "python": ".py", "nodejs": ".js", "go": ".go", "java": ".java", "csharp": ".cs"}


def strip(s: str, ext: str) -> str:
    comment = r"#[^\n]*" if ext == ".py" else r"//[^\n]*|/\*.*?\*/"
    strings = r'"""(?:.*?)"""|"(?:\\.|[^"\\\n])*"|`[^`]*`' if ext in (".js", ".go") else r'"(?:\\.|[^"\\\n])*"'
    s = re.sub(strings + "|" + comment, lambda m: m[0] if m[0][0] in "\"`" else "", s, flags=re.S)
    return "\n".join(l.rstrip() for l in s.split("\n") if l.strip())


qwen = AutoTokenizer.from_pretrained(ROOT / "models/Qwen2.5-Coder-7B-Instruct")
METERS = {"qwen2.5 tokens": lambda s: len(qwen(s, add_special_tokens=False).input_ids)}
for enc in ("o200k_base", "cl100k_base"):
    METERS[enc + " tokens"] = lambda s, e=tiktoken.get_encoding(enc): len(e.encode(s, disallowed_special=()))
METERS["characters"] = lambda s: len(re.sub(r"(?m)^[ \t]+", "", s))
METERS["lines"] = lambda s: s.count("\n") + 1

programs = sorted(p for p in ROSETTA.glob("0*") if p.is_dir())
code = {(l, p.name): "\n".join(strip(f.read_text(), e) for f in sorted((p / l).rglob("*" + e))
                               if not {"node_modules", "bin", "obj"} & set(f.parts))
        for l, e in LANGS.items() for p in programs}
for l, p in code:
    assert code[l, p], f"no {l} source for {p}"
for name, f in METERS.items():
    size = {k: f(v) for k, v in code.items()}
    total = {l: sum(size[l, p.name] for p in programs) for l in LANGS}
    print(f"\n{name}: llmlang {total['llmlang']}")
    for l in list(LANGS)[1:]:
        smaller = sum(size["llmlang", p.name] < size[l, p.name] for p in programs)
        print(f"  {l:7} {total[l]:6}  llmlang is {total['llmlang'] / total[l]:.2f}x, smaller in {smaller} of {len(programs)}")
q = METERS["qwen2.5 tokens"]
llm = "\n".join(code["llmlang", p.name] for p in programs)
print("\nshare of llmlang tokens removed by dropping:")
for label, pat in (("borrow marks `$ `", r"\$ "), ("call arity `@N `", r"@\d+ "), ("indentation", r"(?m)^ +")):
    print(f"  {label:18} {1 - q(re.sub(pat, '', llm)) / q(llm):.0%}")
print("chars per token (qwen):", {l: round(sum(len(code[l, p.name]) for p in programs) / sum(q(code[l, p.name]) for p in programs), 2) for l in LANGS})
