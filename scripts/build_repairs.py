"""Negative compiler tests -> verified repair traces.

For each hand-written minimal fix in data_src/negative_fixes.yaml: compile the
original (must fail with its `// expect:` code), apply the fix, compile again
(must succeed). Comments are stripped from both sides, because the originals'
comments explain the bug and would give the answer away.
Writes data/sft/repairs.jsonl (SFT) and data/dpo/negatives.jsonl
(prompt, chosen = fix, rejected = original) for an optional preference pass.
"""
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval"))
from llmharness import diagnostic_of  # noqa: E402
from build_units import blocks_of, holdout_functions, is_near_copy  # noqa: E402
from run_llmlang_eval import SYSTEM_BASE  # noqa: E402

NEG = ROOT / "work" / "llmlang" / "tests" / "lang" / "negative"
ASK = "Fix it. Reply with exactly one ```llm fenced code block containing the corrected module."


def strip_comments(code: str) -> str:
    return "\n".join(l for l in code.splitlines() if not l.lstrip().startswith("//")).strip() + "\n"


def clean_msg(msg: str) -> str:
    return re.sub(r"\(\S*?c\.llm:(\d+)\)", r"(line \1)", msg)


def main() -> int:
    fixes = yaml.safe_load((ROOT / "data_src" / "negative_fixes.yaml").read_text())
    held_names, held_bodies = holdout_functions()
    sft, dpo, bad, overlap = [], [], 0, []
    for name, subs in fixes.items():
        raw = (NEG / f"{name}.llm").read_text()
        want = re.search(r"expect:\s*(E\d{3})", raw)
        broken = strip_comments(raw)
        code, msg = diagnostic_of(broken)
        fixed = broken
        for old, new in subs:
            if old not in fixed:
                print(f"BAD {name}: text not found: {old!r}")
                bad += 1
                break
            fixed = fixed.replace(old, new, 1)
        else:
            fcode, fmsg = diagnostic_of(fixed)
            if not code or (want and code != want.group(1)) or fcode:
                print(f"BAD {name}: original={code or 'compiles'} fixed={fmsg[:200] or 'ok'}")
                bad += 1
                continue
            fns = [b for b in blocks_of(fixed) if b["kind"] == "fn" and b["name"] != "main"]
            if any(b["name"] in held_names or is_near_copy(b["text"], held_bodies) for b in fns):
                overlap.append(name)
                continue
            user = (f"This llmlang code does not compile:\n\n```llm\n{broken.rstrip()}\n```\n\n"
                    f"Compiler output:\n{clean_msg(msg)}\n\n{ASK}")
            head = [{"role": "system", "content": SYSTEM_BASE}, {"role": "user", "content": user}]
            good = f"```llm\n{fixed.rstrip()}\n```"
            sft.append({"family": "repair", "source": f"negative/{name}",
                        "messages": head + [{"role": "assistant", "content": good}]})
            dpo.append({"source": f"negative/{name}", "prompt": head,
                        "chosen": [{"role": "assistant", "content": good}],
                        "rejected": [{"role": "assistant", "content": f"```llm\n{broken.rstrip()}\n```"}]})
    for path, rows in ((ROOT / "data/sft/repairs.jsonl", sft), (ROOT / "data/dpo/negatives.jsonl", dpo)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(sft)} verified repair traces, {bad} rejected, of {len(list(NEG.glob('*.llm')))} negatives")
    print(f"dropped for holdout overlap: {overlap}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
