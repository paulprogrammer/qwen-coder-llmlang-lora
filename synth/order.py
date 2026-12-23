"""Put helpers before the functions that call them.

The model writes left to right. With the main function first it must commit to
a helper's argument count (`@N helper`) before it has written the helper's
parameters, and it often guessed wrong. Callee-first order removes the guess.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FN = re.compile(r"^: (\w+):")


def helpers_first(code: str) -> str:
    """Reorder top-level functions callee-first; everything else stays on top."""
    blocks, cur = [], []
    for line in code.strip("\n").split("\n"):
        if line and not line[0].isspace() and cur and (FN.match(line) or FN.match(cur[0])):
            blocks.append(cur)
            cur = []
        cur.append(line)
    blocks.append(cur)
    head = [b for b in blocks if not FN.match(b[0])]
    fns = {FN.match(b[0])[1]: b for b in blocks if FN.match(b[0])}
    if len(fns) < 2 or len(fns) + len(head) != len(blocks) or len(head) > 1 or (head and blocks[0] is not head[0]):
        return code  # one function, duplicate names, or declarations between functions: leave alone
    if any(l.lstrip().startswith("//") for b in blocks for l in b):
        return code  # a comment could end up attached to the wrong function
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        seen.add(n)
        for m in re.findall(r"\b\w+\b", " ".join(fns[n][1:])):
            if m in fns:
                visit(m)
        order.append(n)

    for n in fns:
        visit(n)
    return "\n\n".join("\n".join(b).strip("\n") for b in head + [fns[n] for n in order]) + "\n"


def main() -> int:
    """Check that every reordered training answer still compiles and passes."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "scripts")]
    import build_units
    from llmharness import run_task
    build_units.build_interfaces()
    rows = lambda f: [json.loads(l) for l in open(ROOT / "data" / f)]  # noqa: E731
    jobs = [("translated", r) for r in rows("synth/translated.jsonl")] + [("loops", r) for r in rows("synth/loops.jsonl")] + \
        [("targeted", r) for r in rows("synth/targeted.jsonl")] + [("module", r) for r in rows("units.jsonl") if r["kind"] == "module"]

    def check(job):
        fam, r = job
        new = helpers_first(r["code"])
        if new.split() == r["code"].split():
            return fam, False, True
        assert sorted(new.split()) == sorted(r["code"].split()), r.get("name")
        return fam, True, run_task(new, r).passed if "cases" in r else build_units.compiles(new)

    bad = 0
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(check, jobs))
    for fam in ("translated", "loops", "targeted", "module"):
        part = [x for x in res if x[0] == fam]
        bad += sum(not x[2] for x in part)
        print(f"{fam}: {len(part)} total, {sum(x[1] for x in part)} reordered, {sum(not x[2] for x in part)} broken")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
