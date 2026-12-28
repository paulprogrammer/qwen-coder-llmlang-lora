"""Check that a port behaves like the program it was ported from.

Every case runs both programs with the same argv[0], arguments, stdin and
files, and compares stdout, stderr and exit status. Fixed cases live in
ports/<port>/cases.py, which may also define fuzz(rng) to make random ones.
With --record, the original's results are saved to ports/<port>/expected.json,
so later runs need only the port. Usage:
  ports/compare.py <port> --original <binary> [--fuzz N] [--seed N] [--record]
  ports/compare.py <port>                      # against expected.json
"""
import argparse
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(binary: str, case: dict) -> dict:
    with tempfile.TemporaryDirectory() as td:
        for name, text in case.get("files", {}).items():
            (Path(td) / name).write_text(text)
        p = subprocess.run(["prog", *case.get("args", [])], executable=binary, cwd=td,
                           input=case.get("stdin", "").encode(), capture_output=True, timeout=60)
    return {"stdout": p.stdout.decode(errors="replace"), "stderr": p.stderr.decode(errors="replace"),
            "code": p.returncode}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--original")
    ap.add_argument("--fuzz", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    here = ROOT / "ports" / a.port
    spec = importlib.util.spec_from_file_location("cases", here / "cases.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    port = str(ROOT / "work/ports" / a.port)
    # A port may differ from its original on purpose, for example in the time
    # stamp of a log line. normalize() is where that has to be written down.
    norm = getattr(mod, "normalize", lambda r: r)
    cases = [(n, c) for n, c in mod.CASES.items()]
    saved = here / "expected.json"
    if a.original:
        rng = random.Random(a.seed)
        cases += [(f"fuzz-{a.seed}-{i}", mod.fuzz(rng)) for i in range(a.fuzz)]
    want_of = json.loads(saved.read_text()) if not a.original else None

    def check(nc):
        n, c = nc
        want = norm(run(a.original, c)) if a.original else want_of[n]
        return n, c, want, norm(run(port, c))

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(check, cases))
    bad = [r for r in res if r[2] != r[3]]
    for n, c, want, got in bad[:5]:
        print(f"DIFF {n}: {json.dumps(c)[:600]}")
        for k in want:
            if want[k] != got[k]:
                print(f"  {k} original: {want[k]!r:.500}\n  {k} port:     {got[k]!r:.500}")
    print(f"{a.port}: {len(res) - len(bad)}/{len(res)} cases match")
    if a.record and not bad:
        saved.write_text(json.dumps({n: w for n, _, w, _ in res if n in mod.CASES}, indent=1) + "\n")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
