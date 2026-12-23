"""Back-translate corpus units into task prompts with the local 7B.

The teacher sees the code plus a legend of llmlang semantics (it does not know
the language) and writes a behavior description. A description is rejected and
resampled if it quotes llmlang syntax. Resumable; keyed by unit id and code
hash. Output: data_src/unit_descriptions.json (committed, so others can rebuild
the SFT set without rerunning the teacher). Entries with "reviewed": true are
hand edits and are never overwritten. Descriptions of the service code outside
the llmlang repos go to data/private/ (gitignored) instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data_src" / "unit_descriptions.json"
PRIVATE = ROOT / "data" / "private" / "unit_descriptions.json"
# Sentences where the teacher speculates past the code it was shown.
SPECULATION = re.compile(r"^(Edge cases?\b|No parameters|It simply|The function (does not|handles edge|takes)|"
                         r"The program (does not|assumes)|If .* it should handle|It expects|It ensures)|"
                         r"\b(possibly|any errors that occur|appropriately)\b", re.I)


def clean(text: str) -> str:
    kept = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if not SPECULATION.search(s)]
    return " ".join(kept)


def load() -> dict:
    out = {}
    for p in (OUT, PRIVATE):
        if p.exists():
            out |= json.loads(p.read_text())
    return out


def save(done: dict) -> None:
    for path, private in ((OUT, False), (PRIVATE, True)):
        part = {k: v for k, v in sorted(done.items(), key=lambda kv: kv[1]["id"])
                if v["id"].startswith("pepperminto") == private}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(part, indent=1, ensure_ascii=False) + "\n")

LEGEND = """llmlang is prefix notation: the operator comes first, then its operands.
- `: name:ret a:t b:t` defines a function; the last expression is its result.
- `@2 f x y` calls f with 2 arguments. `$ x` reads variable x; `> x` moves (consumes) x.
- `L v expr` binds v. `. expr` runs expr for its side effect.
- `? cond a b` is if/else. `match x N pat val ... default` is a switch.
- `R x` returns early. `! "msg"` panics with msg. `^ expr fallback` evaluates expr and, if it panics, gives fallback.
- `= a b` equality, `lt a b` is a < b, `gt a b` is a > b, `<` less than, `&` and, `|` or, `~` not.
- `+ - * /` are arithmetic and `% a b` is the remainder; `💰+ 💰- 💰* 💰/` are money arithmetic; `💰12.50` is a money literal; `💰str` formats money.
- Loops are written as recursion: an index parameter i and a limit n mean "for i up to but not including n"; acc is an accumulator.
- `# Shape f:t g:t` declares a columnar table type. `N Shape n` allocates n rows.
  `G $ t f i` reads field f of row i. `S $ t f i v` sets field f of row i to v. `sl $ t` is the row count.
- Strings: `sc a b` concatenates, `sl s` length, `str n` int to text, `sp s sep k` k-th piece of a split,
  `ss s start len` substring, `sf s needle` find index (negative if missing), `sr s regex` regex match.
- `map t "f" fn` maps a column, `flt t pred` filters rows, `jn a b "ak=bk" "Out"` joins.
- `jp t` serializes a table to columnar JSON, `ju s "Shape"` parses it, `jpo t i` one row as a JSON object, `jpa t` a JSON array of objects.
- `) handle text` writes text; `( handle` reads a line; `fo path mode` opens a file; `@0 stdout` is standard output.
- `env "K"` reads an environment variable, `tn` current time, `tns` nanosecond clock.
- `rt port n "METHOD" "/path" handler ... fallback` serves HTTP routes. `hdr $ req "Name"` reads a request header.
  `@4 reply > req status headers body` sends an HTTP response.
- `par n limit` runs named branches concurrently and then combines them.
- `M "guard" "name:arg"` runs an authorization guard before an HTTP handler."""

FN_ASK = """Describe what the function `{name}` does, so that a programmer could rewrite it without seeing the code.
- One to four plain sentences starting with a verb such as "Return", "Compute", "Handle", or "Insert".
- Mention parameters by name. State every constant, string literal, SQL table and column, status code, and edge case that affects the result.
- Describe behavior only. Never mention llmlang operators, prefix notation, borrowing, moving, or recursion mechanics, and never quote code.
- Describe only what the code shows. Do not guess intentions or add advice.
Reply with the description only."""

PROG_ASK = """Describe what this program does, so that a programmer could rewrite it without seeing the code.
- Two to eight plain sentences that complete the phrase "Write a complete llmlang program that ...".
- State the data it uses, every step it performs, every constant and literal that affects the result, and the exact text it prints.
- Describe behavior only. Never mention llmlang operators, prefix notation, borrowing, moving, or recursion mechanics, and never quote code.
- Describe only what the code shows. Do not add advice.
Reply with the description only, starting with a lowercase verb such as "prints" or "opens"."""

LEAK = re.compile(r"```|💰|@\d|\$ \w|\bllmlang\b|\bprefix\b|\bborrow|\bG \$|\bN [A-Z]\w+ \d|\bsc \"")


def key(u: dict) -> str:
    return hashlib.sha256((u["name"] + u["code"]).encode()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    units = [json.loads(l) for l in open(ROOT / "data" / "units.jsonl")]
    done = load()
    # `module` units reuse the description of the same function's `function` unit.
    todo, seen = [], set(done)
    for u in units:
        if u["kind"] != "module" and key(u) not in seen:
            seen.add(key(u))
            todo.append(u)
    client = OpenAI(base_url=args.base_url, api_key="none", timeout=600)

    def work(u: dict) -> tuple[str, dict]:
        ask = PROG_ASK if u["kind"] == "program" else FN_ASK.format(name=u["name"])
        ctx = f"Declarations it uses:\n```\n{u['context'].strip()}\n```\n\n" if u["context"].strip() else ""
        user = f"{LEGEND}\n\n{ctx}Code:\n```\n{u['code']}\n```\n\n{ask}"
        text = ""
        for attempt in range(4):
            r = client.chat.completions.create(
                model="model", temperature=0.0 if attempt == 0 else 0.7, seed=attempt,
                max_tokens=500, messages=[{"role": "user", "content": user}])
            text = " ".join((r.choices[0].message.content or "").split())
            if text and not LEAK.search(text) and r.choices[0].finish_reason == "stop":
                return key(u), {"id": u["id"], "text": text, "reviewed": False}
        return key(u), {"id": u["id"], "text": "", "rejected": text, "reviewed": False}

    with ThreadPoolExecutor(args.workers) as ex:
        for k, row in tqdm(ex.map(work, todo), total=len(todo)):
            done[k] = row
    save(done)
    print(f"{len(done)} descriptions, {sum(not d['text'] for d in done.values())} rejected")


if __name__ == "__main__":
    main()
