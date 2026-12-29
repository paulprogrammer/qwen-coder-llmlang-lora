"""Examples for language features that the training data barely showed.

Problem: across 2,563 distinct answers, the built-in `map` appeared in 7, `flt` in 6,
`ju` in 6, `dict` in 5, and `fan` in 3, and only 154 answers had three or more functions.
Models trained on that data miss tasks that need those features on nearly every seed.

RECORDS crosses each feature with twelve record types, so the feature is learned rather
than one shape. SINGLES are individual functions. Expected values are computed in Python
or written by hand, and every example must pass its tests under the pinned compiler and
clear the holdout filters from build_units.

Output: data/synth/coverage.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("lib", "scripts"):
    sys.path.insert(0, str(ROOT / d))
from build_units import blocks_of, holdout_functions, is_near_copy  # noqa: E402
from llmharness import run_task  # noqa: E402

# shape, plural, singular, text field, int field, money field, field order, rows
RECORDS = [
    ("Crate", "crates", "crate", "label", "weight", "fee", "tnm", [("ax", 5, "1.50"), ("bo", 12, "2.25"), ("cy", 9, "0.75"), ("bo", 3, "4.00")]),
    ("Ticket", "tickets", "ticket", "seat", "row", "fare", "ntm", [("a1", 4, "12.00"), ("b7", 19, "30.50"), ("a1", 11, "8.25"), ("c3", 7, "16.00")]),
    ("Parcel", "parcels", "parcel", "zone", "grams", "postage", "tmn", [("north", 250, "3.10"), ("south", 900, "7.45"), ("north", 120, "2.05"), ("east", 640, "5.00")]),
    ("Lease", "leases", "lease", "unit", "months", "rent", "mnt", [("u1", 12, "900.00"), ("u2", 6, "1250.50"), ("u3", 24, "780.25"), ("u2", 18, "1100.00")]),
    ("Meter", "meters", "meter", "site", "kwh", "charge", "tnm", [("dock", 310, "42.10"), ("yard", 95, "15.20"), ("dock", 480, "66.05"), ("gate", 60, "9.90")]),
    ("Shift", "shifts", "shift", "crew", "minutes", "pay", "nmt", [("red", 240, "88.00"), ("blue", 480, "176.50"), ("red", 300, "110.25"), ("gold", 90, "33.00")]),
    ("Trip", "trips", "trip", "city", "miles", "toll", "tmn", [("bend", 42, "1.25"), ("reno", 310, "6.50"), ("bend", 88, "2.00"), ("ames", 15, "0.50")]),
    ("Course", "courses", "course", "dept", "credits", "tuition", "ntm", [("math", 4, "1200.00"), ("art", 2, "450.75"), ("math", 3, "900.00"), ("bio", 5, "1610.40")]),
    ("Pledge", "pledges", "pledge", "donor", "years", "gift", "mtn", [("ann", 1, "50.00"), ("raj", 5, "25.50"), ("ann", 3, "75.25"), ("lee", 2, "10.00")]),
    ("Repair", "repairs", "repair", "bay", "hours", "parts", "tnm", [("b2", 3, "120.40"), ("b1", 8, "61.10"), ("b2", 1, "14.95"), ("b4", 6, "205.00")]),
    ("Harvest", "harvests", "harvest", "field", "bushels", "price", "nmt", [("west", 70, "4.15"), ("hill", 22, "5.60"), ("west", 51, "4.40"), ("creek", 95, "3.95")]),
    ("Rental", "rentals", "rental", "tool", "days", "deposit", "tmn", [("saw", 2, "40.00"), ("lift", 9, "300.00"), ("saw", 5, "45.50"), ("pump", 1, "25.25")]),
]
OPS = [("double", "* x 2", lambda x: x * 2, "doubled"), ("bump", "+ x 10", lambda x: x + 10, "increased by 10"),
       ("negate", "- 0 x", lambda x: -x, "negated"), ("halve", "/ x 2", lambda x: x // 2, "halved, dropping any remainder")]


def m4(x) -> str:
    return f"{Decimal(x):.4f}"


def record_items() -> list[dict]:
    out = []
    for si, (sh, vs, v, t, n, m, order, rows) in enumerate(RECORDS):
        ty = {"t": f"{t}:str", "n": f"{n}:int", "m": f"{m}:money"}
        fields = " ".join(ty[c] for c in order)
        decl = f"# {sh} {fields}"
        ints, cash, names = [r[1] for r in rows], [Decimal(r[2]) for r in rows], [r[0] for r in rows]
        cut = sorted(ints)[1]
        fill = "".join(f'    . S r {t} {i} "{a}"\n    . S r {n} {i} {b}\n    . S r {m} {i} 💰{c}\n' for i, (a, b, c) in enumerate(rows))
        make = f": zz_make:{sh}\n    L r N {sh} {len(rows)}\n{fill}      > r\n"
        opn, opx, opf, opd = OPS[si % 4]
        op2n, op2x, op2f, op2d = OPS[(si + 1) % 4]
        intro = f"Declare the shape `{decl}` exactly as written, then write "

        def add(sig, desc, code, checks, imports=""):
            out.append({"prompt": f"{intro}`: {sig}` {desc}", "raw": make, "checks": checks,
                        "code": (imports + "\n" if imports else "") + f"{decl}\n\n{code}"})

        Z = "@0 zz_make"
        # map
        add(f"{opn}_{n}:{sh} {vs}:{sh}", f"returning a new {sh} instance with every {n} {opd} and the other columns unchanged. Use `map`.",
            f": {opn}_{n}:{sh} {vs}:{sh}\n    map {vs} \"{n}\" {opn}_one\n\n: {opn}_one:int x:int\n    {opx}\n",
            [(f"G @1 {opn}_{n} {Z} {n} {i}", str(opf(ints[i]))) for i in (0, 3)] + [(f"G @1 {opn}_{n} {Z} {t} 1", f'"{names[1]}"')])
        add(f"add_to_{m}:{sh} {vs}:{sh}", f"returning a new {sh} instance with 💰1.25 added to every {m}. Use `map`.",
            f": plus_fee:money x:money\n    💰+ x 💰1.25\n\n: add_to_{m}:{sh} {vs}:{sh}\n    map {vs} \"{m}\" plus_fee\n",
            [(f"G @1 add_to_{m} {Z} {m} 1", f"💰{m4(cash[1] + Decimal('1.25'))}")])
        add(f"tag_{t}:{sh} {vs}:{sh}", f"returning a new {sh} instance where every {t} has \"#\" in front. Use `map`.",
            f": with_hash:str s:str\n    sc \"#\" s\n\n: tag_{t}:{sh} {vs}:{sh}\n    map {vs} \"{t}\" with_hash\n",
            [(f"G @1 tag_{t} {Z} {t} 2", f'"#{names[2]}"'), (f"G @1 tag_{t} {Z} {n} 2", str(ints[2]))])
        # flt: predicate takes every field, in declared order
        add(f"big_{vs}:{sh} {vs}:{sh}", f"returning only the rows whose {n} is at least {cut}. Use the built-in row filter.",
            f": big_{vs}:{sh} {vs}:{sh}\n    flt {vs} is_big\n\n: is_big:bool {fields}\n    ge {n} {cut}\n",
            [(f"sl @1 big_{vs} {Z}", str(sum(x >= cut for x in ints))), (f"G @1 big_{vs} {Z} {n} 0", str(next(x for x in ints if x >= cut)))])
        add(f"count_{rows[0][0]}:int {vs}:{sh}", f"returning how many rows have {t} equal to \"{rows[0][0]}\". Use the built-in row filter.",
            f": is_{rows[0][0]}:bool {fields}\n    = {t} \"{rows[0][0]}\"\n\n: count_{rows[0][0]}:int {vs}:{sh}\n    sl flt {vs} is_{rows[0][0]}\n",
            [(f"@1 count_{rows[0][0]} {Z}", str(names.count(rows[0][0]))), (f"@1 count_{rows[0][0]} N {sh} 0", "0")])
        c2 = sorted(cash)[1]
        add(f"cheap_{vs}:{sh} {vs}:{sh}", f"returning only the rows whose {m} is at most 💰{c2} and whose {n} is positive. Use `flt`.",
            f": is_cheap:bool {fields}\n    & le {m} 💰{c2} gt {n} 0\n\n: cheap_{vs}:{sh} {vs}:{sh}\n    flt {vs} is_cheap\n",
            [(f"sl @1 cheap_{vs} {Z}", str(sum(c <= c2 for c in cash)))])
        # filter, then map, then fold
        kept = [op2f(x) for x in ints if x >= cut]
        add(f"{op2n}_and_sum:int {vs}:{sh}",
            f"which keeps the rows whose {n} is at least {cut}, takes their {n} {op2d}, and returns the sum. Use `flt`, then `map`, then a loop.",
            f": {op2n}_and_sum:int {vs}:{sh}\n    L kept flt {vs} keep_row\n    L changed map kept \"{n}\" {op2n}_value\n    @3 total_{n} changed 0 0\n\n"
            f": keep_row:bool {fields}\n    ge {n} {cut}\n\n: {op2n}_value:int x:int\n    {op2x}\n\n"
            f": total_{n}:int {vs}:{sh} i:int acc:int\n    ? = i sl {vs}\n        acc\n        @3 total_{n} {vs} + i 1 + acc G {vs} {n} i\n",
            [(f"@1 {op2n}_and_sum {Z}", str(sum(kept)))])
        # JSON in and out
        obj = {"t": f'"{t}":"{names[0]}"', "n": f'"{n}":{ints[0]}', "m": f'"{m}":{cash[0]}'}
        js = "{" + ",".join(obj[c] for c in order) + "}"
        add(f"{n}_from_json:int js:str", f"that unpacks a JSON object such as `{js}` into a {sh} instance and returns its {n}, or -1 when the text does not fit the shape.",
            f": {n}_from_json:int js:str\n    L {v} ju js \"{sh}\"\n    ? = {v} 0\n        -1\n        {v}.{n}\n",
            [(f'@1 {n}_from_json {json.dumps(js)}', str(ints[0])), (f'@1 {n}_from_json "[]"', "-1")])
        cols = "{" + ",".join({"t": f'"{t}":{json.dumps(names, separators=(",", ":"))}', "n": f'"{n}":{json.dumps(ints, separators=(",", ":"))}',
                               "m": f'"{m}":[{",".join(str(c) for c in cash)}]'}[c] for c in order) + "}"
        add(f"sum_{n}_json:int js:str", f"that unpacks columnar JSON (each field name mapped to an array of values) into a {sh} instance and returns the sum of the {n} column. Text that does not fit the shape gives 0.",
            f": sum_{n}_json:int js:str\n    L {vs} ju js \"{sh}\"\n    ? = {vs} 0\n        0\n        @3 sum_{n}_from {vs} 0 0\n\n"
            f": sum_{n}_from:int {vs}:{sh} i:int acc:int\n    ? = i sl {vs}\n        acc\n        @3 sum_{n}_from {vs} + i 1 + acc G {vs} {n} i\n",
            [(f"@1 sum_{n}_json {json.dumps(cols)}", str(sum(ints))), (f'@1 sum_{n}_json "nope"', "0")])
        add(f"last_{t}_json:str js:str", f"that unpacks a JSON array of row objects into a {sh} instance and returns the {t} of the last row, or \"\" when the text does not fit the shape.",
            f": last_{t}_json:str js:str\n    L {vs} ju js \"{sh}\"\n    ? = {vs} 0\n        \"\"\n        G {vs} {t} - sl {vs} 1\n",
            [(f"@1 last_{t}_json jpa {Z}", f'"{names[-1]}"'), (f'@1 last_{t}_json "7"', '""')])
        add(f"round_trip_{v}:int {vs}:{sh}", f"that packs the instance as columnar JSON, unpacks it again, and returns how many rows survived.",
            f": round_trip_{v}:int {vs}:{sh}\n    L js jp {vs}\n    L back ju js \"{sh}\"\n    sl back\n",
            [(f"@1 round_trip_{v} {Z}", str(len(rows)))])
        # building instances
        add(f"number_{vs}:{sh} count:int", f"returning a new {sh} instance with count rows, where row i has {t} \"{v}\" followed by i, {n} equal to i * {si + 2}, and {m} left at zero.",
            f": number_{vs}:{sh} count:int\n    L made N {sh} count\n    . @2 number_from made 0\n      > made\n\n"
            f": number_from:int made:{sh} i:int\n    ?! lt i sl made\n        . S made {t} i sc \"{v}\" str i\n        . S made {n} i * i {si + 2}\n          @2 number_from made + i 1\n",
            [(f"G @1 number_{vs} 4 {n} 3", str(3 * (si + 2))), (f"G @1 number_{vs} 4 {t} 2", f'"{v}2"'), (f"sl @1 number_{vs} 0", "0")])
        add(f"split_{vs}:{sh} text:str", f"that reads entries such as \"{names[0]}:{ints[0]};{names[1]}:{ints[1]}\" (a {t}, a colon, a {n}, separated by semicolons) into a new {sh} instance, one row per entry. Empty text gives no rows. Grow the instance with `A`.",
            f"I num int\n\n{decl}\n\n: split_{vs}:{sh} text:str\n    L made N {sh} 0\n    . @3 split_from made text 0\n      > made\n\n"
            f": split_from:int made:{sh} text:str i:int\n    L entry sp text \";\" i\n    ?! ne entry \"\"\n        L at A made\n        . S made {t} at sp entry \":\" 0\n        . S made {n} at @1 int sp entry \":\" 1\n          @3 split_from made text + i 1\n".replace(f"{decl}\n\n", ""),
            [(f'sl @1 split_{vs} "ab:3;cd:14;e:5"', "3"), (f'G @1 split_{vs} "ab:3;cd:14" {n} 1', "14"), (f'sl @1 split_{vs} ""', "0")])
        # dict totals
        tot = Counter()
        for a, b in zip(names, ints):
            tot[a] += b
        add(f"{n}_for:int {vs}:{sh} key:str", f"returning the total {n} of the rows whose {t} equals key, using a dictionary of running totals. A missing key gives 0.",
            f": {n}_for:int {vs}:{sh} key:str\n    L totals @0 new\n    . @3 add_{n} totals {vs} 0\n      @3 get_int_or totals key 0\n\n"
            f": add_{n}:int totals:handle {vs}:{sh} i:int\n    ?! lt i sl {vs}\n        L key G {vs} {t} i\n        . @3 set_int totals key + @3 get_int_or totals key 0 G {vs} {n} i\n          @3 add_{n} $ totals {vs} + i 1\n",
            [(f'@2 {n}_for {Z} "{names[0]}"', str(tot[names[0]])), (f'@2 {n}_for {Z} "zzz"', "0")], "I dict new set_int get_int_or\n")
        add(f"distinct_{t}:int {vs}:{sh}", f"returning how many different {t} values there are, using a dictionary.",
            f": distinct_{t}:int {vs}:{sh}\n    L seen @0 new\n    . @3 mark_{t} $ seen {vs} 0\n      @1 len seen\n\n"
            f": mark_{t}:int seen:handle {vs}:{sh} i:int\n    ?! lt i sl {vs}\n        . @3 set_int seen G {vs} {t} i 1\n          @3 mark_{t} $ seen {vs} + i 1\n",
            [(f"@1 distinct_{t} {Z}", str(len(set(names)))), (f"@1 distinct_{t} N {sh} 0", "0")], "I dict new set_int len\n")
        # money over rows
        bill = sum(a * b for a, b in zip(ints, cash))
        add(f"total_{m}:money {vs}:{sh}", f"returning the sum over all rows of {m} times {n}. {m} is money and {n} is a plain count, so use `*` for the product.",
            f": total_{m}:money {vs}:{sh}\n    @3 total_{m}_from {vs} 0 💰0\n\n: total_{m}_from:money {vs}:{sh} i:int acc:money\n    ? = i sl {vs}\n        acc\n"
            f"        L part * G {vs} {m} i G {vs} {n} i\n        @3 total_{m}_from {vs} + i 1 💰+ acc part\n",
            [(f"@1 total_{m} {Z}", f"💰{m4(bill)}")])
        hi = max(range(4), key=lambda i: cash[i])
        add(f"top_{t}:str {vs}:{sh}", f"returning the {t} of the row with the largest {m}. The instance has at least one row; the first of equal rows wins.",
            f": top_{t}:str {vs}:{sh}\n    L best @3 top_from {vs} 1 0\n    G {vs} {t} best\n\n: top_from:int {vs}:{sh} i:int best:int\n    ? = i sl {vs}\n        $ best\n"
            f"        L better gt G {vs} {m} i G {vs} {m} best\n        @3 top_from {vs} + i 1 ? better i best\n",
            [(f"@1 top_{t} {Z}", f'"{names[hi]}"')])
        # concurrency over rows
        add(f"par_{opn}:{sh} {vs}:{sh}", f"returning a new {sh} instance with every {n} {opd}, computed in parallel by at most {si % 4 + 2} workers. Use `pmap`.",
            f": {opn}_value:int x:int\n    {opx}\n\n: par_{opn}:{sh} {vs}:{sh}\n    pmap {si % 4 + 2} {vs} \"{n}\" {opn}_value\n",
            [(f"G @1 par_{opn} {Z} {n} 2", str(opf(ints[2])))])
        add(f"fan_{n}:int {vs}:{sh}", f"returning the sum of the squares of the {n} column. Use `fan` with at most {si % 3 + 2} workers, one task per row.",
            f": fan_{n}:int {vs}:{sh}\n    fan {si % 3 + 2} sl {vs} i\n        @1 square G {vs} {n} i\n        acc val 0\n        + acc val\n\n: square:int x:int\n    * x x\n",
            [(f"@1 fan_{n} {Z}", str(sum(x * x for x in ints)))])
        # a small program
        report = "".join(f"{a}={b}\n" for a, b in zip(names, ints) if b >= cut)
        add(f"{v}_report:str {vs}:{sh}", f"returning one line per row whose {n} is at least {cut}: the {t}, \"=\", the {n}, and a newline. After the rows add the line \"total \" followed by the exact total {m} of all rows and a newline. Split the work into helper functions.",
            f": {v}_report:str {vs}:{sh}\n    L body @3 report_lines {vs} 0 \"\"\n    sc body sc \"total \" sc 💰str @3 sum_{m} {vs} 0 💰0 \"\\n\"\n\n"
            f": report_lines:str {vs}:{sh} i:int out:str\n    ? = i sl {vs}\n        out\n        @3 report_lines {vs} + i 1 sc out @2 report_line {vs} i\n\n"
            f": report_line:str {vs}:{sh} i:int\n    ? lt G {vs} {n} i {cut}\n        \"\"\n        sc G {vs} {t} i sc \"=\" sc str G {vs} {n} i \"\\n\"\n\n"
            f": sum_{m}:money {vs}:{sh} i:int acc:money\n    ? = i sl {vs}\n        acc\n        @3 sum_{m} {vs} + i 1 💰+ acc G {vs} {m} i\n",
            [(f"@1 {v}_report {Z}", json.dumps(report + f"total {m4(sum(cash))}\n"))])
    return out


# description | code | call => expected ;; ...
SINGLES = (Path(__file__).parent / "coverage_singles.txt")


def single_items() -> list[dict]:
    out = []
    for chunk in SINGLES.read_text().strip().split("\n###\n"):
        lines = chunk.strip().split("\n")
        checks = [tuple(x.strip() for x in c.split(" => ")) for c in lines[-1].split(" ;; ")]
        out.append({"prompt": lines[0], "code": "\n".join(lines[1:-1]) + "\n", "raw": "", "checks": checks})
    return out


def main() -> int:
    items = record_items() + (single_items() if SINGLES.exists() else [])
    names, bodies = holdout_functions()

    def check(it):
        r = run_task(it["code"] + "\n" + it["raw"], {"cases": it["checks"]})
        fns = [b for b in blocks_of(it["code"]) if b["kind"] == "fn"]
        return r, [b["name"] for b in fns if b["name"] in names or is_near_copy(b["text"], bodies)]

    kept, bad, clashes, seen = [], Counter(), Counter(), set()
    with ThreadPoolExecutor(6) as ex:
        for i, (it, (r, clash)) in enumerate(zip(items, ex.map(check, items))):
            name = re.search(r"`: (\w+):", it["prompt"])[1]
            if not r.passed:
                bad[name] += 1
                if sum(bad.values()) <= 25:
                    print(f"BAD {name}: {r.error[:260]}")
            elif clash:
                clashes[",".join(clash)] += 1
            elif it["code"] not in seen:
                seen.add(it["code"])
                kept.append({"id": f"cov-{i}-{name}", "name": name, "prompt": it["prompt"], "code": it["code"]})
    (ROOT / "data/synth/coverage.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
    print(f"{len(kept)} kept, {sum(bad.values())} failed, {sum(clashes.values())} dropped for holdout overlap: {dict(clashes)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
