"""Integer loop functions, generated as Python and translated to llmlang.

Problem addressed: the round 2 LoRA called its loop helpers with the wrong
number of arguments in 58 of 159 answers and imported number functions that do
not exist. These examples drill plain integer loops with 2 to 5 helper
parameters and no imports. They go through translate_pool.process, so each one
is checked against the original Python and against every holdout filter.

Families that resemble a sealed final task (digit positions, trailing zeros,
bit lengths, divisor sums, three-term recurrences) are left out on purpose.

Output: data/synth/loops.jsonl
"""
import collections
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for d in ("lib", "scripts", "synth"):
    sys.path.insert(0, str(ROOT / d))
from translate_pool import process  # noqa: E402

PREDS = [("odd", "i % 2 == 1", "odd numbers"), ("even", "i % 2 == 0", "even numbers")] + \
    [(f"mult{k}", f"i % {k} == 0", f"multiples of {k}") for k in (3, 4, 6, 7, 9, 11)] + \
    [(f"not{k}", f"i % {k} != 0", f"numbers not divisible by {k}") for k in (2, 3, 5)] + \
    [(f"end{d}", f"i % 10 == {d}", f"numbers whose last digit is {d}") for d in (1, 3, 7)] + \
    [(f"rem{r}of{m}", f"i % {m} == {r}", f"numbers that leave remainder {r} when divided by {m}")
     for m, r in ((3, 1), (4, 3), (5, 2), (7, 6))] + \
    [("mult3or5", "i % 3 == 0 or i % 5 == 0", "numbers divisible by 3 or 5"),
     ("mult2and7", "i % 2 == 0 and i % 7 == 0", "numbers divisible by both 2 and 7")]
RANGES = [("upto", "n: int", "range(1, n + 1)", "from 1 to n inclusive"),
          ("below", "n: int", "range(1, n)", "from 1 up to but not including n"),
          ("between", "lo: int, hi: int", "range(lo, hi + 1)", "from lo to hi inclusive, where lo is at least 0")]
AGGS = [("sum", "total", "0", "total += i", "the sum of the {p} {r}"),
        ("count", "count", "0", "count += 1", "how many {p} there are {r}"),
        ("sumsq", "total", "0", "total += i * i", "the sum of the squares of the {p} {r}"),
        ("last", "best", "-1", "best = i", "the largest of the {p} {r}, or -1 if there are none")]


def grid():
    for pn, pc, pd in PREDS:
        for rn, args, it, rd in RANGES:
            for an, acc, init, step, desc in AGGS:
                yield (f"{an}_{pn}_{rn}", args, desc.format(p=pd, r=rd),
                       f"{acc} = {init}\nfor i in {it}:\n    if {pc}:\n        {step}\nreturn {acc}")
            yield (f"first_{pn}_{rn}", args, f"the first of the {pd} {rd}, or -1 if there are none",
                   f"for i in {it}:\n    if {pc}:\n        return i\nreturn -1")


def digits():
    head = "while n > 0:\n    d = n % 10\n"
    tail = "    n = n // 10\n"
    yield "digit_max", "n: int", "the largest decimal digit of the non-negative integer n", \
        f"best = 0\n{head}    if d > best:\n        best = d\n{tail}return best"
    yield "digit_min", "n: int", "the smallest decimal digit of the positive integer n (9 when n is 0)", \
        f"best = 9\n{head}    if d < best:\n        best = d\n{tail}return best"
    yield "digit_product", "n: int", "the product of the decimal digits of the non-negative integer n (1 when n is 0)", \
        f"prod = 1\n{head}    prod = prod * d\n{tail}return prod"
    yield "digit_squares", "n: int", "the sum of the squares of the decimal digits of the non-negative integer n", \
        f"total = 0\n{head}    total += d * d\n{tail}return total"
    yield "digit_cubes", "n: int", "the sum of the cubes of the decimal digits of the non-negative integer n", \
        f"total = 0\n{head}    total += d * d * d\n{tail}return total"
    yield "count_digit", "n: int, want: int", "how many decimal digits of the positive integer n equal want", \
        f"count = 0\n{head}    if d == want:\n        count += 1\n{tail}return count"
    for k in (5, 7):
        yield f"digits_above_{k}", "n: int", f"how many decimal digits of the non-negative integer n are greater than {k}", \
            f"count = 0\n{head}    if d > {k}:\n        count += 1\n{tail}return count"
    for nm, r in (("even", 0), ("odd", 1)):
        yield f"{nm}_digit_count", "n: int", f"how many decimal digits of the positive integer n are {nm}", \
            f"count = 0\n{head}    if d % 2 == {r}:\n        count += 1\n{tail}return count"
        yield f"{nm}_digit_total", "n: int", f"the sum of the {nm} decimal digits of the non-negative integer n", \
            f"total = 0\n{head}    if d % 2 == {r}:\n        total += d\n{tail}return total"
    yield "digits_alternating", "n: int", \
        "the alternating digit sum of the non-negative integer n: last digit minus the one before it, plus the next, and so on", \
        f"total = 0\nsign = 1\n{head}    total += sign * d\n    sign = -sign\n{tail}return total"


def recurrences():
    for nm, p, q, a0, a1 in (("lucas", 1, 1, 2, 1), ("pell", 2, 1, 0, 1), ("jacobsthal", 1, 2, 0, 1),
                             ("seq_three_one", 3, 1, 1, 1), ("seq_two_three", 2, 3, 1, 2)):
        yield (f"{nm}_num", "n: int",
               f"term n of the sequence that starts with a(0) = {a0} and a(1) = {a1} and continues with "
               f"a(n) = {p} * a(n-1) + {q} * a(n-2), for non-negative n",
               f"a = {a0}\nb = {a1}\nfor i in range(n):\n    c = {p} * b + {q} * a\n    a = b\n    b = c\nreturn a")
    for m, c in ((2, 1), (3, 2), (2, -1), (3, -2), (4, 1)):
        op = f"+ {c}" if c > 0 else f"- {-c}"
        yield (f"step_{m}x_{'plus' if c > 0 else 'minus'}_{abs(c)}", "start: int, steps: int",
               f"the value reached from start after replacing x with {m} * x {op} exactly steps times",
               f"x = start\nfor i in range(steps):\n    x = {m} * x {op}\nreturn x")
    for d, s in ((3, 1), (4, 1), (5, 2)):
        yield (f"steps_div{d}_sub{s}", "n: int",
               f"how many steps bring the integer n to 0 or below when each step divides n by {d} if it is divisible "
               f"by {d} and otherwise subtracts {s}",
               f"steps = 0\nwhile n > 0:\n    if n % {d} == 0:\n        n = n // {d}\n    else:\n        n = n - {s}\n    steps += 1\nreturn steps")


def searches():
    yield "cube_root", "n: int", "the largest integer r with r * r * r not above the non-negative integer n", \
        "r = 0\nwhile (r + 1) * (r + 1) * (r + 1) <= n:\n    r += 1\nreturn r"
    yield "first_square_from", "n: int", "the smallest perfect square that is at least n, for non-negative n", \
        "r = 0\nwhile r * r < n:\n    r += 1\nreturn r * r"
    yield "triangle_index", "n: int", "the smallest k for which 1 + 2 + ... + k is at least n, for non-negative n", \
        "k = 0\ntotal = 0\nwhile total < n:\n    k += 1\n    total += k\nreturn k"
    for b in (3, 5, 10):
        yield f"power{b}_from", "n: int", f"the smallest power of {b} (starting with 1) that is at least n", \
            f"p = 1\nwhile p < n:\n    p = p * {b}\nreturn p"
        yield f"power{b}_within", "n: int", f"the largest power of {b} (starting with 1) that is not above the positive integer n", \
            f"p = 1\nwhile p * {b} <= n:\n    p = p * {b}\nreturn p"
    yield "days_to_goal", "start: int, gain: int, goal: int", \
        "how many days it takes a balance of start to reach at least goal when it grows by gain each day, where gain is positive", \
        "if gain <= 0:\n    return -1\ndays = 0\nwhile start < goal:\n    start += gain\n    days += 1\nreturn days"
    yield "times_fits", "total: int, size: int", \
        "how many times size can be subtracted from total before it would go negative, or -1 when size is not positive", \
        "if size <= 0:\n    return -1\ncount = 0\nwhile total >= size:\n    total -= size\n    count += 1\nreturn count"
    yield "add_times", "a: int, times: int", "a added to itself times times, using repeated addition, for non-negative times", \
        "total = 0\nfor i in range(times):\n    total += a\nreturn total"
    yield "sum_products", "n: int, k: int", "the sum of i * (i + k) for i from 1 to n", \
        "total = 0\nfor i in range(1, n + 1):\n    total += i * (i + k)\nreturn total"
    yield "alternating_to", "n: int", "1 - 2 + 3 - 4 and so on up to n, for non-negative n", \
        "total = 0\nsign = 1\nfor i in range(1, n + 1):\n    total += sign * i\n    sign = -sign\nreturn total"
    yield "count_step", "lo: int, hi: int, step: int", \
        "how many values are visited when counting from lo up to hi inclusive in jumps of step, or 0 when step is not positive", \
        "if step <= 0:\n    return 0\ncount = 0\nwhile lo <= hi:\n    count += 1\n    lo += step\nreturn count"
    yield "sum_multiples_of", "n: int, k: int", "the sum of the multiples of k from 1 to n inclusive, or 0 when k is not positive", \
        "if k <= 0:\n    return 0\ntotal = 0\nfor i in range(1, n + 1):\n    if i % k == 0:\n        total += i\nreturn total"
    yield "clipped_sum", "n: int, cap: int", "the sum 1 + 2 + ... + n, stopping as soon as the running total reaches cap", \
        "total = 0\nfor i in range(1, n + 1):\n    if total >= cap:\n        return total\n    total += i\nreturn total"
    for m in (3, 5, 7):
        yield f"pairs_sum_mod{m}", "n: int", \
            f"how many pairs (i, j) with 1 <= i < j <= n have a sum divisible by {m}", \
            f"count = 0\nfor i in range(1, n + 1):\n    for j in range(i + 1, n + 1):\n        if (i + j) % {m} == 0:\n            count += 1\nreturn count"


def direct():
    """No loop needed: keeps the model from wrapping everything in a helper."""
    for nm, args, desc, body in (
            ("larger_of", "a: int, b: int", "the larger of a and b", "return a if a > b else b"),
            ("smaller_of", "a: int, b: int", "the smaller of a and b", "return a if a < b else b"),
            ("gap_above", "a: int, b: int", "how far a is above b, or 0 when it is not above", "return a - b if a > b else 0"),
            ("square_gap", "a: int, b: int", "a squared minus b squared", "return a * a - b * b"),
            ("negate_if", "x: int, flag: int", "minus x when flag is 1, otherwise x", "return -x if flag == 1 else x"),
            ("both_positive", "a: int, b: int", "1 when a and b are both above zero, otherwise 0", "return 1 if a > 0 and b > 0 else 0"),
            ("cost_with_fee", "units: int, rate: int, fee: int", "units times rate plus fee, with no fee when units is 0",
             "return 0 if units == 0 else units * rate + fee"),
            ("same_parity", "a: int, b: int", "1 when a and b are both even or both odd, otherwise 0", "return 1 if (a - b) % 2 == 0 else 0"),
            ("nearest_ten_down", "n: int", "the non-negative integer n rounded down to a multiple of 10", "if n < 0:\n    return 0\nreturn n - n % 10"),
            ("within_gap", "a: int, b: int, limit: int", "1 when a and b differ by at most limit, otherwise 0",
             "if a > b:\n    return 1 if a - b <= limit else 0\nreturn 1 if b - a <= limit else 0")):
        yield nm, args, desc, body


FORMS = ["Write `{s}` returning {d}.", "Write `{s}` that returns {d}.", "Implement `{s}`. It returns {d}.",
         "Write `{s}` which computes {d}."]


def main() -> None:
    rng = random.Random(11)
    g = list(grid())
    rng.shuffle(g)
    items = g[:190] + [x for f in (digits, recurrences, searches, direct) for x in f()]
    rows = []
    for nm, args, desc, body in items:
        src = f"def {nm}({args}) -> int:\n" + "".join(f"    {l}\n" for l in body.split("\n"))
        rows.append((nm, "Write a function returning " + desc + ".", f"```python\n{src}```"))
    stats, kept, bad = collections.Counter(), [], []
    with ProcessPoolExecutor(6) as ex:
        for (nm, _, desc, _), (status, r) in zip(items, ex.map(process, rows, chunksize=8)):
            stats[status] += 1
            if status == "ok":
                form = rng.choice(FORMS)
                kept.append(r | {"id": f"loop-{nm}", "prompt": form.format(s=r["signature"], d=desc)})
            else:
                bad.append((nm, status))
    (ROOT / "data/synth/loops.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
    print(dict(stats))
    print("not kept:", bad)


if __name__ == "__main__":
    main()
