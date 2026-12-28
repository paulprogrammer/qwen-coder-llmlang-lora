import re

A = """; household ledger
account Assets:Cash
    note  ignored

2022/04/01 Grocer ; weekly
\tExpenses:Food:Fresh     42.10 ; fruit
\t; a comment on its own line
\tAssets:Cash

2022-04-03 Salary
    Assets:Bank:Checking    1500.00
    Income:Salary          -1500.00

2022/4/5 Three ways
    Expenses:Food     10.005
    Expenses:Rent    700
    Assets:Bank:Checking
"""


def bal(text, *args, **files):
    return {"args": ["-f", "l.dat", "bal", *args], "files": {"l.dat": text, **{k.replace("_", "."): v for k, v in files.items()}}}


def tx(*posts, date="2022/01/02"):
    return f"{date} Payee\n" + "".join(f"  {p}\n" for p in posts) + "\n"


CASES = {
    "report": bal(A),
    "empty file": bal(""),
    "comments only": bal("; nothing\n\n;here\n"),
    "stdin": {"args": ["-f", "-", "balance"], "stdin": A},
    "filter": bal(A, "Food"),
    "two filters": bal(A, "Food", "Bank"),
    "filter without match": bal(A, "zzz"),
    "depth": bal(A, "--depth", "1"),
    "depth with equals": bal(A, "--depth=2"),
    "columns": bal(A, "--columns", "40"),
    "columns cut names": bal(A, "--columns", "20"),
    "columns too small": bal(A, "--columns", "3"),
    "zero hidden": bal(tx("A:B  5", "C  -5") + tx("A:B  -5", "C  5")),
    "zero shown": bal(tx("A:B  5", "C  -5") + tx("A:B  -5", "C  5"), "--empty"),
    "wide characters": bal(tx("Café:Thé  5", "Zoë")),
    "spaces in names": bal(tx("Assets:My Wallet   5", "Expenses:Eating Out")),
    "large amounts": bal(tx("A  98765432109.99", "B")),
    "half cents": bal(tx("A  0.125", "B  0.135", "C  -0.260") + tx("A  0.005", "B  -0.005")),
    "half cents off": bal(tx("A  0.005", "B  0.005", "C  -0.010")),
    "short decimals": bal(tx("A  .5", "B  -.5", "C  5.", "D  -5")),
    "more than three decimals": bal(tx("A  1.2345", "B  -1.234")),
    "amount only": bal(tx("5", "B")),
    "not an amount": bal(tx("A  $5", "B  +5")),
    "parentheses in a name": bal(tx("A (old)  5", "B (new)")),
    "no final newline": bal("2022/01/02 P\n A 1\n B"),
    "windows line ends": bal(A.replace("\n", "\r\n")),
    "unbalanced": bal(A + "\n" + tx("A  5", "B  6")),
    "two empty": bal(tx("A  5", "B", "C")),
    "one posting": bal(tx("A  5")),
    "no space": bal(A + "\nnonsense\n"),
    "bad date": bal("2022/13/01 P\n A 1\n B\n"),
    "leap day": bal(tx("A 1", "B", date="2020/02/29")),
    "not a leap day": bal(tx("A 1", "B", date="2021/02/29")),
    "include": bal("include more.dat\n" + A, more_dat=tx("Assets:Cash  9", "Equity")),
    "include missing": bal(A + "\ninclude nope.dat\n"),
    "include with an error": bal("include more.dat\n", more_dat=A + tx("A  5")),
    "missing file": {"args": ["-f", "nope", "bal"]},
}


def normalize(r):
    r["stderr"] = re.sub(r"(?m)^\d{4}/\d\d/\d\d \d\d:\d\d:\d\d ", "", r["stderr"])
    # The original adds its date library's explanation after the date.
    r["stderr"] = re.sub(r"(unable to parse date\(.*?\)).*", r"\1", r["stderr"])
    return r


def fuzz(rng):
    parts = ["Assets", "Bank", "Cash", "Food", "Expenses", "Old Car", "é", "a", "B"]
    names = [":".join(rng.choice(parts) for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(2, 9))]

    def amt():
        v = rng.choice([rng.randint(-10**6, 10**6), rng.randint(-999, 999), rng.randint(-10**12, 10**12)])
        return v

    def show(v):
        s = f"{'-' if v < 0 else ''}{abs(v) // 1000}.{abs(v) % 1000:03d}"
        return s.rstrip("0").rstrip(".") if rng.random() < 0.3 else s
    out = []
    for _ in range(rng.randint(0, 80 if rng.random() < 0.05 else 8)):
        n = rng.randint(2, 5)
        vs = [amt() // 10 * 10 if rng.random() < 0.9 else amt() for _ in range(n - 1)]
        vs.append(-sum(vs) + (rng.choice([1, 10, -7]) if rng.random() < 0.03 else 0))
        lines = [f"{rng.choice(names)}{rng.choice(['  ', chr(9), ' '])}{show(v)}" for v in vs]
        if rng.random() < 0.4:
            i = rng.randrange(n)
            lines[i] = rng.choice(names)
        if rng.random() < 0.2:
            lines.insert(rng.randint(0, n), rng.choice(["; note", ";x 5"]))
        if rng.random() < 0.2:
            lines[0] += " ; 12.5"
        out.append(f"{rng.randint(1990, 2030)}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d} P {rng.randint(1, 99)}\n"
                   + "".join(rng.choice(["  ", "\t"]) + x + rng.choice(["", " "]) + "\n" for x in lines) + "\n")
    if rng.random() < 0.2:
        out.insert(rng.randint(0, len(out)), "account x:y\n  payee z\n\n")
    args = (["--empty"] if rng.random() < 0.3 else []) + (["--depth", str(rng.randint(0, 4))] if rng.random() < 0.3 else [])
    args += ["--columns", str(rng.randint(5, 90))] if rng.random() < 0.3 else []
    args += [rng.choice(parts)] if rng.random() < 0.3 else []
    return bal("".join(out), *args)
