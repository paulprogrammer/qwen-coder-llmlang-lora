CASES = {
    "empty": {},
    "chain": {"stdin": "a b\nb c\nc d\n"},
    "posix example": {"stdin": "a b c c d e\ng g\nf g e f\nh h\n"},
    "pair across lines": {"stdin": "one\n\ttwo two\n  three\n"},
    "no final newline": {"stdin": "x y"},
    "duplicate edges": {"stdin": "a b a b a b\nc b\n"},
    "diamond": {"stdin": "top left top right left bottom right bottom\n"},
    "loop": {"stdin": "a b b a\n"},
    "loop with a tail": {"stdin": "start a a b b c c a c end\n"},
    "two loops": {"stdin": "a b b a c d d c b c\n"},
    "odd": {"stdin": "a b c\n"},
    "single name": {"stdin": "alone alone\n"},
    "names with bytes above 127": {"stdin": "é z z a é a ü é\n"},
    "file": {"args": ["in"], "files": {"in": "b a\nc b\n"}},
    "dash is stdin": {"args": ["-"], "stdin": "b a\n"},
    "missing file": {"args": ["nope"]},
    "too many files": {"args": ["a", "b"]},
    "unknown option": {"args": ["-x"]},
    "end of options": {"args": ["--", "in"], "files": {"in": "q r\n"}},
}


def fuzz(rng):
    n = rng.randint(1, 14)
    names = [rng.choice("abcdefgh") * rng.randint(1, 2) + str(rng.randint(0, 9)) for _ in range(n)]
    toks = [rng.choice(names) for _ in range(2 * rng.randint(0, 30) + (rng.random() < 0.05))]
    return {"stdin": "".join(t + rng.choice([" ", "\n", "  ", "\t", " \n\n"]) for t in toks)}
