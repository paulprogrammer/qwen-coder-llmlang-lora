import json

TS = ["2017-11-10T23:36:12Z", "2018-08-15T11:12:39Z", "2018-08-15T11:12:39.5Z", "2018-08-15T13:12:39+02:00",
      "2018-08-15T11:12:39.25Z", "2016-02-29T00:00:00Z", "2018-08-15T05:42:40-05:30"]


def mod(path, version="v1.0.0", time=TS[0], **kw):
    return {"Path": path, "Version": version, "Time": time, **kw}


def text(mods, indent="\t"):
    return "".join(json.dumps(m, indent=indent) + "\n" for m in mods)


M = [mod("example.com/app", Main=True), mod("a.io/one", Update={"Path": "a.io/one", "Version": "v1.2.0", "Time": TS[1]}),
     mod("b.io/two", Indirect=True), mod("c.io/three/with/a/longer/path", "v0.0.0-20180228075044-f6ebaa786a12", TS[1],
                                         Update={"Version": "v0.2.0", "Time": TS[0]}),
     mod("d.io/four", Indirect=True, Update={"Version": "v9.0.0", "Time": TS[1]}),
     mod("e.io/five", Replace={"Path": "../five", "Version": "v0.0.1", "Time": TS[1],
                               "Update": {"Version": "v0.0.2", "Time": TS[0]}})]
CASES = {
    "empty": {},
    "all": {"stdin": text(M)},
    "one line": {"stdin": "".join(json.dumps(m) for m in M)},
    "update": {"stdin": text(M), "args": ["-update"]},
    "direct": {"stdin": text(M), "args": ["--direct"]},
    "update direct ci": {"stdin": text(M), "args": ["-update", "-direct", "-ci"]},
    "ci without updates": {"stdin": text(M[:1] + M[2:3]), "args": ["-ci"]},
    "markdown": {"stdin": text(M), "args": ["-style", "markdown"]},
    "markdown with equals": {"stdin": text(M), "args": ["-style=markdown", "-update"]},
    "unknown style": {"stdin": text(M), "args": ["-style", "fancy"]},
    "main module only": {"stdin": text(M[:1])},
    "braces and quotes in strings": {"stdin": text([mod('x"}{\\"y', Dir="{[}")])},
    "truncated": {"stdin": text(M)[:-20]},
    "text after": {"stdin": text(M) + "oops\n", "args": ["-ci"]},
    "unknown flag": {"args": ["-bogus"]},
    "missing value": {"args": ["-style"]},
}


def normalize(r):
    # The original logs its Go decoder's message with a time stamp; the port
    # has its own wording. Both print no table and exit 0.
    if r["code"] == 0 and r["stderr"]:
        r["stderr"] = "input error"
    return r


def fuzz(rng):
    def rel():
        r = {"Version": f"v{rng.randint(0, 9)}.{rng.randint(0, 99)}.0"}
        r["Time"] = rng.choice(TS)
        return r
    mods = []
    for _ in range(rng.randint(0, 90 if rng.random() < 0.1 else 9)):
        m = mod("h.io/" + "/".join(rng.choice("abcdefg") * rng.randint(1, 9) for _ in range(rng.randint(1, 4))), **{})
        m.update(rel())
        if rng.random() < 0.2:
            del m["Time"]
        if rng.random() < 0.4:
            m["Update"] = rel()
        if rng.random() < 0.3:
            m["Indirect"] = rng.random() < 0.8
        if rng.random() < 0.05:
            m["Main"] = True
        if rng.random() < 0.2:
            m["Replace"] = rel() | ({"Update": rel()} if rng.random() < 0.5 else {})
            if rng.random() < 0.3:
                m["Replace"]["Indirect"] = True
        mods.append(m)
    args = [a for a in ("-update", "-direct", "-ci") if rng.random() < 0.3]
    return {"stdin": text(mods, rng.choice(["\t", None])), "args": args + rng.choice([[], ["-style", "markdown"]])}
