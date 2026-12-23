"""Translate a small, pure subset of Python (int / str / bool) into llmlang.

Statements are lowered in continuation style: a loop becomes a recursive helper
whose exit branch holds the code that follows the loop, so `break`, `continue`,
and `return` inside loops need no special encoding. Reassigned variables get
fresh names. Anything outside the subset raises Unsupported.

Signs matter: `/` and `%` truncate in llmlang and floor in Python. The short
forms are used only when both operands are provably non-negative, or when a
remainder is only compared with zero; otherwise the exact long form is used.
"""
from __future__ import annotations

import ast
import re
from collections import namedtuple

RESERVED = set("""match par fan pmap chan csend csend_to crecv crecv_to cclose map flt http srv rt
hdr env fo jp jpo jpa ju jn oe sl sc ss sf sr sp tn tns tz tg ts str gt lt xor int money f64 bool
bytes json handle main fold from_str at len""".split())

V = namedtuple("V", "text typ nn const", defaults=(False, False))  # nn: provably >= 0
Loop = namedtuple("Loop", "fname params step exit")
Seq = namedtuple("Seq", "stmts next")


class Unsupported(Exception):
    pass


def reads(node) -> set[str]:
    if isinstance(node, list):
        return set().union(*map(reads, node)) if node else set()
    out = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return out | {n.target.id for n in ast.walk(node)
                  if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)}


def writes(node) -> set[str]:
    if isinstance(node, list):
        return set().union(*map(writes, node)) if node else set()
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def kont_reads(k) -> set[str]:
    if k is None:
        return set()
    if isinstance(k, Seq):
        return reads(k.stmts) | kont_reads(k.next)
    return set(k.params)


def ends(stmts: list) -> bool:
    if not stmts:
        return False
    s = stmts[-1]
    return isinstance(s, (ast.Return, ast.Break, ast.Continue)) or \
        (isinstance(s, ast.If) and ends(s.body) and ends(s.orelse))


def simple(text: str) -> bool:
    return bool(re.fullmatch(r'\$ \w+|-?\d+|"(?:\\.|[^"\\])*"', text))


def lit(v) -> V:
    if isinstance(v, bool):
        return V("1" if v else "0", "bool", True, True)
    if isinstance(v, int) and abs(v) < 2 ** 62:
        return V(str(v), "int", v >= 0, True)
    if isinstance(v, str) and v.isascii() and v.isprintable() or v in ("\n", "\t"):
        esc = v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
        return V(f'"{esc}"', "str", False, True)
    raise Unsupported(f"literal {v!r}")


def inline_once(lines: list[str]) -> list[str]:
    """Fold `L x expr` into its only use when that is the next line and stays short."""
    i = len(lines) - 2
    while i >= 1:
        m = re.match(r"^(\s*)L (\w+) (.+)$", lines[i])
        if m and lines[i + 1].startswith(m[1]) and lines[i + 1][len(m[1])] != " ":
            use = rf"\$ {m[2]}(?!\w)"
            total = sum(len(re.findall(use, l)) for l in lines[i + 1:])
            merged = re.sub(use, lambda _: m[3], lines[i + 1])
            # A `?` stays on its own binding line: nested ones are hard to read.
            if total == 1 and merged != lines[i + 1] and len(merged.strip()) <= 64 and not m[3].startswith("?"):
                lines = lines[:i] + [merged] + lines[i + 2:]
        i -= 1
    return lines


def indent(lines: list[str]) -> list[str]:
    return ["    " + l for l in lines]


class Translator:
    def __init__(self, fdef: ast.FunctionDef, name: str, ptypes: list[str], ret: str, consts: dict):
        self.fdef, self.name, self.ret, self.consts = fdef, name, ret, consts
        self.ptypes, self.imports, self.funcs = ptypes, set(), []
        self.used: set[str] = set()
        self.names = {name}
        self.gen = 0

    # ---- names -------------------------------------------------------------
    def fresh(self, base: str) -> str:
        base = base.strip("_").lower() or "tmp"
        if base in RESERVED or base in self.names or len(base) == 1 and not base.isalpha():
            base += "_v"
        name, k = base, 2
        while name in self.used:
            name, k = f"{base}{k}", k + 1
        self.used.add(name)
        return name

    # ---- expressions ---------------------------------------------------------
    def expr(self, e, env, pre) -> V:
        def rec(x):
            return self.expr(x, env, pre)

        def atom(v: V, base="t") -> V:
            if simple(v.text):
                return v
            n = self.fresh(base)
            pre.append(f"L {n} {v.text}")
            return V(f"$ {n}", v.typ, v.nn)

        def want(v: V, *typs) -> V:
            if v.typ not in typs:
                raise Unsupported(f"expected {typs}, got {v.typ}")
            return v

        if isinstance(e, ast.Constant):
            return lit(e.value)
        if isinstance(e, ast.Name):
            if e.id in env:
                return env[e.id]
            if e.id in self.consts:
                return lit(self.consts[e.id])
            raise Unsupported(f"name {e.id}")
        if isinstance(e, ast.UnaryOp):
            if isinstance(e.op, ast.Not):
                return self.cond(e, env, pre)
            v = want(rec(e.operand), "int")
            if isinstance(e.op, ast.USub):
                return lit(-int(v.text)) if v.const else V(f"- 0 {v.text}", "int")
            raise Unsupported("unary")
        if isinstance(e, (ast.Compare, ast.BoolOp)):
            return self.cond(e, env, pre)
        if isinstance(e, ast.IfExp):
            c, a, b = self.cond(e.test, env, pre), rec(e.body), rec(e.orelse)
            if a.typ != b.typ:
                raise Unsupported("mixed ifexp")
            return V(f"? {c.text} {a.text} {b.text}", a.typ, a.nn and b.nn)
        if isinstance(e, ast.JoinedStr):
            parts = []
            for p in e.values:
                if isinstance(p, ast.Constant):
                    parts.append(lit(p.value).text)
                elif p.format_spec or p.conversion not in (-1, 115):
                    raise Unsupported("format spec")
                else:
                    v = want(rec(p.value), "int", "str")
                    parts.append(v.text if v.typ == "str" else f"str {v.text}")
            out = parts[-1] if parts else '""'
            for p in reversed(parts[:-1]):
                out = f"sc {p} {out}"
            return V(out, "str")
        if isinstance(e, ast.BinOp):
            a, b = rec(e.left), rec(e.right)
            op = type(e.op)
            if op is ast.Add and a.typ == b.typ == "str":
                return V(f"sc {a.text} {b.text}", "str")
            want(a, "int"), want(b, "int")
            nn = a.nn and b.nn
            if op in (ast.Add, ast.Mult):
                return V(f"{'+' if op is ast.Add else '*'} {a.text} {b.text}", "int", nn)
            if op is ast.Sub:
                return V(f"- {a.text} {b.text}", "int")
            if op in (ast.Mod, ast.FloorDiv):
                if nn:
                    return V(f"{'%' if op is ast.Mod else '/'} {a.text} {b.text}", "int", True)
                a, b = atom(a, "num"), atom(b, "den")
                m = f"% + % {a.text} {b.text} {b.text} {b.text}"
                if op is ast.Mod:
                    return V(m, "int", b.nn)
                return V(f"/ - {a.text} {m} {b.text}", "int")
            if op is ast.Pow and b.const and b.text in ("2", "3"):
                a = atom(a, "base")
                return V("* " * (int(b.text) - 1) + " ".join([a.text] * int(b.text)), "int", a.nn or b.text == "2")
            bits = {ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "xor"}
            if op in bits:
                return V(f"{bits[op]} {a.text} {b.text}", "int", nn)
            raise Unsupported(op.__name__)
        if isinstance(e, ast.Subscript):
            s = want(rec(e.value), "str") if not self.is_split(e.value) else None
            if s is None:
                call = e.value
                i = rec(e.slice)
                if not (i.const and i.nn and call.args):
                    raise Unsupported("split index")
                return V(f"sp {want(rec(call.func.value), 'str').text} {rec(call.args[0]).text} {i.text}", "str")
            if isinstance(e.slice, ast.Slice):
                if e.slice.step:
                    raise Unsupported("slice step")
                s = atom(s, "text")
                lo = rec(e.slice.lower) if e.slice.lower else lit(0)
                hi = rec(e.slice.upper) if e.slice.upper else None
                if lo.const and not lo.nn:
                    if hi:
                        raise Unsupported("negative slice")
                    k = lo.text[1:]
                    return V(f"? lt sl {s.text} {k} {s.text} ss {s.text} - sl {s.text} {k} {k}", "str")
                if not lo.nn:
                    raise Unsupported("slice sign")
                if hi is None:
                    return V(f"ss {s.text} {lo.text} sl {s.text}", "str")
                if hi.const and not hi.nn:
                    return V(f"ss {s.text} {lo.text} - sl {s.text} "
                             + (hi.text[1:] if lo.text == "0" else f"+ {lo.text} {hi.text[1:]}"), "str")
                return V(f"ss {s.text} {lo.text} " + (hi.text if lo.text == "0" else f"- {hi.text} {lo.text}"), "str")
            i = want(rec(e.slice), "int")
            if i.const and not i.nn:
                s = atom(s, "text")
                return V(f"ss {s.text} - sl {s.text} {i.text[1:]} 1", "str")
            return V(f"ss {s.text} {i.text} 1", "str")
        if isinstance(e, ast.Call):
            return self.call(e, env, pre, rec, atom, want)
        raise Unsupported(type(e).__name__)

    @staticmethod
    def is_split(e) -> bool:
        return isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "split"

    def call(self, e, env, pre, rec, atom, want) -> V:
        if e.keywords:
            raise Unsupported("keywords")
        if isinstance(e.func, ast.Name):
            f, a = e.func.id, e.args
            if f == self.fdef.name:
                if len(a) != len(self.ptypes):
                    raise Unsupported("arity")
                args = [want(rec(x), t) for x, t in zip(a, self.ptypes)]
                return V(f"@{len(a)} {self.name} " + " ".join(x.text for x in args), self.ret)
            vs = [rec(x) for x in a]
            if f == "len" and len(vs) == 1:
                return V(f"sl {want(vs[0], 'str').text}", "int", True)
            if f == "str" and len(vs) == 1:
                return vs[0] if vs[0].typ == "str" else V(f"str {want(vs[0], 'int').text}", "str")
            if f == "int" and len(vs) == 1:
                if vs[0].typ in ("int", "bool"):
                    return V(vs[0].text, "int", vs[0].nn)
                self.imports.add("I num int")
                return V(f"@1 int {vs[0].text}", "int")
            if f == "bool" and len(vs) == 1:
                return self.cond(a[0], env, pre)
            if f == "abs" and len(vs) == 1:
                x = atom(want(vs[0], "int"), "num")
                return V(f"? lt {x.text} 0 - 0 {x.text} {x.text}", "int", True)
            if f in ("max", "min") and len(vs) == 2:
                x, y = (atom(want(v, "int"), "cand") for v in vs)
                return V(f"? {'gt' if f == 'max' else 'lt'} {x.text} {y.text} {x.text} {y.text}", "int",
                         x.nn and y.nn if f == "min" else x.nn or y.nn)
            if f == "ord" and len(vs) == 1:
                self.imports |= {"I bytes from_str", "I bytes at"}
                return V(f"@2 at @1 from_str {want(vs[0], 'str').text} 0", "int", True)
            raise Unsupported(f"call {f}")
        if isinstance(e.func, ast.Attribute):
            s, m = want(rec(e.func.value), "str"), e.func.attr
            vs = [want(rec(x), "str") for x in e.args]
            classes = {"isdigit": "0-9", "isdecimal": "0-9", "isalpha": "A-Za-z", "isalnum": "A-Za-z0-9"}
            if m in classes and not vs:
                return V(f'sr {s.text} "^[{classes[m]}]+$"', "bool")
            if m in ("lower", "casefold") and not vs:
                self.imports.add("I str fold")
                return V(f"@2 fold {s.text} 1", "str")
            if m == "startswith" and len(vs) == 1:
                return V(f"= ss {s.text} 0 sl {vs[0].text} {vs[0].text}", "bool")
            if m == "endswith" and len(vs) == 1:
                s = atom(s, "text")
                return V(f"? lt sl {s.text} sl {vs[0].text} 0 "
                         f"= ss {s.text} - sl {s.text} sl {vs[0].text} sl {vs[0].text} {vs[0].text}", "bool")
            if m in ("find", "index") and len(vs) == 1:
                return V(f"sf {s.text} {vs[0].text}", "int")
            raise Unsupported(f"method {m}")
        raise Unsupported("call")

    # ---- conditions ----------------------------------------------------------
    def cond(self, e, env, pre) -> V:
        """Boolean value of an expression."""
        t, neg = self.test(e, env, pre)
        return V(f"= {t} 0" if neg else t, "bool", True)

    def test(self, e, env, pre) -> tuple[str, bool]:
        """(text, negated): branches can be swapped instead of emitting a `not`."""
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            t, n = self.test(e.operand, env, pre)
            return t, not n
        if isinstance(e, ast.BoolOp):
            parts = [self.cond(v, env, pre).text for v in e.values]
            out = parts[-1]
            risky = any(re.search(r"(^|\s)[/%]\s|@\d", p) for p in parts[1:])
            for p in reversed(parts[:-1]):
                if isinstance(e.op, ast.And):
                    out = f"? {p} {out} 0" if risky else f"& {p} {out}"
                else:
                    out = f"? {p} 1 {out}" if risky else f"| {p} {out}"
            return out, False
        if isinstance(e, ast.Compare):
            if len(e.ops) > 1:
                items = [e.left, *e.comparators]
                parts = [self.cond(ast.Compare(items[i], [op], [items[i + 1]]), env, pre).text
                         for i, op in enumerate(e.ops)]
                out = parts[-1]
                for p in reversed(parts[:-1]):
                    out = f"& {p} {out}"
                return out, False
            op, rhs = e.ops[0], e.comparators[0]
            if isinstance(op, (ast.In, ast.NotIn)):
                neg = isinstance(op, ast.NotIn)
                a = self.expr(e.left, env, pre)
                if isinstance(rhs, (ast.Tuple, ast.List, ast.Set)) and rhs.elts:
                    vals = [self.expr(x, env, pre) for x in rhs.elts]
                    if any(v.typ != a.typ or not v.const for v in vals) or not simple(a.text) or len(vals) > 8:
                        raise Unsupported("membership")
                    out = f"= {a.text} {vals[-1].text}"
                    for v in reversed(vals[:-1]):
                        out = f"| = {a.text} {v.text} {out}"
                    return out, neg
                b = self.expr(rhs, env, pre)
                if a.typ != "str" or b.typ != "str":
                    raise Unsupported("in")
                return f"lt sf {b.text} {a.text} 0", not neg
            # Zero remainders do not depend on sign conventions.
            if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(rhs, ast.Constant) and rhs.value == 0 \
                    and isinstance(e.left, ast.BinOp) and isinstance(e.left.op, ast.Mod):
                a, b = self.expr(e.left.left, env, pre), self.expr(e.left.right, env, pre)
                if a.typ == b.typ == "int":
                    return f"= % {a.text} {b.text} 0", isinstance(op, ast.NotEq)
            a, b = self.expr(e.left, env, pre), self.expr(rhs, env, pre)
            if a.typ != b.typ:
                raise Unsupported("mixed compare")
            if isinstance(op, (ast.Eq, ast.Is)):
                return f"= {a.text} {b.text}", False
            if isinstance(op, (ast.NotEq, ast.IsNot)):
                return f"= {a.text} {b.text}", True
            if a.typ != "int":
                raise Unsupported("ordering on non-int")
            t, n = {ast.Lt: ("lt", False), ast.Gt: ("gt", False),
                    ast.LtE: ("gt", True), ast.GtE: ("lt", True)}[type(op)]
            return f"{t} {a.text} {b.text}", n
        v = self.expr(e, env, pre)
        if v.typ == "bool":
            return v.text, False
        if v.typ == "int":
            return f"= {v.text} 0", True
        return f"= sl {v.text} 0", True

    @staticmethod
    def facts(e, truth: bool) -> set[str]:
        """Variables proven non-negative when `e` evaluates to `truth`."""
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return Translator.facts(e.operand, not truth)
        if isinstance(e, ast.BoolOp):
            if isinstance(e.op, ast.And) == truth:
                return set().union(*(Translator.facts(v, truth) for v in e.values))
            return set()
        if isinstance(e, ast.Compare) and len(e.ops) == 1 and isinstance(e.left, ast.Name):
            try:
                c = ast.literal_eval(e.comparators[0])
            except Exception:
                return set()
            if not isinstance(c, int):
                return set()
            op = type(e.ops[0])
            ok = truth and (op is ast.Gt and c >= -1 or op in (ast.GtE, ast.Eq) and c >= 0) or \
                not truth and (op is ast.Lt and c >= 0 or op is ast.LtE and c >= -1 or op is ast.NotEq and c >= 0)
            return {e.left.id} if ok else set()
        return set()

    @staticmethod
    def learn(env: dict, names: set[str]) -> dict:
        return {k: v._replace(nn=True) if k in names and v.typ == "int" else v for k, v in env.items()}

    # ---- statements ------------------------------------------------------------
    def block(self, stmts: list, env: dict, k) -> list[str]:
        if not stmts:
            return self.resume(k, env)
        s, rest = stmts[0], stmts[1:]
        if isinstance(s, ast.Pass) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
            return self.block(rest, env, k)
        if isinstance(s, ast.Return):
            if s.value is None:
                raise Unsupported("bare return")
            return self.result(s.value, env)
        if isinstance(s, ast.Break):
            return self.resume(self.loop_of(k).exit, env)
        if isinstance(s, ast.Continue):
            return self.resume(self.loop_of(k), env)
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            pre: list[str] = []
            new = self.assign(s, env, pre, bind=True)
            return pre + self.block(rest, new, k)
        if isinstance(s, ast.If):
            return self.branch(s, rest, env, k)
        if isinstance(s, (ast.While, ast.For)):
            if s.orelse:
                raise Unsupported("loop else")
            return self.loop(s, env, Seq(rest, k) if rest else k)
        raise Unsupported(type(s).__name__)

    @staticmethod
    def loop_of(k):
        while isinstance(k, Seq):
            k = k.next
        if k is None:
            raise Unsupported("break outside loop")
        return k

    def resume(self, k, env) -> list[str]:
        if k is None:
            raise Unsupported("falls off the end")
        if isinstance(k, Seq):
            return self.block(k.stmts, env, k.next)
        pre: list[str] = []
        env = k.step(env, pre)
        args = []
        for p, (typ, nn) in k.params.items():
            v = env.get(p)
            if v is None or v.typ != typ:
                raise Unsupported(f"loop variable {p}")
            if nn and not v.nn:
                self.broken.add((k.fname, p))
            args.append(v.text)
        return pre + [f"@{len(args)} {k.fname} " + " ".join(args)]

    def result(self, e, env) -> list[str]:
        if isinstance(e, ast.IfExp):
            return self.fork(e.test, env, lambda en: self.result(e.body, en), lambda en: self.result(e.orelse, en))
        pre: list[str] = []
        v = self.cond(e, env, pre) if self.ret == "bool" and isinstance(e, (ast.Compare, ast.BoolOp)) \
            else self.expr(e, env, pre)
        if v.typ != self.ret:
            raise Unsupported(f"returns {v.typ}, wanted {self.ret}")
        return pre + [v.text]

    def fork(self, test, env, then, other) -> list[str]:
        pre: list[str] = []
        t, neg = self.test(test, env, pre)
        env_t, env_f = self.learn(env, self.facts(test, True)), self.learn(env, self.facts(test, False))
        saved = set(self.used)
        a = then(env_t)
        used_a, self.used = self.used, saved
        b = other(env_f)
        self.used |= used_a
        if neg:
            a, b = b, a
        return pre + [f"? {t}"] + indent(a) + indent(b)

    def assign(self, s, env, pre, bind: bool) -> dict:
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1:
                raise Unsupported("chained assign")
            tgt, val = s.targets[0], s.value
        elif isinstance(s, ast.AnnAssign):
            tgt, val = s.target, s.value
        else:
            tgt, val = s.target, ast.BinOp(ast.Name(s.target.id, ast.Load()), s.op, s.value) \
                if isinstance(s.target, ast.Name) else None
        if val is None:
            raise Unsupported("assign")
        if isinstance(tgt, ast.Tuple) and isinstance(val, ast.Tuple) and len(tgt.elts) == len(val.elts):
            pairs = list(zip(tgt.elts, val.elts))
        else:
            pairs = [(tgt, val)]
        if not all(isinstance(t, ast.Name) for t, _ in pairs):
            raise Unsupported("assign target")
        vals = [(t.id, self.expr(v, env, pre)) for t, v in pairs]
        new = dict(env)
        for name, v in vals:
            if v.const or not bind:
                new[name] = v
            else:
                n = self.fresh(name)
                pre.append(f"L {n} {v.text}")
                new[name] = V(f"$ {n}", v.typ, v.nn)
        return new

    def branch(self, s: ast.If, rest, env, k) -> list[str]:
        chain = self.match_chain([s] + rest, env)
        if chain:
            return chain
        follow = bool(rest) or k is not None
        simple_body = all(isinstance(x, (ast.Assign, ast.AugAssign, ast.Pass)) for x in s.body + s.orelse)
        if follow and simple_body:
            # Both arms only assign: select each value, then carry on once.
            pre: list[str] = []
            c = self.cond(s.test, env, pre)
            t, neg = self.test(s.test, env, pre)
            arms = []
            for body, truth in ((s.body, True), (s.orelse, False)):
                e = self.learn(env, self.facts(s.test, truth))
                for x in body:
                    if not isinstance(x, ast.Pass):
                        e = self.assign(x, e, pre, bind=False)
                arms.append(e)
            changed = [v for v in {**arms[0], **arms[1]} if arms[0].get(v, 0) != arms[1].get(v, 1)
                       and (v in writes(s.body) or v in writes(s.orelse))]
            if all(v in arms[0] and v in arms[1] and arms[0][v].typ == arms[1][v].typ for v in changed):
                if len(changed) > 1 and not simple(t):
                    n = self.fresh("hit")
                    pre.append(f"L {n} {t}")
                    t = f"$ {n}"
                new = dict(env)
                for v in changed:
                    a, b = arms[0][v], arms[1][v]
                    x, y = (b, a) if neg else (a, b)
                    n = self.fresh(v)
                    pre.append(f"L {n} ? {t} {x.text} {y.text}")
                    new[v] = V(f"$ {n}", a.typ, a.nn and b.nn)
                del c
                return pre + self.block(rest, new, k)
        tail = Seq(rest, k) if rest else k
        return self.fork(s.test, env, lambda en: self.block(s.body, en, tail),
                         lambda en: self.block(s.orelse, en, tail))

    def match_chain(self, stmts, env) -> list[str] | None:
        """`if x == A: return P` repeated (>= 3 arms, constant tests) -> match."""
        arms, var, cur = [], None, list(stmts)
        while cur and isinstance(cur[0], ast.If):
            s = cur[0]
            t = s.test
            if not (isinstance(t, ast.Compare) and isinstance(t.ops[0], ast.Eq) and len(t.ops) == 1
                    and isinstance(t.left, ast.Name) and isinstance(t.comparators[0], ast.Constant)
                    and len(s.body) == 1 and isinstance(s.body[0], ast.Return) and s.body[0].value
                    and var in (None, t.left.id)):
                break
            var = t.left.id
            arms.append((t.comparators[0], s.body[0].value))
            cur = s.orelse + cur[1:]
        if len(arms) < 3 or len(cur) != 1 or not isinstance(cur[0], ast.Return) or not cur[0].value:
            return None
        pre: list[str] = []
        scrut = self.expr(ast.Name(var, ast.Load()), env, pre)
        rows = []
        for pat, val in arms:
            p, v = self.expr(pat, env, pre), self.expr(val, env, pre)
            if p.typ != scrut.typ or v.typ != self.ret:
                return None
            rows.append(f"{p.text} {v.text}")
        d = self.expr(cur[0].value, env, pre)
        if pre or d.typ != self.ret:
            return None
        return [f"match {scrut.text} {len(rows)}"] + indent(rows + [d.text])

    # ---- loops -----------------------------------------------------------------
    def loop(self, s, env, after) -> list[str]:
        pre: list[str] = []
        env = dict(env)
        self.gen += 1
        body, char_of, elem = s.body, None, None
        step_node = None
        if isinstance(s, ast.While):
            test = s.test
        else:
            it = s.iter
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
                if not isinstance(s.target, ast.Name):
                    raise Unsupported("target")
                a = it.args
                lo = a[0] if len(a) > 1 else ast.Constant(0)
                hi = a[1] if len(a) > 1 else a[0]
                st = ast.literal_eval(a[2]) if len(a) > 2 and isinstance(a[2], (ast.Constant, ast.UnaryOp)) \
                    else (1 if len(a) < 3 else None)
                if not isinstance(st, int) or st == 0:
                    raise Unsupported("range step")
                i = s.target.id if s.target.id != "_" else f"i__{self.gen}"
                if i in writes(body):
                    raise Unsupported("loop variable reassigned")
                incl = isinstance(hi, ast.BinOp) and isinstance(hi.op, ast.Add) and st > 0 \
                    and isinstance(hi.right, ast.Constant) and hi.right.value == 1 and isinstance(hi.left, ast.Name)
                bound = hi.left if incl else hi
                bv = self.expr(bound, env, pre)
                if not (bv.const or isinstance(bound, ast.Name) and bound.id not in writes(body)):
                    b = f"end__{self.gen}"
                    n = self.fresh("end")
                    pre.append(f"L {n} {bv.text}")
                    env[b] = V(f"$ {n}", "int", bv.nn)
                    bound = ast.Name(b, ast.Load())
                env[i] = self.expr(lo, env, pre)
                op = (ast.LtE() if incl else ast.Lt()) if st > 0 else ast.Gt()
                test = ast.Compare(ast.Name(i, ast.Load()), [op], [bound])
                step_node = (i, st)
                if st < 0 and isinstance(bound, (ast.Constant, ast.UnaryOp)) and ast.literal_eval(bound) >= -1:
                    pass  # facts(test) proves i >= 0 inside the body
            else:
                idx = f"i__{self.gen}"
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "enumerate" \
                        and len(it.args) == 1 and isinstance(s.target, ast.Tuple):
                    idx, elem = s.target.elts[0].id, s.target.elts[1].id
                    it = it.args[0]
                elif isinstance(s.target, ast.Name):
                    elem = s.target.id
                else:
                    raise Unsupported("iteration")
                sv = self.expr(it, env, pre)
                if sv.typ != "str":
                    raise Unsupported("iterable")
                if isinstance(it, ast.Name) and it.id not in writes(body):
                    src = it.id
                else:
                    src = f"text__{self.gen}"
                    n = self.fresh("text")
                    pre.append(f"L {n} {sv.text}")
                    env[src] = V(f"$ {n}", "str")
                env[idx] = lit(0)
                char_of = src
                test = ast.Compare(ast.Name(idx, ast.Load()), [ast.Lt()],
                                   [ast.Call(ast.Name("len", ast.Load()), [ast.Name(src, ast.Load())], [])])
                step_node = (idx, 1)

        changed = writes(body) | ({step_node[0]} if step_node else set())
        need = reads(test) | reads(body) | kont_reads(after) | ({step_node[0]} if step_node else set())
        if char_of:
            need.add(char_of)
        inline = {p for p in env if env[p].const and p not in changed}
        params = {p: (env[p].typ, env[p].nn) for p in env if p in need and p not in inline}
        if not params:
            raise Unsupported("loop without state")
        base = f"{self.name}_loop"
        fname, n = base, 2
        while fname in self.names:
            fname, n = f"{base}{n}", n + 1
        self.names.add(fname)

        def step(en, p):
            if not step_node:
                return en
            i, st = step_node
            v = en[i]
            return {**en, i: V(f"+ {v.text} {st}" if st > 0 else f"- {v.text} {-st}", "int", v.nn and st > 0)}

        entry = [env[p].text for p in params]
        mark = len(self.funcs)
        for _ in range(6):
            outer_used, self.used = self.used, set()
            outer_broken, self.broken = self.broken, set()
            sig, inner = [], {p: env[p] for p in inline}
            for p, (typ, nn) in params.items():
                n = self.fresh(re.sub(r"__\d+$", "", p))
                sig.append(f"{n}:{typ}")
                inner[p] = V(f"$ {n}", typ, nn)
            lp = Loop(fname, params, step, after)
            self.funcs.append(None)
            slot = len(self.funcs) - 1

            def run_body(en):
                p = []
                if elem and elem in reads(body):
                    n = self.fresh(elem)
                    p.append(f"L {n} ss {en[char_of].text} {en[step_node[0]].text} 1")
                    en = {**en, elem: V(f"$ {n}", "str")}
                return p + self.block(body, en, lp)

            code = self.fork(test, inner, run_body, lambda en: self.resume(after, en))
            bad = {p for f, p in self.broken if f == fname}
            leftover = {x for x in self.broken if x[0] != fname}
            self.used, self.broken = outer_used, outer_broken | leftover
            if not bad:
                self.funcs[slot] = [f": {fname}:{self.ret} " + " ".join(sig)] + indent(code)
                return pre + [f"@{len(params)} {fname} " + " ".join(entry)]
            del self.funcs[mark:]
            self.names = {x for x in self.names if not x.startswith(base) or x == fname or x in
                          {f[0].split(":")[1].strip() for f in self.funcs if f}}
            params = {p: (t, nn and p not in bad) for p, (t, nn) in params.items()}
        raise Unsupported("no sign fixpoint")

    broken: set = set()

    def run(self) -> str:
        env = {}
        sig = []
        for a, t in zip(self.fdef.args.args, self.ptypes):
            n = self.fresh(a.arg)
            sig.append(f"{n}:{t}")
            env[a.arg] = V(f"$ {n}", t, t == "bool")
        self.broken = set()
        self.pnames = [x.split(":")[0] for x in sig]
        self.signature = f": {self.name}:{self.ret} " + " ".join(sig)
        body = self.block(desugar(self.fdef.body), env, None)
        if self.broken:
            raise Unsupported("outer sign assumption")
        fns = [inline_once(f) for f in [[self.signature] + indent(body)] + self.funcs]
        code = "\n\n".join("\n".join(f) for f in fns)
        head = "\n".join(sorted(self.imports))
        return (head + "\n\n" if head else "") + code + "\n"


class _Hoist(ast.NodeTransformer):
    """sum/any/all/len/"".join over a comprehension -> explicit loop before the statement."""

    def __init__(self):
        self.out, self.n = [], 0

    def visit_Call(self, node):
        self.generic_visit(node)
        fn = node.func.id if isinstance(node.func, ast.Name) else \
            "join" if isinstance(node.func, ast.Attribute) and node.func.attr == "join" \
            and isinstance(node.func.value, ast.Constant) and node.func.value.value == "" else None
        if fn not in ("sum", "any", "all", "len", "join") or len(node.args) != 1:
            return node
        g = node.args[0]
        if isinstance(g, ast.Call) and isinstance(g.func, ast.Name) and g.func.id == "range" and fn == "sum":
            g = ast.GeneratorExp(ast.Name("i", ast.Load()), [ast.comprehension(ast.Name("i", ast.Store()), g, [], 0)])
        if not isinstance(g, (ast.GeneratorExp, ast.ListComp)) or len(g.generators) != 1:
            return node
        c = g.generators[0]
        self.n += 1
        acc = {"sum": "total", "len": "count", "any": "found", "all": "ok", "join": "out"}[fn] + (str(self.n) if self.n > 1 else "")
        load, store = ast.Name(acc, ast.Load()), ast.Name(acc, ast.Store())
        init = {"sum": 0, "len": 0, "any": False, "all": True, "join": ""}[fn]
        if fn in ("any", "all"):
            test = g.elt if fn == "any" else ast.UnaryOp(ast.Not(), g.elt)
            inner = [ast.If(test, [ast.Assign([store], ast.Constant(fn == "any")), ast.Break()], [])]
        else:
            inner = [ast.AugAssign(store, ast.Add(), ast.Constant(1) if fn == "len" else g.elt)]
        for cond in reversed(c.ifs):
            inner = [ast.If(cond, inner, [])]
        self.out += [ast.Assign([store], ast.Constant(init)), ast.For(c.target, c.iter, inner, [])]
        return load


def desugar(stmts: list) -> list:
    out = []
    for s in stmts:
        if isinstance(s, (ast.If, ast.While, ast.For)):
            for f in ("body", "orelse"):
                setattr(s, f, desugar(getattr(s, f)))
            if isinstance(s, ast.If):
                h = _Hoist()
                s.test = h.visit(s.test)
                out += h.out
        elif isinstance(s, (ast.Return, ast.Assign, ast.AugAssign)) and s.value is not None:
            h = _Hoist()
            s.value = h.visit(s.value)
            out += h.out
        out.append(s)
    return out


def translate(fdef: ast.FunctionDef, name: str, ptypes: list[str], ret: str, consts: dict | None = None):
    """Returns (code, signature line, llmlang parameter names)."""
    t = Translator(fdef, name, ptypes, ret, consts or {})
    code = t.run()
    return code, t.signature, t.pnames
