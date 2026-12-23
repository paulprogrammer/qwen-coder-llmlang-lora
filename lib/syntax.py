"""Convert llmlang 1.x source to 2.x: money moves from % to 💰, % is modulo.

Used when reading corpora that have not been migrated upstream yet; the source
repositories are never modified. String literals and comments are left alone.
"""
import re

_PIECE = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\])*"|//[^\n]*|[^"/]+|/')
_MONEY = re.compile(r"%(?=[-+*/](?:\s|$)|str\b|\d)|% (?=str\b)")
_MOD_DEF = re.compile(r"^: mod:int a:int b:int\n(?:[ \t]+[^\n]*\n)+\n*", re.M)


def migrate(src: str) -> str:
    out = "".join(p if p[0] == '"' or p.startswith("//") else _MONEY.sub("💰", p)
                  for p in _PIECE.findall(src))
    if _MOD_DEF.search(out):  # hand-rolled remainder helper, now an operator
        out = re.sub(r"@2 mod ", "% ", _MOD_DEF.sub("", out))
    return out
