"""How much source must be loaded to work on one spearmint service, against the Node.js backend it replaced?

Reads the Node backend from the last commit that still had it. Comments and blank lines are removed.
Usage: uv run python scripts/service_context.py
"""
import re,subprocess,collections,posixpath as pp
from pathlib import Path
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained("models/Qwen2.5-Coder-7B-Instruct"); n=lambda s:len(t(s,add_special_tokens=False).input_ids)
ROOT=Path(__file__).resolve().parent.parent; G=str(ROOT.parent/"pepperminto-enhanced"); C="775b7c182^"; git=lambda *a:subprocess.run(["git","-C",G,*a],capture_output=True,text=True).stdout
st=lambda s:"\n".join(l for l in re.sub(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|`(?:\\.|[^`\\])*`|//[^\n]*|/\*.*?\*/',lambda m:m[0] if m[0][0] in "\"'`" else "",s,flags=re.S).split("\n") if l.strip())
F={f:st(git("show",f"{C}:{f}")) for f in git("ls-tree","-r","--name-only",C,"--","apps/api").split() if re.search(r"\.(ts|js)$",f) and not re.search(r"test|spec|seed|\.d\.ts",f)}
T={f:n(s) for f,s in F.items()}; print("node api files",len(F),"tokens",sum(T.values()))
def deps(f):
    o=set()
    for m in re.findall(r"""(?:from|require\(|import\()\s*['"](\.[^'"]+)""",F[f])+re.findall(r"""import\s+['"](\.[^'"]+)""",F[f]):
        b=pp.normpath(pp.join(pp.dirname(f),m))
        for c in(b,b+".ts",b+".js",b+"/index.ts"):
            if c in F:o.add(c)
    return o
def clo(f):
    s={f};q=[f]
    while q:
        for d in deps(q.pop())-s: s.add(d);q.append(d)
    return s
for f in sorted(F):
    if "/controllers/" in f:
        c=clo(f); print(pp.basename(f),"own",T[f],"direct files",len(deps(f)),"with direct",T[f]+sum(T[d] for d in deps(f)),"| transitive files",len(c),"tokens",sum(T[x] for x in c),"routes",len(re.findall(r"fastify\.(?:get|post|put|patch|delete)",F[f])))
print("npm deps",len(__import__("json").loads(git("show",f"{C}:apps/api/package.json")).get("dependencies",{})))
sch=[f for f in git("ls-tree","-r","--name-only",C).split() if f.endswith(".prisma")]; print("prisma",[(f,n(git("show",f"{C}:{f}"))) for f in sch])
print("node routes",sum(len(re.findall(r"fastify\.(?:get|post|put|patch|delete)",s)) for s in F.values()))
P=Path(G)/"services"
for p in sorted(P.rglob("*.llm")):
    s=st(p.read_text()); print(p.name,"tokens",n(s),"route-like strings",len(set(re.findall(r'"(?:(?:GET|POST|PUT|PATCH|DELETE) )?/[a-z][^"\s]*"',s))),"handlers",len(re.findall(r"(?m)^(?:X )?: h_\w+",s)))
