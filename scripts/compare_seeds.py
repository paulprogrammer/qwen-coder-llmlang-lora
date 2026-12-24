"""Compare repeat runs of one recipe (different seeds) to show how much scores move by chance."""
import json,random,statistics as st,collections
from pathlib import Path
random.seed(1); R=["qwen7b-lora-v2","qwen7b-lora-v3","qwen7b-lora-v3-s1","qwen7b-lora-v3-s2","qwen7b-lora-v3-3ep"]
def L(r,f,g):
    d=collections.Counter()
    for x in map(json.loads,open(f"results/{r}/{f}_zero.jsonl")):
        ok=True if f=="holdout_b" else (x["sample"]<0)==g
        d[x["task"]]+=x["passed"] if ok else 0
    return d
print("run | final g | final s/180 | A g | A s/275 | B | final any5 | val")
for r in R:
    v=json.load(open(f"results/{r}/train_log.json"))["eval"]["eval_loss"]; fs=L(r,"final",False)
    print(r,sum(L(r,"final",True).values()),sum(fs.values()),sum(L(r,"llmlang",True).values()),sum(L(r,"llmlang",False).values()),sum(L(r,"holdout_b",True).values()),sum(x>0 for x in fs.values()),round(v,3))
V=R[1:4]
for f,g in(("final",True),("final",False),("llmlang",True),("llmlang",False),("holdout_b",True)):
    x=[sum(L(r,f,g).values()) for r in V]; b=sum(L(R[0],f,g).values()); print(f,"greedy" if g else "sampled",x,"mean",round(st.mean(x),1),"sd",round(st.stdev(x),1),"| v2",b,"| 3ep",sum(L(R[4],f,g).values()))
for f in("final","llmlang"):
    D=[L(r,f,False) for r in V]; a=L(R[0],f,False); d=[sum(q[k] for q in D)/3-a[k] for k in a]; o=sum(d); N=20000
    print(f,"v3 mean minus v2",round(o,1),"p",sum(abs(sum(x*random.choice((1,-1)) for x in d if x))>=abs(o)-1e-9 for _ in range(N))/N)
D=[L(r,"llmlang",False) for r in V]
print("A tasks swinging by 3+ of 5 across seeds:",[(k,[q[k] for q in D]) for k in D[0] if max(q[k] for q in D)-min(q[k] for q in D)>=3]); print("A tasks never solved by any seed:",[k for k in D[0] if not sum(q[k] for q in D)])
F=[L(r,"final",False) for r in V]; print("final tasks swinging 3+:",sum(max(q[k] for q in F)-min(q[k] for q in F)>=3 for k in F[0]),"solved by some seed:",sum(any(q[k] for q in F) for k in F[0]))
