"""Reproduce the review simulation from frozen field decisions. No model or network required."""
from pathlib import Path
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
import json
from math import comb

root = Path(__file__).resolve().parent
cfg = json.loads((root / "config.json").read_text())
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--val-export", type=Path, help="Public validation folder containing pages.csv and residual.csv")
args = cli.parse_args()
original = args.val_export is None
if original:
    data = root / cfg["input"]
    out = root / "results"
else:
    folder = args.val_export.resolve()
    if {"private", "test", "test.jsonl"}.intersection(folder.as_posix().lower().split("/")):
        cli.error("Only exported public validation decisions are allowed")
    data = folder / "pages.csv"
    out = folder / "analysis"
with data.open(encoding="utf-8", newline="") as fp:
    rows = list(csv.DictReader(fp))
pages = {r["image"]: r for r in rows}
assert len(rows) == len(pages) == 138
for r in rows:
    for name in ("marked", "errors", "scored", "direct_marked", "direct_errors"):
        r[name] = set(r[name].split())
    assert r["errors"] <= r["scored"] and r["direct_errors"] <= r["scored"]
types = ("clean", "faded", "bad_scan")
sources = {r["source"] for r in rows}
assert len(sources) == 46 and all(s+"_"+t in pages for s in sources for t in types)
assert sum(len(r["scored"]) for r in rows) == 1086
money = set(cfg["money"])
positions = cfg["positions"]
queue = sorted((k for k in pages if pages[k]["marked"]), key=lambda k: (float(pages[k]["ocr_score"]), k))
half = set(queue[:len(queue)//2])
if original:
    assert len(queue) == 74 and len(half)==cfg["full_pages"]
out.mkdir(exist_ok=original)

def assess(full=(), check=False, direct=False, group=False):
    cost, residual = 0, {}
    for k,r in pages.items():
        marked = r["direct_marked" if direct else "marked"].copy()
        errors = r["direct_errors" if direct else "errors"]
        if k in full:
            assert marked
            cost += positions
            continue
        if marked & money and (check or group):
            values = [r[("gold_" if f in marked else "read_")+f] for f in cfg["money"]]
            if group or "" in values or abs(Decimal(values[0])+Decimal(values[1])-Decimal(values[2])) > Decimal(cfg["money_tolerance"]):
                marked |= money
        cost += len(marked)
        if errors - marked:
            residual[k] = errors-marked
    return cost, residual

def save(name, table):
    with (out / name).open("w",encoding="utf-8",newline="") as fp:
        w=csv.writer(fp)
        w.writerows(table)
modes = [("marked",{}),("money",dict(check=True)),("three",dict(group=True)),
         ("rank",dict(full=half)),("rank_money",dict(full=half,check=True)),
         ("all",dict(full=queue)),("direct",dict(direct=True))]
table = [["method","positions","fields_left","reviewed_with_errors","all_with_errors"]]
for mode,kw in modes:
    cost, left = assess(**kw)
    n = sum(bool(pages[k]["direct_marked" if mode=="direct" else "marked"]) for k in left)
    table.append([mode,cost,sum(map(len,left.values())),n,len(left)])
    print(*table[-1])
save("review.csv",table)
cost, left = assess()
if original:
    assert len(left)==25 and cost==144
print("Hidden fields",Counter(f for k in queue if k in left for f in left[k]))
table=[["quality","queued","positions","reviewed_with_errors","auto_with_errors","total_with_errors"]]
for t in types:
    keys={k for k in pages if pages[k]["quality"]==t}
    n=len(keys.intersection(queue,left))
    e=len(keys.intersection(left))
    table.append([t,len(keys.intersection(queue)),sum(len(pages[k]["marked"]) for k in keys),n,e-n,e])
    print(*table[-1])
save("quality.csv",table)
print("Clean vs bad",Counter((s+"_clean" in left,s+"_bad_scan" in left) for s in sources))
print("Source groups",len({pages[k]["source"] for k in left}))
print("Auto",Counter(f for k in left if k not in queue for f in left[k]))

# Compare ranks with a uniform draw within each stratum of equal review cost.
strata=defaultdict(set)
for k in queue:
    strata[len(pages[k]["marked"])].add(k)
matched=defaultdict(set)
for k in queue:
    matched[len(pages[k]["marked"]),pages[k]["quality"]].add(k)
def reference(full, groups=strata):
    distribution={0:1}
    for group in groups.values():
        n=len(group)
        bad=len(group.intersection(left))
        take=len(group.intersection(full))
        ways=Counter()
        for hits in range(max(0,take+bad-n),min(bad,take)+1):
            count=comb(bad,hits)*comb(n-bad,take-hits)
            for total,v in distribution.items():
                ways[total+bad-hits]+=count*v
        assert sum(ways.values())==sum(distribution.values())*comb(n,take)
        distribution=ways
    return {i:v/sum(distribution.values()) for i,v in distribution.items()}

curve=[["full_pages","positions","rank_left","random_mean_left","matched_mean_left"]]
for i in range(len(queue)+1):
    chosen=set(queue[:i])
    dist=reference(chosen)
    adj=reference(chosen,matched)
    cost,residual=assess(full=chosen)
    n=len(set(residual).intersection(queue))
    curve.append([i,cost,n,sum(k*v for k,v in dist.items()),sum(k*v for k,v in adj.items())])
    if i in (0,10,20,30,37,50,60,74):
        print(*curve[-1])
    if chosen==half:
        print("P(random <= observed)",sum(v for k,v in dist.items() if k<=n))
        print("Strata",[(m,len(g),len(g.intersection(left)),len(g & half),len(g.intersection(half,left))) for m,g in sorted(strata.items())])
        print("P(quality matched <= observed)",sum(v for k,v in adj.items() if k<=n))
        save("quality_reference.csv",[["remaining","probability"],*sorted(adj.items())])
        save("reference.csv",[["remaining","probability"],*sorted(dist.items())])
save("curve.csv",curve)
assert tuple(curve[-1][1:])==(len(queue)*positions,0,0.0,0.0)
from datetime import date
with (data.parent/"residual.csv").open(encoding="utf-8",newline="") as fp:
    audit=list(csv.DictReader(fp))
assert sorted((k,f) for k in left for f in left[k]) == sorted((r["image"],r["field"]) for r in audit)
swapped=set()
for r in audit:
    if r["field"]=="document_date" and r["predicted"]:
        try:
            a,b=map(date.fromisoformat,(r["gold"],r["predicted"]))
        except ValueError:
            continue
        if (a.year,a.month,a.day)==(b.year,b.day,b.month):
            swapped.add(r["image"])
print("Day/month reversals",len(swapped))
for full in ((),half):
    remaining=assess(full=full)[1]
    strict={k for k in remaining if k not in swapped or remaining[k]-{"document_date"}}
    print("Except reversals",len(strict),len(strict.intersection(queue)),Counter(pages[k]["quality"] for k in strict))
print("Scored flags",sum(len(r['marked'] & r['scored']) for r in rows))
for mode in ('','direct_'):
    print(mode, "Errors, queued, marked",sum(len(r[mode+'errors']) for r in rows),sum(bool(r[mode+'marked']) for r in rows),sum(len(r[mode+'marked']) for r in rows))
