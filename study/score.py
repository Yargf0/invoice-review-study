"""Reproduce the two new experiments. Only the standard library is needed."""
import csv
import hashlib
import itertools
from math import comb
import json
import random
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from whole import sample

C = json.loads(Path("design.json").read_text(encoding="utf-8-sig"))
F = C["fields"]
M = F[2:]
I = C["items"]


def read(name):
    with open(name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, columns, rows):
    with open(name, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def parse(field, raw):
    text = "".join(raw.split())
    if field == "number":
        return text if re.fullmatch(r"[0-9]{6}", text) else None
    if field == "date":
        if not re.fullmatch(r"[0-9]{2}\.[0-9]{2}\.[0-9]{4}", text):
            return None
        try:
            datetime.strptime(text, "%d.%m.%Y")
        except ValueError:
            return None
        return text
    if re.fullmatch(r"[0-9]+[.,][0-9]{2}", text):
        return int(text[:-3]) * 100 + int(text[-2:])
    return None


def load_ocr(name, keys, fields):
    source = read(name)
    answer = {(r["id"], r["field"]): parse(r["field"], r["text"]) for r in source}
    assert len(answer) == len(source) and set(answer) == set(itertools.product(keys, fields))
    conf = {(r["id"], r["field"]): float(r["confidence"]) for r in source}
    return answer, conf


def balances(values):
    return None not in values and values[0] + values[1] == values[2]


def check_lines(items, net):
    if None in items or net is None:
        return "missing"
    return "match" if sum(items) == net else "mismatch"


def matched(x, y):
    return x is not None and x == y


def outcome(keys, values, truth, order, budget):
    shown = set(order[:budget])
    assert len(shown) == budget
    touched = {i for i, f in shown}
    wrong = {k for k in order if k not in shown and values[k] != truth[k]}
    bad = {i for i, f in wrong}
    return [len(wrong),len(bad),len(keys)-len(touched),len(bad-touched)], bad


def interval(keys, treated, baseline):
    rng = random.Random(C["seed"])
    delta = [int(i in treated)-int(i in baseline) for i in keys]
    sims = sorted(100*sum(rng.choices(delta,k=len(keys)))/len(keys) for _ in range(C["bootstrap"]))
    return [round(100*sum(delta)/len(keys),3),round(sims[len(sims)//40],3),round(sims[-1-len(sims)//40],3)]


def main():
    gold = read("gold.csv")
    ids = sorted(r["id"] for r in gold)
    assert len(ids)==len(set(ids))==len({r["number"] for r in gold})==C["originals"]
    assert len({r["sha256"] for r in gold})==len(ids)
    with ZipFile("pages.zip") as z:
        assert len(z.namelist())==len(ids)
        for r in gold:
            assert hashlib.sha256(z.read(r['id']+".jpg")).hexdigest()==r["sha256"]
    truth = {(r["id"],f):parse(f,r[f]) for r in gold for f in F+I}
    assert None not in truth.values()
    assert all(balances([truth[i,f] for f in M]) and sum(truth[i,f] for f in I)==truth[i,"net"] for i in ids)
    a,ca=load_ocr("rapid.csv",ids,F)
    b,cb=load_ocr("tesseract.csv",ids,F+I)
    fields=list(itertools.product(ids,F))
    bad_sum={i for i in ids if not balances([a[i,f] for f in M])}
    lines={i:check_lines([b[i,f] for f in I],a[i,"net"]) for i in ids}
    common={k for k in fields if matched(a[k],b[k]) and a[k]!=truth[k]}
    detail=[]
    for r in gold:
        i=r["id"]
        same=all(matched(a[i,f],b[i,f]) for f in M)
        wrong=any(a[i,f]!=truth[i,f] for f in M)
        hidden=same and wrong and i not in bad_sum
        detail.append([i,r["font"],r["scale"],sum((i,f) in common for f in F),
                       int(same),int(i not in bad_sum),int(wrong),int(hidden),lines[i]])
    write("hidden.csv","id font scale same_wrong_fields equal_money balanced_primary wrong_money hidden_money line_check",detail)
    groups=[]
    for tag,subset in [("all",fields)]+[(f,[k for k in fields if k[1]==f]) for f in F]+[
        ("scale_"+str(s),[(r["id"],f) for r in gold if float(r["scale"])==s for f in F]) for s in C["scales"]]:
        groups.append([tag,len(subset),sum(a[k]!=truth[k] for k in subset),sum(b[k]!=truth[k] for k in subset),
                       sum(matched(a[k],b[k]) for k in subset),sum(k in common for k in subset),
                       sum(a[k] is None and b[k] is None for k in subset),len({k[0] for k in subset if k in common})])
    write("agreement.csv","group fields rapid_errors tess_errors same_valid same_wrong both_missing pages_same_wrong",groups)
    queries=sorted(ids,key=lambda i:(i not in bad_sum,min(ca[i,f] if a[i,f] is not None else -1 for f in F),i))
    results=[]
    errors={}
    def evaluate(label,values,ranking,nread,reads):
        order=sorted(fields,key=ranking)
        for budget in C["manual_fields"]:
            counts,wrong=outcome(ids,values,truth,order,budget)
            results.append([label,nread,reads,budget,*counts])
            errors[label,nread,budget]=wrong
    for name,pred,conf in (("rapid",a,ca),("tess",b,cb)):
        evaluate(name,pred,lambda k:(pred[k] is not None,conf[k],k[0],F.index(k[1])),0,len(fields))
    for n in C["second_pages"]:
        subset=set(queries[:n])
        for extra in [False, True]:
            def rank(k):
                i,f=k
                differs=i in subset and (a[k]!=b[k] or (extra and f in ("net","total") and lines[i]!="match"))
                level=0 if a[k] is None else 1 if differs else 2 if i in bad_sum and f in M else 3
                return level,ca[k],i,F.index(f)
            evaluate("lines" if extra else "dual",a,rank,n,len(fields)+(8 if extra else 5)*n)
    write("budget.csv","method secondary_pages regions reviewed_fields wrong_fields wrong_pages auto_pages wrong_auto",results)
    comparisons=[]
    for m,n,base,nb in [("dual",len(ids),"rapid",0),("lines",len(ids),"dual",len(ids))]:
        comparisons.append([m,base,100,*interval(ids,errors[m,n,100],errors[base,nb,100])])
    write("intervals.csv","method baseline reviewed_fields delta_pp low high",comparisons)
    # Post hoc exact paired check, with the original review lists held fixed.
    baseline=errors["rapid",0,100]
    dual=errors["dual",len(ids),100]
    better,worse=len(baseline-dual),len(dual-baseline)
    n=better+worse
    p=min(1,2*sum(comb(n,k) for k in range(min(better,worse)+1))/2**n)
    write("paired_test.csv","better worse unchanged exact_p",[[better,worse,len(ids)-n,p]])
    keys=list(sample())
    assert len(keys)==200
    fieldset=list(itertools.product(keys,F))
    modes={"rapid":a,"tess":b}
    whole=[]
    for j in range(4):
        name="vl"+str(j)
        rows=[json.loads(t) for t in Path(name+".jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows)==len(keys) and set(keys)=={r["id"] for r in rows}
        v={(r["id"],f):parse(f,s) for r in rows for f,s in zip(F,r["values"],strict=True)}
        modes[name]=v
        for extra in (False,True):
            def priority(k):
                return (v[k] is not None,extra and v[k]==a[k],ca[k] if extra else 0,k[0],F.index(k[1]))
            order=sorted(fieldset,key=priority)
            for limit in [0,10,20,40]:
                counts,_=outcome(keys,v,truth,order,limit)
                whole.append([name,int(extra),sum(not r["valid"] for r in rows),limit,*counts])
    write("whole_budget.csv","model with_rapid invalid_format reviewed_fields wrong_fields wrong_pages auto_pages wrong_auto",whole)
    pairs=[]
    for l,r in itertools.combinations(modes,2):
        u,v=modes[l],modes[r]
        same=[k for k in fieldset if matched(u[k],v[k])]
        wrong=[k for k in same if u[k]!=truth[k]]
        hidden=[i for i in keys if all(matched(u[i,f],v[i,f]) for f in M) and
                balances([u[i,f] for f in M]) and any(u[i,f]!=truth[i,f] for f in M)]
        pairs.append([l,r,len(same),len(wrong),len({k[0] for k in wrong}),len(hidden)])
    write("pairs.csv","first second same_valid same_wrong pages_same_wrong hidden_money",pairs)


if __name__=="__main__":
    main()
