"""Secondary analysis. Keep the 200 exploratory and 800 additional cases separate."""
import json
from pathlib import Path
from score import F, M, I, read, write, parse, matched, balances, check_lines, load_ocr, outcome
from whole import sample


def main():
    gold = read("gold.csv")
    ids = sorted(r["id"] for r in gold)
    truth = {(r["id"], f): parse(f, r[f]) for r in gold for f in F}
    a, conf = load_ocr("rapid.csv", ids, F)
    items, _ = load_ocr("items.csv", ids, I)
    first = set(sample())
    models = {}
    for j in (1, 3):
        data = {}
        for tag in ("vl", "extra"):
            rows = [json.loads(t) for t in Path(f"{tag}{j}.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(rows) == (200 if tag == "vl" else 800)
            assert all((r["id"] in first) == (tag == "vl") for r in rows)
            data.update({r["id"]:r for r in rows})
        assert set(data)==set(ids)
        models[j] = {(i,f):parse(f,s) for i in ids for f,s in zip(F,data[i]["values"],strict=True)}
    u,v=models[1],models[3]
    cases,counts,errors=[],[],[]
    for name in ("first","additional","all"):
        subset=[i for i in ids if name=="all" or (i in first)==(name=="first")]
        pair=[(i,f) for i in subset for f in F]
        same={k for k in pair if matched(u[k],v[k])}
        wrong={k for k in same if u[k]!=truth[k]}
        balanced=[i for i in subset if all((i,f) in same for f in M) and balances([u[i,f] for f in M])]
        hidden={i for i in balanced if any((i,f) in wrong for f in M)}
        flags={i:check_lines([items[i,f] for f in I],u[i,"net"]) for i in balanced}
        counts.append([name,len(subset),len(same),len(wrong),len({i for i,f in wrong}),
                       len(balanced),len(hidden),*[sum((i in hidden)==h and flags[i]==flag for i in balanced)
                       for h in (True,False) for flag in ("mismatch","missing","match")]])
        if name=="all":
            for i in balanced:
                cases.append([i,int(i in hidden),flags[i],u[i,"net"],truth[i,"net"],
                              u[i,"total"],truth[i,"total"],*[items[i,f] for f in I]])
        for j,pred in models.items():
            for control in ("direct","compare","rows"):
                def priority(k):
                    i,f=k
                    extra=control!="direct"
                    alert=extra and pred[k]!=a[k]
                    if control=="rows" and f in ("net","total"):
                        alert |= check_lines([items[i,t] for t in I],pred[i,"net"])!="match"
                    return pred[k] is not None,not alert,conf[k] if extra else 0,i,F.index(f)
                order=sorted(pair,key=priority)
                for m in (0,5,10,20):
                    limit=m*len(subset)//100
                    row,_=outcome(subset,pred,truth,order,limit)
                    errors.append([name,j,control,len(subset),len(subset)*{"direct":0,"compare":5,"rows":8}[control],limit,*row])
    write("cross.csv","sample pages matched matched_wrong pages_matched_wrong balanced hidden bad_alert bad_missing bad_silent ok_alert ok_missing ok_silent",counts)
    write("cases.csv","id hidden flag net gold_net total gold_total item1 item2 item3",cases)
    write("extension_budget.csv","sample model method full_pages extra_regions manual wrong_fields wrong_pages auto_pages wrong_auto",errors)


if __name__ == "__main__":
    main()
