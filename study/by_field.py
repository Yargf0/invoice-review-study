"""Post hoc residual errors by field. Run inside study/ after score.py."""
from collections import Counter
import csv
from score import F, M, parse, read, load_ocr, balances, outcome

def main():
    gold = read("gold.csv")
    ids = sorted(r["id"] for r in gold)
    truth = {(r["id"], f):parse(f,r[f]) for r in gold for f in F}
    first, conf = load_ocr("rapid.csv",ids,F)
    second, _ = load_ocr("tesseract.csv",ids,F+["line1","line2","line3"])
    unbalanced = {i for i in ids if not balances([first[i,f] for f in M])}
    budgets = read("budget.csv")
    rows, audit = [], []
    for mode, name, extra in [('confidence','rapid',0),('balance','dual',0),('dual','dual',len(ids))]:
        def key(k):
            i, f = k
            if first[k] is None: level=0
            elif mode=='dual' and second[k]!=first[k]: level=1
            elif mode!='confidence' and i in unbalanced and f in M: level=2
            else: level=3
            return level,conf[k],i,F.index(f)
        order = sorted(truth,key=key)
        for record in budgets:
            if record["method"]!=name or int(record["secondary_pages"])!=extra: continue
            limit = int(record['reviewed_fields'])
            counts,_ = outcome(ids,first,truth,order,limit)
            assert counts==[int(record[c]) for c in ('wrong_fields','wrong_pages','auto_pages','wrong_auto')]
            errors = [(i,f) for i,f in order[limit:] if first[i,f]!=truth[i,f]]
            by_field = Counter(f for i,f in errors)
            assert sum(by_field.values())==counts[0]
            rows.append([mode,limit,counts[1],counts[0],*(by_field[f] for f in F)])
            for i,f in errors:
                audit.append([mode,limit,i,f,order.index((i,f))+1,first[i,f],truth[i,f]])
    for path,header,body in [
        ("by_field.csv",["mode","reviewed","wrong_pages","wrong_fields"]+F,rows),
        ("residuals.csv",["mode","reviewed","id","field","rank","read","true"],audit)]:
        with open(path,'w',encoding='utf-8',newline='') as h:
            writer=csv.writer(h,lineterminator='\n')
            writer.writerow(header)
            writer.writerows(body)

if __name__=="__main__":
    main()
