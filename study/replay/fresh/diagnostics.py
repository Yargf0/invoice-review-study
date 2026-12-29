"""Attribute residual errors to field types. A residual may coexist with others on the same page."""
from pathlib import Path
import math
import sys
import csv
from collections import Counter
import io
from zipfile import ZipFile
from compare import HERE, load_model, scores, BATCHES, FORMATS
from replay import F, M, ARCHIVE, Observation, batch, collect, parse, review, write

METHODS = ("adaptive", "trained_update")


def records(source, prefix, name):
    with source.open(f"{prefix}/{name}.csv") as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))


def details(obs, gold, label, n, trace, model):
    _, rem = collect(obs, gold, n, METHODS, scores(obs, model))
    err = {k for k in gold if obs.a[k] != gold[k]}
    missing = {k for k in gold if obs.a[k] is None}
    assert len(missing) <= 100
    rand = len(missing) + (100-len(missing))*(len(err)-len(missing))/(len(gold)-len(missing))
    groups = {"before": err, "missing": missing,
              "different": {k for k in gold if obs.differs(k) and obs.a[k] is not None},
              "aux_empty": {k for k in obs.b if k[1] in F and obs.b[k] is None},
              **rem}
    for mode in METHODS:
        order=review(obs, mode, 100, gold.__getitem__, scores(obs, model))
        groups["checked_" + mode]=set(order)
    a, b = [{i for i, f in rem[mode]} for mode in METHODS]
    gains = {"rescued": len(a-b), "lost":len(b-a)}
    for t, keys in groups.items():
        fields = Counter(f for i, f in keys)
        trace.append(dict(group=label, batch=n, event=t,
                          **{k:fields[k] for k in F}, total_fields=len(keys),
                          **(gains if t=="before" else dict(rescued=0, lost=0)),
                          expected_after_missing=rand if t=="before" else 0))


def main():
    model = load_model()
    trace = []
    with ZipFile(ARCHIVE) as src:
        for n in range(24,48):
            obs, gold, _ = batch(n,src)
            details(obs, gold, "test",n,trace,model)
    with ZipFile(HERE/"pairs.zip") as src:
        pairs=[]
        for n in BATCHES:
            matched=[]
            for fmt in FORMATS:
                prefix = f"{fmt}{n:02}"
                obs = Observation(records(src,prefix,"rapid"),records(src,prefix,"tesseract"),250)
                g = records(src,prefix,"gold")
                gold = {(r["id"],f):parse(f,r[f]) for r in g for f in F}
                details(obs,gold,fmt,n,trace,model)
                matched.append(obs)
            first, second = matched
            common = first.selected & second.selected
            assert all(first.a[i,"number"] == second.a[i,"number"] and
                       first.conf[i,"number"] == second.conf[i,"number"] for i in first.pages)
            pairs.append(dict(batch=n, same_number_outputs=len(first.pages),
                              common_secondary=len(common),
                              switched_pages=len(first.selected-common)))
        write(HERE/"pair_checks.csv",pairs)
    write(HERE/"by_field_batch.csv",trace)
    result = []
    for group in ("test",*FORMATS):
        for event in dict.fromkeys(r["event"] for r in trace):
            subset = [r for r in trace if r["group"]==group and r["event"]==event]
            result.append(dict(group=group,event=event,
                               **{k:sum(r[k] for r in subset) for k in list(trace[0])[3:]}))
    write(HERE/"by_field.csv",result)


if __name__=="__main__":
    main()

