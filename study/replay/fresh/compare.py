"""Score both members of each unseen decimal-mark pair with a frozen model."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from learned import NAMES, scores
from replay import F, Observation, bootstrap, collect, parse, read, summarize, write

PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8-sig"))
BATCHES = range(PROTOCOL["batches"])
FORMATS = PROTOCOL["versions"]
METHODS = PROTOCOL["compare"]


def load_model():
    weights = read(HERE / "weights.csv")
    assert [r["feature"] for r in weights] == NAMES
    vals = lambda rows, k: np.asarray([float(r[k]) for r in rows])
    return vals(weights, "beta"), vals(weights[1:3], "mean"), vals(weights[1:3], "sd")


def compare(input_zip):
    frozen = load_model()
    paired = {}
    seen = set()
    log, results, intervals = [], [], []
    with ZipFile(input_zip) as archive:
        def rows(fmt, n, filename):
            path = f"{fmt}{n:02}/{filename}.csv"
            with archive.open(path) as member:
                return list(csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig")))
        for fmt in FORMATS:
            batch_rows, errors = [], Counter()
            for n in BATCHES:
                ref = rows(fmt, n, "gold")
                assert len(ref) == 1000
                labels = [tuple(r.values())[:-1] for r in ref]
                if n in paired:
                    assert paired[n] == labels
                else:
                    paired[n] = labels
                    seen.update(r["number"] for r in ref)
                obs = Observation(rows(fmt,n,"rapid"), rows(fmt,n,"tesseract"), 250)
                gold = {(r["id"], f):parse(f,r[f]) for r in ref for f in F}
                assert set(obs.a) == set(gold) and None not in gold.values()
                errors[n] = sum(v != gold[k] for k,v in obs.a.items())
                sample, _ = collect(obs, gold, n, METHODS, scores(obs,frozen))
                log.extend(dict(format=fmt, initial_fields=errors[n], **r) for r in sample)
                batch_rows.extend(sample)
            initial = sum(errors.values())
            for mode in METHODS:
                for budget in PROTOCOL["checks"]:
                    counts = summarize(batch_rows, BATCHES, mode, budget)
                    # Compare reviewed errors with the expectation for random review of the same size.
                    lift = (initial-counts["fields"]) / (initial*budget/5000)
                    results.append(dict(format=fmt,mode=mode,budget=budget,initial_fields=initial,
                                        **counts,lift=f"{lift:.5f}"))
            for base, alt in [("adaptive", "trained_update"), ("trained", "trained_update"),
                              ("balance", "adaptive"), ("dual", "adaptive")]:
                def counts(m):
                    return [r["bad"] for r in batch_rows if r["mode"] == m and r["budget"] == 100]
                delta = [a-b for a,b in zip(counts(base),counts(alt),strict=True)]
                assert len(delta)==len(BATCHES)
                mean, low, high = bootstrap(delta)
                intervals.append(dict(format=fmt,base=base,other=alt,delta=sum(delta),
                                      improved=sum(x>0 for x in delta),tied=delta.count(0),
                                      worse=sum(x<0 for x in delta),mean=mean,low=low,high=high))
                print(fmt, base, "minus", alt, sum(delta), "mean, 95%:", mean,low,high)
    assert len(seen) == PROTOCOL["originals"]
    write(HERE/"by_batch.csv",log)
    write(HERE/"results.csv",results)
    write(HERE/"intervals.csv",intervals)


if __name__ == "__main__":
    for r in read(HERE/"frozen.csv"):
        fname = r["File"]
        p = HERE/fname
        if not p.exists():
            p = HERE.parent/fname
        digest = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        assert digest.lower() == r["Hash"].lower(), fname
    compare(HERE/"pairs.zip")


