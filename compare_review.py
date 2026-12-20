"""Equal field budgets for the original validation queue. No models required."""
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "comparison.json").read_text())
FIELDS = CFG["fields"]
MONEY = ("subtotal", "tax_amount", "total")
METHODS = ("ocr", "image", "diff8", "diff9", "combined8", "combined9")


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
        values = list(csv.DictReader(stream))
    data = {r["image"]: r for r in values}
    assert len(data) == len(values) == 138
    return data


def write(name, table):
    with (ROOT / "results" / name).open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(table)


def tie(*keys, seed=CFG["seed"]):
    return hashlib.sha256("|".join((str(seed), *keys)).encode()).hexdigest()


def midranks(values):
    counts = Counter(values.values())
    start, rank = 0, {}
    for value, count in sorted(counts.items()):
        rank[value] = start + (count + 1) / 2
        start += count
    return {k: rank[v] for k, v in values.items()}


def balance(row, marked):
    # Only the fields already inspected by the simulated operator can use corrected values.
    if not marked.intersection(MONEY):
        return set()
    values = [row[("gold_" if f in marked else "read_") + f] for f in MONEY]
    if all(values):
        net, tax, gross = map(Decimal, values)
        if abs(net + tax - gross) <= Decimal(CFG["money_tolerance"]):
            return set()
    return set(MONEY) - marked


def make_queue(pages, signals):
    # Never consult annotations for quality, errors, or unreviewed fields during selection.
    q = {}
    for key, row in pages.items():
        marked = set(row["marked"].split())
        if not marked:
            continue
        sig = signals[key]
        q[key] = dict(marked=marked, money=balance(row, marked), ocr=float(row["ocr_score"]),
                      diff9=set(sig["diff9"].split()) - marked,
                      diff8=set(sig["diff8"].split()) - marked)
    ranks = [midranks({k: float(signals[k][v]) * (-1 if v == "noise" else 1)
                       for k in q}) for v in CFG["ranking"]]
    for k in q:
        q[k]["image"] = sum(r[k] for r in ranks)
    return q


def order(q, method, seed=CFG["seed"]):
    def priority(pair):
        k, f = pair
        info = q[k]
        if method in ("image", "ocr"):
            return (0, info[method], tie(k, seed=seed), tie(k, f, seed=seed))
        if method.startswith("diff"):
            return (int(f not in info[method]), 0, tie(k, seed=seed), tie(k, f, seed=seed))
        assert method in ("combined8", "combined9")
        # Prefer unresolved amounts, then differing answers, then the rest.
        level = 0 if f in info["money"] else 1 if f in info["diff" + method[-1]] else 2
        return (level, info["image"], tie(k, seed=seed), tie(k, f, seed=seed))
    candidates = [(k, f) for k in q for f in FIELDS if f not in q[k]["marked"]]
    return sorted(candidates, key=priority)


def review_cost(q, method, n):
    if not n or method in ("image", "ocr"):
        return 0
    if method.startswith("combined") and n <= sum(len(row["money"]) for row in q.values()):
        return 0
    return len(q)


def order_sensitivity(q, errors, rankings):
    table = [["method", "budget", "mean_left", "min_left", "max_left", "orders"]]
    budgets = CFG["extra_fields"][1:]
    for method, original in rankings.items():
        counts = {n: [] for n in budgets}
        for seed in range(CFG["order_repeats"]):
            ranking = original if seed == CFG["seed"] else order(q, method, seed)
            pending = {k: len(errors[k]) for k in q if errors[k]}
            for i, (k, f) in enumerate(ranking, start=1):
                if f in errors[k]:
                    pending[k] -= 1
                    if not pending[k]:
                        del pending[k]
                if i in counts:
                    counts[i].append(len(pending))
                if i == budgets[-1]:
                    break
        for n, values in counts.items():
            table.append([method, n + sum(len(x["marked"]) for x in q.values()),
                          mean(values), min(values), max(values), len(values)])
    write("order_sensitivity.csv", table)


def main():
    pages, signals = read("pages.csv"), read("signals.csv")
    assert set(pages) == set(signals) and CFG["split"] == "val"
    q = make_queue(pages, signals)
    assert len(q) == 74
    base = sum(len(row["marked"]) for row in q.values())
    assert base == 144
    # Freeze all priorities before evaluating any of them.
    orders = {m: order(q, m) for m in METHODS}
    errors = {k: set(r["errors"].split()) - set(r["marked"].split()) for k, r in pages.items()}
    auto = sum(bool(e) for k, e in errors.items() if k not in q)
    stats = [["method", "budget", "extra", "left_fields_queue", "left_pages_queue",
              "left_pages_all", "extra_direct_reads", "expanded_pages"]]
    for method, ranking in orders.items():
        assert len(set(ranking)) == len(ranking) == len(q)*len(FIELDS) - base
        for n in CFG["extra_fields"]:
            chosen = set(ranking[:n])
            assert len(chosen) == n
            residual = [(k, f) for k in q for f in errors[k] if (k,f) not in chosen]
            count = len({k for k, _ in residual})
            reads = review_cost(q, method, n)
            stats.append([method,base+n,n,len(residual),count,count+auto,reads,
                          len({k for k, _ in chosen})])
    write("equal_budget.csv", stats)
    # Natural stopping point: no filler for the disagreement-only policy.
    diagnostics = [["method","extra","correctly_flagged_errors","nonerrors_scored",
                    "unscored","left_pages_queue","left_pages_all"]]
    for method in ("money", "diff8", "diff9"):
        extra = [(k,f) for k in q for f in q[k][method]]
        hits = sum(f in errors[k] for k,f in extra)
        missing = sum(f not in pages[k]["scored"].split() for k,f in extra)
        count = sum(bool(errors[k]-q[k][method]) for k in q)
        diagnostics.append([method,len(extra),hits,len(extra)-hits-missing,missing,count,count+auto])
    write("signals_audit.csv", diagnostics)
    summary = [["quality", "n", *CFG["ranking"], "selected_image", "selected_ocr"]]
    for variant in ("clean","faded","bad_scan"):
        ids = {k for k in q if pages[k]["quality"] == variant}
        medians = [median(float(signals[k][f]) for k in ids) for f in CFG["ranking"]]
        counts = [len(ids.intersection(sorted(q,key=lambda k:(q[k][s],tie(k)))[:len(q)//2]))
                  for s in ("image","ocr")]
        summary.append([variant,len(ids),*medians,*counts])
    write("quality_signals.csv", summary)
    order_sensitivity(q, errors, orders)
    for row in diagnostics:
        print(*row)


if __name__ == "__main__":
    main()
