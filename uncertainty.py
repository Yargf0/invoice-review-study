"""Paired image-level effects and source-level bootstrap for the frozen cohort."""
from collections import Counter, defaultdict
from csv import DictReader, writer
from math import comb
from pathlib import Path
from random import Random
import json

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
TYPES = ("clean", "faded", "bad_scan")


def read_groups():
    groups = defaultdict(dict)
    with (ROOT / CFG["input"]).open(encoding="utf-8", newline="") as stream:
        for r in DictReader(stream):
            marked = set(r["marked"].split())
            hidden = bool(set(r["errors"].split()) - marked)
            assert r["quality"] not in groups[r["source"]]
            groups[r["source"]][r["quality"]] = (
                float(r["ocr_score"]), r["image"], len(marked), r["quality"], hidden
            )
    assert all(set(g) == set(TYPES) for g in groups.values())
    return groups


def expected_left(queue, selected, matched):
    # The same source can occur repeatedly. Keep its multiplicity in both counts.
    strata = defaultdict(lambda: [0, 0, 0])
    for i, (_, _, flags, quality, hidden) in enumerate(queue):
        row = strata[(flags, quality if matched else None)]
        row[0] += 1
        row[1] += hidden
        row[2] += i < selected
    return sum(h * (n - m) / n for n, h, m in strata.values())


def estimate(sample):
    queue = sorted(page for group in sample for page in group.values() if page[2])
    n = len(queue)
    selected = n // 2
    left = sum(page[-1] for page in queue[selected:])
    all_hidden = sum(page[-1] for page in queue)
    difference = sum(g["bad_scan"][-1] - g["clean"][-1] for g in sample)
    return {
        "bad_minus_clean_pp": 100 * difference / len(sample),
        "marked_residual_queue_pct": 100 * all_hidden / n,
        "random_minus_ocr_pp_queue": 100 * (expected_left(queue, selected, False) - left) / n,
        "matched_minus_ocr_pp_queue": 100 * (expected_left(queue, selected, True) - left) / n,
    }


def quantile(ordered, fraction):
    i = (len(ordered) - 1) * fraction
    lo = int(i)
    return ordered[lo] + (i - lo) * (ordered[lo + 1] - ordered[lo])


def paired(sample):
    counts = Counter((g["clean"][-1], g["bad_scan"][-1]) for g in sample)
    worse, better = counts[False, True], counts[True, False]
    n = worse + better
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(worse, better) + 1)) / 2**n)
    return [len(sample), counts[False, False], worse, better, counts[True, True], p]


def main():
    groups = read_groups()
    dev = set((ROOT / "data/development.txt").read_text().split())
    assert len(groups) == 46 and len(dev) == 20 and dev < groups.keys()
    sample = [groups[k] for k in sorted(groups)]
    other = [groups[k] for k in sorted(groups.keys() - dev)]
    assert paired(sample)[2:4] == [15, 0]
    with (ROOT / "results/pairs.csv").open("w", newline="") as stream:
        w = writer(stream)
        w.writerow(["subset", "sources", "neither", "bad_only", "clean_only", "both", "mcnemar_exact"])
        for name, group in [("all", sample), ("outside_pilot", other)]:
            w.writerow([name, *paired(group)])
    rng = Random(CFG["seed"])
    metrics = estimate(sample)
    reps = {key: [] for key in metrics}
    for _ in range(CFG["bootstrap"]):
        resampled = rng.choices(sample, k=len(sample))
        for key, value in estimate(resampled).items():
            reps[key].append(value)
    with (ROOT / "results/intervals.csv").open("w", newline="") as stream:
        w = writer(stream)
        w.writerow(["metric", "estimate", "p025", "p975", "outside_pilot"])
        for key, values in reps.items():
            values.sort()
            w.writerow([key, metrics[key], quantile(values, .025), quantile(values, .975), estimate(other)[key]])


if __name__ == "__main__":
    main()
