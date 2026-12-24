"""Reproduce the paired bootstrap for the 48 synthetic batches, 100 checks each."""
import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEED = 23122694
REPLICATES = 20_000


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = sorted(read("queue_batches.csv"), key=lambda row: row["batch"])
    if [r["batch"] for r in rows] != [f"b{i:02}" for i in range(48)]:
        raise ValueError("Expected each batch b00 through b47 exactly once")
    totals = {
        r["mode"]: int(r["bad"]) for r in read("queue_summary.csv")
        if r["group"] == "replication" and r["budget"] == "100"
    }
    for mode in ("dual", "balance", "adaptive"):
        if sum(int(r[mode]) for r in rows) != totals[mode]:
            raise ValueError(f"Mismatch with queue_summary.csv for {mode}")

    # Resample entire paired batches; each contains the same 1,000 invoices for both rules.
    delta = [int(r["dual"]) - int(r["adaptive"]) for r in rows]
    rng = random.Random(SEED)
    samples = sorted(mean(rng.choices(delta, k=len(rows))) for _ in range(REPLICATES))
    tail = REPLICATES // 40
    print("Reduction in incorrect invoices per batch:", dict(sorted(Counter(delta).items())))
    print(f"Mean: {mean(delta):.4f}, 95% interval: [{samples[tail]:.4f}, {samples[-tail-1]:.4f}]")


if __name__ == "__main__":
    main()
