"""Пересчёт таблицы VI и парных переходов по сохранённым чтениям."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
FIELDS = ("net", "tax", "total")


def indexed(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {r["image"]: r for r in rows}
    if len(data) != len(rows):
        raise ValueError(f"Duplicate image in {path}")
    return data


def parse(raw):
    match = re.fullmatch(r"([0-9]+)[.,]([0-9]{2})", "".join(raw.split()))
    return 100 * int(match[1]) + int(match[2]) if match else None


def decide(row):
    gray, binary = [tuple(parse(row[f"{f}_{v}"]) for f in FIELDS) for v in ("g", "b")]
    gray_full = gray if None not in gray else None
    checked = gray_full if gray_full and sum(gray[:2]) == gray[2] else None
    choices = [set(pair) - {None} for pair in zip(gray, binary)]
    valid = [t for t in product(*choices) if t[0] + t[1] == t[2]]
    combined = valid[0] if len(valid) == 1 else None
    return gray_full, checked, combined, binary


def compare(folder):
    labels = indexed(folder / "labels.csv")
    reads = indexed(folder / "reads.csv")
    if len(labels) != 600 or labels.keys() != reads.keys():
        raise ValueError("Expected 600 paired images")
    documents, summary, pairs = {}, Counter(), []
    for image, row in sorted(reads.items()):
        label = labels[image]
        gold = tuple(int(label[f]) for f in FIELDS)
        if gold[0] + gold[1] != gold[2]:
            raise ValueError(image)
        scale = label["scale"]
        key = (label["document"], label["font"], gold)
        documents.setdefault(key, set()).add(scale)
        gray, checked, combined, binary = decide(row)
        states = []
        for method, result in zip(("gray", "check", "combine"), (gray, checked, combined)):
            state = "review" if result is None else "correct" if result == gold else "wrong"
            summary[scale, method, state] += 1
            states.append(state)
        reason = ""
        if states[1:] == ["review", "correct"]:
            reason = "binary_only" if binary == gold else "mixed"
        pairs.append((image, scale, *states, reason))
    if len(documents) != 200 or any(v != {"1.0", "0.5", "0.33"} for v in documents.values()):
        raise ValueError("Unpaired scales")
    with (ROOT / "results/fragment_pairs.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["image", "scale", "gray", "check", "combine", "recovered_by"])
        writer.writerows(pairs)
    for scale in ("1.0", "0.5", "0.33"):
        for method in ("gray", "check", "combine"):
            print(scale, method, *(summary[scale, method, k] for k in ("correct", "wrong", "review")))


if __name__ == "__main__":
    compare(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "fragments")
