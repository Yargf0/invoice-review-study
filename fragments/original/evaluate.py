"""Проверка трёх сумм. Пропущенные значения не заменяются нулём."""
import csv
from collections import Counter, defaultdict
from itertools import product
import re


def amount(s):
    m = re.fullmatch(r"([0-9]+)[,.]([0-9]{2})", "".join(s.split()))
    return int(m[1]) * 100 + int(m[2]) if m else None


def decide(row):
    fields = ("net", "tax", "total")
    gray, binary = [tuple(amount(row[f"{f}_{v}"]) for f in fields) for v in ("g", "b")]
    options = [set(pair) - {None} for pair in zip(gray, binary)]
    valid = [(a, b, t) for a, b, t in product(*options) if a + b == t]
    full = gray if None not in gray else None
    return {
        "gray": full,
        "binary": binary if None not in binary else None,
        "agree": full if gray == binary else None,
        "check": full if full and sum(full[:2]) == full[2] else None,
        "combine": valid[0] if len(valid) == 1 else None,
    }


def read(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def evaluate():
    labels = read("data/labels.csv")
    reads = read("results/reads.csv")
    gold = {r["image"]: r for r in labels}
    assert len(set(r["image"] for r in reads)) == len(reads) == len(gold) == len(labels)
    counts = defaultdict(Counter)
    paired = defaultdict(Counter)
    fonts = defaultdict(Counter)
    for row in reads:
        choices = decide(row)
        label = gold[row["image"]]
        expected = tuple(int(label[f]) for f in ("net", "tax", "total"))
        for mode, value in choices.items():
            status = "review" if value is None else "correct" if value == expected else "wrong"
            counts[label["scale"], mode][status] += 1
            fonts[label["scale"], label["font"], mode][status] += 1
        if choices["combine"] == expected and choices["check"] != expected:
            kind = "binary_only" if choices["binary"] == expected else "mixed"
            paired[label["scale"]][kind] += 1
    with open("results/summary.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["scale", "method", "correct", "wrong", "review"])
        for (scale, mode), c in counts.items():
            out.writerow([scale, mode, c["correct"], c["wrong"], c["review"]])
    with open("results/fonts.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["scale", "font", "method", "correct", "wrong", "review"])
        for (scale, font, mode), c in fonts.items():
            out.writerow([scale, font, mode, c["correct"], c["wrong"], c["review"]])
    for scale, pairs in paired.items():
        print(f"Масштаб {scale}. Верных ответов за счёт второго чтения: "
              f"{pairs['binary_only']}, за счёт сочетания полей: {pairs['mixed']}")


if __name__ == "__main__":
    evaluate()
