"""Replay fixed and updated review lists on synthetic OCR outputs, without running OCR."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from bisect import insort
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "plan.json").read_text(encoding="utf-8-sig"))
F = ("number", "date", "net", "tax", "total")
M = F[2:]
ITEMS = ("line1", "line2", "line3")
ORIGINAL = ("confidence", "height", "dual", "recompute", "balance", "adaptive", "lines")
MODES = ORIGINAL + ("promote", "demote")
GROUPS = {"main": range(48), "fonts": range(48, 52), "shift": range(52, 55),
          "both": [55]}
ARCHIVE = ROOT / "observations.zip"
ARCHIVE_HASH = "b7fc494b712dc8ca79249001d8f5d476e30daa4b335dbb0b54ac8ae7c6de33bc"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse(field, raw):
    text = "".join(raw.split())
    if field == "number":
        return text if re.fullmatch(r"[0-9]{6}", text) else None
    if field == "date":
        if re.fullmatch(r"[0-9]{2}\.[0-9]{2}\.[0-9]{4}", text):
            try:
                datetime.strptime(text, "%d.%m.%Y")
                return text
            except ValueError:
                pass
        return None
    if re.fullmatch(r"[0-9]+[.,][0-9]{2}", text):
        return 100 * int(text[:-3]) + int(text[-2:])
    return None


def broken(values, page):
    net, tax, total = (values[page, f] for f in M)
    return None in (net, tax, total) or net + tax != total


class Observation:
    """Only OCR observations. Gold is kept separately from selection features."""
    def __init__(self, primary, secondary, n_second):
        self.a = {(r["id"], r["field"]): parse(r["field"], r["text"]) for r in primary}
        self.conf = {(r["id"], r["field"]): float(r["confidence"]) for r in primary}
        self.height = {(r["id"], r["field"]): int(r.get("height", 0)) for r in primary}
        self.pages = sorted({i for i, _ in self.a})
        assert len(self.a) == len(primary) == len(self.pages) * len(F)
        self.initial = {i: broken(self.a, i) for i in self.pages}

        def priority(i):
            low = min(self.conf[i, f] if self.a[i, f] is not None else -1 for f in F)
            return not self.initial[i], low, i

        self.selected = set(sorted(self.pages, key=priority)[:n_second])
        self.b = {(r["id"], r["field"]): parse(r["field"], r["text"])
                  for r in secondary if r["id"] in self.selected}
        assert len(self.b) == len(self.selected) * (len(F) + len(ITEMS))
        self.line_warning = set()
        for i in self.selected:
            items = [self.b[i, f] for f in ITEMS]
            if None in items or sum(items) != self.a[i, "net"]:
                self.line_warning.add(i)

    def differs(self, key):
        return key[0] in self.selected and self.a[key] != self.b[key]


def batch(n, archive=None):
    def rows(name):
        if archive is None:
            return read(ROOT.parent / name)
        with archive.open(f"b{n:02d}/{name}") as stream:
            return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    truth = rows("gold.csv")
    gold = {(r["id"], f): parse(f, r[f]) for r in truth for f in F}
    obs = Observation(rows("rapid.csv"), rows("tesseract.csv"), PLAN["secondary"])
    assert len(truth) == 1000 and set(gold) == set(obs.a) and None not in gold.values()
    assert all(not broken(gold, i) for i in obs.pages)
    return obs, gold, truth


def review(obs, mode, limit, reveal, learned=None):
    """Update at most two other fields on the same page. One request per step."""
    current = obs.a.copy()
    active = obs.initial.copy()
    seen, order = set(), []
    update = mode in {"adaptive", "recompute", "promote", "demote", "trained_update"}
    if mode not in MODES and mode not in {"trained", "trained_update"}:
        raise ValueError(mode)

    def rank(k):
        page, field = k
        tie = (obs.conf[k], page, F.index(field))
        if obs.a[k] is None:
            return (0, 0, *tie)
        warning = field in M and active[page]
        diff = obs.differs(k)
        if mode in {"trained", "trained_update"}:
            return (1, -learned[k, warning], *tie)
        if mode in {"confidence", "height"}:
            return (1, obs.height[k] if mode == "height" else 0, *tie)
        if mode == "lines" and field in ("net", "total") and page in obs.line_warning:
            diff = True
        first, second = (diff, warning) if mode in ("dual", "recompute", "lines") else (warning, diff)
        return (1 if first else 2 if second else 3, 0, *tie)

    queue = sorted((rank(k), k) for k in current)
    for _ in range(limit):
        _, k = queue.pop(0)
        page, field = k
        assert k not in seen
        order.append(k)
        seen.add(k)
        # Truth can be used only once the next field has been chosen.
        actual = reveal(k)
        if not update or field not in M or current[k] == actual:
            continue
        current[k] = actual
        bad = broken(current, page)
        if mode == "promote":
            bad = obs.initial[page] or bad
        if mode == "demote":
            bad = obs.initial[page] and bad
        if bad == active[page]:
            continue
        remaining = [(page, f) for f in M if (page, f) not in seen]
        for other in remaining:
            queue.remove((rank(other), other))
        active[page] = bad
        for other in remaining:
            insort(queue, (rank(other), other))
    return order


def outcome(obs, gold, order):
    errors = {k for k in obs.a if obs.a[k] != gold[k]} - set(order)
    pages = {i for i, _ in errors}
    totals = [k for k in errors if k[1] == "total"]
    touched = {i for i, _ in order}
    return dict(bad=len(pages), fields=len(errors), totals=len(totals), touched=len(touched),
                unseen=len(pages - touched), missing_totals=sum(obs.a[k] is None for k in totals),
                abs_kopecks=sum(abs(obs.a[k]-gold[k]) for k in totals if obs.a[k] is not None)), errors


def collect(obs, gold, n, modes=MODES, learned=None):
    rows, residuals = [], {}
    for mode in modes:
        order = review(obs, mode, max(PLAN["checks"]), gold.__getitem__, learned)
        for limit in PLAN["checks"]:
            counts, residual = outcome(obs, gold, order[:limit])
            rows.append(dict(batch=f"b{n:02}", mode=mode, budget=limit, **counts))
            if limit == PLAN["primary"]:
                residuals[mode] = residual
    return rows, residuals


def summarize(rows, batches, mode, limit):
    wanted = {f"b{i:02}" for i in batches}
    part = [r for r in rows if r["batch"] in wanted and r["mode"] == mode and r["budget"] == limit]
    assert len(part) == len(wanted)
    return {key: sum(r[key] for r in part) for key in list(part[0])[3:]}


def bootstrap(deltas):
    rng = random.Random(PLAN["seed"])
    size = len(deltas)
    samples = sorted(sum(rng.choices(deltas, k=size)) / size for _ in range(PLAN["replicates"]))
    tail = len(samples) // 40
    return sum(deltas)/size, samples[tail], samples[-tail - 1]


def verify_inputs():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == ARCHIVE_HASH
    assert hashlib.sha256((ROOT / "plan.json").read_bytes()).hexdigest() == (
        "c8a0007a4dc99344c213cfeb0ffe14dd34b15934362a3a9d7b55b1ed960913d4")


def compare_archived(rows):
    # The earlier aggregate combined the four shifted batches. b55 also has new fonts.
    groups = {"replication": range(48), "fonts": range(48, 52), "offsets": range(52, 56)}
    expected = read(ROOT.parent / "queue_summary.csv")
    assert len(expected) == len(groups) * len(ORIGINAL) * len(PLAN["checks"])
    for r in expected:
        totals = summarize(rows, groups[r["group"]], r["mode"], int(r["budget"]))
        assert all(totals[k] == int(r[k]) for k in totals), r
    lookup = {(r["batch"], r["mode"]): r["bad"] for r in rows if r["budget"] == PLAN["primary"]}
    for r in read(ROOT.parent / "queue_batches.csv"):
        for m in ("dual", "balance", "adaptive"):
            assert lookup[r["batch"], m] == int(r[m])
    print("All 63 aggregate rows and 144 batch counts match.")


def main():
    verify_inputs()
    pilot = {int(r["number"]) for r in read(ROOT.parent / "gold.csv")}
    ids = random.Random(PLAN["seed"]).sample([n for n in range(100000, 999999) if n not in pilot], 56000)
    rows, changed, hashes = [], [], set()
    with ZipFile(ARCHIVE) as archive:
        for n in range(56):
            obs, gold, truth = batch(n, archive)
            assert [int(r["number"]) for r in truth] == ids[n*1000:(n+1)*1000]
            assert (({r["font"] for r in truth} == set(PLAN["extra_fonts"]))
                    == (48 <= n < 52 or n == 55))
            hashes.update(r["sha256"] for r in truth)
            counts, res = collect(obs, gold, n)
            rows.extend(counts)
            if n < 48:
                for base in ("dual", "balance", "promote", "demote"):
                    before = {i for i, _ in res[base]}
                    after = {i for i, _ in res["adaptive"]}
                    for label, pages, method in [("rescued", before-after, base),
                                                 ("lost", after-before, "adaptive")]:
                        for page in sorted(pages):
                            fields = ",".join(f for f in F if (page, f) in res[method])
                            changed.append(dict(batch=f"b{n:02}", base=base, change=label,
                                                page=page, fields=fields))
    assert len(hashes) == 56000
    compare_archived(rows)
    totals = [dict(group=g, mode=m, budget=b, **summarize(rows, part, m, b))
              for g, part in GROUPS.items() for m in MODES for b in PLAN["checks"]]
    for base in ("dual", "balance", "promote", "demote"):
        def values(method):
            return [r["bad"] for r in rows if r["mode"] == method and
                    r["budget"] == PLAN["primary"] and r["batch"] < "b48"]
        delta = [i-j for i, j in zip(values(base), values("adaptive"), strict=True)]
        print(base, Counter(delta), "mean, 95% interval", bootstrap(delta))
        print(Counter((s["change"], s["fields"]) for s in changed if s["base"] == base))
    write(ROOT / "by_batch.csv", rows)
    write(ROOT / "results.csv", totals)
    write(ROOT / "transitions.csv", changed)
    obs, gold, truth = batch(None)
    sid = next(r["id"] for r in truth if r["number"] == "544607")
    for mode in ("balance", "adaptive"):
        order = review(obs, mode, 1000, gold.__getitem__)
        print("Pilot 544607", mode, "net and total at", [order.index((sid,f))+1 for f in ("net","total")])


if __name__ == "__main__":
    main()

