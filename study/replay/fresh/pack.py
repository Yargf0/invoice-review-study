"""Pack numeric observations only, after validating identity within each image pair."""
import csv
import hashlib
import io
import math
from pathlib import Path
import random
import re
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import parse, read, PLAN


def serialize(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        val = "".join(r["text"].split())
        r["text"] = val if parse(r["field"], val) is not None else ""
        assert re.fullmatch(r"[0-9.,]*", r["text"])
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


def numbers():
    def ids(excluded, seed, size):
        return random.Random(seed).sample([x for x in range(100000, 999999) if x not in excluded], size)

    old = {int(r["number"]) for r in read(HERE.parents[1] / "gold.csv")}
    old.update(ids(old, PLAN["seed"], 56000))
    old.update(ids(old, 470201, 2000))
    assert len(old) == 59000
    return ids(old, 2912202603, 12000)


def pack(root):
    serials = numbers()
    seen = set()
    paths = []
    for n in range(12):
        paired = None
        for fmt in ("dot", "comma"):
            p = root / f"{fmt}{n:02}"
            gold = read(p/"gold.csv")
            assert len(gold) == 1000
            assert [int(r["number"]) for r in gold] == serials[n*1000:n*1000+1000]
            info = [list(r.values())[:-1] for r in gold]
            if paired is not None:
                assert info == paired
            paired = info
            paths.append((p.name+"/gold.csv", (p/"gold.csv").read_bytes()))
            with ZipFile(p/"pages.zip") as pages:
                for r in gold:
                    digest = hashlib.sha256(pages.read(r["id"]+".jpg")).hexdigest()
                    assert digest == r["sha256"]
                    seen.add(digest)
            for name, count in (("rapid", 5000), ("tesseract", 8000)):
                rows = read(p/(name+".csv"))
                assert len(rows) == count == len({(r["id"], r["field"]) for r in rows})
                assert all(len(r["text"]) < 60 and math.isfinite(float(r["confidence"])) for r in rows)
                paths.append((p.name+"/"+name+".csv", serialize(rows)))
    assert len(seen) == 24000
    with ZipFile(HERE/"pairs.zip", "w") as archive:
        for name, data in paths:
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=7)
    print("Validated 12,000 pairs and 24,000 unique image hashes.")


if __name__ == "__main__":
    pack(Path(sys.argv[1]))

