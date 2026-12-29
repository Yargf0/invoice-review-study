"""Recreate one batch from the published generator. Requires Pillow and the original fonts."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from fresh import render_pair
from replay import ARCHIVE, PLAN, ROOT, read


def make(index, directory):
    old = {int(r["number"]) for r in read(ROOT.parent/"gold.csv")}
    pool = [n for n in range(100000,999999) if n not in old]
    ids = random.Random(PLAN["seed"]).sample(pool,56000)[index*1000:(index+1)*1000]
    directory.mkdir(parents=True,exist_ok=False)
    os.chdir(directory)
    custom_fonts = 48 <= index < 52 or index == 55
    render_pair.C["fonts"] = (PLAN["extra_fonts"] if custom_fonts else
                              json.loads((ROOT.parent/"design.json").read_text(encoding="utf-8-sig"))["fonts"])
    render_pair.generate(ids, PLAN["seed"]+1+index, ".")
    with ZipFile(ARCHIVE) as ar:
        expected = list(csv.DictReader(io.StringIO(ar.read(f"b{index:02}/gold.csv").decode("utf-8-sig"))))
    actual = read(Path("gold.csv"))
    assert len(actual) == len(expected) == 1000
    assert all(list(a.values())[:-1] == list(b.values())[:-1] for a,b in zip(actual,expected))
    exact = sum(a["sha256"] == b["sha256"] for a,b in zip(actual,expected))
    print("All labels match. Byte-identical images:",exact,"/ 1000")
    rng = random.Random(31000+index)
    with ZipFile("pages.zip") as src, ZipFile("crops.zip","w",ZIP_DEFLATED) as out:
        previous = None
        for r in read(Path("regions.csv")):
            if previous != r["id"]:
                previous = r["id"]
                page = Image.open(io.BytesIO(src.read(previous+".jpg"))).convert("L")
            x, y = int(r["left"]), int(r["top"])
            if index >= 52:
                x += rng.randint(-9,9)
                y += rng.randint(-12,12)
            out.writestr(previous+"/"+r["field"], page.crop((x,y,x+167,y+36)).tobytes())
    Path("ready").write_text(hashlib.sha256(Path("crops.zip").read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index",type=int,choices=range(56))
    parser.add_argument("output",type=Path,help="A new folder to create")
    args=parser.parse_args()
    make(args.index,args.output.resolve())

