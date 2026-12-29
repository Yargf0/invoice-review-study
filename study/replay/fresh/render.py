"""Generate decimal-mark pairs from the public generator. Run in a new directory."""
from pathlib import Path
import csv
import hashlib
import json
import os
import random
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import io
from render_pair import generate

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8-sig"))


def numbers():
    with (STUDY / "gold.csv").open(encoding="utf-8-sig") as src:
        old = {int(r["number"]) for r in csv.DictReader(src)}
    prior = json.loads((HERE.parent / "plan.json").read_text(encoding="utf-8-sig"))
    old.update(random.Random(prior["seed"]).sample([x for x in range(100000, 999999) if x not in old], 56000))
    old.update(random.Random(470201).sample([x for x in range(100000, 999999) if x not in old], 2000))
    assert len(old) == 59000
    return random.Random(P["seed"]).sample([x for x in range(100000, 999999) if x not in old], P["originals"])


def render(arg):
    directory, n, ids, fmt = arg
    folder = directory/f"{fmt}{n:02}"
    folder.mkdir(exist_ok=True, parents=True)
    os.chdir(folder)
    if (folder / "ready").exists():
        return folder.name
    generate(ids, P["seed"]+1+n, "." if fmt == "dot" else ",")
    with ZipFile("pages.zip") as src, ZipFile("crops.zip","w",ZIP_DEFLATED) as out, open("regions.csv") as f:
        last = None
        for r in csv.DictReader(f):
            if last != r["id"]:
                last = r["id"]
                page = Image.open(io.BytesIO(src.read(last + ".jpg"))).convert("L")
            x, y = int(r["left"]), int(r["top"])
            crop = page.crop((x, y, x+167, y+36)).tobytes()
            out.writestr(last+"/"+r["field"], crop)
    Path("ready").write_text(hashlib.sha256(Path("crops.zip").read_bytes()).hexdigest())
    return folder.name


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    ids = numbers()
    work = [(root,n,ids[1000*n:1000*(n+1)],fmt)
            for n in range(P["batches"]) for fmt in P["versions"]]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as executor:
        for name in executor.map(render, work):
            print(name, round(time.monotonic()-start,1), flush=True)

