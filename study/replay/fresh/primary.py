"""Use the same installed PP-OCRv4 recognizer as in the pilot. Only the CPU is used."""
import time, csv, json, hashlib, sys, os
from pathlib import Path
from zipfile import ZipFile
from importlib.metadata import version
import cv2
import numpy as np
import rapidocr_onnxruntime as rapid

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8-sig"))
cfg = json.loads((HERE.parents[1]/"design.json").read_text(encoding="utf-8-sig"))
weights = Path(rapid.__file__).parent / "models/ch_PP-OCRv4_rec_infer.onnx"
assert hashlib.sha256(weights.read_bytes()).hexdigest() == cfg["rapid_rec_sha256"]


def run(folder, reader):
    if (folder/"rapid.csv").exists():
        return
    assert (folder/"ready").read_text() == hashlib.sha256((folder/"crops.zip").read_bytes()).hexdigest()
    with ZipFile(folder/"crops.zip") as z, (folder/"primary.partial").open("w",encoding="utf-8",newline="") as out:
        names = [n for n in z.namelist() if n.split('/')[1] in cfg["fields"]]
        assert len(set(names)) == len(names) == 5000
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(["id","field","text","confidence","height"])
        for start in range(0,len(names),100):
            batch = names[start:start+100]
            gray = [np.frombuffer(z.read(n),np.uint8).reshape((36,167)) for n in batch]
            images = [cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) for a in gray]
            values,_ = reader(images)
            for n,(s,p),a in zip(batch,values,gray,strict=True):
                writer.writerow([*n.split('/'),s,float(p),int(np.sum(a.min(axis=1)<165))])
    (folder/"primary.partial").rename(folder/"rapid.csv")


if __name__ == "__main__":
    base = Path(sys.argv[1]).resolve()
    cv2.setNumThreads(1)
    reader = rapid.RapidOCR(intra_op_num_threads=3,inter_op_num_threads=1).text_rec
    print({k:version(k) for k in ["numpy","Pillow","opencv-python","onnxruntime","rapidocr-onnxruntime"]},flush=True)
    for n in range(P["batches"]):
        for fmt in sys.argv[2:] or P["versions"]:
            d = base/f"{fmt}{n:02}"
            if not (d/"ready").is_file():
                raise RuntimeError(f"Run render.py first ({d.name})")
            start = time.monotonic()
            run(d,reader)
            print(d.name,"seconds",round(time.monotonic()-start,2),flush=True)

