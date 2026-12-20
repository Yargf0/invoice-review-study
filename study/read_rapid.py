import time, csv, json, hashlib, platform
from pathlib import Path
from zipfile import ZipFile
from importlib.metadata import version
import cv2
import numpy as np
import rapidocr_onnxruntime as rapid

cfg=json.loads(Path("design.json").read_text(encoding="utf-8-sig"))
rec=Path(rapid.__file__).parent/"models/ch_PP-OCRv4_rec_infer.onnx"
assert hashlib.sha256(rec.read_bytes()).hexdigest()==cfg["rapid_rec_sha256"]
reader=rapid.RapidOCR(intra_op_num_threads=4,inter_op_num_threads=1).text_rec
t=time.perf_counter()
with ZipFile("crops.zip") as z, open("rapid.csv","w",encoding="utf-8",newline="") as out:
    names=[n for n in z.namelist() if n.split('/')[1] in cfg["fields"]]
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(["id","field","text","confidence"])
    for start in range(0,len(names),100):
        batch=names[start:start+100]
        images=[cv2.cvtColor(np.frombuffer(z.read(n),np.uint8).reshape((36,167)),cv2.COLOR_GRAY2BGR) for n in batch]
        values,_=reader(images)
        assert len(values)==len(batch)
        for n,(s,p) in zip(batch,values):
            writer.writerow([*n.split('/'),s,float(p)])
        if start%500==0:print(start+len(batch),flush=True)
elapsed=time.perf_counter()-t
Path("rapid_meta.json").write_text(json.dumps(dict(seconds=elapsed,crops=len(names),threads=4,system=platform.system(),python=platform.python_version(),versions={k:version(k) for k in ["numpy","Pillow","opencv-python","onnxruntime","rapidocr-onnxruntime"]}),indent=2))
