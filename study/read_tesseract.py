"""Read one known region at a time with the Tesseract 5 C API (Linux)."""
import csv, ctypes as C, hashlib, json, os, platform, time
from pathlib import Path
from multiprocessing import Pool
from zipfile import ZipFile

os.environ["OMP_THREAD_LIMIT"]="1"
cfg=json.loads(Path("design.json").read_text(encoding="utf-8-sig"))
data=Path("/usr/share/tesseract-ocr/5/tessdata")
assert hashlib.sha256((data/"eng.traineddata").read_bytes()).hexdigest()==cfg["tess_eng_sha256"]
lib=C.CDLL("libtesseract.so.5")
P,I,S=C.c_void_p,C.c_int,C.c_char_p
def bind(name,out,*args):
    f=getattr(lib,"Tess"+name)
    f.restype=out
    f.argtypes=args
    return f
create=bind("BaseAPICreate",P)
init=bind("BaseAPIInit3",I,P,S,S)
psm=bind("BaseAPISetPageSegMode",None,P,I)
image=bind("BaseAPISetImage",None,P,S,I,I,I,I)
text=bind("BaseAPIGetUTF8Text",P,P)
delete=bind("DeleteText",None,P)
confidence=bind("BaseAPIMeanTextConf",I,P)
clear=bind("BaseAPIClearAdaptiveClassifier",None,P)
def setup():
    global h
    h=create()
    if init(h,str(data).encode(),b"eng"): raise RuntimeError("missing eng")
    psm(h,7)
def read(pair):
    name,pixels=pair
    assert len(pixels)==167*36
    clear(h)
    image(h,pixels,167,36,1,167)
    s=text(h)
    if not s: raise RuntimeError(name)
    val=C.string_at(s).decode().strip()
    delete(s)
    return [*name.split('/'),val,confidence(h)/100]
if __name__=="__main__":
    with ZipFile("crops.zip") as z:
        jobs=[(n,z.read(n)) for n in z.namelist()]
    with Pool(10,initializer=setup) as pool, open("tesseract.csv","w",encoding="utf-8",newline="") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow(["id","field","text","confidence"])
        t=time.perf_counter()
        for i,row in enumerate(pool.imap(read,jobs,chunksize=20),1):
            writer.writerow(row)
            if i%1000==0:print(i,flush=True)
        elapsed=time.perf_counter()-t
    Path("tesseract_meta.json").write_text(json.dumps(dict(seconds=elapsed,crops=i,workers=10,system=platform.system(),python=platform.python_version(),version=bind("Version",S)().decode()),indent=2))
