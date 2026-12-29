"""Read one known region at a time with the Tesseract 5 C API (Linux)."""
import csv, ctypes as C, hashlib, json, os, platform, time
from pathlib import Path
from multiprocessing import Pool
from zipfile import ZipFile

os.environ["OMP_THREAD_LIMIT"]="1"
cfg={"tess_eng_sha256":"7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"}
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

def main():
    import sys,io
    # Read a ZIP on standard input, write the predictions on standard output.
    with ZipFile(io.BytesIO(sys.stdin.buffer.read())) as z:
        jobs = [(name, z.read(name)) for name in z.namelist()]
    assert len(jobs)==8000
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["id","field","text","confidence"])
    with Pool(6, initializer=setup) as pool:
        for row in pool.imap(read,jobs,chunksize=20):
            writer.writerow(row)


if __name__=="__main__":
    main()
