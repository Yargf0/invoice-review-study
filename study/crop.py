from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from PIL import Image
import io, csv

with ZipFile("pages.zip") as pages, ZipFile("crops.zip","w") as out, open("regions.csv") as f:
    prev = None
    for row in csv.DictReader(f):
        sid = row['id']
        if sid != prev:
            im = Image.open(io.BytesIO(pages.read(sid+".jpg"))).convert("L")
            prev = sid
        xy = tuple(int(row[k]) for k in ("left","top","right","bottom"))
        crop = im.crop(xy)
        assert crop.size == (167,36)
        out.writestr(ZipInfo(sid+"/"+row["field"]), crop.tobytes(), compress_type=ZIP_DEFLATED)
