"""Синтетические фрагменты счетов. Все значения хранятся в копейках."""
import csv
import json
import os
from pathlib import Path
import random
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CONFIG = json.loads(Path("config.json").read_text(encoding="utf-8-sig"))
FONTS = Path(os.environ.get("FONT_DIR", "C:/Windows/Fonts"))


def money(n):
    return f"{n // 100},{n % 100:02}"


def render(amounts, font, shift):
    image = Image.new("L", (416, 150), 255)
    pen = ImageDraw.Draw(image)
    for i, (name, value) in enumerate(zip(("Без НДС", "НДС", "К оплате"), amounts)):
        y = 50 * i + 34
        pen.text((10, y), name, font=font, fill=0, anchor="ls")
        pen.text((404 - shift, y), money(value), font=font, fill=0, anchor="rs")
    return np.asarray(image)


def generate():
    rng = random.Random(CONFIG["seed"])
    fonts = [ImageFont.truetype(str(FONTS / f), 24) for f in CONFIG["fonts"]]
    with ZipFile("data/images.zip", "w") as archive, open(
        "data/labels.csv", "w", newline="", encoding="utf-8"
    ) as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["image", "document", "scale", "font", "net", "tax", "total"])
        for i in range(CONFIG["documents"]):
            net = rng.randint(10000, 9999999)
            tax = (net * rng.choice(CONFIG["tax_percent"]) + 50) // 100
            values = (net, tax, net + tax)
            j = i % len(fonts)
            original = render(values, fonts[j], rng.randrange(13))
            for scale in CONFIG["scales"]:
                small = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                frame = cv2.resize(small, (416, 150), interpolation=cv2.INTER_CUBIC)
                name = f"{i:03d}-{round(100 * scale)}.png"
                rows.writerow([name, i, scale, CONFIG["fonts"][j], *values])
                archive.writestr(ZipInfo(name), cv2.imencode(".png", frame)[1].tobytes())


if __name__ == "__main__":
    generate()
