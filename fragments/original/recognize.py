"""Распознавание двух вариантов каждой строки без доступа к меткам сумм."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

CONFIG = json.loads(Path("config.json").read_text(encoding="utf-8-sig"))


def boxes(frame):
    # Строки формы известны. Границы числа находим по тёмным пикселям.
    for y in range(0, 150, 50):
        roi = frame[y:y + 50, 180:]
        pts = cv2.findNonZero((roi < 160).astype("uint8"))
        if pts is None:
            raise ValueError(f"Нет текста в строке {y // 50}")
        x, v, w, h = cv2.boundingRect(pts)
        yield 180 + x, y + v, w, h


def variants(frame):
    for x, y, w, h in boxes(frame):
        gray = frame[y - 4:y + h + 4, x - 5:x + w + 5]
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        yield cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        yield cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def recognize():
    reader = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1).text_rec
    with ZipFile("data/images.zip") as archive, open(
        "results/reads.csv", "w", encoding="utf-8", newline=""
    ) as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["image", "net_g", "net_b", "tax_g", "tax_b", "total_g", "total_b"])
        names = archive.namelist()
        for start in range(0, len(names), CONFIG["batch"]):
            batch = names[start:start + CONFIG["batch"]]
            crops = []
            for name in batch:
                image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), 0)
                crops.extend(variants(image))
            result, _ = reader(crops)
            assert len(result) == 6 * len(batch)
            for i, name in enumerate(batch):
                rows.writerow([name, *(s for s, _ in result[i * 6:i * 6 + 6])])
            print(start + len(batch), flush=True)


if __name__ == "__main__":
    recognize()
