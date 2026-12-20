"""Два примера из той же выборки, что и в таблицах."""
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from recognize import boxes


with ZipFile("data/images.zip") as archive:
    for source in ("106-100.png", "106-33.png", "199-33.png"):
        gray = cv2.imdecode(np.frombuffer(archive.read(source), np.uint8), 0)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if source.endswith("-33.png"):
            for x, y, w, h in boxes(gray):
                cv2.rectangle(frame, (x - 5, y - 4), (x + w + 4, y + h + 3), (150, 65, 0), 1)
        Path("figures", source).write_bytes(cv2.imencode(".png", frame)[1].tobytes())
