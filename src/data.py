"""Download QuickDraw doodles and turn their strokes into 28x28 images.

Run: python -m src.data
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["apple", "bat", "car", "cat", "fish", "flower", "house", "star", "tree", "umbrella"]
PER_CLASS = {"train": 8000, "val": 1000, "test": 1000}

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATASET = ROOT / "data" / "processed" / "doodles.npz"
URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{}.ndjson"

SIZE = 28
SCALE = 4  # draw 4x larger, then shrink, so that lines are smooth
MARGIN = 2


def rasterize(strokes):
    """Turn [[xs, ys], ...] into a 28x28 uint8 image: black background, white lines.

    The training data and the web app both use this function. It moves and scales
    the doodle to fill the image, so the position and size of the input do not matter.
    """
    xs = [x for stroke in strokes for x in stroke[0]]
    ys = [y for stroke in strokes for y in stroke[1]]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    inner = (SIZE - 2 * MARGIN) * SCALE
    scale = inner / max(width, height, 1e-6)
    dx = (SIZE * SCALE - width * scale) / 2 - min(xs) * scale
    dy = (SIZE * SCALE - height * scale) / 2 - min(ys) * scale

    image = Image.new("L", (SIZE * SCALE, SIZE * SCALE))
    draw = ImageDraw.Draw(image)
    for stroke_xs, stroke_ys in strokes:
        # round: tiny float errors must not move a line to the next pixel
        points = [(round(x * scale + dx, 3), round(y * scale + dy, 3)) for x, y in zip(stroke_xs, stroke_ys)]
        if len(points) > 1:
            draw.line(points, fill=255, width=SCALE + 2, joint="curve")
        else:
            x, y = points[0]
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=255)
    return np.array(image.resize((SIZE, SIZE), Image.Resampling.BOX))


def download(name, count):
    """Save the first `count` doodles of one class. Does not download the full file."""
    path = RAW_DIR / f"{name}_{count}.ndjson"
    if path.exists():
        return path
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL.format(name.replace(" ", "%20"))) as response:
        lines = [response.readline() for _ in range(count)]
    path.write_bytes(b"".join(lines))
    return path


def build():
    total = sum(PER_CLASS.values())
    parts = {key: [] for split in PER_CLASS for key in (f"{split}_x", f"{split}_y")}
    parts["test_recognized"] = []
    for label, name in enumerate(CLASSES):
        with open(download(name, total)) as file:
            rows = [json.loads(line) for line in file]
        assert len({row["key_id"] for row in rows}) == total, f"{name}: duplicate doodles"
        images = np.stack([rasterize(row["drawing"]) for row in rows])
        start = 0
        for split, count in PER_CLASS.items():
            parts[f"{split}_x"].append(images[start:start + count])
            parts[f"{split}_y"].append(np.full(count, label))
            start += count
        parts["test_recognized"].append([row["recognized"] for row in rows[-PER_CLASS["test"]:]])
        print(f"{name}: {total} doodles")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATASET, **{key: np.concatenate(value) for key, value in parts.items()})
    print(f"saved {DATASET}")


if __name__ == "__main__":
    build()
