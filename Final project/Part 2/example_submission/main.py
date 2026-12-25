"""Example submission for Part 2: a deliberately naive counter.

    python main.py count --input <input folder> --output <counts file> --device cuda

It shows the format of a submission (command line, input, output), not a
method: it counts the warm-colored regions in one of every ten frames, and
multiplies the median by two, because a frame shows only one side of the tree.
It does not use the camera poses. Expect a poor score.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

# Species by mean hue (degrees) of a region: red apples, orange oranges, yellow lemons, yellow-green pears.
HUE_RANGES = [(2, 0, 14), (1, 14, 38), (4, 38, 52), (3, 52, 70)]     # (category_id, from, to)
MIN_AREA = 40
FRAME_STEP = 10


def detect(image_path):
    """Returns the category_id of every warm-colored region of an image (the example of Part 1, without masks)."""
    hsv = np.asarray(Image.open(image_path).convert("HSV"), np.float32) / 255.0
    hue, sat, val = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
    hue = np.where(hue > 340.0, hue - 360.0, hue)                      # reds near 360 -> near 0
    fruit = (sat > 0.5) & (val > 0.25) & (hue > -20.0) & (hue < 70.0)
    labels, n = ndimage.label(ndimage.binary_opening(fruit, iterations=1))
    if n == 0:
        return []
    ids = np.arange(1, n + 1)
    areas = ndimage.sum_labels(fruit, labels, ids)
    hues = ndimage.mean(np.clip(hue, 0.0, None), labels, ids)
    return [next((c for c, lo, hi in HUE_RANGES if lo <= h < hi), 1) for h, a in zip(hues, areas) if a >= MIN_AREA]


def count(sequence, cameras):
    """Returns {category_id: number of fruits} for a sequence. cameras is not used by this naive method."""
    per_frame, species = [], []
    for frame in cameras["frames"][::FRAME_STEP]:
        found = detect(sequence / "images" / frame["file_name"])
        per_frame.append(len(found))
        species += found
    if not species:
        return {}
    winner = int(np.bincount(species).argmax())                        # all the fruits of a tree have the same species
    return {winner: int(round(2 * np.median(per_frame)))}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="task", required=True)
    c = sub.add_parser("count")                                        # your project also has "detect", from Part 1
    c.add_argument("--input", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--device", default="cuda", choices=["cuda", "cpu"])   # unused: this method runs on the CPU
    args = p.parse_args()

    meta = json.loads((args.input / "sequences.json").read_text())
    results = []
    for s in meta["sequences"]:
        folder = args.input / s["folder"]
        counts = count(folder, json.loads((folder / "cameras.json").read_text()))
        print(f"{s['folder']}: {counts}", flush=True)
        for cat in meta["categories"]:
            results.append({"sequence_id": s["id"], "category_id": cat["id"], "count": counts.get(cat["id"], 0)})
    args.output.write_text(json.dumps(results))
    print(f"Counts written to {args.output}")


if __name__ == "__main__":
    main()
