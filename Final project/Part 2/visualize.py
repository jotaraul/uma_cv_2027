"""Draws the ground truth of a Part 2 sequence over its frames.

    python visualize.py --sequence fruits_part2/train/seq_01 --out vis/
    python visualize.py --sequence fruits_part2/train/seq_01 --out vis/ --centers --step 10

Every fruit keeps its own color in all the frames (it depends on its fruit_id), so
you can follow it along the sequence. Fragments of fewer than 20 visible pixels
(iscrowd = 1) are drawn in white. With --centers, the 3D center of every fruit
(fruits.json) is projected on the frame with the camera of cameras.json: a filled dot
if the fruit is visible in the frame, a cross if it is hidden there.
"""

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils


def progress(action, k, n, item=""):
    """Shows `action k/n: item` on a single line that is updated in place."""
    print(f"\r{action} {k}/{n}" + (f": {item}" if item else "").ljust(40), end="\n" if k == n else "", flush=True)


def color(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0)
    return np.array([r, g, b]) * 255


def project(K, camera_to_world, points):
    """Projects world points (N, 3). Returns their pixels (N, 2) and depths (N,); depth <= 0: behind the camera."""
    T = np.asarray(camera_to_world, float)
    p_cam = (np.asarray(points, float) - T[:3, 3]) @ T[:3, :3]        # R^T (p - t), one point per row
    p = p_cam @ np.asarray(K, float).T
    depth = p_cam[:, 2]
    return p[:, :2] / np.where(depth == 0, 1e-9, depth)[:, None], depth


def mark(draw, u, v, visible, r=6):
    """A dot (visible fruit) or a cross (hidden fruit) at pixel (u, v)."""
    if visible:
        draw.ellipse((u - r / 2, v - r / 2, u + r / 2, v + r / 2), fill=(255, 255, 255), outline=(0, 0, 0))
    else:
        for w, c in ((4, (0, 0, 0)), (2, (255, 255, 255))):
            draw.line((u - r, v - r, u + r, v + r), fill=c, width=w)
            draw.line((u - r, v + r, u + r, v - r), fill=c, width=w)


def draw_masks(rgb, annotations):
    out = rgb.astype(np.float32) * 0.75
    for a in annotations:
        # Work only inside the bounding box of the mask (with a 1-pixel margin): much faster.
        x, y, w, h = (int(v) for v in a["bbox"])
        x0, y0 = max(x - 1, 0), max(y - 1, 0)
        x1, y1 = min(x + w + 1, out.shape[1]), min(y + h + 1, out.shape[0])
        m = mask_utils.decode(a["segmentation"])[y0:y1, x0:x1].astype(bool)
        crop = out[y0:y1, x0:x1]
        c = np.array([255.0, 255, 255]) if a["iscrowd"] else color(a["fruit_id"])
        crop[m] = 0.4 * crop[m] + 0.6 * c
        inner = np.zeros_like(m)
        inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        crop[m & ~inner] = c
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sequence", type=Path, required=True, help="folder of a sequence, e.g. fruits_part2/train/seq_01")
    p.add_argument("--frames", type=int, nargs="+", help="draw only these frames")
    p.add_argument("--step", type=int, default=1, help="draw one of every STEP frames")
    p.add_argument("--centers", action="store_true", help="project the 3D centers of the fruits")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    args = p.parse_args()

    cams = json.loads((args.sequence / "cameras.json").read_text())
    by_image = {}
    for a in json.loads((args.sequence / "annotations.json").read_text())["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    fruits = json.loads((args.sequence / "fruits.json").read_text())["fruits"]
    frames = [f for f in cams["frames"] if args.frames is None or f["frame"] in args.frames][::args.step]
    args.out.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(frames, 1):
        progress("Drawing frame", k, len(frames), f["file_name"])
        anns = by_image.get(f["frame"] + 1, [])                       # image_id = frame + 1
        rgb = np.asarray(Image.open(args.sequence / "images" / f["file_name"]).convert("RGB"))
        img = draw_masks(rgb, anns)
        if args.centers:
            d = ImageDraw.Draw(img)
            seen = {a["fruit_id"] for a in anns if not a["iscrowd"]}
            uv, depth = project(cams["K"], f["camera_to_world"], [x["center"] for x in fruits])
            for x, (u, v), z in zip(fruits, uv, depth):
                if z > 0:
                    mark(d, u, v, x["fruit_id"] in seen)
        img.save(args.out / f["file_name"], quality=90)
    print(f"{len(frames)} frames drawn in {args.out}")


if __name__ == "__main__":
    main()
