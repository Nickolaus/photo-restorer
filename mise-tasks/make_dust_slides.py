# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "numpy>=2.3",
#   "opencv-python-headless>=4.12",
#   "scikit-image>=0.25",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-22T00:00:00Z"
# ///
"""Create synthetic scans of old slides with dust, hairs and scratches, and exact masks of them.

Sources: sample images shipped with scikit-image (astronaut: NASA, rocket: SpaceX, both public
domain; coffee: Rachel Michetti, cat: Stefan van der Walt, both CC0). Each is enlarged, faded with a color cast, and gets film grain, dark dust specks,
hairs and a few bright scratches. The same seed always gives the same slides.

Writes OUT/input/<name> and OUT/masks/<name>.png.

usage: mise run dust-testdata
       (uv run --script mise-tasks/make_dust_slides.py OUT [--long-edge 3000] [--seed 1])
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage import data

CASTS = {  # per-channel (black, white) after fading: emulate cyan-dye fading -> red/magenta cast
    "magenta": ((0.10, 0.98), (0.06, 0.78), (0.09, 0.86)),
    "red": ((0.12, 1.00), (0.05, 0.80), (0.04, 0.72)),
    "cyan": ((0.03, 0.80), (0.07, 0.92), (0.08, 0.95)),
    "none": ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
}


def degrade(img: np.ndarray, cast: str, rng: np.random.Generator, long_edge: int):
    h, w = img.shape[:2]
    s = long_edge / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 0.6 * s / 4)
    x = np.clip(img.astype(np.float32) / 255.0, 0, 1)
    for c, (lo, hi) in enumerate(CASTS[cast]):
        x[..., c] = lo + x[..., c] * (hi - lo)
    # film grain: luma + some chroma noise, slightly correlated
    H, W = x.shape[:2]
    g = rng.normal(0, 0.018, (H, W, 1)).astype(np.float32) + rng.normal(0, 0.008, (H, W, 3)).astype(np.float32)
    x = np.clip(x + cv2.GaussianBlur(g, (0, 0), 0.7).reshape(H, W, 3), 0, 1)

    gt = np.zeros((H, W), np.uint8)
    defects = np.zeros((H, W), np.float32)  # >0 darken, <0 brighten
    scale = long_edge / 6000
    for _ in range(int(rng.integers(60, 120))):  # dust specks
        cy, cx = int(rng.integers(0, H)), int(rng.integers(0, W))
        r = max(1.5, rng.uniform(2, 14) * scale * 2)
        ax = (int(r), int(r * rng.uniform(0.5, 1.0)))
        tmp = np.zeros((H, W), np.uint8)
        cv2.ellipse(tmp, (cx, cy), ax, float(rng.uniform(0, 180)), 0, 360, 255, -1)
        defects[tmp > 0] = rng.uniform(0.35, 0.8)
        gt |= tmp
    for _ in range(int(rng.integers(3, 8))):  # hairs
        pts = [(int(rng.integers(0, W)), int(rng.integers(0, H)))]
        ang = rng.uniform(0, 2 * np.pi)
        for _k in range(6):
            ang += rng.normal(0, 0.4)
            step = rng.uniform(20, 60) * scale * 2
            pts.append((int(pts[-1][0] + np.cos(ang) * step), int(pts[-1][1] + np.sin(ang) * step)))
        tmp = np.zeros((H, W), np.uint8)
        cv2.polylines(tmp, [np.array(pts, np.int32)], False, 255, max(1, int(round(3 * scale * 2))), cv2.LINE_AA)
        defects[tmp > 40] = rng.uniform(0.4, 0.7)
        gt |= (tmp > 40).astype(np.uint8) * 255
    for _ in range(int(rng.integers(1, 3))):  # bright emulsion scratches
        p0 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        p1 = (int(p0[0] + rng.uniform(-200, 200) * scale * 2), int(p0[1] + rng.uniform(-200, 200) * scale * 2))
        tmp = np.zeros((H, W), np.uint8)
        cv2.line(tmp, p0, p1, 255, max(1, int(round(2 * scale * 2))), cv2.LINE_AA)
        defects[tmp > 40] = -0.45
        gt |= (tmp > 40).astype(np.uint8) * 255
    soft = cv2.GaussianBlur(defects, (0, 0), 0.8)
    dark = np.clip(soft, 0, 1)[..., None]
    bright = np.clip(-soft, 0, 1)[..., None]
    x = x * (1 - dark) + 0.05 * dark
    x = x + (0.95 - x) * bright
    return np.clip(x, 0, 1), gt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--long-edge", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for d in ("input", "masks"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    slides = [
        ("astronaut.tif", data.astronaut(), "magenta"),
        ("coffee.jpg", data.coffee(), "red"),
        ("cat.jpg", data.chelsea(), "cyan"),
        ("rocket.tif", data.rocket(), "none"),
    ]
    for name, src, cast in slides:
        x, gt = degrade(src, cast, rng, a.long_edge)
        bgr = cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
        if name.endswith(".tif"):
            img = cv2.imencode(".tif", (bgr * 65535 + 0.5).astype(np.uint16))[1]
        else:
            img = cv2.imencode(".jpg", (bgr * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])[1]
        # not cv2.imwrite: on Windows it cannot open every path
        (a.out / "input" / name).write_bytes(img)
        (a.out / "masks" / f"{name}.png").write_bytes(cv2.imencode(".png", gt)[1])
        print(f"{name}  {cast}, {x.shape[1]}x{x.shape[0]}")


if __name__ == "__main__":
    main()
