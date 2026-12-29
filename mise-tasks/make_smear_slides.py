# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "numpy>=2.3",
#   "pillow>=12.0",
#   "scipy>=1.16",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-22T00:00:00Z"
# ///
"""Create slide scans with realistic scan-border smear and exact smear masks, for tuning the border step.

The scan service deskews each slide by a small angle and fills the pixels the rotation leaves empty by
repeating the picture's edge, then crops. Measured on real 13644 px scans: a leftover smear of
20..180 px that is a flat copy or a slow ramp (tilted along the edge, repeat rate 0.5..0.9), often
behind an outer strip of 14..20 px (dark noise or constant black). This script reproduces that:
rotation by 0.03..1.4 degrees (cubic spline, edge-replicate fill), per-edge crop insets chosen so the
leftover smear reaches a target depth (0 = clean edge), an optional outer strip, JPEG q100 4:2:0.

Sources: 10 public-domain Kodachrome slides (Farm Security Administration / Office of War
Information collection, Library of Congress, via Wikimedia Commons), pinned by sha256 and
downloaded once (~1 GB) into the sources folder. Their own mount frames and film rebates are cut
first, so a correct trim of them is not scored as an error.

Writes OUT/input/<name>.jpg, OUT/masks/<name>_<side>.png (the exact smear that came from each
picture side) and OUT/truth.jsonl. With --control the copies have the same angles, but are
cropped to where the smear ends and get no strip: trims there are picture-content false positives
(`eval-border` scores them apart).

usage: mise run smear-testdata
       (uv run --script mise-tasks/make_smear_slides.py OUT_DIR [--sources DIR] [--sizes 3400,5800] [--reps 3] [--control])
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
EDGES = ("top", "bottom", "left", "right")
REF_LONG_EDGE = 13644  # the measured scans; depths and widths scale with the copy's long edge
# Interpolation of the deskew (the service's kernel is unknown): 3 = cubic spline. Bilinear
# averages neighbours in stripes and lifts the repeat rate of smooth downsized copies to band level.
ORDER = 3
WORKERS = 4  # sources at a time

# id -> (Commons file title, sha256)
SOURCES = {
    "LCCN2017877376": ("Burning the autumn leaves in Norwich, Connecticut LCCN2017877376.tif",
                       "20be2a1cc22b0c848a2aa41f396f51ac11dcc8d0976690efbae3783a8cf90795"),
    "LCCN2017877381": ("A square with old houses in an old fishing village, Stonington, Conn. LCCN2017877381.tif",
                       "ea042e49bcd39dee4a64b191f865328479a883b6e11cadacba0a9a522c07b1cf"),
    "LCCN2017877385": ("At the Vermont state fair, Rutland LCCN2017877385.tif",
                       "21a2985e57e30e8b8b97762886a5ca8305d8841b38ba87b858f2b343aa8a01e9"),
    "LCCN2017877423": ("A mountain farm along the Skyline Drive in Virginia LCCN2017877423.tif",
                       "8ba63de92137a3ea38944d8a69dd77d8dbf2de148a574e5a569a3bb305c3b9fc"),
    "LCCN2017877427": ("A view of the mountains along the Skyline Drive in Virginia LCCN2017877427.tif",
                       "88c73eef07ef51303dfdba0c798028289e5d8a6b11c1043fba30f2f206f281c0"),
    "LCCN2017877891": ("Along the waterfront, Christiansted, Saint Croix, Virgin Islands LCCN2017877891.tif",
                       "8706b057f9a7dac127124692131c75ef6d8dc9e674812a975291cecd9d19b771"),
    "LCCN2017878024": ("A train pulling out of the freight house at C & NW RR's Proviso(?) yard, Chicago, Ill. LCCN2017878024.tif",
                       "f4cee1457df27a8d734e157cc838ee16d41c7c6a8a249c8c4acfa28abb990463"),
    "LCCN2017878088": ("Activity in the Santa Fe R.R. yard, Los Angeles, Calif. Due to blackout regulations, flood lights, "
                       "switch lights, locomotive headlights and lights on the bridge in background have been LCCN2017878088.tif",
                       "c475b554cef1af125d4ceccbd6d5171fa81ac537c07106b42964dea85d77c989"),
    "LCCN2017878108": ("Amarillo, Texas, general view, Santa Fe R.R. trip LCCN2017878108.tif",
                       "081e63fe4f049e0b8af136bfea2696526b64ee9eb16fe9ea5ae5ff66e1a1c0b6"),
    "LCCN2017878363": ("C. & N.W. R.R., women wipers at the roundhouse cleaning one of the giant \"H' class locomotives, "
                       "Clinton, Iowa LCCN2017878363.tif",
                       "37987b8cd57d56291a39a0c409b41f7212c33621a53bef5050cb8d8b662cc8a4"),
}
# Dark-green film rebates the frame test misses (checked on control copies): extra crop per side.
EXTRA_CROP = {"LCCN2017878024": dict(top=0.03, bottom=0.03), "LCCN2017878363": dict(left=0.02)}
USER_AGENT = {"User-Agent": "photo-restorer-testdata/1.0"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def fetch_sources(folder: Path) -> list[Path]:
    """Download missing sources from Wikimedia Commons, one at a time with pauses, and verify sha256."""
    folder.mkdir(parents=True, exist_ok=True)
    paths, missing = [], []
    for id_, (_, digest) in SOURCES.items():
        p = folder / f"{id_}.tif"
        paths.append(p)
        if not (p.exists() and sha256(p) == digest):
            missing.append(id_)
    if not missing:
        return paths
    titles = "|".join("File:" + SOURCES[i][0] for i in missing)
    q = urllib.parse.urlencode({"action": "query", "titles": titles, "prop": "imageinfo", "iiprop": "url", "format": "json"})
    with urllib.request.urlopen(urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers=USER_AGENT), timeout=60) as r:
        d = json.load(r)
    norm = {n["from"]: n["to"] for n in d["query"].get("normalized", [])}
    urls = {p["title"]: p["imageinfo"][0]["url"] for p in d["query"]["pages"].values() if "imageinfo" in p}
    gone = [i for i in missing if norm.get("File:" + SOURCES[i][0], "File:" + SOURCES[i][0]) not in urls]
    if gone:
        raise SystemExit(f"no longer on Wikimedia Commons under this name: {', '.join(gone)}")
    for k, id_ in enumerate(missing):
        title, digest = SOURCES[id_]
        url = urls[norm.get("File:" + title, "File:" + title)]
        if k:
            time.sleep(60)  # large originals: stay well below the upload server's rate limit
        part = folder / f"{id_}.tif.part"
        print(f"download {id_}", flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=300) as r, part.open("wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        if sha256(part) != digest:
            raise SystemExit(f"{id_}: sha256 mismatch, kept as {part}")
        part.replace(folder / f"{id_}.tif")
    return paths


def view(a: np.ndarray, e: str) -> np.ndarray:
    """Array seen from edge e: outer line first."""
    return {"top": a, "bottom": a[::-1], "left": a.swapaxes(0, 1), "right": a.swapaxes(0, 1)[::-1]}[e]


def depth_profile(m: np.ndarray, e: str) -> np.ndarray:
    """Smear depth per position along edge e: the leading True run of the mask."""
    v = view(m, e)
    return np.where(v.all(axis=0), v.shape[0], np.argmin(v, axis=0))


def crop(a: np.ndarray, ins: dict[str, int]) -> np.ndarray:
    h, w = a.shape[:2]
    return a[ins["top"]:h - ins["bottom"], ins["left"]:w - ins["right"]]


def frame_crop(im: Image.Image, extra: dict[str, float] | None) -> Image.Image:
    """Cut the source slide's own mount frame or film rebate (any colour, inner edge often tilted or
    rounded, sprocket holes, bright backlight outside the film). A line is frame-like when >= 2 % of
    it is near black (luma < 60) or within RGB distance 30 of the frame colour (median of the first
    1 % of lines); the frame is the frame-like run that starts within the first 2 % of lines.
    Then 1 % more, clamped to 3..12 % per side."""
    a = np.asarray(im.reduce(4)).astype(np.float32)
    h, w = a.shape[:2]

    def run(v: np.ndarray) -> int:  # v: (depth, along, 3), outer line first; depth is a fifth of the side
        n = v.shape[0]
        col = np.median(v[:max(1, n // 100 + 1)].reshape(-1, 3), axis=0)
        y = v @ np.array([0.299, 0.587, 0.114], np.float32)
        frame = np.maximum((y < 60).mean(axis=1), (np.linalg.norm(v - col, axis=2) < 30).mean(axis=1)) >= 0.02
        start = np.nonzero(frame[:max(2, n // 10)])[0]
        if not len(start):
            return 0
        end = np.nonzero(~frame[start[0]:])[0]
        return start[0] + (end[0] if len(end) else n - start[0])

    share = [run(view(a, e)[: (h if e in ("top", "bottom") else w) // 5]) / (h if e in ("top", "bottom") else w) for e in EDGES]
    t, b, l, r = [min(max(x + 0.01, 0.03), 0.12) + (extra or {}).get(e, 0) for x, e in zip(share, EDGES)]
    W, H = im.size
    return im.crop((int(l * W), int(t * H), int((1 - r) * W), int((1 - b) * H)))


def rotate(a: np.ndarray, theta: float, pad: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Rotate about the picture centre into a canvas padded by pad on each side (so a crop can reach
    beyond the picture, like an offset scan frame), edge-replicate fill. Also returns per picture
    side the mask of pixels whose source sample fell outside the picture on that side: the smear."""
    H, W = a.shape[:2]
    c, s = math.cos(theta), math.sin(theta)
    M = np.array([[c, -s], [s, c]])  # output (y, x) -> source (y, x)
    src_c = np.array([(H - 1) / 2, (W - 1) / 2])
    off = src_c - M @ (src_c + pad)
    shape = (H + 2 * pad, W + 2 * pad)
    out = np.empty(shape + (3,), np.float32)
    for k in range(3):
        ndimage.affine_transform(a[..., k], M, offset=off, output_shape=shape, order=ORDER, mode="nearest",
                                 output=out[..., k], prefilter=ORDER > 1)
    Y, X = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    ys = M[0, 0] * Y + M[0, 1] * X + off[0]
    xs = M[1, 0] * Y + M[1, 1] * X + off[1]
    return out, {"top": ys < -0.5, "bottom": ys > H - 0.5, "left": xs < -0.5, "right": xs > W - 0.5}


def make(im: Image.Image, size: int, seed: int, control: bool):
    rng = np.random.default_rng(seed)
    w, h = im.size
    f = size / max(w, h)
    a = np.asarray(im.resize((round(w * f), round(h * f)), Image.BOX)).astype(np.float32)
    s = size / REF_LONG_EDGE
    # log-uniform |angle| 0.03..1.4 degrees: small angles give near-constant full-edge bands
    deg = math.exp(rng.uniform(math.log(0.03), math.log(1.4))) * rng.choice([-1, 1])
    pad = math.ceil(200 * s)
    a, side = rotate(a, math.radians(deg), pad)
    # target leftover depth per edge (0 = clean)
    target = {e: 0 if rng.random() < 0.35 else int(round(rng.uniform(20, 180) * s)) for e in EDGES}
    if control:
        target = dict.fromkeys(EDGES, 0)
    ins = dict.fromkeys(EDGES, pad)
    for _ in range(3):  # the insets couple through the span the other edges keep: settle in a few rounds
        for e in EDGES:
            ins[e] = max(0, ins[e] + int(depth_profile(crop(side[e], ins), e).max()) - target[e])
    a = crop(a, ins)
    side = {e: crop(m, ins) for e, m in side.items()}
    truth = {}
    for e in EDGES:
        prof = depth_profile(side[e], e)
        strip = 0
        if rng.random() < 0.4 and not control:  # outer strip (mount or film rebate) over the outermost lines
            strip = max(1, int(round(rng.uniform(14, 20) * s)))
            v = view(a, e)
            if rng.random() < 0.25:
                v[:strip] = 7.0
            else:
                lvl, sd = rng.uniform(10, 35), rng.uniform(1.5, 3.0)
                v[:strip] = rng.normal(lvl, sd, v[:strip].shape[:2])[..., None] + rng.normal(0, 1.0, v[:strip].shape)
        depth = int(prof.max())
        kind = "clean" if depth == 0 else ("band" if (prof > 0).mean() > 0.9 else "wedge")
        truth[e] = dict(kind=kind, depth=depth, strip=strip)
    return np.clip(np.round(a), 0, 255).astype(np.uint8), side, truth, deg


def make_copies(k: int, path: Path, out: Path, sizes: list[int], reps: int, control: bool) -> list[str]:
    """Write all copies of source number k; returns their lines of truth.jsonl."""
    id_ = path.stem
    with Image.open(path) as src:
        im = frame_crop(src.convert("RGB"), EXTRA_CROP.get(id_))
    lines = []
    for size in sizes:
        if max(im.size) < size:  # no upscaling: it would smooth away the texture the step relies on
            continue
        for rep in range(reps):
            a, side, truth, deg = make(im, size, seed=7000 + 1000 * k + 10 * rep + size, control=control)
            name = f"{id_}_{size}_{rep}"
            Image.fromarray(a).save(out / "input" / f"{name}.jpg", quality=100, subsampling=2)
            for e, m in side.items():
                Image.fromarray(m).save(out / "masks" / f"{name}_{e}.png", optimize=True)
            lines.append(json.dumps(dict(file=f"{name}.jpg", size=size, deg=round(deg, 3), truth=truth)))
            print(name, f"{deg:+.2f} deg", {e: (t["kind"], t["depth"], t["strip"]) for e, t in truth.items()}, flush=True)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--sources", type=Path, default=Path("testdata/smear-sources"))
    ap.add_argument("--sizes", default="3400,5800", help="long edges of the copies")
    ap.add_argument("--reps", type=int, default=3, help="copies per source and size")
    ap.add_argument("--control", action="store_true", help="same angles, cropped to where the smear ends, no strip")
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",")]
    (args.out / "input").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    truth = args.out / "truth.jsonl"
    truth.unlink(missing_ok=True)  # written last: without it the folder is incomplete
    sources = sorted(fetch_sources(args.sources))
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(make_copies, k, p, args.out, sizes, args.reps, args.control) for k, p in enumerate(sources)]
        lines = [line for j in jobs for line in j.result()]
    part = truth.with_suffix(".jsonl.tmp")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    part.replace(truth)


if __name__ == "__main__":
    main()
