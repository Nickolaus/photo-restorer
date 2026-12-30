# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "torch==2.14.*",
#   "spandrel==0.4.*",
#   "spandrel-extra-arches==0.2.*", # CodeFormer: non-commercial licenses
#   "onnx>=1.20",
#   "onnxruntime==1.28.*",
#   "onnxconverter-common>=1.16",
#   "numpy>=2.3",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-22T00:00:00Z"
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Convert the weights `phr models download` has fetched to the ONNX models phr uses.

    mise run models-export [--only scunet drunet yunet codeformer] [--force]

Every model is compared with the original on the same input. Only if both give the same result is it
put into the folder onnx/ of the models folder and its sha256 recorded in onnx/onnx.lock.json, which
phr checks.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

TILE = 1024  # tile size of the denoising models, fixed in the exported files
SIGMA = 15  # noise level (of 255) DRUNet is told, fixed in the exported model
MIN_PSNR = 40.0

# the same as in crates/phr-app/src/models.rs (a test there compares them)
SOURCES = {
    "scunet": ("scunet_color_real_psnr.pth", "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"),
    "drunet": ("drunet_color.pth", "479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4"),
    "yunet": ("face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "codeformer": ("codeformer.pth", "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7"),
}


def sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def models_dir() -> Path:
    """The folder phr uses: the config can name another one than models/."""
    phr = ["cargo", "run", "-q", "--release", "-p", "phr-cli", "--", "models", "dir"]
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(phr, cwd=root, stdout=subprocess.PIPE, encoding="utf-8")
    if done.returncode:
        sys.exit(done.returncode)  # phr has told why
    return Path(done.stdout.rstrip("\r\n"))


def source(models: Path, name: str) -> Path:
    file, expected = SOURCES[name]
    p = models / file
    if not p.is_file() or sha256(p) != expected:
        raise RuntimeError(f"{p} is missing or damaged: run `phr models download {name}`")
    return p


def picture(size: int) -> np.ndarray:
    """A smooth pattern with grain, 1x3xHxW in 0..1."""
    y, x = np.mgrid[0:size, 0:size] / size
    base = np.stack([np.sin(6 * x), np.cos(5 * y), np.sin(4 * (x + y))]) * 0.4 + 0.5
    noise = np.random.default_rng(0).normal(0, 0.03, base.shape)
    return np.clip(base + noise, 0, 1).astype(np.float32)[None]


def run(model: Path, inputs: dict) -> list[np.ndarray]:
    import onnxruntime as ort

    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]).run(None, inputs)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """For values in 0..1. Not a number if one of the pictures holds one."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 200.0 if mse == 0 else round(-10 * float(np.log10(mse)), 2)


def compare(file: Path, expected: np.ndarray, got: np.ndarray) -> dict:
    p = psnr(expected, got)
    if not p >= MIN_PSNR:
        raise RuntimeError(f"{file.name} differs from the original: {p} dB, at least {MIN_PSNR} needed")
    return {"psnr_vs_original": p}


def torch_export(model, args: tuple, dst: Path, input_names: list[str]) -> None:
    import torch

    # The older exporter on purpose: the graph the new one makes of SCUNet's window attention ran 7
    # times slower.
    torch.onnx.export(
        model, args, str(dst), input_names=input_names, output_names=["output"],
        opset_version=17, dynamo=False, do_constant_folding=True,
    )


def export_denoiser(model, name: str, out: Path) -> dict[str, dict]:
    import onnx
    import torch
    from onnxconverter_common import float16

    x = picture(TILE)
    with torch.inference_mode():
        expected = model(torch.from_numpy(x)).numpy()
    fp32 = out / f"{name}_{TILE}_fp32.onnx"
    fp16 = out / f"{name}_{TILE}_fp16.onnx"
    with torch.no_grad():
        torch_export(model, (torch.from_numpy(x),), fp32, ["input"])
    # half precision inside, inputs and outputs stay fp32
    onnx.save(float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(fp16))
    return {f.name: compare(f, expected, run(f, {"input": x})[0]) for f in (fp32, fp16)}


def export_scunet(src: Path, out: Path) -> dict[str, dict]:
    from spandrel import ModelLoader

    model = ModelLoader(device="cpu").load_from_file(str(src)).eval().model.float()
    return export_denoiser(model, "scunet_color_real_psnr", out)


def export_drunet(src: Path, out: Path) -> dict[str, dict]:
    import torch
    from spandrel import ModelLoader

    class Drunet(torch.nn.Module):
        """With a fixed noise level; the network takes it as a fourth channel."""

        def __init__(self, net):
            super().__init__()
            self.net = net
            self.register_buffer("level", torch.full((1, 1, TILE, TILE), SIGMA / 255))

        def forward(self, x):
            return self.net(torch.cat([x, self.level], 1))

    net = ModelLoader(device="cpu").load_from_file(str(src)).eval().model.float()
    return export_denoiser(Drunet(net).eval(), f"drunet_color_sigma{SIGMA}", out)


def export_yunet(src: Path, out: Path) -> dict[str, dict]:
    """The published model with any input size: it only works with 640x640. The weights stay."""
    import onnx

    m = onnx.load(str(src))
    size = m.graph.input[0].type.tensor_type.shape.dim
    size[2].dim_param, size[3].dim_param = "height", "width"
    for o in m.graph.output:
        o.type.tensor_type.shape.dim[1].dim_param = "anchors_" + o.name.split("_")[-1]
    del m.graph.value_info[:]  # sizes for 640x640
    onnx.checker.check_model(m)
    dst = out / "yunet_2023mar_dynamic.onnx"
    onnx.save(m, str(dst))
    x = picture(640) * 255
    pairs = zip(run(src, {"input": x}), run(dst, {"input": x}), strict=True)
    # np.max, unlike max, never loses a NaN
    diff = float(np.max([np.abs(a - b).max() for a, b in pairs]))
    if not diff <= 1e-4:
        raise RuntimeError(f"{dst.name} differs from the original by {diff}")
    run(dst, {"input": x[:, :, :320, :480]})  # another size works
    return {dst.name: {"max_diff_vs_original": diff}}


def export_codeformer(src: Path, out: Path) -> dict[str, dict]:
    import spandrel_extra_arches
    import torch
    from spandrel import ModelLoader

    class ShapeKeys(torch.nn.ModuleDict):
        """While exporting, a size as a key is `tensor(32)` instead of `32`."""

        def __getitem__(self, key):
            return super().__getitem__(str(key).removeprefix("tensor(").removesuffix(")"))

    class CodeFormer(torch.nn.Module):
        """With the fidelity as an input; pictures are in -1..1."""

        def __init__(self, net):
            super().__init__()
            self.net = net
            net.fuse_convs_dict.__class__ = ShapeKeys

        def forward(self, x, weight):
            return self.net(x, weight=weight)[0]

    spandrel_extra_arches.install(ignore_duplicates=True)
    net = ModelLoader(device="cpu").load_from_file(str(src)).eval().model.float()
    model = CodeFormer(net).eval()
    x, w = picture(512) * 2 - 1, np.array(0.7, np.float32)
    dst = out / "codeformer_512.onnx"
    with torch.no_grad():
        torch_export(model, (torch.from_numpy(x), torch.tensor(0.7)), dst, ["input", "weight"])
        expected = model(torch.from_numpy(x), torch.tensor(0.7)).numpy()
    got = run(dst, {"input": x, "weight": w})[0]
    return {dst.name: compare(dst, (expected + 1) / 2, (got + 1) / 2)}


EXPORTS = {
    "scunet": export_scunet, "drunet": export_drunet, "yunet": export_yunet, "codeformer": export_codeformer,
}


def up_to_date(out: Path, entry: dict | None) -> bool:
    if not entry:
        return False
    return all((out / f).is_file() and sha256(out / f) == e["sha256"] for f, e in entry["files"].items())


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert the downloaded model weights to ONNX.")
    ap.add_argument("--only", nargs="+", choices=EXPORTS, default=["drunet", "yunet"],
                    help="default: drunet yunet (scunet is optional, codeformer has a non-commercial license)")
    ap.add_argument("--force", action="store_true", help="convert again even if the models are there")
    args = ap.parse_args()
    # hundreds, all expected: sizes become constants, tiny numbers are rounded for half precision, the
    # exporter is the older one. The comparison with the original tells whether that matters.
    warnings.simplefilter("ignore")
    models = models_dir()
    out = models / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    lock_file = out / "onnx.lock.json"
    lock = json.loads(lock_file.read_text("utf-8")) if lock_file.exists() else {}
    failed = False
    for name in args.only:
        if not args.force and up_to_date(out, lock.get(name)):
            print(f"{name}: up to date (--force: convert again)", flush=True)
            continue
        print(f"{name}: converting ...", flush=True)
        try:
            # on the same drive, so a model appears in one piece
            with tempfile.TemporaryDirectory(dir=out, prefix=".export-") as tmp:
                files = EXPORTS[name](source(models, name), Path(tmp))
                for f, entry in files.items():
                    entry["sha256"] = sha256(Path(tmp, f))
                for f in files:
                    Path(tmp, f).replace(out / f)
        except Exception as e:  # the other models can still work
            failed = True
            print(f"{name}: FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        lock[name] = {"source": SOURCES[name][0], "files": files}
        new = lock_file.with_suffix(".tmp")
        new.write_text(json.dumps(lock, indent=2) + "\n", "utf-8")
        new.replace(lock_file)
        for f, entry in files.items():
            print(f"{name}: {f} {json.dumps(entry)}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
