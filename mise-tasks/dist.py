# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Put phr, its models and all licenses into one folder to copy to another PC.

    mise run dist [FOLDER]      (default: dist/photo-restorer; must not exist yet)

For the system it runs on; on Linux the other PC must be at least as new. Left out: the GPU runtime, because NVIDIA's libraries have their own
terms and `phr runtime download` gets them on the other PC, and CodeFormer, whose license forbids
commercial use.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = "phr.exe" if sys.platform == "win32" else "phr"
LAMA = "lama_fp32_512.onnx"
CONVERTED = ["drunet", "yunet"]  # not everything in the lock file: it can also hold SCUNet and CodeFormer

START = """\
photo-restorer
==============

Needs a 64-bit PC; an NVIDIA graphics card is recommended. Open a terminal in this folder
(Windows: PowerShell) and run:

1. ./phr runtime download           ONNX Runtime and NVIDIA libraries, about 3 GB
2. Install ExifTool (https://exiftool.org), so that `exiftool` works in a terminal.
   It copies date and camera data to the results.
3. ./phr init --input "<slides>"    writes config.toml; the slides are only ever read
4. ./phr doctor                     every line must be free of PROBLEM
5. ./phr run --sample 20            restores 20 of them: see output/ and review/
6. ./phr run                        restores all

If Windows misses VCRUNTIME140.dll: https://aka.ms/vs/17/release/vc_redist.x64.exe

Licenses: LICENSE for photo-restorer, licenses/ for everything else.
"""


def output(*command: str, **env: str) -> str:
    done = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", env=os.environ | env)
    if done.returncode:
        sys.exit(done.returncode)  # the program has told why
    return done.stdout


HOST = output("rustc", "--print", "host-tuple").strip()


def phr(*args: str) -> str:
    return output("cargo", "run", "-q", "--release", "-p", "phr-cli", "--", *args)


def build() -> Path:
    """A build of its own: the usual one holds the paths of this PC, and with them the user's name."""
    flags = [f"--remap-path-prefix={Path.home()}=home", f"--remap-path-prefix={ROOT}=photo-restorer"]
    env = {"CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}
    if sys.platform == "win32":
        # the same for the C code of the encryption library; elsewhere it does so itself. Quoted, as
        # the path can hold spaces.
        env |= {"CC_SHELL_ESCAPED_FLAGS": "1", "CFLAGS": shlex.quote(f"/d1trimfile:{Path.home()}\\")}
    target = ROOT / "target" / "dist"
    # with --target, the place of the result does not depend on the settings of the user
    output("cargo", "build", "--release", "--locked", "-p", "phr-cli", "--target", HOST,
           "--target-dir", str(target), **env)
    exe = target / HOST / "release" / EXE
    if str(Path.home()).encode() in exe.read_bytes():
        sys.exit(f"{exe} still holds the path {Path.home()}")
    return exe


def copy(src: Path, dst: Path, hint: str) -> None:
    if not src.is_file():
        sys.exit(f"{src} is missing: {hint}")
    shutil.copy2(src, dst)


def copy_models(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True)
    shutil.copy2(src / LAMA, dst)  # checked by `phr models download`
    lock_file = src / "onnx.lock.json"
    lock = json.loads(lock_file.read_text("utf-8")) if lock_file.is_file() else {}
    if missing := [name for name in CONVERTED if name not in lock]:
        sys.exit(f"not converted yet: {', '.join(missing)}. Run `mise run models-export`")
    lock = {name: lock[name] for name in CONVERTED}
    for entry in lock.values():
        for name, info in entry["files"].items():
            copy(src / name, dst, "run `mise run models-export -- --force`")
            with open(dst / name, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                    sys.exit(f"{src / name} is damaged: run `mise run models-export -- --force`")
    (dst / lock_file.name).write_text(json.dumps(lock, indent=1), "utf-8")


def crate_licenses() -> str:
    """The license files of all crates that phr is built from; equal texts only once."""
    tree = output("cargo", "tree", "--locked", "-p", "phr-cli", "-e", "normal", "--target", HOST,
                  "--prefix", "none", "-f", "{p}")
    used = {tuple(line.split()[:2]) for line in tree.splitlines() if line}
    texts: dict[str, list[str]] = {}
    for p in json.loads(output("cargo", "metadata", "--locked", "--format-version", "1"))["packages"]:
        if p["source"] is None or (p["name"], "v" + p["version"]) not in used:
            continue
        files = [
            f for f in Path(p["manifest_path"]).parent.rglob("*")
            if re.match(r"(licen[cs]e|copying|copyright|notice|unlicense)", f.name, re.I)
            and f.is_file() and f.suffix not in (".rs", ".py")
        ]
        if not files:
            sys.exit(f"no license file in the crate {p['name']} {p['version']}")
        for f in sorted(files):
            users = texts.setdefault(f.read_text("utf-8", "replace").strip(), [])
            user = f"{p['name']} {p['version']} ({p['license']}) {p['repository'] or ''}".rstrip()
            if user not in users:
                users.append(user)
    line = "=" * 80
    return "\n\n".join(f"{line}\n" + "\n".join(users) + f"\n{line}\n\n{text}" for text, users in texts.items()) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT / "dist" / "photo-restorer")
    dest = ap.parse_args().folder.absolute()
    if dest.exists():
        sys.exit(f"{dest} exists: move or delete it first, it may hold a config or pictures")
    phr("models", "download", "lama")
    models = Path(phr("models", "dir").rstrip("\r\n"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    # complete or not there at all
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        new = Path(tmp) / "new"
        copy_models(models / "onnx", new / "models" / "onnx")
        shutil.copy2(build(), new)
        shutil.copy2(ROOT / "LICENSE", new)
        shutil.copytree(ROOT / "licenses", new / "licenses")
        (new / "licenses" / "rust-crates.txt").write_text(crate_licenses(), "utf-8")
        rust = Path(output("rustc", "--print", "sysroot").strip())
        copy(rust / "share/doc/rust/COPYRIGHT-library.html", new / "licenses" / "rust-library.html",
             "use the Rust that `mise install` installs")
        (new / "START.txt").write_text(START, "utf-8")
        new.rename(dest)
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"{dest}: {size / 1e9:.1f} GB. Copy it to the other PC and follow START.txt there.")


if __name__ == "__main__":
    main()
