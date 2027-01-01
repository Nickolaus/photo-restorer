# Third-party licenses

photo-restorer itself: see `LICENSE` in the folder above.

| Part | License | Source |
|---|---|---|
| LaMa model, converted to ONNX by Carve | Apache-2.0, `lama.txt` | https://github.com/advimman/lama, https://huggingface.co/Carve/LaMa-ONNX |
| DRUNet model, converted to ONNX here, also in half precision | MIT, `drunet.txt` | https://github.com/cszn/KAIR |
| YuNet model, changed here to accept any picture size | MIT, `yunet.txt` | https://github.com/opencv/opencv_zoo |
| Alignment of faces follows facexlib | MIT, `facexlib.txt` | https://github.com/xinntao/facexlib |
| sRGB color profile from Compact ICC Profiles | CC0-1.0 | https://github.com/saucecontrol/Compact-ICC-Profiles |
| Several image operations follow OpenCV | Apache-2.0, `opencv.txt` | https://github.com/opencv/opencv |
| Icons of the desktop app, from Material Symbols | Apache-2.0, `material-symbols.txt` | https://github.com/google/material-design-icons |

The portable folder made by `mise run dist` also holds the licenses of the Rust crates
(`rust-crates.txt`) and of the Rust standard library (`rust-library.html`) that are part of `phr`.

Not included anywhere, each with its own license: ONNX Runtime and the NVIDIA libraries, which
`phr runtime download` gets from their publishers, ExifTool, the SCUNet model (Apache-2.0), and the
CodeFormer model, whose license forbids commercial use.
