//! Runs every model once on a test pattern and prints the times; needs the runtime and models.
//! `cargo run --release -p phr-infer --example smoke -- <repo-root> [cpu|cuda|trt]`
//! On Linux, start it with `LD_LIBRARY_PATH=<repo-root>/runtime`: the loader reads it only once.
#![allow(unsafe_code)]

use phr_core::ports::{FaceDetector, FaceRestorer, Inpainter};
use phr_imaging::buffer::{Mask, Rgb32};
use phr_infer::{
    SessionFactory, codeformer::CodeFormer, denoiser::DenoiseModel, init_runtime, lama::Lama,
    yunet::Yunet,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn timed<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let r = f();
    println!("  {what}: {:?}", t.elapsed());
    r
}

/// Identifies the model file, so that every model has its own TensorRT engines.
fn hash(model: &Path) -> String {
    phr_io::sha256_file(model).expect("model file")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(args.get(1).map_or(".", String::as_str));
    let mode = args.get(2).map_or("trt", String::as_str);
    let rt = root.join("runtime");
    if cfg!(windows) {
        let old = std::env::var_os("PATH").unwrap_or_default();
        let paths = std::iter::once(rt.clone()).chain(std::env::split_paths(&old));
        // SAFETY: single-threaded at this point (start of main)
        unsafe { std::env::set_var("PATH", std::env::join_paths(paths).unwrap()) };
    }
    let info = init_runtime(Some(&rt)).expect("runtime");
    println!("{} | {}", info.library.display(), info.build_info);
    let onnx = root.join("models/onnx");
    let f = SessionFactory {
        device_id: (mode != "cpu").then_some(0),
        tensorrt: mode == "trt",
        trt_cache: onnx.join("trt_cache"),
    };
    let img = Rgb32::from_fn(1024, 1024, |x, y| {
        [
            ((x ^ y) % 256) as f32 / 255.0,
            x as f32 / 1024.0,
            y as f32 / 1024.0,
        ]
    });

    let scunet = "scunet_color_real_psnr_1024_fp16.onnx";
    for file in ["drunet_color_sigma15_1024_fp16.onnx", scunet] {
        let model = onnx.join(file);
        if file == scunet && !model.is_file() {
            println!("{file}: not there, optional");
            continue;
        }
        let open = || DenoiseModel::open(&f, &model, true, &hash(&model));
        let mut m = timed("open", open).expect(file);
        println!("{file} on {} {:?}", m.provider, m.notes);
        for _ in 0..3 {
            timed("tile", || {
                phr_core::steps::denoise::denoise_tiled(&img, 1024, 64, &mut m)
            })
            .expect("tile");
        }
    }

    let model = onnx.join("lama_fp32_512.onnx");
    let mut m = timed("open", || Lama::open(&f, &model, 8, &hash(&model))).expect("lama");
    println!("lama on {} {:?}", m.provider, m.notes);
    let crops = vec![img.crop(0, 0, 512, 512); 9];
    let hole = |x, y| [(200..260).contains(&x) && (100..400).contains(&y)];
    let masks = vec![Mask::from_fn(512, 512, hole); 9];
    // one more than the engine is built for: it has to be split
    for _ in 0..3 {
        timed("9 crops", || m.inpaint(&crops, &masks, 9)).expect("crops");
    }

    let model = onnx.join("yunet_2023mar_dynamic.onnx");
    let m = timed("open", || Yunet::open(&f, &model, &hash(&model))).expect("yunet");
    println!("yunet on {} {:?}", m.provider, m.notes);
    let gray = Rgb32::filled(2048, 1365, [0.5; 3]);
    for _ in 0..3 {
        timed("2048x1365", || m.detect(&gray, 0.75)).expect("faces");
    }

    let model = onnx.join("codeformer_512.onnx");
    if !model.exists() {
        println!("codeformer: not installed (optional)");
        return;
    }
    let m = timed("open", || CodeFormer::open(&f, &model, &hash(&model))).expect("codeformer");
    println!("codeformer on {} {:?}", m.provider, m.notes);
    let face = img.crop(0, 0, 512, 512);
    for _ in 0..3 {
        timed("face", || m.restore(&face, 0.7)).expect("face");
    }
}
