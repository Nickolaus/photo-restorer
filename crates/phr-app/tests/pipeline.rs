//! Whole runs without any model: caching, interrupted runs, damaged cache files and the backup.

use phr_app::control::{events_file, forget_stop, request_stop};
use phr_app::engine::Engine;
use phr_app::feedback::{self, Change, Verdict};
use phr_app::items::{Item, discover};
use phr_app::pipeline::{Manifest, RunOptions, Summary, free_space, run};
use phr_core::config::Config;
use phr_imaging::buffer::Rgb32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The test picture is small, so its dust is large for a slide.
const DUST: &str = "[steps.dust]\nreference_long_edge = 320\n";
const TELEA: &str = "[steps.dust]\nreference_long_edge = 320\n[steps.inpaint]\nmethod = \"telea\"\n\
                     [steps.denoise]\nmethod = \"nlmeans\"\n";

struct Env {
    dir: tempfile::TempDir,
    cfg: Config,
}

/// Grainy, so denoising has work to do, with a dark spot of dust.
fn picture(seed: u64) -> Rgb32 {
    let mut s = seed;
    let mut img = Rgb32::from_fn(320, 240, |_, _| [0.0; 3]);
    for (i, px) in img
        .as_mut_slice()
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (x, y) = (i % 320, i / 320);
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let grain = (s >> 40) as f32 / (1u64 << 24) as f32 * 0.04;
        let dust = (100..103).contains(&x) && (80..83).contains(&y);
        px.fill(if dust { 0.02 } else { 0.5 + grain });
    }
    img
}

fn config(dir: &Path, more: &str) -> Config {
    let text = format!(
        "input_dir = \"input\"\nmodels_dir = \"models\"\ndevice = \"cpu\"\n{more}\n\
         [runtime]\ndir = \"no-runtime\"\n[steps.export]\ncopy_metadata = false\n"
    );
    Config::from_toml(&text, &dir.join("config.toml")).unwrap()
}

fn env(files: &[&str], more: &str) -> Env {
    let dir = tempfile::tempdir().unwrap();
    for (i, f) in files.iter().enumerate() {
        let p = dir.path().join("input").join(f);
        phr_io::write_jpeg(&p, &picture(i as u64 + 7), None, 92).unwrap();
    }
    let cfg = config(dir.path(), more);
    Env { dir, cfg }
}

impl Env {
    fn items(&self) -> Vec<Item> {
        discover(&self.cfg).items
    }

    /// A file of the first image in work_dir.
    fn file(&self, name: &str) -> PathBuf {
        self.cfg
            .work_dir
            .join(self.items()[0].id.as_str())
            .join(name)
    }

    fn manifest(&self) -> Manifest {
        let id = &self.items()[0].id;
        let text = std::fs::read(self.cfg.manifest_dir.join(format!("{id}.json"))).unwrap();
        serde_json::from_slice(&text).unwrap()
    }

    fn run_with(&self, force: bool, cancel_at: Option<&str>) -> Summary {
        let cancel = Arc::new(AtomicBool::new(false));
        let log = |m: String| {
            if cancel_at.is_some_and(|c| m.trim_start().starts_with(c)) {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        let opt = RunOptions {
            force,
            workers: 2,
            cancel: cancel.clone(),
            log: &log,
            overview_dir: None,
            free_space: &free_space,
        };
        run(&self.cfg, &Engine::new(&self.cfg), &self.items(), &opt)
    }

    fn run(&self) -> Summary {
        self.run_with(false, None)
    }
}

#[test]
fn only_the_changed_stage_runs_again() {
    let mut e = env(&["a.jpg", "sub/b.jpg"], TELEA);
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (2, 0), "{s:?}");
    assert_eq!((s.cached.prepare, s.cached.gpu, s.cached.finish), (0, 0, 0));
    for f in ["a.tif", "a.jpg", "sub/b.tif", "sub/b.jpg"] {
        assert!(e.cfg.output_dir.join(f).is_file(), "{f}");
    }
    let m = e.manifest();
    assert_eq!(m.status, "ok");
    assert!(Path::new(&m.review_sheet.unwrap()).is_file());
    assert_eq!(m.steps["dust"].metrics["spots"], 1);
    assert_eq!(m.steps["inpaint"].metrics["telea_spots"], 1);

    let s = e.run();
    assert_eq!((s.ok, s.cached.prepare, s.cached.gpu), (2, 2, 2));
    assert_eq!(s.cached.finish, 2);
    let other = format!("{TELEA}[steps.color]\nneutralize_strength = 0.3");
    e.cfg = config(e.dir.path(), &other);
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (2, 2, 0));
}

/// The events of the last run.
fn events(e: &Env) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(events_file(&e.cfg.work_dir)).unwrap();
    let lines = text.lines().map(|l| serde_json::from_str(l).unwrap());
    lines.collect()
}

#[test]
fn the_events_tell_what_a_run_does() {
    let e = env(&["a.jpg", "b.jpg"], TELEA);
    std::fs::write(e.dir.path().join("input/b.jpg"), "no picture").unwrap();
    for cached in [false, true] {
        e.run();
        let ev = events(&e);
        assert_eq!(
            (&ev[0]["event"], &ev[0]["images"]),
            (&"run".into(), &2.into())
        );
        let images: Vec<_> = ev.iter().filter(|v| v["event"] == "image").collect();
        assert_eq!(images.len(), 2);
        assert_eq!(
            (&images[0]["settled"], &images[1]["settled"]),
            (&1.into(), &2.into())
        );
        assert!(images.iter().all(|v| v["manifest"] == true));
        let failed = images.iter().find(|v| v["rel"] == "b.jpg").unwrap();
        assert!(failed["result"] == "error" && failed["error"].is_string());
        let done = |v: &&serde_json::Value| v["stage"] == "finish" && v["state"] == "done";
        assert_eq!(ev.iter().find(done).unwrap()["cached"], cached);
        let end = ev.last().unwrap();
        assert_eq!((&end["event"], &end["ok"]), (&"end".into(), &1.into()));
        assert_eq!(end["errors"], 1);
    }
}

#[test]
fn an_image_has_its_manifest_before_the_run_ends() {
    let e = env(&["a.jpg", "b.jpg", "c.jpg"], TELEA);
    std::fs::write(e.dir.path().join("input/a.jpg"), "no picture").unwrap();
    let states = std::sync::Mutex::new(Vec::new());
    let opt = RunOptions {
        force: false,
        workers: 1,
        cancel: Arc::default(),
        // one worker: when the last picture is finished, the others are through
        log: &|m| {
            if m.contains("finish") && m.contains("c.jpg") {
                let rows = phr_app::status::rows(&e.cfg.manifest_dir, false).unwrap();
                *states.lock().unwrap() = rows.into_iter().map(|r| r.status).collect();
            }
        },
        overview_dir: None,
        free_space: &free_space,
    };
    run(&e.cfg, &Engine::new(&e.cfg), &e.items(), &opt);
    let mut states = states.into_inner().unwrap();
    states.sort();
    assert_eq!(states, ["error", "ok"]);
}

#[test]
fn a_run_stops_on_request() {
    let names: Vec<String> = (0..9).map(|n| format!("{n}.jpg")).collect();
    let e = env(&names.iter().map(String::as_str).collect::<Vec<_>>(), TELEA);
    let opt = RunOptions {
        force: false,
        workers: 1,
        cancel: Arc::default(),
        log: &|m| {
            if m.trim_start().starts_with("finish") {
                request_stop(&e.cfg.work_dir).unwrap();
            }
        },
        overview_dir: None,
        free_space: &free_space,
    };
    let s = run(&e.cfg, &Engine::new(&e.cfg), &e.items(), &opt);
    assert!(s.interrupted && (1..9).contains(&s.ok), "{s:?}");
    assert_eq!(events(&e).last().unwrap()["interrupted"], true);
    // the request was for that run only
    forget_stop(&e.cfg.work_dir).unwrap();
    assert_eq!(e.run().ok, 9);
}

#[test]
fn a_cleaned_checkpoint_only_comes_back_if_it_is_needed() {
    let mut e = env(&["a.jpg"], TELEA);
    assert_eq!(e.run().ok, 1);
    let before = std::fs::read(e.file("checkpoint.tif")).unwrap();
    std::fs::remove_file(e.file("checkpoint.tif")).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 1, 1));
    assert_eq!(e.manifest().status, "ok");
    assert!(!e.file("checkpoint.tif").exists());

    // another setting for the last stage
    let other = format!("{TELEA}[steps.color]\nneutralize_strength = 0.3");
    e.cfg = config(e.dir.path(), &other);
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 0, 0));
    assert_eq!(std::fs::read(e.file("checkpoint.tif")).unwrap(), before);

    // a result is gone
    std::fs::remove_file(e.file("checkpoint.tif")).unwrap();
    std::fs::remove_file(e.cfg.output_dir.join("a.jpg")).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 0, 0));
    assert!(e.cfg.output_dir.join("a.jpg").is_file());
}

#[test]
fn a_repeated_last_stage_gives_the_same_picture() {
    let e = env(&["a.jpg"], TELEA);
    assert_eq!(e.run().ok, 1);
    let out = e.cfg.output_dir.join("a.tif");
    let first = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 1, 0));
    assert!(std::fs::read(&out).unwrap() == first);
}

#[test]
fn a_model_that_cannot_be_opened_is_tried_once() {
    let more = "[[overrides]]\nmatch = \"b*\"\nsteps = { denoise = { half_precision = false } }\n\
                [[overrides]]\nmatch = \"d*\"\nsteps = { denoise = { method = \"scunet\" } }";
    let e = env(&["a.jpg", "b.jpg", "c.jpg", "d.jpg"], more);
    let lines = std::sync::Mutex::new(Vec::new());
    let opt = RunOptions {
        force: false,
        workers: 1, // one after the other: a and c need another model than b and d
        cancel: Arc::default(),
        log: &|m| lines.lock().unwrap().push(m),
        overview_dir: None,
        free_space: &free_space,
    };
    assert_eq!(run(&e.cfg, &Engine::new(&e.cfg), &e.items(), &opt).ok, 4);
    let lines = lines.into_inner().unwrap();
    let tries = lines.iter().filter(|l| l.contains("Net unavailable"));
    assert_eq!(tries.count(), 3, "{lines:?}");
}

#[test]
fn a_cancelled_run_keeps_finished_gpu_work() {
    let mut e = env(&["a.jpg"], TELEA);
    // the "gpu" line is logged before the image reaches the finish workers
    let s = e.run_with(false, Some("gpu"));
    assert!(s.interrupted && s.errors.is_empty(), "{s:?}");
    assert_eq!((s.ok, e.manifest().status.as_str()), (0, "incomplete"));
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 1, 0));

    // new settings: the finished result of the old ones does not count
    e.cfg = config(e.dir.path(), &format!("{TELEA}strength_luma = 0.9"));
    assert_eq!(e.run_with(false, Some("gpu")).ok, 0);
    let m = e.manifest();
    assert_eq!((m.status.as_str(), m.outputs.len()), ("incomplete", 0));
    assert!(!m.steps.contains_key("color"));
    assert_eq!(e.run().ok, 1);

    // also if only the last stage is missing
    e.cfg = config(
        e.dir.path(),
        &format!("{TELEA}strength_luma = 0.9\n[steps.color]\nneutralize_strength = 0.3"),
    );
    for cancel_at in ["prepare", "gpu"] {
        assert_eq!(e.run_with(false, Some(cancel_at)).ok, 0);
        assert_eq!(e.manifest().status, "incomplete", "{cancel_at}");
    }
}

#[test]
fn a_run_stops_before_the_drive_is_full_and_goes_on_later() {
    let names: Vec<String> = (0..9).map(|n| format!("{n}.jpg")).collect();
    let e = env(&names.iter().map(String::as_str).collect::<Vec<_>>(), TELEA);
    let full = AtomicBool::new(false);
    let opt = RunOptions {
        force: false,
        workers: 1,
        cancel: Arc::default(),
        log: &|m| {
            // from the first result on
            if m.trim_start().starts_with("finish") {
                full.store(true, Ordering::Relaxed);
            }
        },
        overview_dir: None,
        free_space: &|_| {
            Ok(if full.load(Ordering::Relaxed) {
                1000
            } else {
                1 << 40
            })
        },
    };
    let engine = Engine::new(&e.cfg);
    let s = run(&e.cfg, &engine, &e.items(), &opt);
    assert!((1..9).contains(&s.ok), "{s:?}");
    assert!(s.errors.is_empty() && !s.interrupted, "{s:?}");
    let warned = |s: &Summary| s.notes.iter().any(|n| n.contains("will stop before"));
    assert!(!warned(&s));
    assert!(s.stopped.unwrap().contains("almost full"));

    // still full: said before the start, and nothing new is finished
    let again = run(&e.cfg, &engine, &e.items(), &opt);
    assert!(again.stopped.is_some() && again.errors.is_empty());
    assert!(warned(&again));

    let s = e.run();
    assert_eq!((s.ok, s.stopped), (9, None));
    // nothing left to write: a full drive does not matter
    let s = run(&e.cfg, &engine, &e.items(), &opt);
    assert!(!warned(&s));
    assert_eq!((s.ok, s.stopped), (9, None));
}

#[test]
fn a_full_backup_drive_is_no_error_of_an_image() {
    let e = env(
        &["a.jpg", "b.jpg"],
        &format!("originals_backup = \"backup\"\n{TELEA}"),
    );
    // another value at each call, as on a drive in use
    let free = AtomicU64::new(100_000);
    let opt = RunOptions {
        force: false,
        workers: 2,
        cancel: Arc::default(),
        log: &|_| {},
        overview_dir: None,
        free_space: &|_| Ok(free.fetch_sub(1, Ordering::Relaxed)),
    };
    let s = run(&e.cfg, &Engine::new(&e.cfg), &e.items(), &opt);
    assert!(s.stopped.is_some() && s.errors.is_empty(), "{s:?}");
    assert!(!e.dir.path().join("backup").exists());
    assert_eq!(e.run().ok, 2);
    assert!(e.dir.path().join("backup/a.jpg").is_file());
}

#[test]
fn a_finished_image_stays_finished_if_its_models_cannot_be_opened() {
    let e = env(&["a.jpg"], DUST);
    for model in [
        "lama_fp32_512",
        "drunet_color_sigma15_1024_fp16",
        "scunet_color_real_psnr_1024_fp16",
        "yunet_2023mar_dynamic",
    ] {
        let p = e.cfg.models_dir.join(format!("onnx/{model}.onnx"));
        phr_io::write_atomic(&p, b"no model").unwrap();
    }
    assert_eq!(e.run().ok, 1);
    std::fs::remove_file(e.file("checkpoint.tif")).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 1, 1));
    assert!(!e.file("checkpoint.tif").exists());
}

#[test]
fn a_damaged_header_does_not_stop_the_run() {
    let e = env(&["a.png", "b.jpg"], TELEA);
    // a PNG that claims 40 000 x 40 000 pixels
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    for _ in 0..2 {
        png.extend(40_000u32.to_be_bytes());
    }
    png.extend([8, 2, 0, 0, 0]);
    let crc = png[12..].iter().fold(!0u32, |crc, b| {
        (0..8).fold(crc ^ *b as u32, |c, _| {
            (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())
        })
    });
    png.extend((!crc).to_be_bytes());
    png.extend(b"\0\0\0\0IDAT");
    std::fs::write(e.dir.path().join("input/a.png"), png).unwrap();
    let opt = RunOptions {
        force: false,
        workers: 1,
        cancel: Arc::default(),
        log: &|_| {},
        overview_dir: None,
        free_space: &|_| Ok(10_000_000_000),
    };
    let s = run(&e.cfg, &Engine::new(&e.cfg), &e.items(), &opt);
    assert_eq!((s.ok, s.errors.len(), &s.stopped), (1, 1, &None), "{s:?}");
    assert!(s.errors.values().all(|m| m.contains("too large")), "{s:?}");
}

#[test]
fn images_a_cancelled_run_did_not_reach_keep_their_manifest() {
    let mut e = env(&["a.jpg"], TELEA);
    assert_eq!(e.run().ok, 1);
    e.cfg = config(e.dir.path(), &format!("{TELEA}strength_luma = 0.9"));
    let s = e.run_with(false, Some("=="));
    assert!(s.interrupted && s.ok == 0, "{s:?}");
    assert_eq!(e.manifest().status, "ok");
}

#[test]
fn contradicting_overrides_only_stop_their_image() {
    let more = format!(
        "{TELEA}[[overrides]]\nmatch = \"a*\"\nsteps = {{ denoise = {{ noise_floor = 0.012 }} }}\n\
         [[overrides]]\nmatch = \"*a.jpg\"\nsteps = {{ denoise = {{ noise_full = 0.008 }} }}\n"
    );
    let e = env(&["a.jpg", "b.jpg"], &more);
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (1, 1), "{s:?}");
    assert!(s.errors.values().all(|m| m.contains("overrides matching")));
}

#[test]
fn a_missing_review_sheet_is_drawn_again() {
    let mut e = env(&["a.jpg"], TELEA);
    assert_eq!(e.run().ok, 1);
    e.cfg = config(e.dir.path(), &format!("review_dir = \"other\"\n{TELEA}"));
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu, s.cached.finish), (1, 1, 0));
    assert!(Path::new(&e.manifest().review_sheet.unwrap()).starts_with(e.dir.path().join("other")));
}

#[test]
fn a_failed_checkpoint_write_leaves_no_valid_gpu_json() {
    let e = env(&["a.jpg"], TELEA);
    assert_eq!(e.run().ok, 1);
    std::fs::remove_file(e.file("checkpoint.tif")).unwrap();
    std::fs::create_dir(e.file("checkpoint.tif")).unwrap();
    assert_eq!(e.run_with(true, None).errors.len(), 1);
    assert!(!e.file("gpu.json").exists());
    assert_eq!(e.manifest().status, "error");
    std::fs::remove_dir(e.file("checkpoint.tif")).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.cached.gpu), (1, 0));
}

#[test]
fn damaged_cache_files_are_made_again() {
    let e = env(&["a.jpg"], TELEA);
    assert_eq!(e.run().ok, 1);
    for (broken, next) in [
        ("checkpoint.tif", "finish.json"),
        ("dust_mask.png", "gpu.json"),
    ] {
        // a picture of another size
        let small = Rgb32::from_fn(9, 9, |_, _| [0.5; 3]);
        phr_io::write_jpeg(&e.file(broken), &small, None, 90).unwrap();
        std::fs::remove_file(e.file(next)).unwrap();
        let s = e.run();
        let error = s.errors.values().next().expect(broken);
        assert!(error.contains("damaged"), "{error}");
        assert_eq!(e.run().ok, 1, "{broken}");
    }
}

#[test]
fn without_changes_there_is_no_checkpoint() {
    let e = env(
        &["a.jpg"],
        "[steps.dust]\nenabled = false\n[steps.denoise]\nenabled = false",
    );
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (1, 0), "{s:?}");
    assert!(!e.file("checkpoint.tif").exists());
    assert_eq!((e.run().cached.gpu, e.run().cached.finish), (1, 1));
}

#[test]
fn models_that_cannot_be_opened_are_replaced_and_cached() {
    // faces on: this must not be mistaken for restored faces later
    let e = env(&["a.jpg"], &format!("{DUST}[steps.faces]\nenabled = true"));
    for f in [
        "lama_fp32_512.onnx",
        "drunet_color_sigma15_1024_fp16.onnx",
        "yunet_2023mar_dynamic.onnx",
        "codeformer_512.onnx",
    ] {
        phr_io::write_atomic(&e.cfg.models_dir.join("onnx").join(f), b"x").unwrap();
    }
    let s = e.run();
    assert_eq!((s.ok, s.with_warnings.len()), (1, 1), "{s:?}");
    let warnings = e.manifest().warnings.join("\n");
    for step in ["dust: ", "inpaint: ", "denoise: ", "faces: "] {
        assert!(warnings.contains(step), "{step} in {warnings}");
    }
    let s = e.run();
    assert_eq!((s.cached.prepare, s.cached.gpu, s.cached.finish), (1, 1, 1));
}

#[test]
fn images_with_the_same_output_are_not_processed() {
    let e = env(&["a.jpg", "a.jpeg", "b.jpg"], TELEA);
    let s = e.run();
    assert_eq!((s.images, s.ok, s.errors.len()), (3, 1, 2), "{s:?}");
    assert!(!e.cfg.output_dir.join("a.tif").exists());
}

#[test]
fn problems_of_the_original_are_reported() {
    let e = env(&["cut.jpg", "no picture.jpg"], TELEA);
    let input = e.dir.path().join("input");
    let bytes = std::fs::read(input.join("cut.jpg")).unwrap();
    std::fs::write(input.join("cut.jpg"), &bytes[..bytes.len() * 3 / 4]).unwrap();
    std::fs::write(input.join("no picture.jpg"), b"text").unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (1, 1), "{s:?}");
    let warnings = e.manifest().warnings;
    assert!(warnings[0].starts_with("source: "), "{warnings:?}");
}

#[test]
fn the_backup_is_never_replaced() {
    let e = env(
        &["sub/a.jpg"],
        &format!("originals_backup = \"backup\"\n{TELEA}"),
    );
    let src = e.items()[0].src.clone();
    let backup = e.dir.path().join("backup/sub/a.jpg");
    let first = std::fs::read(&src).unwrap();
    assert_eq!(e.run().ok, 1);
    assert_eq!(std::fs::read(&backup).unwrap(), first);
    assert!(std::fs::metadata(&backup).unwrap().permissions().readonly());
    assert_eq!(std::fs::read(&src).unwrap(), first);

    // the original was scanned again: say so every time, until the user decides
    phr_io::write_jpeg(&src, &picture(99), None, 90).unwrap();
    for _ in 0..2 {
        let s = e.run();
        assert!(
            s.errors.values().any(|m| m.contains("another version")),
            "{s:?}"
        );
        assert_eq!(std::fs::read(&backup).unwrap(), first);
    }
    std::fs::rename(&backup, backup.with_file_name("a.old.jpg")).unwrap();
    assert_eq!(e.run().ok, 1);
    assert_eq!(
        std::fs::read(&backup).unwrap(),
        std::fs::read(&src).unwrap()
    );
}

/// Approve the result of the first image. Returns the file with the feedback.
fn approve(e: &Env) -> PathBuf {
    let item = &e.items()[0];
    let change = Change::Verdict {
        verdict: Verdict::Approved,
        result: e.manifest().keys["finish"].as_str().map(String::from),
        note: None,
    };
    feedback::add(&e.cfg, item.id.as_str(), &item.rel, "user", change).unwrap();
    e.cfg.feedback_dir.join(format!("{}.json", item.id))
}

#[test]
fn an_approval_that_cannot_be_read_for_now_counts_again_later() {
    let mut e = env(&["a.jpg"], DUST);
    e.run();
    let file = approve(&e);
    let good = std::fs::read(&file).unwrap();
    let result = std::fs::read(e.cfg.output_dir.join("a.tif")).unwrap();
    e.cfg = config(
        e.dir.path(),
        &format!("{DUST}max_coverage = 0.5\n[steps.color]\ngamma = 1.3\n"),
    );

    std::fs::write(&file, "damaged").unwrap();
    let s = e.run();
    assert!(s.errors.values().all(|e| e.contains("damaged")) && s.errors.len() == 1);
    assert_eq!(e.manifest().status, "ok");

    std::fs::write(&file, good).unwrap();
    let s = e.run();
    assert_eq!((s.images, s.approved), (0, 1));
    assert!(result == std::fs::read(e.cfg.output_dir.join("a.tif")).unwrap());
}

#[test]
fn a_new_image_does_not_replace_the_files_of_an_approved_one() {
    let mut e = env(&["a.jpg"], DUST);
    e.run();
    approve(&e);
    let result = std::fs::read(e.cfg.output_dir.join("a.tif")).unwrap();
    // the approved one would get other names now
    let more =
        "[[overrides]]\nmatch = \"a.jpg\"\nsteps = { export = { preserve_structure = false } }\n";
    e.cfg = config(e.dir.path(), &format!("{DUST}{more}"));
    let new = e.dir.path().join("input/a.jpeg");
    phr_io::write_jpeg(&new, &picture(99), None, 92).unwrap();
    let s = e.run();
    assert_eq!((s.approved, s.errors.len()), (1, 1), "{:?}", s.errors);
    assert!(s.errors.values().all(|e| e.contains("same output")));
    assert!(result == std::fs::read(e.cfg.output_dir.join("a.tif")).unwrap());
}

#[test]
fn an_image_waits_until_its_file_names_are_free() {
    let mut e = env(&["a.jpg"], DUST);
    e.run();
    let file = e.cfg.output_dir.join("a.tif");
    let result = std::fs::read(&file).unwrap();
    // nobody has approved it yet, but that can happen at any moment of the next run
    let more =
        "[[overrides]]\nmatch = \"a.jpg\"\nsteps = { export = { preserve_structure = false } }\n";
    e.cfg = config(e.dir.path(), &format!("{DUST}{more}"));
    let new = e.dir.path().join("input/a.jpeg");
    phr_io::write_jpeg(&new, &picture(99), None, 92).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (1, 1), "{:?}", s.errors);
    assert!(
        s.errors
            .values()
            .all(|e| e.contains("still the result of a.jpg"))
    );
    assert!(result == std::fs::read(&file).unwrap());

    // the other one has its new names now
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (2, 0), "{:?}", s.errors);
    assert!(result != std::fs::read(&file).unwrap());
}

#[test]
fn a_renamed_original_replaces_its_old_result() {
    let e = env(&["a.jpg"], DUST);
    e.run();
    let input = e.dir.path().join("input");
    std::fs::rename(input.join("a.jpg"), input.join("a.jpeg")).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (1, 0), "{:?}", s.errors);
}

#[test]
fn nothing_is_restored_if_nobody_can_see_the_progress() {
    let e = env(&["a.jpg"], DUST);
    let events = events_file(&e.cfg.work_dir);
    std::fs::create_dir_all(events.join("folder")).unwrap();
    let s = e.run();
    assert_eq!((s.ok, s.errors.len()), (0, 0));
    assert!(s.stopped.unwrap().contains("progress"));
    assert!(!e.cfg.output_dir.join("a.tif").exists());

    std::fs::remove_dir_all(&events).unwrap();
    assert_eq!(e.run().ok, 1);
}
