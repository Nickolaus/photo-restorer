//! Tests of the `phr` program: exit codes, what goes to stdout, the cache and the untouched
//! originals. They run without models and GPU runtime.

use phr_imaging::buffer::Rgb32;
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Output};

/// Exit code, stdout, stderr.
fn phr(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let Output {
        status,
        stdout,
        stderr,
    } = Command::new(env!("CARGO_BIN_EXE_phr"))
        .current_dir(dir)
        .env_remove("PHR_CONFIG")
        .env_remove("PHR_LOG")
        .args(args)
        .output()
        .unwrap();
    let text = |b| String::from_utf8(b).unwrap();
    (status.code().unwrap(), text(stdout), text(stderr))
}

/// Run a command that must succeed.
fn ok(dir: &Path, args: &[&str]) -> String {
    let (code, out, err) = phr(dir, args);
    assert_eq!(code, 0, "{args:?}: {out}{err}");
    out
}

fn ok_json(dir: &Path, args: &[&str]) -> Value {
    serde_json::from_str(&ok(dir, args)).unwrap()
}

/// Run a command that must fail with `code` and a message that contains `part`.
fn fails(dir: &Path, args: &[&str], code: i32, part: &str) {
    let (c, out, err) = phr(dir, args);
    assert_eq!(c, code, "{args:?}: {out}{err}");
    assert!(err.contains(part), "{args:?}: {err}");
}

/// A gradient with a red block, dark specks and grain.
fn slide(path: &Path, seed: usize) {
    let img = Rgb32::from_fn(450, 300, |x, y| {
        let (u, v) = (x as f32 / 450.0, y as f32 / 300.0);
        let speck = (0..8).any(|k| {
            let (cx, cy) = (200 + 29 * k + 13 * seed, 30 + 31 * k);
            cx.abs_diff(x).pow(2) + cy.abs_diff(y).pow(2) <= 5
        });
        let p = if speck {
            [0.1; 3]
        } else if (50..150).contains(&x) && (50..200).contains(&y) {
            [0.8, 0.2, 0.2]
        } else {
            [0.3 + 0.4 * u, 0.35 + 0.3 * v, 0.5 - 0.2 * u]
        };
        let grain = (x * 7919 + y * 104_729) as u32;
        let grain = grain.wrapping_mul(2_654_435_761) >> 24;
        p.map(|c| c + (grain as f32 / 255.0 - 0.5) * 0.1)
    });
    phr_io::write_jpeg(path, &img, None, 92).unwrap();
}

const STEPS: &str = "
[steps]
dust = { reference_long_edge = 450 }
inpaint = { method = \"telea\" }
denoise = { method = \"nlmeans\" }
export = { copy_metadata = false }
";

fn config(dir: &Path, head: &str) {
    let text = format!("{head}\nworkers = 2\ndevice = \"cpu\"\n{STEPS}");
    std::fs::write(dir.join("config.toml"), text).unwrap();
}

#[test]
fn wrong_usage_ends_with_2() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    fails(d, &["frobnicate"], 2, "frobnicate");
    fails(d, &["init"], 2, "--input");
    for cmd in ["list", "run", "watch", "stop", "status", "review", "clean"] {
        fails(d, &[cmd], 2, "phr init");
    }
    fails(d, &["run", "--sample", "0"], 2, "--sample");
    fails(d, &["run", "--only", ""], 2, "--only");
    std::fs::write(d.join("config.toml"), "[steps.color]\nsaturaton = 1.2\n").unwrap();
    let runtime = ["runtime", "download", "--dir", "config.toml"];
    for cmd in [&["list"][..], &["doctor"], &["models", "list"], &runtime] {
        fails(d, cmd, 2, "saturaton");
    }
    std::fs::create_dir(d.join("in")).unwrap();
    config(d, "input_dir = \"in\"");
    fails(d, &["run"], 2, "no images");
    fails(d, &["watch"], 2, "inbox.root");
    fails(d, &["status", "--inbox"], 2, "inbox.root");
    fails(d, &["review"], 2, "no processed images");
    fails(d, &["models", "download", "lamma"], 2, "unknown model");
    config(d, "inbox = { root = \"lab\" }");
    fails(d, &["run"], 2, "phr watch");
}

#[test]
fn init_writes_a_config_that_fits() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    std::fs::create_dir_all(d.join("Dias Ä #1")).unwrap();
    fails(d, &["init", "--input", "missing"], 2, "does not exist");
    assert!(!d.join("config.toml").exists());
    ok(d, &["init", "--input", "Dias Ä #1", "--inbox", "lab"]);
    assert!(d.join("lab/01_inbox").is_dir());
    let text = std::fs::read_to_string(d.join("config.toml")).unwrap();
    assert!(text.contains("\ninput_dir = \"Dias Ä #1\"  # folder"));
    assert!(ok(d, &["list"]).contains("0 image(s)"));
    ok(d, &["status", "--inbox"]);

    fails(d, &["init", "--inbox", "x"], 2, "--overwrite");
    assert!(!d.join("x").exists());
    ok(d, &["init", "--inbox", "x", "--overwrite"]);
    fails(d, &["list"], 2, "input_dir is not set");

    // from another folder: the arguments are relative to the current one
    std::fs::create_dir(d.join("sub")).unwrap();
    ok(d, &["init", "--input", "Dias Ä #1", "-c", "sub/c.toml"]);
    ok(d, &["list", "-c", "sub/c.toml"]);
    // the config would name another folder than the argument
    std::fs::create_dir(d.join("%PATH%")).unwrap();
    let args = ["init", "--input", "%PATH%", "-c", "p.toml"];
    assert_eq!(phr(d, &args).0, 2);
    assert!(!d.join("p.toml").exists());
}

#[test]
fn a_run_is_cached_and_leaves_the_originals_alone() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    let originals = ["a", "b", "c"].map(|n| d.join(format!("in/Box Ä/{n}.jpg")));
    for (i, p) in originals.iter().enumerate() {
        slide(p, i);
    }
    let content = || originals.each_ref().map(|p| std::fs::read(p).unwrap());
    let before = content();
    let head = "input_dir = \"in\"\n[[overrides]]\nmatch = \"Bxo*\"\nsteps = {}\n";
    let head = format!("{head}[review]\nper_sheet = 12\n");
    let text = format!("workers = 2\ndevice = \"cpu\"\n{head}{STEPS}");
    std::fs::write(d.join("config.toml"), &text).unwrap();

    let list = ok_json(d, &["list", "--json", "--only", "box ä/*", "--sample", "2"]);
    assert_eq!(list.as_array().unwrap().len(), 2);
    let r = ok_json(d, &["run", "--only", "a.jpg", "b.jpg"]);
    assert_eq!((&r["images"], &r["ok"]), (&json!(2), &json!(2)), "{r}");
    let r = ok_json(d, &["run"]);
    assert_eq!(r["ok"], 3, "{r}");
    assert_eq!(r["cached"], json!({"prepare": 2, "gpu": 2, "finish": 2}));
    assert!(r["notes"].to_string().contains("Bxo*"), "{r}");
    for f in ["output/Box Ä/a.tif", "output/Box Ä/c.jpg"] {
        assert!(d.join(f).is_file(), "{f}");
    }
    // only the last stage depends on the colors
    std::fs::write(d.join("config.toml"), text + "color = { gamma = 1.1 }\n").unwrap();
    let r = ok_json(d, &["run"]);
    assert_eq!(r["cached"], json!({"prepare": 3, "gpu": 3, "finish": 0}));

    let rows = ok_json(d, &["status", "--json"]);
    assert_eq!(rows.as_array().unwrap().len(), 3);
    assert!(ok(d, &["status"]).contains("Box Ä/a.jpg"));
    assert!(ok(d, &["review"]).contains("overview_001.jpg"));

    let work = |f: &str| {
        let dirs = std::fs::read_dir(d.join("work")).unwrap().flatten();
        dirs.filter(|e| e.path().join(f).exists()).count()
    };
    assert_eq!(work("checkpoint.tif"), 3);
    ok(d, &["clean"]);
    assert_eq!(work("checkpoint.tif"), 3, "not without --yes");
    ok(d, &["clean", "--yes"]);
    assert_eq!((work("checkpoint.tif"), work("gpu.json")), (0, 3));
    std::fs::write(d.join("work/mine.txt"), "x").unwrap();
    ok(d, &["clean", "--all", "--yes"]);
    assert!(d.join("work/mine.txt").is_file());
    assert_eq!(work("source.json"), 0);
    assert!(d.join("output/Box Ä/a.tif").is_file());
    // the previews are gone: the old sheets are better than none
    fails(d, &["review"], 1, "phr run");
    assert!(d.join("review/overview_001.jpg").is_file());
    ok(d, &["run", "--only", "a.jpg"]);
    assert!(phr(d, &["review"]).2.contains("2 image(s)"));

    assert!(content() == before);
    assert_eq!(std::fs::read_dir(d.join("in/Box Ä")).unwrap().count(), 3);
}

#[test]
fn failures_end_with_1_and_conflicts_with_2() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    slide(&d.join("in/a.jpg"), 0);
    std::fs::write(d.join("in/b.jpg"), "no picture").unwrap();
    config(d, "input_dir = \"in\"");
    let (code, out, _) = phr(d, &["run"]);
    let r: Value = serde_json::from_str(&out).unwrap();
    assert_eq!((code, &r["ok"]), (1, &json!(1)), "{r}");
    assert_eq!(r["errors"].as_object().unwrap().len(), 1);
    let rows = ok_json(d, &["status", "--problems", "--json"]);
    assert!(rows.to_string().contains("b.jpg"));

    // `a.png` would replace the result of `a.jpg`, also if only one of them is selected
    std::fs::copy(d.join("in/a.jpg"), d.join("in/a.png")).unwrap();
    fails(d, &["run", "--only", "a.png"], 2, "a.jpg, a.png");
    assert!(phr(d, &["list"]).2.contains("a.jpg, a.png"));
}

#[test]
fn only_one_phr_works_with_a_cache() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    slide(&d.join("in/a.jpg"), 0);
    config(d, "input_dir = \"in\"");
    assert!(ok(d, &["stop"]).contains("nothing is running"));
    ok(d, &["run"]);
    assert!(ok(d, &["stop"]).contains("nothing is running"));

    let lock = std::fs::File::open(d.join("work/run.lock")).unwrap();
    lock.lock().unwrap();
    for args in [&["run"][..], &["review"], &["clean", "--yes"]] {
        fails(d, args, 1, "another phr is working");
    }
    ok(d, &["clean"]);
    ok(d, &["status"]);
    // `phr clean` or `phr review` holds that lock, and neither can be asked to stop
    assert!(ok(d, &["stop"]).contains("nothing is running"));
    let active = std::fs::File::open(d.join("work/run.active")).unwrap();
    active.lock().unwrap();
    assert!(ok(d, &["stop"]).contains("stopping"));
    drop((lock, active));
    // nobody answered that request: it must not stop the next run
    assert_eq!(ok_json(d, &["run"])["ok"], 1);
}

/// Wait for a file that another process makes.
fn wait_for(what: &str, found: impl Fn() -> bool) {
    let t = std::time::Instant::now();
    while !found() {
        assert!(t.elapsed().as_secs() < 60, "no {what}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// `phr` in the background.
fn start(dir: &Path, args: &[&str]) -> std::process::Child {
    Command::new(env!("CARGO_BIN_EXE_phr"))
        .current_dir(dir)
        .env_remove("PHR_CONFIG")
        .env_remove("PHR_LOG")
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap()
}

#[test]
fn a_killed_run_keeps_what_was_finished() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    for i in 0..30 {
        slide(&d.join(format!("in/{i:02}.jpg")), i % 3);
    }
    config(d, "input_dir = \"in\"");
    let manifests = || {
        let files = std::fs::read_dir(d.join("manifest")).into_iter().flatten();
        let names = files.filter_map(|e| e.ok()?.file_name().into_string().ok());
        // not those that are still being written
        names.filter(|n| n.ends_with(".json")).count()
    };
    let mut child = start(d, &["run"]);
    wait_for("manifest", || manifests() >= 2);
    child.kill().unwrap();
    child.wait().unwrap();
    let rows = ok_json(d, &["status", "--json"]);
    let rows = rows.as_array().unwrap();
    assert!((2..30).contains(&rows.len()), "{}", rows.len());
    assert!(rows.iter().all(|r| r["status"] == "ok"), "{rows:?}");
    let events = std::fs::read_to_string(d.join("work/run.events.jsonl")).unwrap();
    assert!(!events.contains("\"end\""));

    // the lock ended with the process
    let r = ok_json(d, &["run"]);
    assert_eq!(r["ok"], 30);
    assert!(r["cached"]["finish"].as_u64().unwrap() >= rows.len() as u64);
}

#[test]
fn a_waiting_inbox_service_stops_on_request() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    config(d, "inbox = { root = \"lab\", poll_seconds = 1000 }");
    let mut child = start(d, &["watch"]);
    wait_for("answer", || ok(d, &["stop"]).contains("stopping"));
    assert_eq!(child.wait().unwrap().code(), Some(0));
    assert!(ok(d, &["stop"]).contains("nothing is running"));
}

#[test]
fn the_inbox_is_processed_once() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    config(d, "inbox = { root = \"lab\", stable_seconds = 0 }");
    assert_eq!(ok_json(d, &["watch", "--once"]), Value::Null);
    slide(&d.join("lab/01_inbox/x/a.jpg"), 0);
    let r = ok_json(d, &["watch", "--once"]);
    assert_eq!(r["processed"], 1, "{r}");
    assert!(d.join("lab/03_outbox/x/a.tif").is_file());
    let s = ok_json(d, &["status", "--json"]);
    assert_eq!(s["inbox"]["done_originals"], 1);
    assert_eq!(s["images"].as_array().unwrap().len(), 1);

    std::fs::write(d.join("lab/01_inbox/b.jpg"), "no picture").unwrap();
    assert_eq!(phr(d, &["watch", "--once"]).0, 1);

    let lock = std::fs::File::open(d.join("lab/.state/intake.lock")).unwrap();
    lock.lock().unwrap();
    ok(d, &["clean", "--all"]);
    fails(d, &["clean", "--all", "--yes"], 1, "phr watch is running");
    drop(lock);
    ok(d, &["clean", "--all", "--yes"]);
    assert!(d.join("lab/05_originals/x/a.jpg").is_file());
}

#[test]
fn an_original_that_cannot_be_archived_is_a_failure() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    config(d, "inbox = { root = \"lab\", stable_seconds = 0 }");
    slide(&d.join("lab/02_processing/x/a.jpg"), 0);
    std::fs::create_dir_all(d.join("lab/05_originals")).unwrap();
    std::fs::write(d.join("lab/05_originals/x"), "in the way").unwrap();
    let (code, out, _) = phr(d, &["watch", "--once"]);
    assert_eq!(code, 1, "{out}");
    assert!(d.join("lab/02_processing/x/a.jpg").is_file());
    let r: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(r["not_archived"], json!(["x/a.jpg"]));

    // folders that must be separate are wrong configuration
    config(d, "inbox = { root = \"scans\" }\ninput_dir = \"in\"");
    let link = d.join("scans/01_inbox");
    std::fs::create_dir_all(d.join("in")).unwrap();
    std::fs::create_dir_all(d.join("scans")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(d.join("in"), &link).unwrap();
    #[cfg(windows)]
    {
        let (link, target) = (link.to_str().unwrap(), d.join("in"));
        let args = ["/c", "mklink", "/J", &link.replace('/', "\\")];
        let made = Command::new("cmd").args(args).arg(target).output().unwrap();
        assert!(made.status.success());
    }
    fails(d, &["watch", "--once"], 2, "leads to input_dir");
}

#[test]
fn doctor_names_what_is_missing() {
    let t = tempfile::tempdir().unwrap();
    let d = t.path();
    let paths = "models_dir = \"m\"\nruntime = { dir = \"r\" }\ninbox = { root = \"lab\" }";
    config(d, paths);
    let (code, out, _) = phr(d, &["doctor"]);
    assert_eq!(code, 1);
    assert!(out.contains("phr runtime download"), "{out}");
    assert!(out.contains("PROBLEM model 'yunet' missing"), "{out}");
    assert!(out.contains("not needed by this config"), "{out}");
    assert!(ok(d, &["models", "list"]).contains("missing"));
    let dir = ok(d, &["models", "dir"]);
    assert_eq!(Path::new(dir.trim_end()), d.join("m"));
    assert_eq!(phr(d, &["models", "warmup"]).0, 1);
}

#[cfg(all(windows, target_env = "msvc"))]
#[test]
fn the_program_uses_utf_8_on_windows() {
    let exe = std::fs::read(env!("CARGO_BIN_EXE_phr")).unwrap();
    let part = b"UTF-8</activeCodePage>";
    assert!(exe.windows(part.len()).any(|w| w == part));
}
