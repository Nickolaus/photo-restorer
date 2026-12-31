//! Regression check on your own slides: process them and compare every measured value and warning
//! with the values saved earlier. `mise run eval-real`
//!
//! usage: eval_real [RUN] [--fresh] [--save REASON]
//!
//! RUN (default testdata/real-run) is a folder that holds a config, for example made with
//! `phr -c testdata/real-run/config.toml init --input <slides>`. git ignores everything in
//! testdata/. The first run needs `--save`: it writes RUN/baseline.json, which later runs are
//! compared with. RUN/report.json holds the result of the last run; there is none if it failed, unless
//! RUN/config.toml could not be read. A run that could judge adds a line to RUN/history.jsonl. A
//! save adds two: "saving" with the reason, then "saved" once the baseline is replaced.
//!
//! Exit code 0: nothing moved. 1: a value moved or a slide is new, which a change must explain. 2:
//! no verdict (stale cache, missing slide, no baseline, the run failed).
//!
//! A number counts as moved when it changes by more than 1 % of the saved value plus 0.0001. The
//! Lab values of the color step are rounded to 0.01 and may also move by that last digit: the step
//! gets the picture from memory or, if the GPU stage is cached, from its 16-bit file. Everything
//! else must be equal, so a warning that quotes a number is reported even if the number itself
//! moved less. Times and parameters are not compared: parameters show in the values they change.
//!
//! Stale cache: the cache follows the `VERSION` of a step, not its code. After an edit without a
//! new `VERSION`, results of the older code would pass as unchanged. So the code each `VERSION` ran
//! with is recorded per slide in the work_dir, next to the cache, and a run with other code is
//! refused, as is a cache that `phr run` made before. `--fresh` processes everything again.
//! Not noticed: a `phr run` with the same config in between, and code that was edited while a run was
//! killed, if the edit is undone before the next one. The code of a step is its file, the crates it computes
//! with and Cargo.lock; comments count too. Not covered: `pipeline.rs`, which only queues images.
//!
//! RUN/patches.toml is optional and names things that are white, gray or black in reality:
//!
//! ```toml
//! [[patch]]
//! slide = "Box 1/0001.jpg"
//! name = "shirt"
//! box = [0.40, 0.55, 0.43, 0.60]   # left, top, right, bottom as fractions of the result
//! ```
//!
//! With `neutral = false` it may be any area to watch, such as a face or a dark room; it is then
//! left out of the mean chroma of the neutral patches.
//!
//! Their mean color in the JPEG result is compared like the other values. The color step chooses
//! the pixels it takes for neutral itself, so its own values do not show a wrong choice; these do.

use phr_app::items::{Item, discover};
use phr_app::pipeline::{Manifest, finish, gpu, prepare};
use phr_app::util::{outside_input, write_json};
use phr_core::config::Config;
use phr_core::steps::{border, color, denoise, dust, faces, inpaint};
use phr_imaging::buffer::Rgb32;
use phr_imaging::color::rgb_to_lab_px;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

type Result<T> = std::result::Result<T, String>;
/// The compared values of one slide.
type Values = BTreeMap<String, Value>;
type Slides = BTreeMap<String, Values>;

const USAGE: &str = "usage: eval_real [RUN] [--fresh] [--save REASON]";

/// `None` if there is no such file.
fn read<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let error = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map(Some).map_err(|e| error(&e)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(error(&e)),
    }
}

// ---------------------------------------------------------------------- values

fn flatten(v: &Value, key: String, out: &mut Values) {
    match v {
        Value::Object(m) if !m.is_empty() => {
            for (k, x) in m {
                flatten(x, format!("{key}.{k}"), out);
            }
        }
        Value::Array(a) if !a.is_empty() => {
            for (i, x) in a.iter().enumerate() {
                flatten(x, format!("{key}[{i}]"), out);
            }
        }
        _ => {
            out.insert(key, v.clone());
        }
    }
}

/// The status, the metrics and warnings of each step, and what is odd about the original.
fn values(m: &Manifest) -> Values {
    let mut out = Values::from([("status".into(), json!(m.status))]);
    let source: Vec<_> = m
        .warnings
        .iter()
        .filter(|w| w.starts_with("source: "))
        .collect();
    for (i, w) in source.iter().enumerate() {
        out.insert(format!("source.warnings[{i}]"), json!(w));
    }
    for (name, s) in &m.steps {
        flatten(&s.metrics, name.clone(), &mut out);
        for (i, w) in s.warnings.iter().enumerate() {
            out.insert(format!("{name}.warnings[{i}]"), json!(w));
        }
    }
    out
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patches {
    patch: Vec<Patch>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Patch {
    slide: String,
    name: String,
    #[serde(rename = "box")]
    area: [f64; 4],
    /// white, gray or black in reality; otherwise an area to watch
    #[serde(default = "yes")]
    neutral: bool,
}

fn yes() -> bool {
    true
}

/// Mean L*, a*, b* of the box, rounded to 0.1: finer steps would report every patch after any small
/// change elsewhere in the picture.
fn mean_lab(img: &Rgb32, p: &Patch) -> Result<[f64; 3]> {
    let (w, h) = img.dims();
    let px = |f: f64, n: usize| (f * n as f64) as usize;
    let [x0, y0, x1, y1] = p.area;
    let (xs, ys) = (px(x0, w)..px(x1, w), px(y0, h)..px(y1, h));
    if p.area.iter().any(|f| !(0.0..=1.0).contains(f)) || xs.is_empty() || ys.is_empty() {
        let (slide, name) = (&p.slide, &p.name);
        return Err(format!(
            "patches.toml: {slide} {name}: empty box or not from 0 to 1"
        ));
    }
    let n = (xs.len() * ys.len()) as f64;
    let mut sum = [0f64; 3];
    for y in ys {
        for x in xs.clone() {
            let lab = rgb_to_lab_px(img.px(x, y));
            for (s, v) in sum.iter_mut().zip(lab) {
                *s += v as f64;
            }
        }
    }
    Ok(sum.map(|s| (s / n * 10.0).round() / 10.0))
}

/// Add the patches to the values of the slides.
fn measure(patches: &Patches, jpegs: &BTreeMap<String, PathBuf>, now: &mut Slides) -> Result<()> {
    let mut by_slide: BTreeMap<&str, Vec<&Patch>> = BTreeMap::new();
    for p in &patches.patch {
        by_slide.entry(&p.slide).or_default().push(p);
    }
    for (slide, patches) in by_slide {
        let (Some(jpeg), Some(values)) = (jpegs.get(slide), now.get_mut(slide)) else {
            return Err(format!("patches.toml: {slide} has no JPEG result"));
        };
        let (img, _) = phr_io::read_image(jpeg).map_err(|e| e.to_string())?;
        for p in patches {
            for (c, v) in ["L", "a", "b"].iter().zip(mean_lab(&img, p)?) {
                let kind = if p.neutral { "patch" } else { "area" };
                let key = format!("{kind}.{}.{c}", p.name);
                if values.insert(key, json!(v)).is_some() {
                    return Err(format!("patches.toml: {slide} {}: given twice", p.name));
                }
            }
        }
    }
    Ok(())
}

/// How far the patches are from gray: number, mean chroma, mean a*, mean b*. `None` without any.
fn cast(slides: &Slides) -> Option<[f64; 4]> {
    let mut ab = Vec::new();
    for values in slides.values() {
        for (key, a) in values {
            let name = key
                .strip_prefix("patch.")
                .and_then(|k| k.strip_suffix(".a"));
            let b = name.and_then(|n| values.get(&format!("patch.{n}.b")));
            if let (Some(a), Some(b)) = (a.as_f64(), b.and_then(Value::as_f64)) {
                ab.push((a, b));
            }
        }
    }
    let n = ab.len() as f64;
    let mean =
        |f: fn(&(f64, f64)) -> f64| (ab.iter().map(f).sum::<f64>() / n * 100.0).round() / 100.0;
    (!ab.is_empty()).then(|| [n, mean(|p| p.0.hypot(p.1)), mean(|p| p.0), mean(|p| p.1)])
}

// ---------------------------------------------------------------------- comparison

fn moved(key: &str, was: Option<&Value>, is: Option<&Value>) -> bool {
    let lab = key.starts_with("color.cast_") || key.starts_with("color.color_bands_after.");
    let last_digit = if lab { 0.015 } else { 0.0 };
    match (was.and_then(Value::as_f64), is.and_then(Value::as_f64)) {
        (Some(x), Some(y)) => (x - y).abs() > (0.01 * x.abs() + 1e-4).max(last_digit),
        _ => was != is,
    }
}

#[derive(Default)]
struct Diff {
    /// slide, key, saved value, value now
    changes: Vec<(String, String, Value, Value)>,
    missing: Vec<String>,
    new: Vec<String>,
}

impl Diff {
    fn between(base: &Slides, now: &Slides) -> Diff {
        let not_in = |a: &Slides, b: &Slides| {
            let missing = a.keys().filter(|k| !b.contains_key(*k));
            missing.cloned().collect::<Vec<_>>()
        };
        let mut changes = Vec::new();
        for (slide, was) in base {
            let Some(is) = now.get(slide) else { continue };
            for key in was.keys().chain(is.keys()).collect::<BTreeSet<_>>() {
                let (x, y) = (was.get(key), is.get(key));
                if moved(key, x, y) {
                    let value = |v: Option<&Value>| v.cloned().unwrap_or("nothing".into());
                    changes.push((slide.clone(), key.clone(), value(x), value(y)));
                }
            }
        }
        Diff {
            changes,
            missing: not_in(base, now),
            new: not_in(now, base),
        }
    }

    fn slides_moved(&self) -> usize {
        self.changes
            .iter()
            .map(|c| &c.0)
            .collect::<BTreeSet<_>>()
            .len()
    }

    fn verdict(&self) -> (&'static str, u8) {
        if !self.missing.is_empty() {
            ("no verdict: slides are missing", 2)
        } else if !self.changes.is_empty() || !self.new.is_empty() {
            ("changed", 1)
        } else {
            ("unchanged", 0)
        }
    }

    fn print(&self) {
        for s in &self.missing {
            println!("{s}: missing");
        }
        for s in &self.new {
            println!("{s}: new");
        }
        let mut per_step: BTreeMap<&str, usize> = BTreeMap::new();
        let mut last = "";
        for (slide, key, x, y) in &self.changes {
            if slide != last {
                println!("{slide}:");
                last = slide;
            }
            println!("  {key}: {x} -> {y}");
            let step = key.split(['.', '[']).next().unwrap_or(key);
            *per_step.entry(step).or_default() += 1;
        }
        if !per_step.is_empty() {
            println!("moved values per step: {per_step:?}");
        }
    }
}

// ---------------------------------------------------------------------- code behind the cache

struct Code {
    step: &'static str,
    version: &'static str,
    sha256: String,
}

fn hash_files(path: &Path, hash: &mut Sha256) -> std::io::Result<()> {
    if path.is_dir() {
        let mut entries = std::fs::read_dir(path)?
            .map(|e| Ok(e?.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        entries.sort();
        return entries.iter().try_for_each(|p| hash_files(p, hash));
    }
    let data = std::fs::read(path)?;
    hash.update(path.file_name().unwrap_or_default().as_encoded_bytes());
    hash.update((data.len() as u64).to_le_bytes());
    hash.update(data);
    Ok(())
}

/// `VERSION` and code of every step and stage.
fn current_code() -> Result<Vec<Code>> {
    const INFER: &str = "phr-infer/src";
    const IO: &str = "phr-io/src";
    // the stages pass images between the crates and open the models
    const STAGE: &[&str] = &[IO, "phr-app/src/engine.rs"];
    let steps: [(&str, &str, &str, &[&str]); 10] = [
        (
            "dust",
            dust::VERSION,
            "phr-core/src/steps/dust.rs",
            // it leaves out faces, but faces::VERSION is not in its cache key
            &[INFER, IO, "phr-core/src/steps/faces.rs"],
        ),
        (
            "inpaint",
            inpaint::VERSION,
            "phr-core/src/steps/inpaint.rs",
            &[INFER],
        ),
        (
            "denoise",
            denoise::VERSION,
            "phr-core/src/steps/denoise.rs",
            &[INFER],
        ),
        (
            "border",
            border::VERSION,
            "phr-core/src/steps/border.rs",
            &[],
        ),
        ("color", color::VERSION, "phr-core/src/steps/color.rs", &[]),
        (
            "faces",
            faces::VERSION,
            "phr-core/src/steps/faces.rs",
            &[INFER],
        ),
        (
            "export",
            phr_app::export::VERSION,
            "phr-app/src/export.rs",
            &[IO],
        ),
        (
            "prepare stage",
            prepare::VERSION,
            "phr-app/src/pipeline/prepare.rs",
            STAGE,
        ),
        (
            "gpu stage",
            gpu::VERSION,
            "phr-app/src/pipeline/gpu.rs",
            STAGE,
        ),
        (
            "finish stage",
            finish::VERSION,
            "phr-app/src/pipeline/finish.rs",
            STAGE,
        ),
    ];
    let shared = [
        "phr-imaging/src",
        "phr-core/src/metrics.rs",
        "phr-core/src/units.rs",
        "../Cargo.lock",
    ];
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).with_file_name("");
    let code = |(step, version, file, uses): (_, _, &str, &[&str])| {
        let mut hash = Sha256::new();
        for f in [file].iter().chain(uses).chain(&shared) {
            let f = crates.join(f);
            hash_files(&f, &mut hash).map_err(|e| format!("{}: {e}", f.display()))?;
        }
        let sha256 = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        Ok(Code {
            step,
            version,
            sha256,
        })
    };
    steps.into_iter().map(code).collect()
}

/// Which code made the cache of each slide: id, step and `VERSION`, hash.
type Recorded = BTreeMap<String, BTreeMap<String, String>>;

/// In place of the hash while a `--fresh` run has not finished: part of the cache may be older.
const UNFINISHED: &str = "unfinished";

fn name(c: &Code) -> String {
    format!("{} {}", c.step, c.version)
}

/// The steps and versions whose cached result may be from other code. `None`: the slide has a cache
/// that nothing is recorded about.
fn stale(recorded: Option<&BTreeMap<String, String>>, code: &[Code]) -> Vec<String> {
    let other = |c: &&Code| match recorded {
        Some(r) => r.get(&name(c)).is_some_and(|sha256| *sha256 != c.sha256),
        None => true,
    };
    code.iter().filter(other).map(name).collect()
}

fn record(recorded: &mut Recorded, id: &str, code: &[Code], unfinished: bool) {
    let of_slide = recorded.entry(id.to_string()).or_default();
    for c in code {
        let sha256 = if unfinished { UNFINISHED } else { &c.sha256 };
        of_slide.insert(name(c), sha256.into());
    }
}

// ---------------------------------------------------------------------- run

/// Process the slides with `phr run`. A failed image is no error here: its status is compared.
fn process(config: &Path, fresh: bool, images: usize) -> Result<()> {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
    let mut phr = Command::new("cargo");
    phr.args(["run", "-q", "--release", "-p", "phr-cli", "--manifest-path"]);
    phr.arg(workspace)
        .arg("--")
        .arg("-c")
        .arg(config)
        .arg("run");
    if fresh {
        phr.arg("--force");
    }
    let out = phr.stderr(Stdio::inherit()).output();
    let out = out.map_err(|e| format!("cargo: {e}"))?;
    let summary: Value = serde_json::from_slice(&out.stdout).unwrap_or_default();
    if !matches!(out.status.code(), Some(0 | 1)) || summary["images"] != json!(images) {
        return Err(format!("`phr run` did not finish ({})", out.status));
    }
    Ok(())
}

fn git(args: &[&str]) -> Option<String> {
    let mut git = Command::new("git");
    let out = git
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    out.status.success().then_some(text)
}

#[derive(Debug, PartialEq)]
struct Args {
    run: PathBuf,
    fresh: bool,
    save: Option<String>,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Args> {
    let (mut run, mut fresh, mut save) = (None, false, None);
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--fresh" => fresh = true,
            "--save" => {
                let reason = args
                    .next()
                    .filter(|r| !r.trim().is_empty() && !r.starts_with("--"));
                save = Some(reason.ok_or("--save needs the reason, for the history")?);
            }
            _ if a.starts_with('-') || run.is_some() => return Err(USAGE.into()),
            _ => run = Some(PathBuf::from(a)),
        }
    }
    let run = run.unwrap_or_else(|| "testdata/real-run".into());
    Ok(Args { run, fresh, save })
}

/// Remove what an earlier run wrote, so that it cannot be taken for a result of this one.
fn remove(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("{}: {e}", path.display()))
        }
        _ => Ok(()),
    }
}

fn open_log(path: &Path) -> Result<File> {
    let log = File::options()
        .create(true)
        .read(true)
        .append(true)
        .open(path);
    log.map_err(|e| format!("{}: {e}", path.display()))
}

/// Starts a new line if the last one is incomplete, because the disk was full or the run was killed.
fn append(log: &mut File, line: &Value) -> Result<()> {
    let mut add = || {
        let mut last = *b"\n";
        if log.seek(SeekFrom::End(0))? > 0 {
            log.seek(SeekFrom::End(-1))?;
            log.read_exact(&mut last)?;
        }
        let start = if last == *b"\n" { "" } else { "\n" };
        log.write_all(format!("{start}{line}\n").as_bytes())
    };
    add().map_err(|e: std::io::Error| format!("history.jsonl: {e}"))
}

/// The history gets the reason before the baseline is replaced, and "saved" only after it.
fn save(log: &mut File, report: &Value, baseline: &Path, now: &Slides) -> Result<()> {
    let mut saving = report.clone();
    saving["verdict"] = json!("saving");
    append(log, &saving)?;
    write_json(baseline, now).map_err(|e| e.to_string())?;
    append(log, &json!({"verdict": "saved", "at": report["at"]}))
        .map_err(|e| format!("the baseline is saved, but the history does not say so: {e}"))
}

fn check(args: &Args) -> Result<u8> {
    let file = |name: &str| args.run.join(name);
    let error = |e: phr_io::IoError| e.to_string();
    let config = std::path::absolute(file("config.toml")).map_err(|e| e.to_string())?;
    let cfg = Config::load(&config).map_err(|e| e.to_string())?;
    let history = file("history.jsonl");
    outside_input(&history, cfg.input_dir.as_deref()).map_err(error)?;
    remove(&file("report.json"))?;
    let base: Option<Slides> = read(&file("baseline.json"))?;
    if base.is_none() && args.save.is_none() {
        return Err("no baseline.json yet: the first run needs `--save REASON`".into());
    }
    let patches: Patches = match std::fs::read_to_string(file("patches.toml")) {
        Ok(text) => toml::from_str(&text).map_err(|e| format!("patches.toml: {e}"))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Patches::default(),
        Err(e) => return Err(format!("patches.toml: {e}")),
    };
    let found = discover(&cfg);
    if let Some(s) = found.skipped.first() {
        return Err(format!("not every slide can be read: {s}"));
    }

    // before the work: a baseline is not saved without its reason
    let mut log = open_log(&history)?;

    let code_file = cfg.work_dir.join("eval_code.json");
    let mut recorded: Recorded = read(&code_file)?.unwrap_or_default();
    let code = current_code()?;
    let mut old = BTreeSet::new();
    for item in &found.items {
        let id = item.id.as_str();
        if recorded.contains_key(id) || cfg.work_dir.join(id).exists() {
            old.extend(stale(recorded.get(id), &code));
        }
        record(&mut recorded, id, &code, args.fresh);
    }
    if !args.fresh && !old.is_empty() {
        let old = Vec::from_iter(old).join(", ");
        return Err(format!(
            "the cache may be from other code of: {old}.\nRaise VERSION there if results can \
             change, else run again with --fresh"
        ));
    }
    write_json(&code_file, &recorded).map_err(error)?;
    let manifest = |item: &Item| cfg.manifest_dir.join(format!("{}.json", item.id));
    for item in &found.items {
        remove(&manifest(item))?;
    }
    let processed = process(&config, args.fresh, found.items.len());
    let same = |(a, b): (&Code, &Code)| a.sha256 == b.sha256;
    if !code.iter().zip(&current_code()?).all(same) {
        for item in &found.items {
            record(&mut recorded, item.id.as_str(), &code, true);
        }
        write_json(&code_file, &recorded).map_err(error)?;
        return Err("the code was edited during the run: run again with --fresh".into());
    }
    processed?;

    let (mut now, mut jpegs) = (Slides::new(), BTreeMap::new());
    for item in &found.items {
        let (path, id) = (manifest(item), item.id.as_str());
        let m: Manifest = read(&path)?.ok_or_else(|| format!("{}: missing", path.display()))?;
        if args.fresh && m.status == "ok" {
            // all of its cache is new
            recorded.remove(id);
            record(&mut recorded, id, &code, false);
        }
        now.insert(item.rel.clone(), values(&m));
        if let Some(jpeg) = m.outputs.iter().find(|o| o.ends_with(".jpg")) {
            jpegs.insert(item.rel.clone(), PathBuf::from(jpeg));
        }
    }
    write_json(&code_file, &recorded).map_err(error)?;
    measure(&patches, &jpegs, &mut now)?;

    let mut diff = base
        .as_ref()
        .map(|b| Diff::between(b, &now))
        .unwrap_or_default();
    let (verdict, exit) = match &args.save {
        None => {
            diff.print();
            diff.verdict()
        }
        Some(_) => {
            let bad = now.iter().find(|(_, v)| v["status"] != "ok");
            if let Some((slide, _)) = bad {
                return Err(format!("not saved: {slide} failed"));
            }
            // the values may move, that is why they are saved; but a slide must not get lost unseen
            diff.changes.clear();
            diff.print();
            ("saved", 0)
        }
    };
    if let Some([n, chroma, a, b]) = cast(&now) {
        let was = base.as_ref().and_then(cast);
        let was = was.map_or(String::new(), |w| format!(" (saved: {})", w[1]));
        println!("neutral patches: {n}, mean chroma {chroma}{was}, mean a {a:+} b {b:+}");
    }
    let moved = diff.slides_moved();
    println!("{verdict}: {} slides, {moved} with moved values", now.len());

    let versions: BTreeMap<_, _> = code.iter().map(|c| (c.step, c.version)).collect();
    let dirty = git(&[
        "status",
        "--porcelain",
        "--",
        "..",
        "../../Cargo.toml",
        "../../Cargo.lock",
    ]);
    let mut report = json!({
        "at": jiff::Timestamp::now().strftime("%FT%TZ").to_string(),
        "verdict": verdict,
        "exit": exit,
        "reason": args.save,
        "fresh": args.fresh,
        "commit": git(&["rev-parse", "--short", "HEAD"]),
        "dirty": dirty.map(|d| !d.is_empty()),
        "versions": versions,
        "slides": now.len(),
        "moved": moved,
        "missing": diff.missing,
        "new": diff.new,
        "patches": cast(&now).map(|[n, chroma, a, b]| json!({"n": n, "chroma": chroma, "a": a, "b": b})),
    });
    if args.save.is_some() {
        save(&mut log, &report, &file("baseline.json"), &now)?;
    } else if exit != 2 {
        append(&mut log, &report)?;
    }
    let change = |(slide, key, x, y): &(String, String, Value, Value)| json!({"slide": slide, "key": key, "from": x, "to": y});
    report["changes"] = diff.changes.iter().map(change).collect();
    write_json(&file("report.json"), &report).map_err(error)?;
    Ok(exit)
}

fn main() -> ExitCode {
    let result = parse(std::env::args().skip(1)).and_then(|a| check(&a));
    ExitCode::from(result.unwrap_or_else(|e| {
        eprintln!("no verdict: {e}");
        2
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slides(v: Value) -> Slides {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn small_moves_are_tolerated() {
        let base = slides(json!({"a": {"x": 1.0, "k": "low"}, "b": {"x": 2.0}}));
        let same = slides(json!({"a": {"x": 1.005, "k": "low"}, "b": {"x": 2.0}}));
        assert_eq!(Diff::between(&base, &same).verdict().1, 0);
        let other = slides(json!({"a": {"x": 1.2, "k": "high"}, "b": {"x": 2.0, "y": 1}}));
        let d = Diff::between(&base, &other);
        assert_eq!(
            (d.verdict().1, d.changes.len(), d.slides_moved()),
            (1, 3, 2)
        );
        assert_eq!(
            d.changes[2],
            ("b".into(), "y".into(), json!("nothing"), json!(1))
        );
        let null = slides(json!({"a": {"x": 1.0, "k": "low", "n": null}, "b": {"x": 2.0}}));
        assert_eq!(Diff::between(&base, &null).verdict().1, 1);
    }

    #[test]
    fn empty_lists_are_values_too() {
        let mut v = Values::new();
        flatten(&json!({"a": [], "b": [1], "c": {}}), "faces".into(), &mut v);
        let all = json!({"faces.a": [], "faces.b[0]": 1, "faces.c": {}});
        assert_eq!(json!(v), all);
    }

    #[test]
    fn the_last_digit_of_lab_values_may_flip() {
        let moved = |key, was: f64, is: f64| moved(key, Some(&json!(was)), Some(&json!(is)));
        let lab = "color.cast_bands_after.mids.a";
        assert!(!moved(lab, -0.36, -0.35));
        assert!(moved(lab, -0.36, -0.34));
        assert!(moved("color.black_point[0]", 0.035, 0.045));
    }

    #[test]
    fn a_new_slide_is_a_change_a_missing_one_no_verdict() {
        let one = slides(json!({"a": {}}));
        let two = slides(json!({"a": {}, "b": {}}));
        assert_eq!(Diff::between(&one, &two).verdict().1, 1);
        assert_eq!(Diff::between(&two, &one).verdict().1, 2);
    }

    #[test]
    fn the_history_says_saved_only_after_the_baseline_is() {
        let dir = tempfile::tempdir().unwrap();
        let (history, baseline) = (dir.path().join("h"), dir.path().join("b"));
        let mut log = open_log(&history).unwrap();
        let mut verdicts = |baseline: &Path| {
            let report = json!({"verdict": "saved", "reason": "why", "at": "now"});
            let result = save(&mut log, &report, baseline, &Slides::new());
            let text = std::fs::read_to_string(&history).unwrap();
            let line = |l| serde_json::from_str::<Value>(l).unwrap()["verdict"].clone();
            (result.is_ok(), Vec::from_iter(text.lines().map(line)))
        };
        // a folder in its place: the baseline cannot be written
        std::fs::create_dir_all(baseline.join("x")).unwrap();
        assert_eq!(verdicts(&baseline), (false, vec![json!("saving")]));
        let all = ["saving", "saving", "saved"].map(|v| json!(v)).to_vec();
        assert_eq!(verdicts(&dir.path().join("free")), (true, all));
    }

    #[test]
    fn an_incomplete_line_does_not_spoil_the_next_one() {
        let dir = tempfile::tempdir().unwrap();
        let history = dir.path().join("h");
        std::fs::write(&history, "{\"verdict\": \"unch").unwrap();
        let mut log = open_log(&history).unwrap();
        let line = json!({"verdict": "changed"});
        append(&mut log, &line).unwrap();
        append(&mut log, &line).unwrap();
        let text = std::fs::read_to_string(&history).unwrap();
        let line = line.to_string();
        assert_eq!(Vec::from_iter(text.lines().skip(1)), [&line, &line]);
    }

    #[test]
    fn patches_are_measured_on_the_result() {
        let dir = tempfile::tempdir().unwrap();
        let jpeg = dir.path().join("a.png");
        let file = image_file(&jpeg);
        let patch = |slide: &str, area| Patch {
            slide: slide.into(),
            name: "shirt".into(),
            area,
            neutral: true,
        };
        let run = |patch: Vec<Patch>| {
            let mut now = slides(json!({"a.jpg": {}}));
            let jpegs = BTreeMap::from([("a.jpg".to_string(), file.clone())]);
            measure(&Patches { patch }, &jpegs, &mut now).map(|()| now)
        };
        let now = run(vec![patch("a.jpg", [0.5, 0.0, 1.0, 1.0])]).unwrap();
        assert_eq!(now["a.jpg"]["patch.shirt.L"], json!(100.0));
        assert_eq!(cast(&now), Some([1.0, 0.0, 0.0, 0.0]));
        let watched = Patch {
            neutral: false,
            ..patch("a.jpg", [0.5, 0.0, 1.0, 1.0])
        };
        let now = run(vec![watched]).unwrap();
        assert_eq!(now["a.jpg"]["area.shirt.L"], json!(100.0));
        assert_eq!(
            cast(&now),
            None,
            "a watched area says nothing about the cast"
        );
        assert!(run(vec![patch("b.jpg", [0.0, 0.0, 1.0, 1.0])]).is_err());
        assert!(run(vec![patch("a.jpg", [0.5, 0.0, 0.5, 1.0])]).is_err());
        assert!(run(vec![patch("a.jpg", [f64::NAN, 0.0, 1.0, 1.0])]).is_err());
        assert!(run(vec![patch("a.jpg", [0.0, 0.0, 40.0, 20.0])]).is_err());
        let twice = || patch("a.jpg", [0.0, 0.0, 1.0, 1.0]);
        assert!(run(vec![twice(), twice()]).is_err());
    }

    /// Left half black, right half white.
    fn image_file(path: &Path) -> PathBuf {
        let white = phr_imaging::buffer::Mask::from_fn(40, 20, |x, _| [x >= 20]);
        phr_io::write_mask(path, &white).unwrap();
        path.to_path_buf()
    }

    #[test]
    fn edited_code_needs_a_new_version() {
        let code = |version, sha256: &str| {
            let sha256 = sha256.to_string();
            [Code {
                step: "color",
                version,
                sha256,
            }]
        };
        let mut r = Recorded::new();
        let stale = |r: &Recorded, code: &[Code]| stale(r.get("a"), code);
        // a cache made by `phr run`
        assert_eq!(stale(&r, &code("1", "x")), ["color 1"]);
        record(&mut r, "a", &code("1", "x"), false);
        assert!(stale(&r, &code("1", "x")).is_empty());
        assert_eq!(stale(&r, &code("1", "y")), ["color 1"]);
        assert!(stale(&r, &code("2", "y")).is_empty());
        // an interrupted --fresh run: no code can be trusted
        record(&mut r, "a", &code("1", "y"), true);
        assert_eq!(stale(&r, &code("1", "x")), ["color 1"]);
        assert_eq!(stale(&r, &code("1", "y")), ["color 1"]);
    }

    #[test]
    fn every_step_has_code() {
        let code = current_code().unwrap();
        let hashes: BTreeSet<_> = code.iter().map(|c| &c.sha256).collect();
        assert_eq!(hashes.len(), 10);
    }

    #[test]
    fn arguments() {
        let parse = |s: &str| parse(s.split_whitespace().map(String::from));
        let a = parse("").unwrap();
        assert_eq!(
            (a.run, a.fresh, a.save),
            ("testdata/real-run".into(), false, None)
        );
        let a = parse("box --save why --fresh").unwrap();
        assert_eq!(
            (a.run, a.fresh, a.save),
            ("box".into(), true, Some("why".into()))
        );
        assert!(parse("--save").is_err());
        assert!(parse("--save --fresh").is_err());
        assert!(parse("--sav why").is_err());
        assert!(parse("a b").is_err());
    }
}
