//! Pipeline runner.
//!
//! Steps (fixed order) and the stage they run in:
//!
//!   prepare (CPU, parallel workers): hash + optional backup of the original, dust detection → mask
//!   gpu     (one thread, owns the models): inpaint (LaMa/Telea), denoise (SCUNet/DRUNet/NL-means)
//!           (blending and writing the checkpoint are left to the finish workers)
//!   finish  (CPU, parallel workers): scan border trim, color correction, faces (optional), export, review sheet
//!
//! The stages are streamed: images flow through bounded queues, so the GPU works on one image
//! while the CPU prepares the next and finishes the previous one.
//!
//! Every stage is cached by a key chained from the source hash and the effective parameters
//! (+ algorithm versions + model hashes). Re-running after changing e.g. color settings only
//! re-runs the finish stage. Dust removal and denoising happen before color correction so that
//! tuning color, the most frequently adjusted step, never repeats the expensive GPU work. If
//! `phr clean` has deleted the checkpoint, that work is only repeated when a later stage has to run.
//!
//! A stage leaves a JSON file with its key. It is removed before the stage writes anything else
//! and written last, so it never vouches for files of another run.
//!
//! What the stages do to an image lives in `prepare`, `gpu` and `finish`, each with a `VERSION`.
//! This file only queues images and records results; keep image processing out of it.

pub mod finish;
pub mod gpu;
mod memory;
pub mod prepare;
mod space;

use crate::awake::Awake;
use crate::control::{self, EVENTS_VERSION, Events};
use crate::engine::Engine;
use crate::export::{files_in_use, output_collisions};
use crate::feedback;
use crate::items::Item;
use crate::models::{self, Model};
use crate::review;
use crate::util::{read_json, secs, write_json};
use crossbeam_channel::bounded;
use memory::{Memory, Reserved};
use phr_core::config::{Config, Steps};
use phr_core::steps::denoise::ModelOutcome;
use phr_imaging::buffer::{Mask, Rgb32};
use phr_io::ImageInfo;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
pub use space::free_space;
use space::{Room, Space};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// One step's record in the stage files and the manifest.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StepEntry {
    pub params: Value,
    pub metrics: Value,
    #[serde(default)]
    pub warnings: Vec<String>,
    pub seconds: f64,
}

impl StepEntry {
    fn new(
        params: &impl Serialize,
        metrics: &impl Serialize,
        warnings: Vec<String>,
        t: Instant,
    ) -> Self {
        Self {
            params: json!(params),
            metrics: json!(metrics),
            warnings,
            seconds: secs(t),
        }
    }
}

/// `source.json`: the original as it was last hashed.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SourceInfo {
    path: String,
    rel: String,
    bytes: u64,
    mtime_ns: i128,
    sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    backup: Option<String>,
}

/// `dust.json`, the result of the prepare stage; the mask is `dust_mask.png`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct DustFile {
    key: String,
    #[serde(flatten)]
    entry: StepEntry,
}

/// `gpu.json`; the picture is `checkpoint.tif`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct GpuFile {
    key: String,
    /// key of the prepare stage this result was made from
    #[serde(default)]
    after: String,
    #[serde(default)]
    steps: BTreeMap<String, StepEntry>,
    /// nothing was changed: there is no checkpoint, the next stage reads the original
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    checkpoint_is_source: bool,
}

/// `finish.json`
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct FinishFile {
    key: String,
    /// key of the GPU stage this result was made from
    #[serde(default)]
    after: String,
    #[serde(default)]
    steps: BTreeMap<String, StepEntry>,
    /// what is odd about the original file
    #[serde(default)]
    source_warnings: Vec<String>,
    #[serde(default)]
    outputs: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Cached {
    pub prepare: usize,
    pub gpu: usize,
    pub finish: usize,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub images: usize,
    /// images left as they are, because their result is approved
    pub approved: usize,
    /// images whose result is complete after this run
    pub ok: usize,
    /// their ids
    #[serde(skip)]
    pub finished: BTreeSet<String>,
    pub errors: BTreeMap<String, String>,
    pub with_warnings: Vec<String>,
    pub cached: Cached,
    pub seconds: f64,
    pub overview_sheets: Vec<String>,
    pub device: String,
    pub providers: BTreeMap<String, String>,
    pub config: String,
    pub tool_version: &'static str,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub interrupted: bool,
    /// why the run ended early by itself: a drive is almost full, or its progress cannot be written
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// Result of the GPU stage that still has to be blended and written (see `Run::save_gpu`).
struct UnsavedGpu {
    /// the picture without dust, if there was any
    img: Option<Rgb32>,
    /// model output and the seconds it took
    denoised: Option<(ModelOutcome, f64)>,
    result: GpuFile,
}

/// An image travelling through the stages, with what is already in memory.
struct Job {
    item: Item,
    steps: Steps,
    /// folder of this image in work_dir
    wd: PathBuf,
    original: Option<Arc<Rgb32>>,
    info: Option<ImageInfo>,
    mask: Option<Mask>,
    unsaved: Option<UnsavedGpu>,
    checkpoint: Option<Rgb32>,
    dust_key: String,
    gpu_key: String,
    gpu_cached: bool,
    /// share of the memory for originals, given back when the image is done
    reserved: Option<Reserved>,
    /// share of the disk space, reserved before the first file is written
    room: Option<Room>,
}

impl Job {
    fn load_original(&mut self) -> Result<Arc<Rgb32>, String> {
        if self.original.is_none() {
            let (img, info) = phr_io::read_image(&self.item.src).map_err(|e| e.to_string())?;
            self.original = Some(Arc::new(img));
            self.info = Some(info);
        }
        Ok(self.original.clone().expect("loaded"))
    }

    /// Fill `mask` from the file of the prepare stage. It has the size of the original.
    fn load_mask(&mut self) -> Result<(), String> {
        if self.mask.is_none() {
            let size = self.load_original()?.dims();
            let mask = phr_io::read_mask(&self.wd.join("dust_mask.png"));
            if mask.as_ref().map(Mask::dims).ok() != Some(size) {
                return Err(damaged("dust mask", &self.wd.join("dust.json")));
            }
            self.mask = mask.ok();
        }
        Ok(())
    }
}

/// Forget the result of a stage, before it is made again.
pub(crate) fn forget(meta: &Path) -> Result<(), String> {
    match std::fs::remove_file(meta) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("{}: {e}", meta.display()))
        }
        _ => Ok(()),
    }
}

/// Message for an unusable file of the cache. The stage that wrote it runs again next time.
fn damaged(what: &str, meta: &Path) -> String {
    match forget(meta) {
        Ok(()) => format!("the cached {what} is damaged: the next run makes a new one"),
        Err(e) => format!("the cached {what} is damaged: {e}"),
    }
}

/// Shared run state.
struct Run<'a> {
    cfg: &'a Config,
    engine: &'a Engine,
    opt: &'a RunOptions<'a>,
    errors: Mutex<BTreeMap<String, String>>,
    cached: Mutex<Cached>,
    providers: Mutex<BTreeMap<String, String>>,
    fingerprints: Mutex<BTreeMap<&'static str, Option<String>>>,
    memory: Memory,
    space: Space,
    /// why no further image is started: a drive is almost full, or nobody can see the progress
    stopped: OnceLock<String>,
    /// number of crops LaMa is opened for: the most any image wants
    lama_batch: usize,
    /// images this run got to, and whether their result is missing or outdated
    started: Mutex<BTreeMap<String, bool>>,
    /// Images whose feedback could not be read. They may be approved, which only counts together with
    /// their manifest, so that stays as it is.
    unclear: Mutex<BTreeSet<String>>,
    done: AtomicUsize,
    /// Images with a result or an error, as the events count them.
    settled: Mutex<usize>,
    total: usize,
    events: Events,
}

impl Run<'_> {
    fn log(&self, line: String) {
        (self.opt.log)(line);
    }

    fn cancelled(&self) -> bool {
        control::cancelled(&self.opt.cancel, &self.cfg.work_dir) || self.stopped.get().is_some()
    }

    /// Start no further image. Returns the reason of the first image that stopped the run: as an
    /// error of a stage it is none of the image, see [`Self::stage`].
    fn stop(&self, why: String) -> String {
        if self.stopped.set(why.clone()).is_ok() {
            self.log(format!("  {why}"));
        }
        self.stopped.get().cloned().unwrap_or(why)
    }

    /// Reserve disk space for the files of `item`, unless that is done. The error is the reason to
    /// stop the run: see [`Self::stage`].
    fn reserve_room(&self, item: &Item, room: &mut Option<Room>) -> Result<(), String> {
        if room.is_none() {
            let reserved = self.space.reserve(item.id.as_str(), self.opt.free_space);
            // another image may have stopped the run in the meantime
            if let Some(why) = self.stopped.get() {
                return Err(why.clone());
            }
            match reserved {
                Ok(reserved) => *room = Some(reserved),
                Err(why) => return Err(self.stop(why)),
            }
        }
        Ok(())
    }

    fn set_unfinished(&self, item: &Item, unfinished: bool) {
        let mut started = self.started.lock().expect("poisoned");
        started.insert(item.id.to_string(), unfinished);
    }

    fn progress(&self, stage: &str, item: &Item, cached: bool, t: Instant) {
        let msg = if cached {
            " (cached)".to_string()
        } else {
            format!(" {:.1}s", t.elapsed().as_secs_f64())
        };
        self.log(format!("  {stage:<7} {}{msg}", item.rel));
        self.events.send(
            "stage",
            json!({"stage": stage, "state": "done", "id": item.id, "rel": item.rel,
                   "cached": cached, "seconds": secs(t)}),
        );
    }

    /// The image is through: write its manifest now, so nothing is lost if the process is killed.
    /// If that fails, the check of the manifests at the end of the run tries again and reports it.
    fn settle(&self, item: &Item, error: Option<&str>) {
        let unclear = self.unclear.lock().expect("poisoned");
        if unclear.contains(item.id.as_str()) {
            return self.send_settled(item, error, false);
        }
        drop(unclear);
        let unfinished =
            self.started.lock().expect("poisoned").get(item.id.as_str()) == Some(&true);
        let m = manifest(self.cfg, item, error, unfinished);
        let written = write_json(&manifest_path(self.cfg, item), &m).is_ok();
        self.send_settled(item, error, written);
    }

    fn send_settled(&self, item: &Item, error: Option<&str>, written: bool) {
        let mut event =
            json!({"id": item.id, "rel": item.rel, "result": "ok", "manifest": written});
        if let Some(e) = error {
            event["result"] = json!("error");
            event["error"] = json!(e);
        }
        // locked until the event is written, so the numbers never go back
        let mut settled = self.settled.lock().expect("poisoned");
        *settled += 1;
        event["settled"] = json!(*settled);
        self.events.send("image", event);
    }

    fn fail(&self, item: &Item, e: String) {
        let first = e.lines().next().unwrap_or("");
        self.log(format!("  ERROR   {}: {first}", item.rel));
        let mut errors = self.errors.lock().expect("poisoned");
        errors.insert(item.id.to_string(), e.clone());
        drop(errors);
        self.settle(item, Some(&e));
    }

    /// One stage for one image. A panic is an error of this image, not the end of the run.
    fn stage<T>(
        &self,
        name: &str,
        item: &Item,
        f: impl FnOnce() -> Result<T, String>,
    ) -> Option<T> {
        self.events.send(
            "stage",
            json!({"stage": name, "state": "started", "id": item.id, "rel": item.rel}),
        );
        let e = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(v)) => return Some(v),
            // no error of this image: it is resumed later
            Ok(Err(e)) if self.stopped.get() == Some(&e) => return None,
            Ok(Err(e)) => e,
            Err(p) => {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic".into());
                format!("internal error: {msg}")
            }
        };
        self.fail(item, format!("{name}: {e}"));
        None
    }

    /// Fingerprint of a usable model file, checked once per run.
    fn fingerprint(&self, model: Model) -> Option<String> {
        let mut known = self.fingerprints.lock().expect("poisoned");
        known
            .entry(model.spec().name)
            .or_insert_with(|| {
                let file = models::verify(model, &self.cfg.models_dir).ok()?;
                Some(file.fingerprint().to_string())
            })
            .clone()
    }

    fn prepare_worker(&self, items: &crossbeam_channel::Receiver<Item>, next: &Queue) {
        for item in items {
            if self.cancelled() {
                break;
            }
            // somebody may have approved it since the run began
            let job = self.stage("prepare", &item, || {
                if !self.events.work() {
                    // somebody could approve this picture now, and would not see that it changes
                    let file = control::events_file(&self.cfg.work_dir);
                    let why = format!("the progress cannot be written to {}", file.display());
                    return Err(self.stop(why));
                }
                let approved = feedback::is_approved_at_start(self.cfg, &item);
                if approved.is_err() {
                    let mut unclear = self.unclear.lock().expect("poisoned");
                    unclear.insert(item.id.to_string());
                }
                Ok(match approved? {
                    true => None,
                    false => Some(self.prepare(item.clone())?),
                })
            });
            match job {
                Some(Some(job)) => drop(next.send(job)),
                Some(None) => {
                    self.done.fetch_add(1, Ordering::Relaxed);
                    self.send_settled(&item, None, true);
                }
                None => {}
            }
        }
    }

    fn gpu_worker(&self, jobs: &crossbeam_channel::Receiver<Job>, next: &Queue) {
        let mut models = gpu::GpuModels::default();
        for job in jobs {
            if self.cancelled() {
                continue; // drain, so the prepare workers can end
            }
            let item = job.item.clone();
            if let Some(job) = self.stage("gpu", &item, || self.gpu(job, &mut models)) {
                let _ = next.send(job);
            }
        }
    }

    fn finish_worker(&self, jobs: &crossbeam_channel::Receiver<Job>) {
        for mut job in jobs {
            let item = job.item.clone();
            if self.cancelled() {
                // keep the GPU work that is already done
                self.stage("finish", &item, || self.save_gpu(&mut job));
                continue;
            }
            if self.stage("finish", &item, || self.finish(job)).is_some() {
                self.set_unfinished(&item, false);
                let n = self.done.fetch_add(1, Ordering::Relaxed) + 1;
                self.settle(&item, None);
                if n.is_multiple_of(10) || n == self.total {
                    self.log(format!("  -- {n}/{} done", self.total));
                }
            }
        }
    }
}

type Queue = crossbeam_channel::Sender<Job>;

// ---------------------------------------------------------------------- manifest

#[derive(Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub id: String,
    pub source: Value,
    /// "ok", "error" or "incomplete" (the last run was interrupted)
    pub status: String,
    pub error: Option<String>,
    pub keys: Value,
    pub steps: BTreeMap<String, StepEntry>,
    pub warnings: Vec<String>,
    pub outputs: Vec<String>,
    pub review_sheet: Option<String>,
    pub tool_version: String,
}

const STEP_ORDER: [&str; 7] = [
    "dust", "inpaint", "denoise", "border", "color", "faces", "export",
];

fn manifest_path(cfg: &Config, item: &Item) -> PathBuf {
    cfg.manifest_dir.join(format!("{}.json", item.id))
}

fn sheet_path(cfg: &Config, item: &Item) -> PathBuf {
    cfg.review_dir
        .join("images")
        .join(format!("{}.jpg", item.id))
}

/// What the stage files say about an image. Later stages only count if they were made from the
/// result of the stage before, and the last one not if the image is `unfinished`.
fn manifest(cfg: &Config, item: &Item, error: Option<&str>, unfinished: bool) -> Manifest {
    let wd = cfg.work_dir.join(item.id.as_str());
    let source: Value = read_json(&wd.join("source.json"))
        .unwrap_or_else(|| json!({"path": item.src.display().to_string(), "rel": item.rel}));
    let dust: Option<DustFile> = read_json(&wd.join("dust.json"));
    let gpu = read_json::<GpuFile>(&wd.join("gpu.json"))
        .filter(|g| dust.as_ref().is_some_and(|d| d.key == g.after));
    let fin = read_json::<FinishFile>(&wd.join("finish.json"))
        .filter(|f| !unfinished && gpu.as_ref().is_some_and(|g| g.key == f.after));
    let status = match (error, &fin) {
        (Some(_), _) => "error",
        (None, Some(_)) => "ok",
        (None, None) => "incomplete",
    };
    let keys = json!({
        "dust": dust.as_ref().map(|d| &d.key),
        "gpu": gpu.as_ref().map(|g| &g.key),
        "finish": fin.as_ref().map(|f| &f.key),
    });
    let mut steps = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut outputs = Vec::new();
    let mut review_sheet = None;
    if let Some(d) = dust {
        steps.insert("dust".to_string(), d.entry);
    }
    if let Some(g) = gpu {
        steps.extend(g.steps);
    }
    if let Some(f) = fin {
        steps.extend(f.steps);
        warnings.extend(f.source_warnings.iter().map(|w| format!("source: {w}")));
        outputs = f.outputs;
        review_sheet = Some(sheet_path(cfg, item))
            .filter(|p| p.is_file())
            .map(|p| p.display().to_string());
    }
    for name in STEP_ORDER {
        if let Some(s) = steps.get(name) {
            warnings.extend(s.warnings.iter().map(|w| format!("{name}: {w}")));
        }
    }
    Manifest {
        id: item.id.to_string(),
        source,
        status: status.into(),
        error: error.map(String::from),
        keys,
        steps,
        warnings,
        outputs,
        review_sheet,
        tool_version: env!("CARGO_PKG_VERSION").into(),
    }
}

// ---------------------------------------------------------------------- orchestration

pub struct RunOptions<'a> {
    pub force: bool,
    pub workers: usize,
    /// stop after the images in progress
    pub cancel: Arc<AtomicBool>,
    pub log: &'a (dyn Fn(String) + Sync),
    /// overview sheets go here instead of review_dir (inbox mode)
    pub overview_dir: Option<PathBuf>,
    /// free bytes on the drive of a folder: [`free_space`]
    pub free_space: &'a (dyn Fn(&Path) -> std::io::Result<u64> + Sync),
}

/// Images that would overwrite each other's files, with the reason. [`run`] only sees the images it
/// is given: before running a selection, check all of them.
pub fn conflicts(cfg: &Config, items: &[Item]) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    for group in output_collisions(cfg, items) {
        for rel in &group {
            let e = format!("these images have the same output: {}", group.join(", "));
            found.insert(rel.clone(), e);
        }
    }
    // the id is a short hash after a shortened name
    let mut by_id: BTreeMap<_, Vec<&str>> = BTreeMap::new();
    for i in items {
        by_id.entry(&i.id).or_default().push(&i.rel);
    }
    for group in by_id.into_values().filter(|g| g.len() > 1) {
        for rel in &group {
            let e = format!("rename one of these images: {}", group.join(", "));
            found.insert(rel.to_string(), format!("they have the same id, {e}"));
        }
    }
    found
}

fn lama_batch(cfg: &Config, items: &[Item]) -> usize {
    let steps = items.iter().filter_map(|i| cfg.steps_for(&i.rel).ok());
    steps.map(|s| s.inpaint.batch_size).max().unwrap_or(1)
}

/// Process `items`, except those whose result is approved. A problem with one image is recorded and
/// does not stop the others.
pub fn run(cfg: &Config, engine: &Engine, items: &[Item], opt: &RunOptions) -> Summary {
    let t_all = Instant::now();
    let _awake = Awake::new();
    let mut conflicts = files_in_use(cfg, items);
    conflicts.extend(self::conflicts(cfg, items));
    let selected = items;
    let items = selected.iter();
    // feedback that cannot be read is an error of this image later on
    let items = items.filter(|i| !matches!(feedback::approved_outputs(cfg, i), Ok(Some(_))));
    let items: &[Item] = &items.cloned().collect::<Vec<_>>();
    let approved = selected.len() - items.len();
    let mut notes = Vec::new();
    let events = Events::create(&cfg.work_dir).unwrap_or_else(|e| {
        notes.push(format!("no progress events: {e}"));
        Events::none()
    });
    let run = Run {
        cfg,
        engine,
        opt,
        errors: Mutex::default(),
        cached: Mutex::default(),
        providers: Mutex::default(),
        fingerprints: Mutex::default(),
        memory: Memory::default(),
        space: Space::plan(cfg, items),
        stopped: OnceLock::new(),
        lama_batch: lama_batch(cfg, items),
        started: Mutex::default(),
        unclear: Mutex::default(),
        done: AtomicUsize::new(0),
        settled: Mutex::new(0),
        total: items.len(),
        events,
    };
    let workers = opt.workers.clamp(1, items.len().max(1));
    run.log(format!(
        "== {} image(s): {workers} worker(s), models on {}",
        items.len(),
        engine.device.device
    ));
    run.events.send(
        "run",
        json!({"version": EVENTS_VERSION, "pid": std::process::id(), "images": items.len(),
               "workers": workers, "device": engine.device.device}),
    );
    if approved > 0 {
        run.log(format!("== {approved} approved image(s) stay as they are"));
    }
    let space_warnings = run.space.warnings(opt.free_space);
    for w in &space_warnings {
        run.log(format!("[warn] {w}"));
    }

    let (tx_items, rx_items) = bounded(items.len());
    for it in items {
        match conflicts.get(&it.rel) {
            Some(e) => run.fail(it, e.clone()),
            None => tx_items.send(it.clone()).expect("open"),
        }
    }
    drop(tx_items);
    let (tx_gpu, rx_gpu) = bounded(2);
    let (tx_fin, rx_fin) = bounded(2);
    std::thread::scope(|sc| {
        let run = &run;
        for _ in 0..workers {
            let (rx, tx) = (rx_items.clone(), tx_gpu.clone());
            sc.spawn(move || run.prepare_worker(&rx, &tx));
            let rx = rx_fin.clone();
            sc.spawn(move || run.finish_worker(&rx));
        }
        drop(tx_gpu);
        sc.spawn(move || run.gpu_worker(&rx_gpu, &tx_fin));
    });

    let errors = run.errors.into_inner().expect("poisoned");
    let started = run.started.into_inner().expect("poisoned");
    let unclear = run.unclear.into_inner().expect("poisoned");
    notes.extend(engine.notes());
    notes.extend(space_warnings);
    let mut with_warnings = Vec::new();
    for it in selected {
        let id = it.id.as_str();
        let path = manifest_path(cfg, it);
        let error = errors.get(id).map(String::as_str);
        let unfinished = started.get(id).copied();
        // an interrupted run says nothing new about the images it did not get to
        let earlier = (error.is_none() && unfinished.is_none() || unclear.contains(id))
            .then(|| read_json::<Manifest>(&path))
            .flatten();
        let m = earlier.unwrap_or_else(|| {
            let m = manifest(cfg, it, error, unfinished.unwrap_or(false));
            if let Err(e) = write_json(&path, &m) {
                notes.push(format!("manifest: {e}"));
            }
            m
        });
        if !m.warnings.is_empty() {
            with_warnings.push(m.id);
        }
    }
    let ids: Vec<String> = selected.iter().map(|i| i.id.to_string()).collect();
    let (sheets, problems) = review::overview_sheets(
        opt.overview_dir.as_ref().unwrap_or(&cfg.review_dir),
        cfg.input_dir.as_deref(),
        &cfg.work_dir,
        &cfg.manifest_dir,
        &ids,
        cfg.raw.review.per_sheet,
        cfg.raw.review.thumb_px,
    );
    notes.extend(problems);
    let mut summary = Summary {
        images: items.len(),
        approved,
        ok: run.done.into_inner(),
        finished: started
            .into_iter()
            .filter_map(|(id, unfinished)| (!unfinished).then_some(id))
            .collect(),
        errors,
        with_warnings,
        cached: run.cached.into_inner().expect("poisoned"),
        seconds: secs(t_all),
        overview_sheets: sheets.iter().map(|p| p.display().to_string()).collect(),
        device: engine.device.device.clone(),
        providers: run.providers.into_inner().expect("poisoned"),
        config: cfg.config_path.display().to_string(),
        tool_version: env!("CARGO_PKG_VERSION"),
        interrupted: opt.cancel.load(Ordering::Relaxed),
        stopped: run.stopped.into_inner(),
        notes,
    };
    if let Err(e) = write_json(&cfg.review_dir.join("last_run.json"), &summary) {
        summary.notes.push(format!("summary: {e}"));
    }
    run.events.send(
        "end",
        json!({"ok": summary.ok, "errors": summary.errors.len(), "seconds": summary.seconds,
               "interrupted": summary.interrupted, "stopped": summary.stopped}),
    );
    summary
}
