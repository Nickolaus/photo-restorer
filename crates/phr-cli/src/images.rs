//! Commands that work on images, results and caches.

use crate::{CmdResult, Failure, Select, load, log, out, usage};
use phr_app::control;
use phr_app::engine::Engine;
use phr_app::intake::{self, Intake, Layout, inbox_config};
use phr_app::items::{Item, discover, select, unused_overrides};
use phr_app::pipeline::{self, RunOptions, conflicts};
use phr_app::review::overview_sheets;
use phr_app::status::{clean_targets, format_row, manifests, rows, size_of};
use phr_app::util::lock;
use phr_core::config::Config;
use serde::Serialize;
use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

fn json(v: &impl Serialize) {
    out(serde_json::to_string_pretty(v).unwrap_or_default());
}

fn warn(warnings: &[String]) {
    for w in warnings {
        log(format!("warning: {w}"));
    }
}

/// The inbox folders with `--inbox`, or if only the inbox is configured.
fn uses_inbox(cfg: &Config, inbox: bool) -> bool {
    inbox || cfg.input_dir.is_none()
}

fn load_target(config: &Path, inbox: bool) -> Result<Config, Failure> {
    let cfg = load(config)?;
    if uses_inbox(&cfg, inbox) {
        return inbox_config(&cfg).map_err(usage);
    }
    Ok(cfg)
}

/// What is in input_dir.
struct Found {
    items: Vec<Item>,
    /// left out images and useless overrides
    warnings: Vec<String>,
    /// images that would replace each other's results. Judged on all images: the other one of a
    /// pair may be left out by `--only`, but its result can already be there.
    conflicts: BTreeSet<String>,
}

fn find(cfg: &Config) -> Result<Found, Failure> {
    if cfg.input_dir.is_none() {
        return Err(usage("input_dir is not set; for the inbox use `phr watch`"));
    }
    let all = discover(cfg);
    let mut warnings: Vec<String> = all.skipped;
    for w in &mut warnings {
        w.insert_str(0, "left out: ");
    }
    for p in unused_overrides(cfg, &all.items) {
        warnings.push(format!("the override '{p}' matches no image"));
    }
    warn(&warnings);
    Ok(Found {
        conflicts: conflicts(cfg, &all.items).into_values().collect(),
        items: all.items,
        warnings,
    })
}

fn selected(items: Vec<Item>, sel: &Select) -> Vec<Item> {
    select(items, &sel.only, sel.sample.map(NonZeroUsize::get))
}

pub fn list(config: &Path, sel: &Select, as_json: bool) -> CmdResult {
    let found = find(&load(config)?)?;
    warn(&Vec::from_iter(found.conflicts));
    let items = selected(found.items, sel);
    if as_json {
        let v = items.iter();
        let v = v.map(|i| serde_json::json!({"id": i.id, "rel": i.rel}));
        json(&v.collect::<Vec<_>>());
    } else {
        for i in &items {
            out(format!("{:<60} {}", i.id.as_str(), i.rel));
        }
        out(format!("{} image(s)", items.len()));
    }
    Ok(0)
}

/// Becomes true at the first Ctrl+C; the second one ends the process.
fn cancel_flag() -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let f = flag.clone();
    let set = ctrlc::set_handler(move || {
        if f.swap(true, Ordering::Relaxed) {
            std::process::exit(130);
        }
        log("stopping after the images in progress (Ctrl+C again: at once); finished work is kept");
    });
    if let Err(e) = set {
        log(format!("warning: Ctrl+C will stop at once: {e}"));
    }
    flag
}

fn workers(cfg: &Config, given: Option<NonZeroUsize>) -> usize {
    given.map_or_else(|| cfg.raw.workers.resolve(), NonZeroUsize::get)
}

pub fn run(
    config: &Path,
    sel: &Select,
    force: bool,
    given_workers: Option<NonZeroUsize>,
) -> CmdResult {
    let cfg = load(config)?;
    let found = find(&cfg)?;
    if !found.conflicts.is_empty() {
        let list = Vec::from_iter(found.conflicts).join("\n  ");
        return Err(usage(format!(
            "results are named after the image without its extension, so some would replace each \
             other. Rename images or leave some out with `extensions`:\n  {list}"
        )));
    }
    let items = selected(found.items, sel);
    if items.is_empty() {
        return Err(usage("no images selected"));
    }
    let _lock = control::lock_cache(&cfg.work_dir)?;
    control::forget_stop(&cfg.work_dir)?;
    let cancel = cancel_flag();
    let engine = Engine::new(&cfg);
    let opt = RunOptions {
        force,
        workers: workers(&cfg, given_workers),
        cancel,
        log: &|s| log(s),
        overview_dir: None,
        free_space: &pipeline::free_space,
    };
    let mut summary = pipeline::run(&cfg, &engine, &items, &opt);
    summary.notes.extend(found.warnings);
    json(&summary);
    Ok(match summary.interrupted {
        true => 130,
        false => (!summary.errors.is_empty() || summary.stopped.is_some()) as u8,
    })
}

pub fn watch(config: &Path, once: bool, given_workers: Option<NonZeroUsize>) -> CmdResult {
    let cfg = load(config)?;
    if cfg.inbox_root.is_none() {
        return Err(usage(
            "inbox.root is not set in the config (`phr init --inbox <folder>` writes one)",
        ));
    }
    inbox_config(&cfg).map_err(usage)?;
    let cancel = cancel_flag();
    let engine = Engine::new(&cfg);
    let intake = Intake {
        cfg: &cfg,
        engine: &engine,
        workers: workers(&cfg, given_workers),
        cancel: cancel.clone(),
        log: &|s| log(s),
        recheck: Duration::from_secs(1),
        free_space: &pipeline::free_space,
    };
    if !once {
        intake.watch()?; // ends with Ctrl+C, as intended
        return Ok(0);
    }
    let result = intake.once()?;
    json(&result); // `null` if there was nothing to do
    Ok(match result {
        _ if cancel.load(Ordering::Relaxed) => 130,
        Some(r) => !(r.failed.is_empty() && r.not_archived.is_empty() && r.stopped.is_none()) as u8,
        None => 0,
    })
}

/// Ask the `phr run` or `phr watch` of this config to stop.
pub fn stop(config: &Path, inbox: bool) -> CmdResult {
    let original = load(config)?;
    let work = load_target(config, inbox)?.work_dir;
    let busy = match &original.inbox_root {
        Some(root) if uses_inbox(&original, inbox) => Layout::new(root).lock_file(),
        _ => control::lock_file(&work),
    };
    if !busy.is_file() || lock(&busy, "").is_ok() {
        out("nothing is running");
        return Ok(0);
    }
    control::request_stop(&work)?;
    out("stopping after the images in progress; finished work is kept");
    Ok(0)
}

pub fn status(config: &Path, inbox: bool, as_json: bool, problems: bool) -> CmdResult {
    let cfg = load(config)?;
    let info = match uses_inbox(&cfg, inbox) {
        true => Some(intake::status(&cfg).map_err(usage)?),
        false => None,
    };
    let manifest_dir = load_target(config, inbox)?.manifest_dir;
    let rows = rows(&manifest_dir, problems).map_err(|e| e.to_string())?;
    if let Some(i) = &info {
        warn(&i.problems);
    }
    if as_json {
        match &info {
            Some(i) => json(&serde_json::json!({"inbox": i, "images": rows})),
            None => json(&rows),
        }
        return Ok(0);
    }
    if let Some(i) = &info {
        out(format!(
            "inbox {}: waiting {}, processing {}, done {}, failed {}",
            i.root, i.waiting_in_inbox, i.in_processing, i.done_originals, i.failed
        ));
    }
    for r in &rows {
        out(format_row(r));
    }
    out(format!("{} image(s)", rows.len()));
    Ok(0)
}

pub fn review(config: &Path, inbox: bool) -> CmdResult {
    let inbox = uses_inbox(&load(config)?, inbox);
    let cfg = load_target(config, inbox)?;
    let files = manifests(&cfg.manifest_dir).map_err(|e| e.to_string())?;
    let ids = files.iter().filter_map(|p| p.file_stem()?.to_str());
    let ids: Vec<String> = ids.map(String::from).collect();
    if ids.is_empty() {
        let dir = cfg.manifest_dir.display();
        return Err(usage(format!("no processed images in {dir}")));
    }
    // `phr watch` makes its own sheets elsewhere, so it is not in the way
    let _lock = match inbox {
        true => None,
        false => Some(control::lock_cache(&cfg.work_dir)?),
    };
    // the old sheets are deleted first
    let work = |id: &String| cfg.work_dir.join(id).join("preview_after.jpg");
    let missing = ids.iter().filter(|id| !work(id).is_file()).count();
    if missing == ids.len() {
        return Err(Failure(
            1,
            "the previews were cleaned, so the old sheets stay (`phr run` makes new ones)".into(),
        ));
    }
    if missing > 0 {
        log(format!(
            "warning: {missing} image(s) left out, without preview"
        ));
    }
    let (sheets, problems) = overview_sheets(
        &cfg.review_dir,
        cfg.input_dir.as_deref(),
        &cfg.work_dir,
        &cfg.manifest_dir,
        &ids,
        cfg.raw.review.per_sheet,
        cfg.raw.review.thumb_px,
    );
    for s in sheets {
        out(s.display());
    }
    warn(&problems);
    Ok(!problems.is_empty() as u8)
}

pub fn clean(config: &Path, all: bool, yes: bool, inbox: bool) -> CmdResult {
    let original = load(config)?;
    let cfg = load_target(config, inbox)?;
    let work = &cfg.work_dir;
    // asked only once: a folder that appears later belongs to a run, and then nothing is locked here
    let exists = work.is_dir();
    // a run or an inbox service at work needs the files
    let _lock = match &original.inbox_root {
        _ if !yes || !exists => None,
        Some(root) if uses_inbox(&original, inbox) => Some(lock(
            &Layout::new(root).lock_file(),
            "phr watch is running",
        )?),
        _ => Some(control::lock_cache(work)?),
    };
    let targets = match exists {
        true => clean_targets(work, all).map_err(|e| e.to_string())?,
        false => Vec::new(),
    };
    let mut size = 0;
    for t in &targets {
        size += size_of(t).map_err(|e| e.to_string())?;
    }
    let what = match all {
        true => "the cache of",
        false => "the GPU checkpoints of",
    };
    let gib = size as f64 / (1_u64 << 30) as f64;
    let (n, dir) = (targets.len(), work.display());
    out(format!("{what} {n} image(s) in {dir}: {gib:.2} GiB"));
    if targets.is_empty() {
        return Ok(0);
    }
    if !yes {
        out("nothing deleted yet: run this again with --yes");
        return Ok(0);
    }
    for t in &targets {
        let deleted = match all {
            true => std::fs::remove_dir_all(t),
            false => std::fs::remove_file(t),
        };
        deleted.map_err(|e| format!("{}: {e}", t.display()))?;
    }
    out("deleted");
    Ok(0)
}
