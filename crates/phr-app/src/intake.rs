//! Inbox / outbox service (`phr watch`).
//!
//! ```text
//! <root>/01_inbox/       drop scans here (sub-folders = batches, structure is kept)
//! <root>/02_processing/  files being worked on; leftovers of an interrupted run are resumed
//! <root>/03_outbox/      restored results (16-bit TIFF + JPEG), same structure
//! <root>/04_review/      review sheets: images/<id>.jpg and <timestamp>/overview_###.jpg per cycle
//! <root>/05_originals/   originals after success (read-only)
//! <root>/99_failed/      originals that failed + <name>.error.txt (move back to 01_inbox to retry)
//! <root>/.state/         caches, manifests, intake.log.jsonl, last_cycle.json, lock
//! ```
//!
//! A file is taken only when it seems complete: it is at least `stable_seconds` old, does not change
//! during a short second look, and can be moved (Windows refuses that while a program writes to it).
//!
//! An original is only ever moved, with one exception: a second copy of one that is already in
//! 05_originals is deleted after both were compared.
//!
//! The main folders may be links to other places. Nothing is written or moved through a link further
//! down: it could lead to other originals, or back into the inbox.
//!
//! Polling (not file-system events) is used on purpose: it works the same on local disks,
//! SMB/NAS shares and Linux.

use crate::control;
use crate::engine::Engine;
use crate::export::output_base;
use crate::items::{Item, discover_in};
use crate::pipeline::{RunOptions, forget, run};
use crate::util::{file_stamp, lock, now, read_json, write_json};
use phr_core::config::{Config, path_within};
use phr_core::glob::fold;
use phr_io::sha256_file;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant, SystemTime};

const DAY: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Clone, Debug)]
pub struct Layout {
    pub inbox: PathBuf,
    pub processing: PathBuf,
    pub outbox: PathBuf,
    pub review: PathBuf,
    pub originals: PathBuf,
    pub failed: PathBuf,
    pub state: PathBuf,
}

impl Layout {
    pub fn new(root: &Path) -> Self {
        Self {
            inbox: root.join("01_inbox"),
            processing: root.join("02_processing"),
            outbox: root.join("03_outbox"),
            review: root.join("04_review"),
            originals: root.join("05_originals"),
            failed: root.join("99_failed"),
            state: root.join(".state"),
        }
    }

    /// Locked while `phr watch` works.
    pub fn lock_file(&self) -> PathBuf {
        self.state.join("intake.lock")
    }

    fn folders(&self) -> [&PathBuf; 7] {
        [
            &self.inbox,
            &self.processing,
            &self.outbox,
            &self.review,
            &self.originals,
            &self.failed,
            &self.state,
        ]
    }

    /// Create the folders. Check them with [`inbox_config`] first.
    pub fn create(root: &Path) -> Result<Self, String> {
        let l = Self::new(root);
        for d in l.folders() {
            std::fs::create_dir_all(d).map_err(|e| at(d, e))?;
        }
        Ok(l)
    }
}

fn at(p: &Path, e: std::io::Error) -> String {
    format!("{}: {e}", p.display())
}

fn root(cfg: &Config) -> Result<&Path, String> {
    let root = cfg.inbox_root.as_deref();
    root.ok_or_else(|| "inbox.root is not set in the config".into())
}

/// The configuration for the pipeline, with its folders in the inbox layout.
pub fn inbox_config(cfg: &Config) -> Result<Config, String> {
    let l = Layout::new(root(cfg)?);
    let [work, manifest, feedback] =
        ["work", "manifest", "feedback"].map(|name| l.state.join(name));
    // Links may lead to another place, but not to where originals are: they could be moved or, as a
    // part of the cache, deleted. Nor may one folder be another or lie in it.
    let mut all = l.folders().to_vec();
    all.extend([&work, &manifest, &feedback]);
    let overlap = |a: &Path, b: &Path| path_within(a, b) || path_within(b, a);
    for (i, a) in all.iter().enumerate() {
        if let Some(input) = &cfg.input_dir
            && overlap(a, input)
        {
            let (a, input) = (a.display(), input.display());
            return Err(format!(
                "{a} leads to input_dir ({input}): originals there are never moved"
            ));
        }
        for b in &all[i + 1..] {
            if *a != &l.state && overlap(a, b) {
                let (a, b) = (a.display(), b.display());
                return Err(format!("{a} and {b} must be separate folders"));
            }
        }
    }
    cfg.with_folders(l.processing, l.outbox, l.review, work, manifest, feedback)
        .map_err(|e| e.to_string())
}

/// A setting too large for a `Duration` means "forever".
fn seconds(s: f64) -> Duration {
    Duration::try_from_secs_f64(s).unwrap_or(Duration::MAX)
}

/// Was the file last changed or created at least `min` ago? A date more than a day ahead comes from
/// a wrong clock (a camera's, say) and says nothing: waiting for it could take years.
fn old_enough(p: &Path, min: Duration) -> bool {
    let Ok(md) = std::fs::metadata(p) else {
        return false;
    };
    let now = SystemTime::now();
    // Explorer keeps the time of the last change when it copies: only the creation is new
    [md.modified(), md.created()]
        .into_iter()
        .flatten()
        .filter(|t| *t < now + DAY)
        .all(|t| min.is_zero() || now.duration_since(t).is_ok_and(|age| age >= min))
}

/// `name.jpg`, `name_2.jpg`, `name_3.jpg`, ... A name that gets too long for a file (255) is cut.
fn numbered(p: &Path) -> impl Iterator<Item = PathBuf> {
    let stem = p.file_stem().unwrap_or_default().to_string_lossy();
    let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy()));
    let ext = ext.unwrap_or_default();
    std::iter::once(p.to_path_buf()).chain((2..10_000).map(move |k| {
        let end = format!("_{k}{ext}");
        let room = 255_usize.saturating_sub(end.len());
        let stem = &stem[..stem.floor_char_boundary(room)];
        p.with_file_name(format!("{stem}{end}"))
    }))
}

/// The files next to `p` with its name, whatever their extension and case: results are named after
/// the stem, so all of them would have the same one.
fn same_stem(p: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = p.parent().unwrap_or(p);
    let stem = |p: &Path| p.file_stem().map(|s| fold(&s.to_string_lossy()));
    let entries = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(vec![]),
        rd => rd.and_then(Iterator::collect::<std::io::Result<Vec<_>>>),
    };
    let mut found: Vec<PathBuf> = entries
        .map_err(|e| at(dir, e))?
        .iter()
        .map(std::fs::DirEntry::path)
        .collect();
    found.retain(|q| stem(q) == stem(p) && !q.is_dir());
    Ok(found)
}

fn same_content(a: &Path, b: &Path) -> Result<bool, String> {
    let hash = |p| sha256_file(p).map_err(|e| e.to_string());
    Ok(hash(a)? == hash(b)?)
}

fn exists(p: &Path) -> bool {
    p.symlink_metadata().is_ok()
}

/// Move a file within the inbox root, without replacing one.
fn move_file(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(p) = dst.parent() {
        std::fs::create_dir_all(p).map_err(|e| at(p, e))?;
    }
    if exists(dst) {
        return Err(at(dst, ErrorKind::AlreadyExists.into()));
    }
    std::fs::rename(src, dst).map_err(|e| at(src, e))
}

fn set_readonly(p: &Path, readonly: bool) -> Result<(), String> {
    let change = || {
        let mut perm = std::fs::metadata(p)?.permissions();
        perm.set_readonly(readonly);
        std::fs::set_permissions(p, perm)
    };
    change().map_err(|e| at(p, e))
}

/// Remove the empty folders below `dir` that have not changed for `min`. Hidden ones are left
/// alone: they belong to other programs.
fn remove_empty_folders(dir: &Path, min: Duration) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let hidden = e.file_name().to_string_lossy().starts_with('.');
        if !hidden && e.file_type().is_ok_and(|t| t.is_dir()) {
            let old = old_enough(&e.path(), min);
            remove_empty_folders(&e.path(), min);
            if old {
                let _ = std::fs::remove_dir(e.path()); // refused if there is something in it
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CycleResult {
    pub processed: usize,
    /// paths relative to 01_inbox
    pub failed: Vec<String>,
    /// what has a result, but could not be moved to 05_originals (paths relative to 02_processing)
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub not_archived: Vec<String>,
    /// ids
    pub with_warnings: Vec<String>,
    pub overview_sheets: Vec<String>,
    pub seconds: f64,
    pub outbox: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub interrupted: bool,
    /// a drive is almost full, or the progress cannot be written: the images without a result stay in 02_processing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

pub struct Intake<'a> {
    pub cfg: &'a Config,
    pub engine: &'a Engine,
    pub workers: usize,
    /// stop after the images in progress; the others are resumed at the next start
    pub cancel: Arc<AtomicBool>,
    pub log: &'a (dyn Fn(String) + Sync),
    /// time between the two looks at a file
    pub recheck: Duration,
    /// see [`RunOptions::free_space`]
    pub free_space: &'a (dyn Fn(&Path) -> std::io::Result<u64> + Sync),
}

/// An inbox this process has locked.
struct Open {
    lay: Layout,
    /// configuration for the pipeline
    cfg: Config,
    /// what was left out in the last cycle, to report it only once
    skipped: BTreeSet<String>,
    _lock: control::Active,
}

impl Intake<'_> {
    /// Process what is in the inbox now. `None`: there was nothing to do.
    pub fn once(&self) -> Result<Option<CycleResult>, String> {
        self.cycle(&mut self.open()?)
    }

    /// Check the inbox every `poll_seconds` until cancelled. A problem with the folders, such as a
    /// network share that is gone for a while, is logged and does not end the service. Only at the
    /// start it is an error. An almost full drive ends the service with an error, and so does progress
    /// that cannot be written.
    pub fn watch(&self) -> Result<(), String> {
        let mut open = self.open()?;
        let poll = seconds(self.cfg.raw.inbox.poll_seconds);
        (self.log)(format!(
            "watching {} every {}s (Ctrl+C to stop; interrupted work resumes on next start)",
            open.lay.inbox.display(),
            poll.as_secs_f64()
        ));
        while !self.cancelled(&open) {
            match self.cycle(&mut open) {
                Ok(Some(r)) => {
                    (self.log)(serde_json::to_string_pretty(&r).unwrap_or_default());
                    if let Some(why) = r.stopped {
                        return Err(why);
                    }
                }
                Ok(None) => {}
                Err(e) => (self.log)(format!("  ERROR   {e}")),
            }
            let t = Instant::now();
            while t.elapsed() < poll && !self.cancelled(&open) {
                std::thread::sleep(Duration::from_millis(200).min(poll));
            }
        }
        Ok(())
    }

    fn cancelled(&self, open: &Open) -> bool {
        control::cancelled(&self.cancel, &open.cfg.work_dir)
    }

    fn open(&self) -> Result<Open, String> {
        let cfg = inbox_config(self.cfg)?;
        let lay = Layout::create(root(self.cfg)?)?;
        let busy = "another phr is already working on this inbox";
        let lock = control::start(&cfg.work_dir, || lock(&lay.lock_file(), busy))?;
        Ok(Open {
            cfg,
            skipped: BTreeSet::new(),
            _lock: lock,
            lay,
        })
    }

    /// Images in `dir`, and what had to be left out.
    fn discover(&self, dir: &Path, skipped: &mut BTreeSet<String>) -> Result<Vec<Item>, String> {
        std::fs::read_dir(dir).map_err(|e| at(dir, e))?; // not the same as an empty folder
        let found = discover_in(dir, &self.cfg.extensions, true);
        skipped.extend(found.skipped);
        Ok(found.items)
    }

    fn event(&self, lay: &Layout, mut event: Value) {
        event["time"] = json!(now());
        let path = lay.state.join("intake.log.jsonl");
        // through a link of any kind it could be an original
        let mut start = Vec::new();
        let read = std::fs::File::open(&path).and_then(|f| f.take(1).read_to_end(&mut start));
        let other = read.is_ok() && !start.is_empty() && start != b"{";
        if other || path.is_symlink() {
            return (self.log)(format!(
                "  {} is not a log: nothing written",
                path.display()
            ));
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path);
        // in one piece, so an interrupted write cannot mix two lines
        if let Err(e) = file.and_then(|mut f| f.write_all(format!("{event}\n").as_bytes())) {
            (self.log)(format!("  {}", at(&path, e)));
        }
    }

    fn cycle(&self, open: &mut Open) -> Result<Option<CycleResult>, String> {
        // a folder can have become a link since the last cycle
        open.cfg = inbox_config(self.cfg)?;
        let (lay, ib) = (&open.lay, &self.cfg.raw.inbox);
        let mut skipped = BTreeSet::new();
        let waiting = self.discover(&lay.inbox, &mut skipped)?;
        let mut claimed = 0;
        for it in self.complete(waiting) {
            if claimed == ib.max_per_cycle || self.cancelled(open) {
                break;
            }
            match claim(lay, &open.cfg, &it) {
                Ok(rel) => {
                    claimed += 1;
                    self.event(
                        lay,
                        json!({"event": "claimed", "file": rel, "from": it.rel}),
                    );
                }
                Err(e) => (self.log)(format!("  cannot be taken yet, retry later: {e}")),
            }
        }
        // a day: someone may still be scanning into the folder, one slide after the other
        remove_empty_folders(&lay.inbox, DAY);

        // everything in processing, including leftovers of an interrupted run
        let mut items = self.discover(&lay.processing, &mut skipped)?;
        items.retain(|i| match no_links(lay, &open.cfg, i) {
            Ok(()) => true,
            Err(e) => {
                skipped.insert(format!("{}: {e}", i.src.display()));
                false
            }
        });
        for s in skipped.difference(&open.skipped) {
            (self.log)(format!("  left out: {s}"));
        }
        open.skipped = skipped;
        if items.is_empty() {
            return Ok(None);
        }
        (self.log)(format!(
            "== intake: {claimed} new file(s), {} resumed",
            items.len().saturating_sub(claimed)
        ));
        let stamp = jiff::Zoned::now().strftime("%Y-%m-%d_%H%M%S").to_string();
        // two short cycles can start in the same second
        let overview_dir = numbered(&lay.review.join(stamp)).find(|p| !exists(p));
        let opt = RunOptions {
            force: false,
            workers: self.workers,
            cancel: self.cancel.clone(),
            log: self.log,
            overview_dir,
            free_space: self.free_space,
        };
        let summary = run(&open.cfg, self.engine, &items, &opt);
        let mut result = CycleResult {
            processed: 0,
            failed: Vec::new(),
            not_archived: Vec::new(),
            with_warnings: summary.with_warnings,
            overview_sheets: summary.overview_sheets,
            seconds: summary.seconds,
            outbox: lay.outbox.display().to_string(),
            interrupted: summary.interrupted,
            stopped: summary.stopped,
            notes: summary.notes,
        };
        for it in &items {
            let id = it.id.as_str();
            let archived = if let Some(error) = summary.errors.get(id) {
                result.failed.push(it.rel.clone());
                Self::archive_failed(lay, it, error).map(|to| {
                    let error = error.lines().next();
                    json!({"event": "failed", "file": it.rel, "moved_to": to, "error": error})
                })
            } else if summary.finished.contains(id) {
                let archived = archive_done(lay, it, &mut result.notes);
                if archived.is_err() {
                    result.not_archived.push(it.rel.clone());
                }
                archived.map(|to| {
                    result.processed += 1;
                    let warnings = result.with_warnings.iter().any(|w| w == id);
                    json!({"event": "done", "file": it.rel, "id": id, "moved_to": to, "warnings": warnings})
                })
            } else {
                continue; // interrupted: stays in processing, the next cycle goes on with it
            };
            match archived {
                Ok(event) => self.event(lay, event),
                Err(e) => result
                    .notes
                    .push(format!("{} stays in 02_processing: {e}", it.rel)),
            }
        }
        remove_empty_folders(&lay.processing, Duration::ZERO);
        let mut last = json!(result);
        last["time"] = json!(now());
        if let Err(e) = write_json(&lay.state.join("last_cycle.json"), &last) {
            result.notes.push(e.to_string());
        }
        Ok(Some(result))
    }

    /// The files nobody seems to be writing to any more.
    fn complete(&self, mut items: Vec<Item>) -> Vec<Item> {
        let min = seconds(self.cfg.raw.inbox.stable_seconds);
        items.retain(|i| old_enough(&i.src, min));
        let stamps: Vec<_> = items.iter().map(|i| file_stamp(&i.src).ok()).collect();
        if !items.is_empty() {
            std::thread::sleep(self.recheck);
        }
        let pairs = items.into_iter().zip(stamps);
        pairs
            .filter(|(i, s)| s.is_some() && file_stamp(&i.src).ok() == *s)
            // again: it may have changed after the first check, but before its stamp was taken
            .filter(|(i, _)| old_enough(&i.src, min))
            .map(|(i, _)| i)
            .collect()
    }

    /// To 99_failed, with the reason next to it.
    fn archive_failed(lay: &Layout, it: &Item, error: &str) -> Result<String, String> {
        let dst = numbered(&lay.failed.join(&it.rel)).find(|p| !exists(p));
        let dst = dst.ok_or("no free name in 99_failed")?;
        // first the reason: a file without one would be hard to understand
        phr_io::write_atomic(&note_for(&dst)?, error.as_bytes()).map_err(|e| e.to_string())?;
        move_file(&it.src, &dst)?;
        Ok(dst.display().to_string())
    }
}

/// A free name for the reason: `<name>.error.txt`, shorter if that would be too long for a file
/// name (255).
fn note_for(failed: &Path) -> Result<PathBuf, String> {
    const END: &str = ".error.txt";
    let mut name = failed.file_name().unwrap_or_default().to_string_lossy();
    if name.len() + END.len() > 255 {
        name = name[..name.floor_char_boundary(200)].to_string().into();
    }
    let note = numbered(&failed.with_file_name(format!("{name}{END}"))).find(|p| !exists(p));
    note.ok_or_else(|| "no free name in 99_failed".into())
}

/// Error if one of the folders used for this image is a link below the layout folders, the cache or
/// the manifests. Those themselves can be links, see [`inbox_config`].
fn no_links(lay: &Layout, cfg: &Config, it: &Item) -> Result<(), String> {
    let mut used = vec![
        (&lay.processing, lay.processing.join(&it.rel)),
        (&lay.originals, lay.originals.join(&it.rel)),
        (&lay.failed, lay.failed.join(&it.rel)),
        (&lay.review, cfg.review_dir.join("images").join("sheet")),
        (
            &cfg.work_dir,
            cfg.work_dir.join(it.id.as_str()).join("file"),
        ),
        (&cfg.manifest_dir, cfg.manifest_dir.join("file")),
    ];
    if let Ok(steps) = cfg.steps_for(&it.rel) {
        used.push((&lay.outbox, output_base(cfg, it, &steps)));
    }
    for (base, file) in used {
        let below = |d: &&Path| *d != base.as_path();
        for dir in file.ancestors().skip(1).take_while(below) {
            if dir.is_symlink() {
                return Err(format!("{} is a link, which is not used", dir.display()));
            }
        }
    }
    Ok(())
}

/// Results are named after the original or after its id (`preserve_structure`). Could one of the two
/// names belong to another picture that uses the other way?
fn mixed_up(lay: &Layout, cfg: &Config, it: &Item) -> Result<bool, String> {
    let like_our_id = lay.originals.join(format!("{}.jpg", it.id));
    let stem = it.rel.rsplit_once('.').map_or(&*it.rel, |(s, _)| s);
    let id_like_our_name = cfg.manifest_dir.join(format!("{stem}.json"));
    Ok(exists(&id_like_our_name) || !same_stem(&like_our_id)?.is_empty())
}

/// Move a file of the inbox into processing and return its path there. It gets a new name if the
/// old one belongs to another picture, so no result is ever overwritten by that of another.
fn claim(lay: &Layout, cfg: &Config, it: &Item) -> Result<String, String> {
    for rel in numbered(Path::new(&it.rel)) {
        let dst = lay.processing.join(&rel);
        if exists(&dst) || !same_stem(&dst)?.is_empty() {
            continue;
        }
        let new = Item::new(&lay.processing, dst.clone()).ok_or("the name is not valid")?;
        no_links(lay, cfg, &new)?;
        if mixed_up(lay, cfg, &new)? {
            continue;
        }
        let free = match same_stem(&lay.originals.join(&rel))?.as_slice() {
            // its original may have been moved elsewhere: look for results, in any format and with
            // either way to name them
            [] => {
                let by_id = cfg.output_dir.join(format!("{}.tif", new.id));
                same_stem(&cfg.output_dir.join(&rel))?.is_empty() && same_stem(&by_id)?.is_empty()
            }
            // the same picture again: do it again
            [one] => one.file_name() == rel.file_name() && same_content(one, &it.src)?,
            _ => false,
        };
        if free {
            // what is known about an earlier file of this name; its size and time could be the same
            forget(&cfg.work_dir.join(new.id.as_str()).join("source.json"))?;
            move_file(&it.src, &dst)?;
            return Ok(new.rel);
        }
    }
    Err(format!("{}: no free name", it.rel))
}

/// To 05_originals, read-only.
fn archive_done(lay: &Layout, it: &Item, notes: &mut Vec<String>) -> Result<String, String> {
    let mut dst = lay.originals.join(&it.rel);
    if exists(&dst) {
        let real = |p: &Path| p.canonicalize().map_err(|e| at(p, e));
        if dst.is_file() && real(&dst)? == real(&it.src)? {
            // through a link: deleting the "copy" would delete the only original
            return Err(format!("{} leads to the same file", dst.display()));
        }
        if dst.is_file() && same_content(&dst, &it.src)? {
            set_readonly(&it.src, false)?; // else Windows may refuse to delete it
            let removed = std::fs::remove_file(&it.src);
            // both can be names (hard links) of one file
            notes.extend(set_readonly(&dst, true).err());
            removed.map_err(|e| at(&it.src, e))?;
            return Ok(dst.display().to_string());
        }
        let free = numbered(&dst).find(|p| !exists(p));
        dst = free.ok_or("no free name in 05_originals")?;
    }
    // before the move: afterwards nobody would try again
    set_readonly(&it.src, true)?;
    move_file(&it.src, &dst)?;
    Ok(dst.display().to_string())
}

#[derive(Debug, Serialize)]
pub struct InboxStatus {
    pub root: String,
    pub waiting_in_inbox: usize,
    pub in_processing: usize,
    pub done_originals: usize,
    pub failed: usize,
    pub outbox_files: usize,
    pub last_cycle: Option<Value>,
    /// folders and files that could not be counted
    pub problems: Vec<String>,
}

pub fn status(cfg: &Config) -> Result<InboxStatus, String> {
    let root = root(cfg)?;
    let lay = Layout::new(root);
    let mut problems = Vec::new();
    let mut count = |dir: &Path, extensions: &[String]| {
        let found = discover_in(dir, extensions, true);
        problems.extend(found.skipped);
        found.items.len()
    };
    let results = [".tif", ".jpg"].map(String::from);
    Ok(InboxStatus {
        root: root.display().to_string(),
        waiting_in_inbox: count(&lay.inbox, &cfg.extensions),
        in_processing: count(&lay.processing, &cfg.extensions),
        done_originals: count(&lay.originals, &cfg.extensions),
        failed: count(&lay.failed, &cfg.extensions),
        outbox_files: count(&lay.outbox, &results),
        last_cycle: read_json(&lay.state.join("last_cycle.json")),
        problems,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_date_far_ahead_does_not_keep_a_file_waiting() {
        let f = tempfile::NamedTempFile::new().unwrap();
        let hour = Duration::from_secs(3600);
        assert!(old_enough(f.path(), Duration::ZERO));
        assert!(!old_enough(f.path(), hour), "just written");
        let ahead = |d| f.as_file().set_modified(SystemTime::now() + d).unwrap();
        ahead(hour);
        assert!(!old_enough(f.path(), Duration::from_millis(1)));
        ahead(DAY * 400);
        std::thread::sleep(Duration::from_millis(20));
        assert!(old_enough(f.path(), Duration::from_millis(1)));
    }

    #[test]
    fn only_old_empty_folders_are_removed() {
        let t = tempfile::tempdir().unwrap();
        let dir = |d: &str| {
            let d = t.path().join(d);
            std::fs::create_dir_all(&d).unwrap();
            d
        };
        let (empty, hidden, full) = (dir("a/b"), dir(".sync"), dir("c"));
        std::fs::write(full.join("x.txt"), b"x").unwrap();
        remove_empty_folders(t.path(), DAY);
        assert!(empty.exists());
        remove_empty_folders(t.path(), Duration::ZERO);
        assert!(!t.path().join("a").exists());
        assert!(hidden.exists() && full.exists());
    }

    /// A processed picture `a.jpg` in the sub-folder `box`.
    fn processed(root: &Path) -> (Layout, Item) {
        let lay = Layout::create(root).unwrap();
        let src = lay.processing.join("box").join("a.jpg");
        phr_io::write_atomic(&src, b"picture").unwrap();
        let it = Item::new(&lay.processing, src).unwrap();
        (lay, it)
    }

    #[cfg(windows)]
    #[test]
    fn an_unreadable_copy_is_never_taken_for_the_same_picture() {
        use std::os::windows::fs::OpenOptionsExt;
        let t = tempfile::tempdir().unwrap();
        let (lay, it) = processed(t.path());
        let archived = lay.originals.join("box").join("a.jpg");
        phr_io::write_atomic(&archived, b"picture").unwrap();
        let mut only_me = std::fs::OpenOptions::new();
        let _locked = only_me.read(true).share_mode(0).open(&archived).unwrap();
        assert!(archive_done(&lay, &it, &mut vec![]).is_err());
        assert!(it.src.exists() && archived.exists());
    }

    #[test]
    fn the_only_original_is_not_its_own_second_copy() {
        let t = tempfile::tempdir().unwrap();
        let (lay, it) = processed(t.path());
        let link = lay.originals.join("box");
        crate::util::tests::link_dir(it.src.parent().unwrap(), &link);
        assert!(archive_done(&lay, &it, &mut vec![]).is_err());
        assert_eq!(std::fs::read(&it.src).unwrap(), b"picture");
    }

    #[test]
    fn a_folder_with_the_name_of_an_original_does_not_block_it() {
        let t = tempfile::tempdir().unwrap();
        let (lay, it) = processed(t.path());
        let dir = lay.originals.join("box");
        std::fs::create_dir_all(dir.join("a.jpg")).unwrap();
        archive_done(&lay, &it, &mut vec![]).unwrap();
        assert_eq!(std::fs::read(dir.join("a_2.jpg")).unwrap(), b"picture");
    }

    #[test]
    fn linked_folders_must_be_separate() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        std::fs::remove_dir(&lay.originals).unwrap();
        crate::util::tests::link_dir(&lay.outbox, &lay.originals);
        assert!(inbox_config(&cfg).is_err());
    }

    /// An inbox for pictures of any age that needs no models.
    fn config(dir: &Path) -> (Config, Layout) {
        let text = "models_dir = \"m\"\ndevice = \"cpu\"\n[runtime]\ndir = \"r\"\n\
                    [inbox]\nroot = \"lab\"\nstable_seconds = 0\n\
                    [steps.inpaint]\nmethod = \"telea\"\n[steps.denoise]\nmethod = \"nlmeans\"\n\
                    [steps.export]\ncopy_metadata = false\n";
        let cfg = Config::from_toml(text, &dir.join("config.toml")).unwrap();
        let lay = Layout::create(cfg.inbox_root.as_deref().unwrap()).unwrap();
        (cfg, lay)
    }

    fn try_once(cfg: &Config) -> Option<CycleResult> {
        let intake = Intake {
            cfg,
            engine: &Engine::new(cfg),
            workers: 1,
            cancel: Arc::default(),
            log: &|_| {},
            recheck: Duration::ZERO,
            free_space: &crate::pipeline::free_space,
        };
        intake.once().unwrap()
    }

    fn once(cfg: &Config) -> CycleResult {
        try_once(cfg).expect("something to do")
    }

    fn picture(path: &Path, brightness: f32) {
        let img =
            phr_imaging::buffer::Rgb32::from_fn(64, 48, |x, _| [brightness + x as f32 / 400.0; 3]);
        phr_io::write_jpeg(path, &img, None, 90).unwrap();
    }

    fn claim_one(cfg: &Config, lay: &Layout, rel: &str) -> String {
        let it = Item::new(&lay.inbox, lay.inbox.join(rel)).unwrap();
        claim(lay, &inbox_config(cfg).unwrap(), &it).unwrap()
    }

    #[test]
    fn a_full_drive_ends_the_service_and_keeps_the_files() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        picture(&lay.inbox.join("a.jpg"), 0.3);
        let intake = Intake {
            cfg: &cfg,
            engine: &Engine::new(&cfg),
            workers: 1,
            cancel: Arc::default(),
            log: &|_| {},
            recheck: Duration::ZERO,
            free_space: &|_| Ok(1000),
        };
        assert!(intake.watch().unwrap_err().contains("almost full"));
        assert!(lay.processing.join("a.jpg").is_file());
        assert_eq!(once(&cfg).processed, 1);
    }

    #[test]
    fn nothing_is_written_or_moved_through_a_link() {
        let id = phr_core::ImageId::from_rel("box/a.jpg");
        let work = format!(".state/work/{id}");
        let links = [
            "02_processing/box",
            "03_outbox/box",
            "04_review/images",
            "05_originals/box",
            "99_failed/box",
            &work,
        ];
        for link in links {
            for left_over in [false, true] {
                let t = tempfile::tempdir().unwrap();
                let (cfg, lay) = config(t.path());
                let other = lay.originals.join("other");
                picture(&other.join("a.jpg"), 0.5);
                std::fs::write(other.join("source.json"), b"an original").unwrap();
                let link = link.split('/').fold(t.path().join("lab"), |p, d| p.join(d));
                std::fs::create_dir_all(link.parent().unwrap()).unwrap();
                crate::util::tests::link_dir(&other, &link);
                let from = if left_over {
                    &lay.processing
                } else {
                    &lay.inbox
                };
                let src = from.join("box").join("a.jpg");
                if link.starts_with(from) {
                    continue; // files behind a link are not found
                }
                picture(&src, 0.3);
                let content = |p: &Path| std::fs::read(p).unwrap();
                let before = (content(&other.join("a.jpg")), content(&src));
                assert!(try_once(&cfg).is_none(), "{link:?}");
                assert!((content(&other.join("a.jpg")), content(&src)) == before);
                assert_eq!(std::fs::read_dir(&other).unwrap().count(), 2, "{link:?}");
            }
        }
    }

    #[test]
    fn an_unused_link_does_not_matter() {
        let t = tempfile::tempdir().unwrap();
        let (mut cfg, lay) = config(t.path());
        cfg.raw.steps.export.preserve_structure = false;
        crate::util::tests::link_dir(&lay.originals, &lay.outbox.join("box"));
        picture(&lay.inbox.join("box").join("a.jpg"), 0.3);
        assert_eq!(once(&cfg).processed, 1);
    }

    #[test]
    fn every_cycle_keeps_its_overview() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        let mut sheets = BTreeSet::new();
        for n in 0..4 {
            picture(&lay.inbox.join(format!("{n}.jpg")), 0.3);
            sheets.extend(once(&cfg).overview_sheets);
        }
        assert_eq!(sheets.len(), 4, "{sheets:?}");
        assert!(sheets.iter().all(|s| Path::new(s).exists()));
    }

    #[test]
    fn the_longest_name_can_fail_too() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        for end in ["1.jpg", "2.jpg"] {
            let name = "a".repeat(250) + end;
            phr_io::write_atomic(&lay.inbox.join(name), b"no picture").unwrap();
        }
        assert_eq!(once(&cfg).failed.len(), 2);
        assert_eq!(std::fs::read_dir(&lay.failed).unwrap().count(), 4);
    }

    #[test]
    fn a_folder_in_the_way_is_a_taken_name() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        std::fs::create_dir(lay.processing.join("a.jpg")).unwrap();
        picture(&lay.inbox.join("a.jpg"), 0.3);
        assert_eq!(claim_one(&cfg, &lay, "a.jpg"), "a_2.jpg");
    }

    #[test]
    fn results_count_whatever_their_format() {
        let t = tempfile::tempdir().unwrap();
        let (mut cfg, lay) = config(t.path());
        cfg.raw.steps.export.jpeg = false;
        for (name, result) in [("a.png", "a.jpg"), ("b.png", "id")] {
            let id = phr_core::ImageId::from_rel(name);
            let result = result.replace("id", &format!("{id}.tif"));
            std::fs::write(lay.outbox.join(result), b"of another picture").unwrap();
            std::fs::write(lay.inbox.join(name), b"x").unwrap();
            assert_eq!(claim_one(&cfg, &lay, name), name.replace('.', "_2."));
        }
    }

    #[test]
    fn a_new_file_is_not_taken_for_an_earlier_one() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        let time = SystemTime::now() - DAY;
        let drop_file = |content: &[u8]| {
            let p = lay.inbox.join("a.jpg");
            std::fs::write(&p, content).unwrap();
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(time).unwrap();
        };
        let hash = || {
            let id = phr_core::ImageId::from_rel("a.jpg");
            let work = inbox_config(&cfg).unwrap().work_dir;
            let v: Value = read_json(&work.join(id.as_str()).join("source.json")).unwrap();
            v["sha256"].clone()
        };
        drop_file(b"no picture 1");
        once(&cfg);
        let first = hash();
        drop_file(b"no picture 2"); // same name, size and time
        once(&cfg);
        assert_ne!(hash(), first);
    }

    #[test]
    fn an_archived_original_stays_read_only() {
        let t = tempfile::tempdir().unwrap();
        let (lay, it) = processed(t.path());
        let archived = lay.originals.join("box").join("a.jpg");
        std::fs::create_dir(archived.parent().unwrap()).unwrap();
        std::fs::hard_link(&it.src, &archived).unwrap();
        set_readonly(&archived, true).unwrap();
        archive_done(&lay, &it, &mut vec![]).unwrap();
        assert!(!it.src.exists());
        assert!(archived.metadata().unwrap().permissions().readonly());
    }

    #[test]
    fn a_number_fits_into_the_longest_name() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        for name in ["a".repeat(251) + ".jpg", "ä".repeat(125) + ".jpg"] {
            std::fs::write(lay.originals.join(&name), b"another picture").unwrap();
            std::fs::write(lay.inbox.join(&name), b"x").unwrap();
            let new = claim_one(&cfg, &lay, &name);
            assert!(new.ends_with("_2.jpg") && new.len() <= 255, "{new}");
        }
    }

    #[test]
    fn results_named_by_id_and_by_name_never_mix() {
        for id_first in [false, true] {
            let t = tempfile::tempdir().unwrap();
            let (cfg, lay) = config(t.path());
            let like_id = format!("{}.jpg", phr_core::ImageId::from_rel("a.jpg"));
            let names = if id_first {
                [&*like_id, "a.jpg"]
            } else {
                ["a.jpg", &*like_id]
            };
            for (name, brightness) in names.into_iter().zip([0.3, 0.5]) {
                picture(&lay.inbox.join(name), brightness);
                assert_eq!(once(&cfg).processed, 1);
            }
            assert!(lay.originals.join(names[0]).exists());
            assert!(!lay.originals.join(names[1]).exists(), "needs a new name");
        }
    }

    #[test]
    fn an_error_file_never_replaces_a_file() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        let first = lay.failed.join("a.jpg.error.txt");
        std::fs::write(&first, b"an original").unwrap();
        std::fs::write(lay.inbox.join("a.jpg"), b"no picture").unwrap();
        assert_eq!(once(&cfg).failed.len(), 1);
        assert_eq!(std::fs::read(&first).unwrap(), b"an original");
        assert!(lay.failed.join("a.jpg.error_2.txt").exists());
    }

    #[test]
    fn an_inbox_never_leads_to_the_batch_folder() {
        for inside in [false, true] {
            let t = tempfile::tempdir().unwrap();
            let (mut cfg, lay) = config(t.path());
            let scans = t.path().join("scans");
            let original = scans.join("box/a.jpg");
            picture(&original, 0.3);
            cfg.input_dir = Some(if inside {
                scans.join("box")
            } else {
                scans.clone()
            });
            std::fs::remove_dir(&lay.inbox).unwrap();
            crate::util::tests::link_dir(&scans, &lay.inbox);
            assert!(inbox_config(&cfg).is_err());
            let engine = Engine::new(&cfg);
            let intake = Intake {
                cfg: &cfg,
                engine: &engine,
                workers: 1,
                cancel: Arc::default(),
                log: &|_| {},
                recheck: Duration::ZERO,
                free_space: &crate::pipeline::free_space,
            };
            assert!(intake.once().is_err());
            assert!(original.exists());
        }
    }

    #[test]
    fn a_link_made_while_the_service_runs_is_noticed() {
        let t = tempfile::tempdir().unwrap();
        let (mut cfg, lay) = config(t.path());
        let scans = t.path().join("scans");
        let id = phr_core::ImageId::from_rel("a.jpg");
        let original = scans.join(id.as_str()).join("source.json");
        phr_io::write_atomic(&original, b"an original").unwrap();
        cfg.input_dir = Some(scans.clone());
        let engine = Engine::new(&cfg);
        let intake = Intake {
            cfg: &cfg,
            engine: &engine,
            workers: 1,
            cancel: Arc::default(),
            log: &|_| {},
            recheck: Duration::ZERO,
            free_space: &crate::pipeline::free_space,
        };
        let mut open = intake.open().unwrap();
        let work = lay.state.join("work");
        std::fs::remove_dir_all(&work).unwrap();
        crate::util::tests::link_dir(&scans, &work);
        picture(&lay.inbox.join("a.jpg"), 0.3);
        assert!(intake.cycle(&mut open).is_err());
        assert!(original.exists() && lay.inbox.join("a.jpg").exists());
    }

    #[test]
    fn the_cache_of_an_inbox_never_leads_to_originals() {
        use crate::util::tests::link_dir;
        let t = tempfile::tempdir().unwrap();
        let (mut cfg, lay) = config(t.path());
        let scans = t.path().join("scans");
        std::fs::create_dir(&scans).unwrap();
        cfg.input_dir = Some(scans.clone());
        assert!(inbox_config(&cfg).is_ok());
        let work = lay.state.join("work");
        for target in [&scans, &lay.originals] {
            link_dir(target, &work);
            assert!(inbox_config(&cfg).is_err());
            std::fs::remove_dir(&work)
                .or_else(|_| std::fs::remove_file(&work))
                .unwrap();
        }
        let elsewhere = t.path().join("fast drive");
        std::fs::create_dir(&elsewhere).unwrap();
        link_dir(&elsewhere, &work);
        picture(&lay.inbox.join("a.jpg"), 0.3);
        assert_eq!(once(&cfg).processed, 1);
        let files = std::fs::read_dir(&elsewhere).unwrap().flatten();
        assert_eq!(files.filter(|e| e.path().is_dir()).count(), 1);

        cfg.input_dir = None;
        std::fs::remove_dir_all(&lay.state).unwrap();
        link_dir(&lay.originals, &lay.state);
        assert!(inbox_config(&cfg).is_err());
    }

    #[test]
    fn a_failure_counts_even_if_the_file_cannot_be_moved() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        phr_io::write_atomic(&lay.inbox.join("box/a.jpg"), b"no picture").unwrap();
        std::fs::write(lay.failed.join("box"), b"in the way").unwrap();
        let r = once(&cfg);
        assert_eq!((r.failed.len(), r.notes.is_empty()), (1, false));
        assert!(lay.processing.join("box/a.jpg").exists());
    }

    #[test]
    fn huge_waiting_times_are_no_crash() {
        let t = tempfile::tempdir().unwrap();
        let (mut cfg, lay) = config(t.path());
        cfg.raw.inbox.stable_seconds = 1e20;
        picture(&lay.inbox.join("a.jpg"), 0.3);
        assert!(try_once(&cfg).is_none());
    }

    #[test]
    fn the_log_is_never_written_into_an_original() {
        let t = tempfile::tempdir().unwrap();
        let (cfg, lay) = config(t.path());
        let original = lay.failed.join("b.jpg");
        let log = lay.state.join("intake.log.jsonl");
        std::fs::write(&original, b"an original").unwrap();
        let check = || {
            picture(&lay.inbox.join("a.jpg"), 0.3);
            assert_eq!(once(&cfg).processed, 1);
            assert_eq!(std::fs::read(&original).unwrap(), b"an original");
            std::fs::remove_file(&log).unwrap();
        };
        std::fs::hard_link(&original, &log).unwrap();
        check();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&original, &log).unwrap();
            check();
        }
    }
}
