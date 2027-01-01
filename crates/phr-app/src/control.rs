//! What another process (a GUI, `phr stop`, `phr clean`) needs to follow and steer a run: one lock
//! per cache, a request to stop, and the progress as JSON lines. All of it is files in `work_dir`:
//!
//! - `run.lock`: locked as long as `phr run` works (`phr watch` locks its inbox instead)
//! - `run.stop`: created to ask a run to stop after the images in progress
//! - `run.events.jsonl`: one event per line (see `Events`), replaced by each run
//!
//! So they outlive the process that reads them, and a run does not depend on its reader.

use crate::util::{lock, now};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn lock_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.lock")
}

fn stop_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.stop")
}

pub fn events_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.events.jsonl")
}

/// Keep every other `phr` out of this cache and of the results made from it, until the file is
/// dropped or the process ends.
pub fn lock_cache(work_dir: &Path) -> Result<File, String> {
    std::fs::create_dir_all(work_dir).map_err(|e| format!("{}: {e}", work_dir.display()))?;
    lock(
        &lock_file(work_dir),
        "another phr is working with these pictures",
    )
}

/// Ask the process that works in `work_dir` to stop after the images in progress.
pub fn request_stop(work_dir: &Path) -> Result<(), String> {
    let path = stop_file(work_dir);
    phr_io::write_atomic(&path, b"").map_err(|e| e.to_string())
}

/// Drop a request nobody has answered: it was meant for an earlier run. Call it with the lock.
pub fn forget_stop(work_dir: &Path) -> Result<(), String> {
    let path = stop_file(work_dir);
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(format!("{}: {e}", path.display())),
        _ => Ok(()),
    }
}

/// Is `cancel` set? A request to stop sets it.
pub(crate) fn cancelled(cancel: &AtomicBool, work_dir: &Path) -> bool {
    if !cancel.load(Ordering::Relaxed) && stop_file(work_dir).exists() {
        cancel.store(true, Ordering::Relaxed);
    }
    cancel.load(Ordering::Relaxed)
}

/// The progress of a run. Every event has `event` and `time`:
///
/// - `run`: the run starts; `version` of this format, `pid`, `images`, `workers`, `device`
/// - `stage`: `state` is "started" or "done", the latter with `cached` and `seconds`
/// - `image`: a picture is through; `result` is "ok" or "error" (with `error`), and `settled` of
///   the `images` have a result or an error. `manifest` tells whether its manifest is written; if
///   not, the run tries again at its end.
/// - `end`: the run is over, with the counts of the summary
///
/// A process that was killed leaves no `end` and may leave half a line, but its lock is free.
pub(crate) struct Events(Mutex<Option<File>>);

pub(crate) const EVENTS_VERSION: u32 = 1;

impl Events {
    /// A new file. The old one is deleted, not emptied: it could be a link to an original.
    pub fn create(work_dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(work_dir)?;
        let path = events_file(work_dir);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        Ok(Self(Mutex::new(Some(File::create_new(path)?))))
    }

    /// For a run whose events cannot be written. It goes on without them.
    pub fn none() -> Self {
        Self(Mutex::new(None))
    }

    pub fn send(&self, event: &str, mut fields: Value) {
        fields["event"] = json!(event);
        fields["time"] = json!(now());
        let mut file = self.0.lock().expect("poisoned");
        // in one piece; after a failed write the next line could continue a broken one
        if let Some(f) = file.as_mut()
            && f.write_all(format!("{fields}\n").as_bytes()).is_err()
        {
            *file = None;
        }
    }
}
