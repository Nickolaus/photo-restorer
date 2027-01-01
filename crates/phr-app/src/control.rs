//! What another process (`phr stop`, `phr clean`) needs to steer a run: one lock per cache and a
//! request to stop. Both are files in `work_dir`:
//!
//! - `run.lock`: locked as long as `phr run` works (`phr watch` locks its inbox instead)
//! - `run.stop`: created to ask a run to stop after the images in progress

use crate::util::lock;
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

pub fn lock_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.lock")
}

fn stop_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.stop")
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
