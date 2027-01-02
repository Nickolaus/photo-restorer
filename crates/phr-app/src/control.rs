//! What another process (a GUI, `phr stop`, `phr clean`) needs to follow and steer a run: one lock
//! per cache, a request to stop, and the progress as JSON lines. All of it is files in `work_dir`:
//!
//! - `run.lock`: locked as long as `phr run` works (`phr watch` locks its inbox instead)
//! - `run.stop`: created to ask a run to stop after the images in progress
//! - `run.active`: locked as long as `phr run` or `phr watch` works, so while there is something to
//!   stop; `phr clean` and `phr review` only take the lock that keeps others out
//! - `run.gate`: locked for a moment while a run starts or is asked to stop
//! - `run.events.jsonl`: one event per line (see `Events`), replaced by each run
//!
//! So they outlive the process that reads them, and a run does not depend on its reader.

use crate::util::{lock, now, try_lock};
use serde_json::{Value, json};
use std::fs::{File, TryLockError};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub fn lock_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.lock")
}

fn active_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.active")
}

fn stop_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.stop")
}

pub fn events_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.events.jsonl")
}

/// Is a process at work that holds this lock? Any number of programs can look at the same time. But
/// the look shares the lock for a moment, so a process that wants to start tries again, see
/// [`lock_cache`].
pub fn is_held(lock_file: &Path) -> bool {
    let look = |f: File| matches!(f.try_lock_shared(), Err(TryLockError::WouldBlock));
    File::open(lock_file).is_ok_and(look)
}

/// A request to stop that was not yet answered.
pub fn stop_requested(work_dir: &Path) -> bool {
    stop_file(work_dir).exists()
}

/// Keep every other `phr` out of this cache and of the results made from it, until the file is
/// dropped or the process ends.
pub fn lock_cache(work_dir: &Path) -> Result<File, String> {
    std::fs::create_dir_all(work_dir).map_err(|e| format!("{}: {e}", work_dir.display()))?;
    let busy = "another phr is working with these pictures";
    for _ in 0..5 {
        if let Ok(file) = lock(&lock_file(work_dir), busy) {
            return Ok(file);
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    lock(&lock_file(work_dir), busy)
}

/// Wait until no run starts in `work_dir` and no request to stop is made, and prevent both until the
/// file is dropped.
fn gate(work_dir: &Path) -> Result<File, String> {
    let path = work_dir.join("run.gate");
    let error = |e: std::io::Error| format!("{}: {e}", path.display());
    std::fs::create_dir_all(work_dir).map_err(error)?;
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(error)?;
    file.lock().map_err(error)?;
    Ok(file)
}

/// A process that answers a request to stop, until this is dropped or the process ends.
pub struct Active {
    _active: File,
    _lock: File,
}

/// Take the lock of a run and drop a request to stop an earlier one. A request made from now on
/// counts for this run.
pub fn start(
    work_dir: &Path,
    take_lock: impl FnOnce() -> Result<File, String>,
) -> Result<Active, String> {
    let _gate = gate(work_dir)?;
    let _lock = take_lock()?;
    let _active = lock(&active_file(work_dir), "another phr is at work")?;
    forget_stop(work_dir)?;
    Ok(Active { _active, _lock })
}

/// Ask the run or the inbox service that works in `work_dir` to stop. `false` if there is none.
pub fn stop(work_dir: &Path) -> Result<bool, String> {
    // without a cache there was no run yet, and none is made here
    if !work_dir.is_dir() {
        return Ok(false);
    }
    let _gate = gate(work_dir)?;
    if try_lock(&active_file(work_dir))?.is_some() {
        return Ok(false);
    }
    request_stop(work_dir)?;
    Ok(true)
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
    if !cancel.load(Ordering::Relaxed) && stop_requested(work_dir) {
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

    /// For a run whose events cannot be written. It starts no image.
    pub fn none() -> Self {
        Self(Mutex::new(None))
    }

    /// Was everything written so far?
    pub fn work(&self) -> bool {
        self.0.lock().expect("poisoned").is_some()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_made_while_a_run_starts_counts() {
        let t = tempfile::tempdir().unwrap();
        let work = t.path();
        request_stop(work).unwrap(); // for an earlier run
        std::thread::scope(|s| {
            let mut stopping = None;
            let run = start(work, || {
                let lock = lock_cache(work)?;
                stopping = Some(s.spawn(|| stop(work)));
                // time enough for the request, if nothing held it back
                std::thread::sleep(std::time::Duration::from_millis(200));
                Ok(lock)
            });
            assert!(stopping.unwrap().join().unwrap().unwrap());
            assert!(stop_file(work).exists());
            // not only dropped: on Linux a process that another test starts has a copy for a moment
            let run = run.unwrap();
            run._active.unlock().unwrap();
            run._lock.unlock().unwrap();
        });
        assert!(!stop(work).unwrap());
        assert!(!stop(&work.join("none")).unwrap() && !work.join("none").exists());
        // `phr clean` and `phr review` do not listen
        let _lock = lock_cache(work).unwrap();
        assert!(!stop(work).unwrap());
    }

    #[test]
    fn looking_at_a_lock_does_not_hold_it() {
        let t = tempfile::tempdir().unwrap();
        let path = lock_file(t.path());
        assert!(!is_held(&path) && !path.exists());
        std::fs::write(&path, "").unwrap();
        let other = File::open(&path).unwrap();
        other.try_lock_shared().unwrap(); // another program looks as well
        assert!(!is_held(&path));
        drop(other);
        let _lock = lock_cache(t.path()).unwrap();
        assert!(is_held(&path));
    }

    #[test]
    fn a_lock_that_cannot_be_checked_is_not_a_run() {
        let t = tempfile::tempdir().unwrap();
        let path = active_file(t.path());
        std::fs::write(&path, "").unwrap();
        let writable = std::fs::metadata(&path).unwrap().permissions();
        let mut locked = writable.clone();
        locked.set_readonly(true);
        std::fs::set_permissions(&path, locked).unwrap();
        // the administrator of a Linux system may write to it all the same
        let result = stop(t.path());
        std::fs::set_permissions(&path, writable).unwrap();
        assert!(!matches!(result, Ok(true)), "{result:?}");
        assert!(!stop_file(t.path()).exists());
    }
}
