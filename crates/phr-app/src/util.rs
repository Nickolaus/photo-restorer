//! JSON files, cache keys, file stamps and the protection of the originals.

use phr_core::config::path_within;
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fs::{File, TryLockError};
use std::path::Path;
use std::time::{Instant, UNIX_EPOCH};

/// `None` if the file is missing or does not fit: all JSON files read here can be rebuilt.
pub fn read_json<T: DeserializeOwned>(p: &Path) -> Option<T> {
    let text = std::fs::read_to_string(p).ok()?;
    serde_json::from_str(&text).ok()
}

/// Pretty JSON, written atomically.
pub fn write_json<T: Serialize + ?Sized>(p: &Path, v: &T) -> phr_io::Result<()> {
    let text = serde_json::to_string_pretty(v).map_err(|e| phr_io::IoError::encode(p, e))?;
    phr_io::write_atomic(p, text.as_bytes())
}

/// Cache key: hash of the parameters and versions a result depends on. Objects have sorted keys.
pub fn key(parts: &serde_json::Value) -> String {
    phr_io::hash::sha256_bytes(parts.to_string().as_bytes())[..24].to_string()
}

/// The local time with its offset, as RFC 3339.
pub(crate) fn now() -> String {
    let now = jiff::Zoned::now();
    now.strftime("%Y-%m-%dT%H:%M:%S%:z").to_string()
}

/// Seconds since `t`, rounded for the records.
pub fn secs(t: Instant) -> f64 {
    phr_core::metrics::round(t.elapsed().as_secs_f64(), 2)
}

/// Size and modification time (ns) of a file: if both are unchanged, so is the content.
pub fn file_stamp(p: &Path) -> std::io::Result<(u64, i128)> {
    let md = std::fs::metadata(p)?;
    let mtime_ns = match md.modified()?.duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_nanos() as i128,
        Err(e) => -(e.duration().as_nanos() as i128),
    };
    Ok((md.len(), mtime_ns))
}

/// Lock a file, which is created if needed, or fail with the message `busy`. The lock ends when the
/// file is dropped or with the process, however that ends.
pub fn lock(path: &Path, busy: &str) -> Result<File, String> {
    try_lock(path)?.ok_or_else(|| format!("{busy} ({})", path.display()))
}

/// Like [`lock`], but `None` if another process holds the lock.
pub(crate) fn try_lock(path: &Path) -> Result<Option<File>, String> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(format!("{}: {e}", path.display())),
    }
}

/// Error if `target` is `input` (a folder or one original) or lies in it, also through links. Call it before writing to a folder
/// the user can choose: the check of the configuration does not see links further down.
pub fn outside_input(target: &Path, input: Option<&Path>) -> phr_io::Result<()> {
    if input.is_some_and(|i| path_within(target, i)) {
        let msg = "this path leads to the originals, which are never written to";
        return Err(phr_io::IoError::encode(target, msg));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn times_before_1970_differ() {
        let f = tempfile::NamedTempFile::new().unwrap();
        let stamp = |seconds| {
            let time = UNIX_EPOCH - Duration::from_secs(seconds);
            f.as_file().set_modified(time).unwrap();
            file_stamp(f.path()).unwrap()
        };
        assert_ne!(stamp(1), stamp(2));
    }

    /// A folder link that needs no special rights: a junction on Windows, else a symlink.
    pub fn link_dir(target: &Path, link: &Path) {
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, link).unwrap();
        #[cfg(windows)]
        assert!(
            std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .args([link, target])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}
