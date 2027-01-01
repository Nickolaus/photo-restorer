//! One lock per cache: `work_dir/run.lock` is locked as long as `phr run` works. `phr watch` locks its
//! inbox instead.

use crate::util::lock;
use std::fs::File;
use std::path::{Path, PathBuf};

pub fn lock_file(work_dir: &Path) -> PathBuf {
    work_dir.join("run.lock")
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
