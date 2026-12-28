//! Atomic file replacement: write a temporary file next to the target, then rename it over the
//! target. A dropped, uncommitted or failed [`AtomicFile`] removes its temporary file.

use crate::{IoError, Result};
use std::fs::File;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct AtomicFile {
    target: PathBuf,
    tmp: PathBuf,
    /// `None` once the temporary file has become the target
    file: Option<BufWriter<File>>,
}

impl AtomicFile {
    pub fn create(target: &Path) -> Result<Self> {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| IoError::io(parent, e))?;
        }
        let (tmp, file) = create_tmp(target)?;
        Ok(Self {
            target: target.to_path_buf(),
            tmp,
            file: Some(BufWriter::with_capacity(1 << 20, file)),
        })
    }

    fn writer(&mut self) -> &mut BufWriter<File> {
        self.file.as_mut().expect("not committed")
    }

    /// The target is only replaced after all data has reached the disk.
    pub fn commit(mut self) -> Result<()> {
        let w = self.writer();
        w.flush()
            .and_then(|()| w.get_ref().sync_all())
            .map_err(|e| IoError::io(&self.target, e))?;
        // Windows cannot rename an open file
        drop(self.file.take());
        std::fs::rename(&self.tmp, &self.target).map_err(|e| {
            let _ = std::fs::remove_file(&self.tmp);
            IoError::io(&self.target, e)
        })
    }
}

/// A new file next to `target` that no other writer uses and that never replaces an existing one.
/// The name is short, because `target` may already have the longest name allowed. It ends in
/// `.tmp`, which the inbox ignores.
pub(crate) fn create_tmp(target: &Path) -> Result<(PathBuf, File)> {
    static N: AtomicU64 = AtomicU64::new(0);
    loop {
        let name = format!(
            "phr-{}-{}.tmp",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        );
        let tmp = target.with_file_name(name);
        if tmp == target {
            continue;
        }
        match File::create_new(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(IoError::io(&tmp, e)),
        }
    }
}

impl Write for AtomicFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writer().write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.writer().flush()
    }
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        if let Some(w) = self.file.take() {
            // the unwritten rest of the buffer is not wanted any more
            drop(w.into_parts());
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Write `bytes` to `target` atomically.
pub fn write_atomic(target: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = AtomicFile::create(target)?;
    f.write_all(bytes).map_err(|e| IoError::io(target, e))?;
    f.commit()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(dir: &Path) -> usize {
        std::fs::read_dir(dir).unwrap().count()
    }

    #[test]
    fn commit_and_drop() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("sub/ä.txt");
        write_atomic(&p, b"x").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"x");
        {
            let mut f = AtomicFile::create(&p).unwrap();
            f.write_all(b"y").unwrap();
        }
        assert_eq!(std::fs::read(&p).unwrap(), b"x");
        assert_eq!(files(p.parent().unwrap()), 1);
    }

    #[test]
    fn an_existing_tmp_file_is_left_alone() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a.txt");
        std::fs::write(t.path().join("a.txt.tmp"), b"someone else's").unwrap();
        write_atomic(&p, b"x").unwrap();
        let other = std::fs::read(t.path().join("a.txt.tmp")).unwrap();
        assert_eq!(other, b"someone else's");
    }

    #[test]
    fn the_longest_file_name_works() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a".repeat(255));
        write_atomic(&p, b"x").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"x");
    }

    #[test]
    fn the_target_is_never_its_own_tmp_file() {
        let t = tempfile::tempdir().unwrap();
        let mut target = t.path().join("a");
        for _ in 0..20 {
            let f = AtomicFile::create(&target).unwrap();
            assert_ne!(f.tmp, target);
            // the name the next temporary file would get
            let name = f.tmp.file_stem().unwrap().to_str().unwrap().to_string();
            let (start, n) = name.rsplit_once('-').unwrap();
            let next = n.parse::<u64>().unwrap() + 1;
            target = t.path().join(format!("{start}-{next}.tmp"));
        }
    }

    #[test]
    fn two_writers_of_one_target_do_not_mix() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a.txt");
        let mut a = AtomicFile::create(&p).unwrap();
        let mut b = AtomicFile::create(&p).unwrap();
        a.write_all(b"aaaa").unwrap();
        b.write_all(b"bb").unwrap();
        a.commit().unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"aaaa");
        b.commit().unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"bb");
    }

    #[test]
    fn a_failed_rename_leaves_no_tmp_file() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a");
        std::fs::create_dir_all(p.join("not empty")).unwrap();
        assert!(write_atomic(&p, b"x").is_err());
        assert_eq!(files(t.path()), 1);
    }
}
