//! Prepare stage (CPU, parallel workers): hash and optional backup of the original, dust
//! detection → mask, plan of the later stages.

use super::*;
use crate::util::{file_stamp, key, outside_input};
use phr_core::steps::{dust, faces};

/// Part of this stage's cache key: bump it when a change in this file can change results. The
/// steps have their own versions.
pub const VERSION: &str = "2";

impl Run<'_> {
    pub(super) fn prepare(&self, item: Item) -> Result<Job, String> {
        let t = Instant::now();
        let steps = self.cfg.steps_for(&item.rel).map_err(|e| e.to_string())?;
        let wd = self.cfg.work_dir.join(item.id.as_str());
        outside_input(&wd, self.cfg.input_dir.as_deref()).map_err(|e| e.to_string())?;
        let mut room = None;
        let sha = self.identify(&item, &wd, &mut room)?;
        let mut job = Job {
            item,
            steps,
            wd,
            original: None,
            info: None,
            mask: None,
            unsaved: None,
            checkpoint: None,
            dust_key: String::new(),
            gpu_key: String::new(),
            gpu_cached: false,
            reserved: None,
            room,
        };
        let cached = self.dust(&mut job, &sha)?;
        if cached {
            self.cached.lock().expect("poisoned").prepare += 1;
        }

        // plan the later stages: load the original here (in parallel) if they need it
        job.gpu_key = gpu::key_for(&job.dust_key, &job.steps, &self.gpu_models(&job.steps));
        job.gpu_cached = self.gpu_done(&job);
        let finish_key = self.finish_key(
            &job,
            self.face_models(&job.steps),
            self.exposure_model(&job.steps),
        );
        let done = job.gpu_cached && self.finish_done(&job, &finish_key);
        self.set_unfinished(&job.item, !done);
        if !done {
            self.reserve_room(&job.item, &mut job.room)?;
            self.load_reserved(&mut job)?;
        }
        self.progress("prepare", &job.item, cached, t);
        Ok(job)
    }

    /// Load the original as soon as there is room for it in memory. Reserve the disk space first:
    /// an image that waits for it must not hold memory.
    fn load_reserved(&self, job: &mut Job) -> Result<Arc<Rgb32>, String> {
        if job.reserved.is_none() {
            // reading an unusable file reports the error
            let pixels = phr_io::pixel_count(&job.item.src).unwrap_or(0);
            job.reserved = Some(self.memory.reserve(pixels));
        }
        job.load_original()
    }

    /// sha256 of the original, remembered by size and modification time, and its backup.
    fn identify(&self, item: &Item, wd: &Path, room: &mut Option<Room>) -> Result<String, String> {
        let (bytes, mtime_ns) =
            file_stamp(&item.src).map_err(|e| format!("{}: {e}", item.src.display()))?;
        let meta = wd.join("source.json");
        let known = read_json::<SourceInfo>(&meta).filter(|p| {
            !self.opt.force && p.rel == item.rel && p.bytes == bytes && p.mtime_ns == mtime_ns
        });
        let sha256 = match &known {
            Some(p) => p.sha256.clone(),
            None => phr_io::sha256_file(&item.src).map_err(|e| e.to_string())?,
        };
        let mut backup = None;
        if let Some(dir) = &self.cfg.originals_backup {
            let path = dir.join(&item.rel);
            let name = path.display().to_string();
            let saved = known.is_some_and(|p| p.backup.as_ref() == Some(&name));
            if !(saved && path.is_file()) {
                outside_input(&path, self.cfg.input_dir.as_deref()).map_err(|e| e.to_string())?;
                if !path.is_file() {
                    self.reserve_room(item, room)?;
                }
                backup_original(&item.src, &path, &sha256)
                    .map_err(|e| format!("backup {name}: {e}"))?;
            }
            backup = Some(name);
        }
        let source = SourceInfo {
            path: item.src.display().to_string(),
            rel: item.rel.clone(),
            bytes,
            mtime_ns,
            sha256: sha256.clone(),
            backup,
        };
        write_json(&meta, &source).map_err(|e| e.to_string())?;
        Ok(sha256)
    }

    /// Find the dust and write the mask, unless this is already done. Returns whether it was.
    fn dust(&self, job: &mut Job, sha: &str) -> Result<bool, String> {
        let steps = job.steps.clone();
        let p = &steps.dust;
        let detector = (p.enabled && p.protect_faces)
            .then(|| self.engine.detector())
            .flatten();
        let face_model = detector.as_ref().map(|d| d.fingerprint());
        job.dust_key = key(&json!(["dust", VERSION, dust::VERSION, sha, p, face_model]));
        let meta = job.wd.join("dust.json");
        let mask_path = job.wd.join("dust_mask.png");
        if !self.opt.force
            && read_json::<DustFile>(&meta).is_some_and(|m| m.key == job.dust_key)
            && (!p.enabled || mask_path.is_file())
        {
            return Ok(true);
        }
        self.reserve_room(&job.item, &mut job.room)?;
        forget(&meta)?;
        let t = Instant::now();
        let entry = if p.enabled {
            let img = self.load_reserved(job)?;
            let faces = match &detector {
                Some(d) => {
                    faces::detect_faces(&img, d.as_ref(), 2048, p.protect_faces_score as f32)
                        .map_err(|e| e.to_string())?
                }
                None => vec![],
            };
            let protect = (!faces.is_empty())
                .then(|| dust::face_protect_mask(img.width(), img.height(), &faces, 1.4));
            let (mask, mut metrics, mut warnings) = dust::detect(&img, p, protect.as_ref());
            metrics.faces_protected = faces.len();
            if p.protect_faces && detector.is_none() {
                warnings.push(
                    "the face detector is unavailable: faces are not protected from dust removal"
                        .into(),
                );
            }
            phr_io::write_mask(&mask_path, &mask).map_err(|e| e.to_string())?;
            job.mask = Some(mask);
            StepEntry::new(p, &metrics, warnings, t)
        } else {
            StepEntry::new(p, &json!({"spots": 0, "disabled": true}), vec![], t)
        };
        let result = DustFile {
            key: job.dust_key.clone(),
            entry,
        };
        write_json(&meta, &result).map_err(|e| e.to_string())?;
        Ok(false)
    }
}

/// Copy the original and check the copy. An existing backup is never replaced.
fn backup_original(src: &Path, dst: &Path, sha: &str) -> Result<(), String> {
    // one at a time: through a link in the backup folder two images can have the same `dst`
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let same = |p: &Path| phr_io::sha256_file(p).map(|s| s == sha);
    if dst.exists() {
        return match same(dst) {
            Ok(true) => Ok(()),
            Ok(false) => Err(
                "it holds another version of this image. Move it away to save \
                              the current one"
                    .into(),
            ),
            Err(e) => Err(e.to_string()),
        };
    }
    if let Some(p) = dst.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let mut part = dst.as_os_str().to_os_string();
    part.push(".part");
    let part = PathBuf::from(part);
    std::fs::copy(src, &part).map_err(|e| e.to_string())?;
    if !same(&part).map_err(|e| e.to_string())? {
        let _ = std::fs::remove_file(&part);
        return Err("the copy differs from the original".into());
    }
    std::fs::rename(&part, dst).map_err(|e| e.to_string())?;
    // only a help against accidents, not every file system can do it
    if let Ok(md) = std::fs::metadata(dst) {
        let mut perm = md.permissions();
        perm.set_readonly(true);
        let _ = std::fs::set_permissions(dst, perm);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn two_images_never_share_a_backup() {
        let t = tempfile::tempdir().unwrap();
        for round in 0..20 {
            let dst = t.path().join(format!("backup/{round}.jpg"));
            let start = Barrier::new(2);
            let save = |n: u8| {
                let src = t.path().join(format!("{n}.jpg"));
                std::fs::write(&src, vec![n; 300_000]).unwrap();
                let sha = phr_io::sha256_file(&src).unwrap();
                start.wait();
                backup_original(&src, &dst, &sha).is_ok()
            };
            let saved = std::thread::scope(|sc| {
                let (a, b) = (sc.spawn(|| save(1)), sc.spawn(|| save(2)));
                [a.join().unwrap(), b.join().unwrap()]
            });
            let kept = std::fs::read(&dst).unwrap();
            assert_eq!(saved, [kept[0] == 1, kept[0] == 2], "round {round}");
            assert_eq!(
                std::fs::read_dir(t.path().join("backup")).unwrap().count(),
                round + 1
            );
        }
    }
}
