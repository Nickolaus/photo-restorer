//! Free disk space: a warning before a run that will not fit, and a stop before a drive is full.

use crate::export::{output_base, output_files};
use crate::items::Item;
use phr_core::config::{Config, real_path};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

/// Compressed 16-bit pictures, for a grainy scan. Without compression it would be 6.
const TIFF_BYTES_PER_PIXEL: u64 = 5;
const JPEG_PIXELS_PER_BYTE: u64 = 4;
/// Never used: for review sheets, dust masks and other programs.
const SPARE: u64 = 2_000_000_000;

type Free<'a> = &'a dyn Fn(&Path) -> std::io::Result<u64>;

struct Drive {
    /// one of the folders on it
    folder: PathBuf,
    /// bytes of the files that are not there yet
    missing: u64,
}

/// What the images in progress can still write.
struct InProgress {
    images: usize,
    /// for each drive
    bytes: Vec<u64>,
}

pub(super) struct Space {
    drives: Vec<Drive>,
    /// bytes of all files of an image (by id), with the index of their drive
    sizes: BTreeMap<String, Vec<(usize, u64)>>,
    in_progress: Arc<(Mutex<InProgress>, Condvar)>,
}

/// Room for the files of one image until this is dropped.
pub(super) struct Room {
    in_progress: Arc<(Mutex<InProgress>, Condvar)>,
    sizes: Vec<(usize, u64)>,
}

/// Free bytes on the drive of `folder`, which does not have to exist yet.
pub fn free_space(folder: &Path) -> std::io::Result<u64> {
    fs4::available_space(existing(folder))
}

fn existing(folder: &Path) -> PathBuf {
    let real = real_path(folder);
    let found = real.ancestors().find(|p| p.exists());
    found.unwrap_or(&real).to_path_buf()
}

/// The same for all folders on one drive.
#[cfg(windows)]
fn drive_id(folder: &Path) -> String {
    let first = existing(folder);
    let first = first.components().next();
    first
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(unix)]
fn drive_id(folder: &Path) -> String {
    use std::os::unix::fs::MetadataExt;
    let device = existing(folder).metadata().map(|m| m.dev());
    device.map(|d| d.to_string()).unwrap_or_default()
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// A file the run writes.
struct Planned {
    folder: PathBuf,
    bytes: u64,
    missing: bool,
}

fn planned(cfg: &Config, i: &Item) -> Option<Vec<Planned>> {
    // an unusable file is an error of this image, which must not stop the run
    let pixels = phr_io::pixel_count(&i.src).unwrap_or(0);
    let steps = cfg.steps_for(&i.rel).ok()?;
    let tiff = pixels * TIFF_BYTES_PER_PIXEL;
    let wd = cfg.work_dir.join(i.id.as_str());
    let outputs = output_files(&output_base(cfg, i, &steps), &steps.export);
    // a finished image gets no new checkpoint, unless its settings have changed
    let finished = wd.join("finish.json").is_file() && outputs.iter().all(|o| o.is_file());
    let mut files = vec![Planned {
        folder: cfg.work_dir.clone(),
        bytes: tiff,
        missing: !finished && !wd.join("checkpoint.tif").is_file(),
    }];
    let mut add = |file: &Path, bytes| {
        files.push(Planned {
            folder: file.parent().unwrap_or(file).to_path_buf(),
            bytes,
            missing: !file.is_file(),
        });
    };
    for o in outputs {
        let is_tiff = o.extension().is_some_and(|e| e == "tif");
        add(
            &o,
            if is_tiff {
                tiff
            } else {
                pixels / JPEG_PIXELS_PER_BYTE
            },
        );
    }
    if let Some(dir) = &cfg.originals_backup {
        let backup = dir.join(&i.rel);
        // an existing one is never written again
        if !backup.is_file() {
            add(&backup, i.src.metadata().map_or(0, |m| m.len()));
        }
    }
    // small files: SPARE is enough, but on their drive too
    for folder in [&cfg.review_dir, &cfg.manifest_dir] {
        files.push(Planned {
            folder: folder.clone(),
            bytes: 0,
            missing: false,
        });
    }
    Some(files)
}

impl Space {
    pub fn plan(cfg: &Config, items: &[Item]) -> Self {
        Self::plan_with(cfg, items, &drive_id)
    }

    fn plan_with(cfg: &Config, items: &[Item], drive_id: &dyn Fn(&Path) -> String) -> Self {
        let files: Vec<_> = items.par_iter().map(|i| planned(cfg, i)).collect();
        // folders below the configured ones can be links to other drives
        let mut folders: BTreeMap<PathBuf, usize> = BTreeMap::new();
        let mut ids: Vec<String> = Vec::new();
        let mut drives: Vec<Drive> = Vec::new();
        let mut sizes = BTreeMap::new();
        for (item, files) in items.iter().zip(files) {
            let mut of_image = Vec::new();
            for f in files.unwrap_or_default() {
                let n = *folders.entry(f.folder).or_insert_with_key(|folder| {
                    let id = drive_id(folder);
                    ids.iter().position(|i| *i == id).unwrap_or_else(|| {
                        ids.push(id);
                        drives.push(Drive {
                            folder: folder.clone(),
                            missing: 0,
                        });
                        ids.len() - 1
                    })
                });
                drives[n].missing += if f.missing { f.bytes } else { 0 };
                of_image.push((n, f.bytes));
            }
            sizes.insert(item.id.to_string(), of_image);
        }
        let in_progress = InProgress {
            images: 0,
            bytes: vec![0; drives.len()],
        };
        Self {
            drives,
            sizes,
            in_progress: Arc::new((Mutex::new(in_progress), Condvar::new())),
        }
    }

    /// Drives that cannot hold the results of the whole run.
    pub fn warnings(&self, free: Free) -> Vec<String> {
        // a finished set needs no space
        let work_left = self.drives.iter().any(|d| d.missing > 0);
        let check = |d: &Drive| {
            let folder = d.folder.display();
            match free(&d.folder) {
                Ok(free) if work_left && free < d.missing + SPARE => Some(format!(
                    "the run needs about {} more on the drive of {folder}, but only {} are free: \
                     it will stop before the drive is full",
                    gb(d.missing),
                    gb(free)
                )),
                Ok(_) => None,
                Err(e) => Some(format!("free space on the drive of {folder} unknown: {e}")),
            }
        };
        self.drives.iter().filter_map(check).collect()
    }

    /// Room for all files of an image, before it writes the first one. If it does not fit, this
    /// waits for the images in progress, which may need less than reserved. An error if it does not
    /// fit after that either. The caller must not hold anything they wait for, such as memory.
    pub fn reserve(&self, id: &str, free: Free) -> Result<Room, String> {
        let sizes = self.sizes.get(id).cloned().unwrap_or_default();
        let (state, freed) = &*self.in_progress;
        let mut state = state.lock().expect("poisoned");
        loop {
            let mut needed = state.bytes.clone();
            sizes.iter().for_each(|(n, bytes)| needed[*n] += bytes);
            let full = sizes.iter().find_map(|(n, _)| {
                let left = free(&self.drives[*n].folder).ok()?;
                (left < needed[*n] + SPARE).then_some((&self.drives[*n].folder, left))
            });
            let Some((folder, left)) = full else {
                state.images += 1;
                state.bytes = needed;
                return Ok(Room {
                    in_progress: self.in_progress.clone(),
                    sizes,
                });
            };
            if state.images == 0 {
                return Err(format!(
                    "stopped, the drive of {} is almost full ({} free). Make room, then start \
                     again: finished work is kept",
                    folder.display(),
                    gb(left)
                ));
            }
            state = freed.wait(state).expect("poisoned");
        }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        let (state, freed) = &*self.in_progress;
        let mut state = state.lock().expect("poisoned");
        state.images -= 1;
        for (n, bytes) in &self.sizes {
            state.bytes[*n] -= bytes;
        }
        freed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const G: u64 = 1_000_000_000;

    /// One drive; the images are called 0, 1, ...
    fn space(missing: u64, images: &[u64]) -> Space {
        let sizes = images.iter().enumerate();
        Space {
            drives: vec![Drive {
                folder: PathBuf::from("out"),
                missing,
            }],
            sizes: sizes.map(|(n, b)| (n.to_string(), vec![(0, *b)])).collect(),
            in_progress: Arc::new((
                Mutex::new(InProgress {
                    images: 0,
                    bytes: vec![0],
                }),
                Condvar::new(),
            )),
        }
    }

    #[test]
    fn the_warning_is_about_missing_files() {
        let s = space(10 * G, &[]);
        assert!(s.warnings(&|_| Ok(13 * G)).is_empty());
        assert!(s.warnings(&|_| Ok(11 * G))[0].contains("10.0 GB more"));
        assert!(space(0, &[]).warnings(&|_| Ok(0)).is_empty());
        let unknown = s.warnings(&|_| Err(std::io::Error::other("no such share")));
        assert!(unknown[0].contains("no such share"));
    }

    #[test]
    fn a_large_image_after_small_ones_needs_its_own_size() {
        let s = space(0, &[G, G, 6 * G]);
        for small in ["0", "1"] {
            assert!(s.reserve(small, &|_| Ok(4 * G)).is_ok());
        }
        assert!(s.reserve("2", &|_| Ok(4 * G)).is_err());
        assert!(s.reserve("2", &|_| Ok(8 * G)).is_ok());
        // unknown: go on
        let unknown = |_: &Path| Err(std::io::Error::other("?"));
        assert!(s.reserve("2", &unknown).is_ok());
    }

    #[test]
    fn a_tight_drive_waits_for_the_images_in_progress() {
        let s = space(0, &[5 * G, 5 * G, 5 * G]);
        let free = AtomicU64::new(12 * G);
        let left = |_: &Path| Ok(free.load(Ordering::Relaxed));
        let first = s.reserve("0", &left).ok().unwrap();
        let second = s.reserve("1", &left).ok().unwrap();
        std::thread::scope(|sc| {
            // fits only without the reservation of the first one, which wrote 1 GB instead of 5
            let third = sc.spawn(|| s.reserve("2", &left).is_ok());
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!third.is_finished());
            free.store(12 * G, Ordering::Relaxed);
            drop(first);
            assert!(third.join().unwrap());
        });
        drop(second);
        free.store(6 * G, Ordering::Relaxed);
        assert!(s.reserve("2", &left).is_err());
    }

    fn one_image(folder: &str) -> (tempfile::TempDir, Config, Vec<Item>, u64) {
        let t = tempfile::tempdir().unwrap();
        let src = t.path().join("input").join(folder).join("a.jpg");
        let img = phr_imaging::buffer::Rgb32::from_fn(40, 20, |_, _| [0.5; 3]);
        phr_io::write_jpeg(&src, &img, None, 90).unwrap();
        let bytes = src.metadata().unwrap().len();
        let text = "input_dir = \"input\"\noriginals_backup = \"backup\"\n";
        let cfg = Config::from_toml(text, &t.path().join("config.toml")).unwrap();
        let items = crate::items::discover(&cfg).items;
        (t, cfg, items, bytes)
    }

    #[test]
    fn folders_on_one_drive_are_added_up() {
        let (t, cfg, items, bytes) = one_image("");
        let missing = |s: Space| {
            assert_eq!(s.drives.len(), 1);
            s.drives[0].missing
        };
        let all = 4000 + 4000 + 200 + bytes;
        assert_eq!(missing(Space::plan(&cfg, &items)), all);
        phr_io::write_atomic(&cfg.output_dir.join("a.tif"), b"done").unwrap();
        assert_eq!(missing(Space::plan(&cfg, &items)), all - 4000);
        assert!(free_space(&t.path().join("not/there/yet")).unwrap() > 0);
    }

    #[test]
    fn a_folder_linked_to_another_drive_counts_there() {
        let (_t, cfg, items, bytes) = one_image("box");
        let linked = cfg.output_dir.join("box");
        let id = |folder: &Path| (folder == linked).to_string();
        let s = Space::plan_with(&cfg, &items, &id);
        let missing: Vec<u64> = s.drives.iter().map(|d| d.missing).collect();
        assert_eq!(missing, [4000 + bytes, 4000 + 200]);
        assert_eq!(s.drives[1].folder, linked);
    }

    #[test]
    fn only_drives_that_are_written_to_matter() {
        let (_t, cfg, items, _) = one_image("");
        let stops_if_full = |dir: &Path| {
            let id = |folder: &Path| folder.display().to_string();
            let s = Space::plan_with(&cfg, &items, &id);
            let free = |folder: &Path| Ok(if folder == dir { G } else { 9 * G });
            s.reserve(items[0].id.as_str(), &free).is_err()
        };
        let backup = cfg.originals_backup.clone().unwrap();
        for dir in [
            &cfg.work_dir,
            &cfg.output_dir,
            &cfg.review_dir,
            &cfg.manifest_dir,
            &backup,
        ] {
            assert!(stops_if_full(dir), "{}", dir.display());
        }
        phr_io::write_atomic(&backup.join("a.jpg"), b"saved").unwrap();
        assert!(!stops_if_full(&backup));
    }
}
