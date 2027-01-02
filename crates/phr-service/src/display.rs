//! Pictures for the viewer, in tiles of several sizes. A scan of 120 megapixels takes 360 MB even in
//! 8 bit, so a page can only hold what is visible.
//!
//! The levels are numbered like those of OpenSeadragon: the largest is the full size, and each one
//! below has half the width and height, rounded up, down to one pixel. Small levels are made from
//! the preview of the last stage, which is there at once; the large ones need the whole file.

use phr_imaging::buffer::Rgb8;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

pub const TILE_SIZE: usize = 512;

/// The longer side of the previews that the last stage writes.
const PREVIEW_PX: usize = 1400;

/// Decoded pictures that are kept: a pair of 120 megapixels, or several usual ones.
const KEEP_BYTES: usize = 1_200_000_000;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Before,
    After,
}

/// Where a picture comes from.
pub struct Files {
    pub full: PathBuf,
    /// left, top, width, height of the part that is shown
    pub crop: Option<[usize; 4]>,
    pub preview: PathBuf,
    /// profile of the preview, which is saved without one
    pub profile: Option<Vec<u8>>,
    /// size after cropping
    pub size: (usize, usize),
}

pub fn max_level(size: (usize, usize)) -> u32 {
    size.0.max(size.1).next_power_of_two().trailing_zeros()
}

fn level_size(size: (usize, usize), below_full: u32) -> (usize, usize) {
    let half = |v: usize| v.div_ceil(1 << below_full);
    (half(size.0), half(size.1))
}

/// Half the size: the mean of 2 x 2 pixels, and of fewer at an odd edge.
fn halve(img: &Rgb8) -> Rgb8 {
    let (w, h) = img.dims();
    let mut out = Rgb8::new(w.div_ceil(2), h.div_ceil(2));
    out.par_rows_mut().for_each(|(y, row)| {
        let (a, b) = (img.row(2 * y), img.row((2 * y + 1).min(h - 1)));
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (l, r) = (6 * x, 3 * (2 * x + 1).min(w - 1));
            for c in 0..3 {
                let sum = a[l + c] as u16 + a[r + c] as u16 + b[l + c] as u16 + b[r + c] as u16;
                px[c] = ((sum + 2) / 4) as u8;
            }
        }
    });
    out
}

/// All levels of a picture, the full size first.
struct Pyramid {
    levels: Vec<Rgb8>,
}

impl Pyramid {
    fn new(full: Rgb8) -> Self {
        let mut levels = vec![full];
        while levels.last().expect("not empty").len_px() > 1 {
            levels.push(halve(levels.last().expect("not empty")));
        }
        Self { levels }
    }

    fn bytes(&self) -> usize {
        self.levels.iter().map(|l| l.len_px() * 3).sum()
    }
}

/// `None` while another request makes it.
type Entry = Option<Result<Arc<Pyramid>, String>>;

/// The pictures in memory, those used last at the end.
#[derive(Default)]
struct Cache {
    entries: Vec<(String, Entry)>,
    /// the picture somebody asked for last
    wanted: String,
}

impl Cache {
    fn touch(&mut self, key: &str) -> Option<&Entry> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        let e = self.entries.remove(i);
        self.entries.push(e);
        self.entries.last().map(|(_, e)| e)
    }

    /// Drop what was not used for the longest time. The last pair always stays.
    fn shrink(&mut self) {
        let size = |e: &Entry| match e {
            Some(Ok(p)) => p.bytes(),
            _ => 0,
        };
        let mut total: usize = self.entries.iter().map(|(_, e)| size(e)).sum();
        let mut i = 0;
        while total > KEEP_BYTES && i + 2 < self.entries.len() {
            match size(&self.entries[i].1) {
                0 => i += 1,
                n => {
                    total -= n;
                    self.entries.remove(i);
                }
            }
        }
    }
}

fn read_full(files: &Files) -> Result<Rgb8, String> {
    let mut img = phr_io::display::read_display(&files.full, None).map_err(|e| e.to_string())?;
    if let Some([x, y, w, h]) = files.crop {
        if x + w > img.width() || y + h > img.height() {
            return Err("the original has changed since it was restored".into());
        }
        img = img.crop(x, y, w, h);
    }
    if img.dims() != files.size {
        return Err("the picture has another size than expected".into());
    }
    Ok(img)
}

/// The key of a file as it is now. A run replaces files before it names the new result, so the version
/// alone could belong to other pixels. For the same reason nothing in memory stands for a missing file.
fn key_of(name: &str, file: &Path) -> String {
    match phr_app::util::file_stamp(file) {
        Ok((size, time)) => format!("{name}/{size}/{time}"),
        Err(_) => format!("{name}{MISSING}"),
    }
}

const MISSING: &str = "/missing";

#[derive(Default)]
pub struct Display {
    cache: Mutex<Cache>,
    changed: Condvar,
    /// one pair is read at a time: more would only fill the memory
    full: Mutex<()>,
}

/// The name of a picture in the cache. `version` changes with the result.
pub struct Key<'a> {
    pub id: &'a str,
    pub version: &'a str,
    pub side: Side,
}

impl Display {
    /// One tile as JPEG.
    pub fn tile(
        &self,
        key: &Key,
        files: &Files,
        level: u32,
        x: usize,
        y: usize,
    ) -> Result<Vec<u8>, String> {
        let max = max_level(files.size);
        let below = max.checked_sub(level).ok_or("no such level")?;
        let size = level_size(files.size, below);
        let (x0, y0) = (x.saturating_mul(TILE_SIZE), y.saturating_mul(TILE_SIZE));
        if x0 >= size.0 || y0 >= size.1 {
            return Err("no such tile".into());
        }
        let name = format!("{}/{}/{:?}", key.id, key.version, key.side);
        let pyramid = self.pyramid(&name, key.id, files, size)?;
        // in the preview the same level is at another place
        let img = pyramid
            .levels
            .iter()
            .find(|l| l.dims() == size)
            .ok_or("no such level")?;
        let (w, h) = (TILE_SIZE.min(size.0 - x0), TILE_SIZE.min(size.1 - y0));
        phr_io::display::tile_jpeg(&img.crop(x0, y0, w, h))
    }

    /// The preview, or the picture in about that size if `phr clean` has deleted the preview.
    pub fn preview(&self, files: &Files) -> Result<Rgb8, String> {
        if files.preview.is_file() {
            return phr_io::display::read_display(&files.preview, files.profile.as_deref())
                .map_err(|e| e.to_string());
        }
        let _one = self.full.lock().expect("poisoned");
        let mut img = read_full(files)?;
        // in 8 bit: a scan of 120 megapixels would take 1.4 GB as floats
        while img.width().max(img.height()) >= 2 * PREVIEW_PX {
            img = halve(&img);
        }
        Ok(img)
    }

    /// The levels from `size` down.
    fn pyramid(
        &self,
        name: &str,
        id: &str,
        files: &Files,
        size: (usize, usize),
    ) -> Result<Arc<Pyramid>, String> {
        let full = key_of(&format!("{name}/full"), &files.full);
        let preview = key_of(&format!("{name}/preview"), &files.preview);
        {
            let mut cache = self.cache.lock().expect("poisoned");
            cache.wanted = id.to_string();
            for key in [&full, &preview] {
                if let Some(Some(Ok(p))) = cache.touch(key)
                    && p.levels[0].width() >= size.0
                    && p.levels[0].height() >= size.1
                {
                    return Ok(p.clone());
                }
            }
        }
        // the largest level that the preview can fill
        let max = max_level(files.size);
        let on_disk = phr_io::display::read_size(&files.preview).ok();
        let small = on_disk.and_then(|p| {
            (0..=max)
                .map(|b| level_size(files.size, b))
                .find(|s| s.0 <= p.0.max(1) && s.1 <= p.1.max(1))
        });
        if let Some(top) = small.filter(|s| size.0 <= s.0 && size.1 <= s.1) {
            return self.once(&preview, || {
                let img = phr_io::display::read_display(&files.preview, files.profile.as_deref())
                    .map_err(|e| e.to_string())?;
                let img = phr_imaging::resize::resize(&img.to_f32(), top.0, top.1);
                Ok(Pyramid::new(img.to_u8()))
            });
        }
        self.once(&full, || {
            let _one = self.full.lock().expect("poisoned");
            if self.cache.lock().expect("poisoned").wanted != id {
                return Err(GONE.into());
            }
            Ok(Pyramid::new(read_full(files)?))
        })
    }

    /// Make a picture, or wait until another request has made it. An error is not kept.
    fn once(
        &self,
        key: &str,
        make: impl FnOnce() -> Result<Pyramid, String>,
    ) -> Result<Arc<Pyramid>, String> {
        let mut cache = self.cache.lock().expect("poisoned");
        loop {
            match cache.touch(key) {
                Some(Some(done)) => return done.clone(),
                Some(None) => cache = self.changed.wait(cache).expect("poisoned"),
                None => break,
            }
        }
        cache.entries.push((key.to_string(), None));
        drop(cache);
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make))
            .unwrap_or_else(|_| Err("internal error".into()))
            .map(Arc::new);
        let mut cache = self.cache.lock().expect("poisoned");
        cache.entries.retain(|(k, _)| k != key);
        // a file that has just appeared has another key from now on
        if made.is_ok() && !key.ends_with(MISSING) {
            cache.entries.push((key.to_string(), Some(made.clone())));
            cache.shrink();
        }
        drop(cache);
        self.changed.notify_all();
        made
    }
}

/// The error for a picture that is not shown any more.
const GONE: &str = "another picture is shown by now";

#[cfg(test)]
mod tests {
    use super::*;
    use phr_imaging::buffer::Rgb32;

    fn picture(w: usize, h: usize) -> Rgb32 {
        Rgb32::from_fn(w, h, |x, y| [x as f32 / w as f32, y as f32 / h as f32, 0.5])
    }

    fn files(dir: &Path) -> Files {
        let full = dir.join("full.tif");
        phr_io::write_tiff16(&full, &picture(3010, 1207), None).unwrap();
        let preview = dir.join("preview.jpg");
        phr_io::write_preview(&preview, &picture(3000, 1200), 1400, 88).unwrap();
        Files {
            full,
            crop: Some([6, 4, 3000, 1200]),
            preview,
            profile: None,
            size: (3000, 1200),
        }
    }

    fn size(jpeg: &[u8], dir: &Path) -> (usize, usize) {
        let p = dir.join("tile.jpg");
        std::fs::write(&p, jpeg).unwrap();
        phr_io::display::read_size(&p).unwrap()
    }

    #[test]
    fn levels_are_those_of_openseadragon() {
        assert_eq!(max_level((3000, 1200)), 12);
        assert_eq!(max_level((4096, 1)), 12);
        assert_eq!(max_level((1, 1)), 0);
        assert_eq!(level_size((3000, 1201), 3), (375, 151));
        let p = Pyramid::new(Rgb8::new(3000, 1201));
        assert_eq!(p.levels.len(), 13);
        for (b, l) in p.levels.iter().enumerate() {
            assert_eq!(l.dims(), level_size((3000, 1201), b as u32));
        }
    }

    #[test]
    fn small_levels_do_not_need_the_full_picture() {
        let t = tempfile::tempdir().unwrap();
        let f = files(t.path());
        let d = Display::default();
        let key = Key {
            id: "a",
            version: "1",
            side: Side::After,
        };
        // the full size, and its last tile
        assert_eq!(
            size(&d.tile(&key, &f, 12, 0, 0).unwrap(), t.path()),
            (512, 512)
        );
        assert_eq!(
            size(&d.tile(&key, &f, 12, 5, 2).unwrap(), t.path()),
            (440, 176)
        );
        assert!(d.tile(&key, &f, 12, 6, 0).is_err());
        assert!(d.tile(&key, &f, 13, 0, 0).is_err());

        std::fs::remove_file(&f.full).unwrap();
        let other = Key {
            id: "a",
            version: "2",
            side: Side::After,
        };
        assert_eq!(
            size(&d.tile(&other, &f, 10, 1, 0).unwrap(), t.path()),
            (238, 300)
        );
        assert!(d.tile(&other, &f, 11, 0, 0).is_err());
    }

    #[test]
    fn a_replaced_file_is_read_again() {
        let t = tempfile::tempdir().unwrap();
        let (f, d) = (files(t.path()), Display::default());
        let key = Key {
            id: "a",
            version: "1",
            side: Side::After,
        };
        let tiles = || [3, 12].map(|level| d.tile(&key, &f, level, 0, 0).unwrap());
        tiles(); // the small one comes from the preview as long as the full picture is not read
        let before = tiles();
        assert_eq!(before, tiles());
        // the run has written the new result, but not yet its version
        let other = Rgb32::from_fn(3010, 1207, |_, _| [0.9, 0.1, 0.1]);
        phr_io::write_tiff16(&f.full, &other, None).unwrap();
        phr_io::write_preview(&f.preview, &other, 1400, 88).unwrap();
        let after = tiles();
        assert!(before[0] != after[0] && before[1] != after[1]);

        // `phr clean` deletes the preview: what was read from an earlier one may not come back
        phr_io::write_tiff16(&f.full, &picture(3010, 1207), None).unwrap();
        std::fs::remove_file(&f.preview).unwrap();
        assert_eq!(tiles(), before);
        std::fs::remove_file(&f.full).unwrap();
        assert!(d.tile(&key, &f, 3, 0, 0).is_err());
    }

    #[test]
    fn nothing_is_kept_for_a_missing_file() {
        let t = tempfile::tempdir().unwrap();
        let d = Display::default();
        let key = key_of("a", &t.path().join("none"));
        // the run writes the file after its key was made
        let made = d.once(&key, || Ok(Pyramid::new(Rgb8::new(4, 4))));
        assert!(made.is_ok());
        assert!(d.once(&key, || Err("read again".into())).is_err());
    }

    #[test]
    fn a_missing_preview_is_replaced_by_a_small_picture() {
        let t = tempfile::tempdir().unwrap();
        let (f, d) = (files(t.path()), Display::default());
        assert_eq!(d.preview(&f).unwrap().dims(), (1400, 560));
        std::fs::remove_file(&f.preview).unwrap();
        assert_eq!(d.preview(&f).unwrap().dims(), (1500, 600));
    }

    #[test]
    fn requests_at_the_same_time_read_the_file_once() {
        let t = tempfile::tempdir().unwrap();
        let (f, d) = (files(t.path()), Display::default());
        std::thread::scope(|s| {
            for x in 0..6 {
                let (f, d) = (&f, &d);
                s.spawn(move || {
                    let key = Key {
                        id: "a",
                        version: "1",
                        side: Side::Before,
                    };
                    d.tile(&key, f, 12, x, 0).unwrap();
                });
            }
        });
        assert_eq!(d.cache.lock().unwrap().entries.len(), 1);
    }
}
