//! Review artefacts for humans and agents.
//!
//! Per image  (review/images/<id>.jpg):
//!   row 1: original | restored                                     (fitted)
//!   row 2: dust mask overlay | 100% crop before | 100% crop after   (crop at the densest defect area)
//! Overview   (review/overview_###.jpg): rows of original | restored thumbnails with id + key metrics.

use crate::util::{outside_input, read_json};
use phr_imaging::buffer::{Mask, Rgb8, Rgb32};
use phr_imaging::draw::{label, stroke_rect};
use phr_imaging::filter::box_blur;
use phr_imaging::resize::{resize, resize_max};
use rayon::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Fit into `w x h` (area interpolation), centered on a dark gray canvas.
fn fit(img: &Rgb32, w: usize, h: usize) -> Rgb8 {
    let (iw, ih) = img.dims();
    let s = (w as f64 / iw as f64).min(h as f64 / ih as f64);
    let (rw, rh) = (
        ((iw as f64 * s) as usize).clamp(1, w),
        ((ih as f64 * s) as usize).clamp(1, h),
    );
    centered(&resize(img, rw, rh), w, h)
}

/// `img` in its own size, which must fit, centered on a dark gray canvas.
fn centered(img: &Rgb32, w: usize, h: usize) -> Rgb8 {
    let mut canvas = Rgb8::filled(w, h, [40, 40, 40]);
    let (x0, y0) = ((w - img.width()) / 2, (h - img.height()) / 2);
    canvas.paste(&img.to_u8(), x0, y0);
    canvas
}

fn hstack(parts: &[Rgb8]) -> Rgb8 {
    let h = parts.iter().map(Rgb8::height).max().unwrap_or(0);
    let w = parts.iter().map(Rgb8::width).sum();
    let mut out = Rgb8::new(w, h);
    let mut x = 0;
    for p in parts {
        out.paste(p, x, 0);
        x += p.width();
    }
    out
}

fn vstack(parts: &[Rgb8]) -> Rgb8 {
    let w = parts.iter().map(Rgb8::width).max().unwrap_or(0);
    let h = parts.iter().map(Rgb8::height).sum();
    let mut out = Rgb8::new(w, h);
    let mut y = 0;
    for p in parts {
        out.paste(p, 0, y);
        y += p.height();
    }
    out
}

fn labelled(mut img: Rgb8, text: &str, scale: usize) -> Rgb8 {
    label(&mut img, text, scale);
    img
}

/// Top-left corner `(x0, y0)` of the `size` window with the most masked pixels, which are centered
/// in it. `size` must fit into the image.
fn densest_window(mask: Option<&Mask>, w: usize, h: usize, size: usize) -> (usize, usize) {
    let middle = ((w - size) / 2, (h - size) / 2);
    let Some(m) = mask.filter(|m| m.any()) else {
        return middle;
    };
    let (sw, sh) = ((w / 16).max(1), (h / 16).max(1));
    let small = resize(&m.map(|p| [p[0] as u8 as f32]), sw, sh);
    // two cells less than the window: what is counted must also lie inside after rounding
    let dens = box_blur(&small, (size / 16).saturating_sub(2).max(1));
    let (mut best, mut bi) = (f32::MIN, 0);
    for (i, &v) in dens.as_slice().iter().enumerate() {
        if v > best {
            best = v;
            bi = i;
        }
    }
    let start = |center: usize, n: usize| center.saturating_sub(size / 2).min(n - size);
    let mut at = (start(bi % sw * w / sw, w), start(bi / sw * h / sh, h));
    // Every window around a spot is equally dense, and the first one has it in its corner, where
    // the spots next to it are cut off. So center it, and again with those spots.
    for _ in 0..2 {
        let inside = (at.1..at.1 + size)
            .flat_map(|y| (at.0..at.0 + size).map(move |x| (x, y)))
            .filter(|&(x, y)| m.get(x, y));
        let bounds = inside.fold(None, |b, (x, y)| {
            let (l, t, r, b) = b.unwrap_or((x, y, x, y));
            Some((l.min(x), t.min(y), r.max(x), b.max(y)))
        });
        // in a very small window the rounding can miss them all: take the first one
        let (l, t, r, b) = bounds.unwrap_or_else(|| {
            let i = m.as_slice().iter().position(|&on| on).expect("any");
            (i % w, i / w, i % w, i / w)
        });
        at = (start((l + r) / 2, w), start((t + b) / 2, h));
    }
    at
}

/// Sheet of one image. `before`, `after` and `mask` must have the same size. Nothing is written if
/// `path` lies in `input_dir`.
pub fn image_sheet(
    path: &Path,
    input_dir: Option<&Path>,
    before: &Rgb32,
    after: &Rgb32,
    mask: Option<&Mask>,
    title: &str,
    faces: &[[i64; 4]],
) -> phr_io::Result<()> {
    const W: usize = 1100;
    outside_input(path, input_dir)?;
    let size = before.dims();
    let same = after.dims() == size && mask.is_none_or(|m| m.dims() == size);
    if before.len_px() == 0 || !same {
        let msg = "empty pictures or different sizes";
        return Err(phr_io::IoError::encode(path, msg));
    }
    let b = resize_max(before, 2 * W);
    let a = resize_max(after, 2 * W);
    // a very narrow picture would make the sheet higher than a JPEG can be
    let hh = (W * b.height() / b.width()).clamp(1, 2 * W);
    let top = hstack(&[
        labelled(fit(&b, W, hh), "original", 2),
        labelled(fit(&a, W, hh), "restored", 2),
    ]);

    let (w, h) = before.dims();
    let cw = (2 * W) / 3;
    let size = cw.min(w).min(h);
    let (x0, y0) = densest_window(mask, w, h, size);
    let cb = before.crop(x0, y0, size, size);
    let ca = after.crop(x0, y0, size, size);
    let mut ov = before.clone();
    if let Some(m) = mask {
        for (px, &on) in ov
            .as_mut_slice()
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(m.as_slice())
        {
            if on {
                px.copy_from_slice(&[1.0, 0.0, 0.0]);
            }
        }
    }
    let mut ov8 = resize_max(&ov, 2 * W).to_u8();
    // the shrunk size is rounded, so both axes have their own scale
    let sx = ov8.width() as f64 / w as f64;
    let sy = ov8.height() as f64 / h as f64;
    let mut outline = |[x, y, w, h]: [i64; 4], color| {
        let (x0, x1) = (x as f64 * sx, (x + w) as f64 * sx);
        let (y0, y1) = (y as f64 * sy, (y + h) as f64 * sy);
        let [x0, y0, x1, y1] = [x0, y0, x1, y1].map(|v| v as isize);
        stroke_rect(&mut ov8, x0, y0, x1, y1, 2, color);
    };
    outline([x0, y0, size, size].map(|v| v as i64), [255, 255, 0]);
    for &f in faces {
        outline(f, [0, 255, 0]);
    }
    let ov_f = ov8.to_f32();
    let bottom = hstack(&[
        labelled(
            fit(&ov_f, cw, cw),
            "defect mask (red), crop (yellow), faces (green)",
            1,
        ),
        labelled(centered(&cb, cw, cw), "100% before", 1),
        labelled(centered(&ca, 2 * W - 2 * cw, cw), "100% after", 1),
    ]);
    let header = labelled(Rgb8::new(2 * W, 36), title, 2);
    let sheet = vstack(&[header, top, bottom]);
    phr_io::write_jpeg(path, &sheet.to_f32(), None, 88)
}

fn get<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    path.iter().try_fold(v, |v, k| v.get(k))
}

fn fmt(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "-".into(),
        Some(Value::String(s)) => s.clone(),
        Some(x) => x.to_string(),
    }
}

/// The boosts in the exposure metrics, such as ` +1.2EV face +0.6EV`; empty without any.
pub(crate) fn boosts(exposure: &Value) -> String {
    let ev = |v: Option<&Value>| v.and_then(Value::as_f64).filter(|&ev| ev != 0.0);
    let mut text = String::new();
    if let Some(ev) = ev(exposure.get("ev")) {
        text += &format!(" +{ev:.1}EV");
    }
    if let Some(ev) = ev(exposure.pointer("/face_lift/ev")) {
        text += &format!(" face +{ev:.1}EV");
    }
    text
}

/// One line of key metrics for the overview sheet; `m` is the manifest.
pub fn overview_text(id: &str, m: &Value) -> String {
    let spots = fmt(get(m, &["steps", "dust", "metrics", "spots"]));
    let cast = get(m, &["steps", "color", "metrics", "cast_before_ab"]);
    let ex = get(m, &["steps", "color", "metrics", "exposure"]);
    let nw = m
        .get("warnings")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let gamma = ex
        .and_then(|e| e.get("gamma"))
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let boost = ex.map(boosts).unwrap_or_default();
    let expo = if gamma != 1.0 || !boost.is_empty() {
        format!(
            " | bright {}>{}{boost}",
            fmt(ex.and_then(|e| e.get("median_before"))),
            fmt(ex.and_then(|e| e.get("median_after")))
        )
    } else {
        String::new()
    };
    let key = match ex.and_then(|e| e.get("scene_key")).and_then(Value::as_str) {
        Some("overexposed") => " | overexposed".to_string(),
        Some(k) if k != "normal" && boost.is_empty() => format!(" | {k}-key"),
        _ => String::new(),
    };
    // the pictures can be from an earlier run
    let failed = match m.get("status").and_then(Value::as_str) {
        Some("error") => " | ERROR",
        _ => "",
    };
    format!(
        "{id}{failed} | spots {spots} | cast a{} b{}{expo}{key} | warn {nw}",
        fmt(cast.and_then(|c| c.get("a"))),
        fmt(cast.and_then(|c| c.get("b")))
    )
}

/// `overview_001.jpg`: other pictures in the review folder are not ours.
fn is_overview(name: &str) -> bool {
    name.strip_prefix("overview_")
        .and_then(|n| n.strip_suffix(".jpg"))
        .is_some_and(|n| n.len() >= 3 && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The longest side a JPEG can have.
const MAX_EDGE: usize = 65_535;
/// Height of the line between two rows.
const LINE: usize = 6;

/// Replace the overview sheets by new ones for the images `ids` that have previews. Returns their
/// paths and what went wrong. Nothing is written or removed if `review_dir` lies in `input_dir`.
pub fn overview_sheets(
    review_dir: &Path,
    input_dir: Option<&Path>,
    work_dir: &Path,
    manifest_dir: &Path,
    ids: &[String],
    per_sheet: usize,
    thumb: usize,
) -> (Vec<PathBuf>, Vec<String>) {
    if let Err(e) = outside_input(review_dir, input_dir) {
        return (Vec::new(), vec![format!("overview sheets: {e}")]);
    }
    if thumb > MAX_EDGE / 2 {
        let e = format!("review.thumb_px can be at most {}", MAX_EDGE / 2);
        return (Vec::new(), vec![format!("overview sheets: {e}")]);
    }
    let (mut paths, mut problems) = (Vec::new(), Vec::new());
    let unreadable = |e| format!("old overview sheets in {}: {e}", review_dir.display());
    match std::fs::read_dir(review_dir) {
        Ok(entries) => {
            for e in entries {
                match e {
                    Ok(e) if is_overview(&e.file_name().to_string_lossy()) => {
                        if let Err(err) = std::fs::remove_file(e.path()) {
                            let p = e.path();
                            problems.push(format!("old overview sheet {}: {err}", p.display()));
                        }
                    }
                    Ok(_) => {}
                    Err(e) => problems.push(unreadable(e)),
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => problems.push(unreadable(e)),
    }
    let th = (thumb * 2 / 3).max(1);
    let preview = |id: &str, name: &str| work_dir.join(id).join(name);
    let shown: Vec<&String> = ids
        .iter()
        .filter(|id| {
            ["preview_before.jpg", "preview_after.jpg"]
                .iter()
                .all(|n| preview(id, n).is_file())
        })
        .collect();
    let row = |id: &str| -> phr_io::Result<Rgb8> {
        let (b, _) = phr_io::read_image(&preview(id, "preview_before.jpg"))?;
        let (a, _) = phr_io::read_image(&preview(id, "preview_after.jpg"))?;
        let text = read_json::<Value>(&manifest_dir.join(format!("{id}.json")))
            .map_or_else(|| id.to_string(), |m| overview_text(id, &m));
        let pictures = hstack(&[fit(&b, thumb, th), fit(&a, thumb, th)]);
        Ok(labelled(pictures, &text, 1))
    };
    // sheet by sheet: the rows of a large archive do not fit into memory
    let rows_per_sheet = per_sheet.clamp(1, MAX_EDGE / (th + LINE));
    for (i, chunk) in shown.chunks(rows_per_sheet).enumerate() {
        let rows: Vec<_> = chunk.par_iter().map(|id| row(id)).collect();
        let mut parts = Vec::new();
        for r in rows {
            match r {
                Ok(r) => {
                    let line = Rgb8::filled(r.width(), LINE, [255, 255, 255]);
                    parts.extend([r, line]);
                }
                Err(e) => problems.push(format!("overview sheet: {e}")),
            }
        }
        if parts.is_empty() {
            continue;
        }
        let p = review_dir.join(format!("overview_{:03}.jpg", i + 1));
        match phr_io::write_jpeg(&p, &vstack(&parts).to_f32(), None, 85) {
            Ok(()) => paths.push(p),
            Err(e) => problems.push(format!("overview sheet: {e}")),
        }
    }
    (paths, problems)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::tests::link_dir;
    use serde_json::json;

    #[test]
    fn the_crop_is_centered_on_the_spots() {
        let mut m = Mask::new(2000, 1500);
        assert_eq!(densest_window(Some(&m), 2000, 1500, 500), (750, 500));
        for (x, y) in [(1200, 900), (1210, 904)] {
            m.set_px(x, y, [true]);
        }
        assert_eq!(densest_window(Some(&m), 2000, 1500, 500), (955, 652));
        // at the border the window stays inside
        let mut m = Mask::new(2000, 1500);
        m.set_px(1999, 0, [true]);
        assert_eq!(densest_window(Some(&m), 2000, 1500, 500), (1500, 0));
        // a window smaller than the cells the mask is counted in
        let mut m = Mask::new(3, 4000);
        m.set_px(2, 3999, [true]);
        assert_eq!(densest_window(Some(&m), 3, 4000, 3), (0, 3997));
    }

    #[test]
    fn sheets_of_odd_sizes() {
        let t = tempfile::tempdir().unwrap();
        for (w, h) in [(1, 1), (3, 4000), (4000, 3), (900, 600)] {
            let img = Rgb32::from_fn(w, h, |_, _| [0.5; 3]);
            let mut m = Mask::new(w, h);
            m.set_px(w - 1, h - 1, [true]);
            let p = t.path().join("sheet.jpg");
            image_sheet(&p, None, &img, &img, Some(&m), "Kasten Ü/a.jpg", &[]).unwrap();
            let (sheet, _) = phr_io::read_image(&p).unwrap();
            assert_eq!(sheet.width(), 2200);
        }
        let sheet =
            |a: &Rgb32, b: &Rgb32| image_sheet(&t.path().join("x"), None, a, b, None, "", &[]);
        assert!(sheet(&Rgb32::new(0, 10), &Rgb32::new(0, 10)).is_err());
        assert!(sheet(&Rgb32::new(9, 10), &Rgb32::new(9, 9)).is_err());
    }

    #[test]
    fn overview_replaces_only_its_own_sheets() {
        let t = tempfile::tempdir().unwrap();
        let (review, work, manifest) = (
            t.path().join("review"),
            t.path().join("work"),
            t.path().join("manifest"),
        );
        for f in ["overview_009.jpg", "overview_trip.jpg"] {
            phr_io::write_atomic(&review.join(f), b"x").unwrap();
        }
        // cannot be removed like a file
        std::fs::create_dir(review.join("overview_008.jpg")).unwrap();
        let img = Rgb32::from_fn(30, 20, |_, _| [0.5; 3]);
        for id in ["a", "b", "c", "damaged"] {
            for n in ["preview_before.jpg", "preview_after.jpg"] {
                phr_io::write_jpeg(&work.join(id).join(n), &img, None, 90).unwrap();
            }
        }
        std::fs::write(work.join("damaged/preview_after.jpg"), b"x").unwrap();
        let ids = ["a", "no preview", "b", "c", "damaged"].map(String::from);
        let (paths, problems) = overview_sheets(&review, None, &work, &manifest, &ids, 2, 1);
        assert_eq!(
            paths,
            [
                review.join("overview_001.jpg"),
                review.join("overview_002.jpg")
            ]
        );
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(review.join("overview_trip.jpg").exists());
        assert!(!review.join("overview_009.jpg").exists());
    }

    #[test]
    fn overview_sheets_fit_into_a_jpeg() {
        let t = tempfile::tempdir().unwrap();
        let (review, work) = (t.path().join("review"), t.path().join("work"));
        let old = review.join("overview_001.jpg");
        phr_io::write_atomic(&old, b"old").unwrap();
        for n in ["preview_before.jpg", "preview_after.jpg"] {
            let img = Rgb32::from_fn(3, 2, |_, _| [0.5; 3]);
            phr_io::write_jpeg(&work.join("a").join(n), &img, None, 90).unwrap();
        }
        // too wide: the old sheet stays
        let ids = vec!["a".to_string(); 9400];
        let sheets = |thumb| overview_sheets(&review, None, &work, &work, &ids, 9400, thumb);
        let (paths, problems) = sheets(40_000);
        assert!(paths.is_empty() && problems.len() == 1, "{problems:?}");
        assert_eq!(std::fs::read(&old).unwrap(), b"old");
        // 9400 rows of 7 pixels are higher than 65535
        let (paths, problems) = sheets(1);
        assert_eq!((paths.len(), problems), (2, vec![]));
    }

    #[test]
    fn an_unreadable_review_folder_is_reported() {
        let t = tempfile::tempdir().unwrap();
        let problems = |review: &Path| overview_sheets(review, None, review, review, &[], 2, 9).1;
        assert!(problems(&t.path().join("new")).is_empty());
        let file = t.path().join("file");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(problems(&file).len(), 1);
    }

    #[test]
    fn a_link_into_the_input_folder_is_not_followed() {
        let t = tempfile::tempdir().unwrap();
        let (input, review) = (t.path().join("in"), t.path().join("review"));
        let original = input.join("overview_001.jpg");
        phr_io::write_atomic(&original, b"original").unwrap();
        std::fs::create_dir(&review).unwrap();
        link_dir(&input, &review.join("images"));
        let images = review.join("images");
        let img = Rgb32::from_fn(9, 9, |_, _| [0.5; 3]);
        let sheet = images.join("overview_001.jpg");
        assert!(image_sheet(&sheet, Some(&input), &img, &img, None, "", &[]).is_err());
        let (paths, problems) = overview_sheets(&images, Some(&input), &input, &input, &[], 2, 9);
        assert!(paths.is_empty() && problems.len() == 1, "{problems:?}");
        assert_eq!(std::fs::read(&original).unwrap(), b"original");
    }

    #[test]
    fn overview_text_names_what_happened() {
        let exposure = json!({"ev": 1.2, "median_before": 0.1, "median_after": 0.3,
                              "scene_key": "low"});
        let mut m = json!({"status": "ok", "warnings": ["w"], "steps": {
            "dust": {"metrics": {"spots": 3}},
            "color": {"metrics": {"cast_before_ab": {"a": 1.0, "b": -2.5}, "exposure": exposure}},
        }});
        let line = "spots 3 | cast a1.0 b-2.5 | bright 0.1>0.3 +1.2EV | warn 1";
        assert_eq!(overview_text("x", &m), format!("x | {line}"));
        m["status"] = json!("error");
        assert_eq!(overview_text("x", &m), format!("x | ERROR | {line}"));
        // brightened only for a dark face: not a scene that was left alone
        let exposure = json!({"ev": 0.0, "gamma": 1.0, "median_before": 0.1, "median_after": 0.2,
            "scene_key": "low", "face_lift": {"ev": 0.6}});
        let m = json!({"steps": {"color": {"metrics": {"exposure": exposure}}}});
        let text = overview_text("x", &m);
        assert!(
            text.contains(" | bright 0.1>0.2 face +0.6EV | warn"),
            "{text}"
        );
    }
}
