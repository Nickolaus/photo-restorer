//! Write outputs: 16-bit TIFF master + JPEG with the original's ICC profile, or sRGB if it has none,
//! metadata copied with ExifTool.

use crate::feedback::approved_outputs;
use crate::items::Item;
use crate::util::{outside_input, read_json};
use phr_core::config::{Config, ExportParams, Steps, real_path};
use phr_imaging::buffer::Rgb32;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub const VERSION: &str = "4";

/// For originals without a usable profile: every step already takes their colors for sRGB.
/// From https://github.com/saucecontrol/Compact-ICC-Profiles (CC0).
const SRGB: &[u8] = include_bytes!("../assets/sRGB-v2-magic.icc");

#[derive(Debug, Serialize)]
pub struct ExportMetrics {
    /// the original has a profile, which was kept
    pub icc_profile: bool,
}

/// Output path of an image without the extension.
pub fn output_base(cfg: &Config, item: &Item, steps: &Steps) -> PathBuf {
    if steps.export.preserve_structure {
        let stem = item.rel.rsplit_once('.').map_or(&*item.rel, |(s, _)| s);
        cfg.output_dir.join(stem)
    } else {
        cfg.output_dir.join(item.id.as_str())
    }
}

/// The files written for `out_base`: TIFF master and JPEG, as far as they are switched on.
pub(crate) fn output_files(out_base: &Path, p: &ExportParams) -> Vec<PathBuf> {
    [(p.tiff16, ".tif"), (p.jpeg, ".jpg")]
        .into_iter()
        .filter(|(on, _)| *on)
        .map(|(_, ext)| {
            // not `with_extension`: the name may contain more dots
            let mut s = out_base.as_os_str().to_os_string();
            s.push(ext);
            PathBuf::from(s)
        })
        .collect()
}

/// Upper case without the few characters that turn into several (`ß`), which is close to how
/// Windows compares file names.
fn upper(s: &str) -> String {
    s.chars()
        .map(|c| {
            let mut u = c.to_uppercase();
            match (u.next(), u.next()) {
                (Some(u), None) => u,
                _ => c,
            }
        })
        .collect()
}

/// The same for all names of one file. `folders` remembers where the links lead.
fn file_key(file: &Path, folders: &mut BTreeMap<PathBuf, PathBuf>) -> Option<PathBuf> {
    let (folder, name) = (file.parent()?, file.file_name()?);
    let real = folders
        .entry(folder.to_path_buf())
        .or_insert_with(|| real_path(folder));
    Some(upper(&real.join(name).to_string_lossy()).into())
}

/// Images that would replace a file of another image's finished result, with the reason. Two images
/// can want different files now and still meet, because the other one was written with other settings.
/// It does not matter whether that result is approved: somebody can do so at any time.
pub(crate) fn files_in_use(cfg: &Config, items: &[Item]) -> BTreeMap<String, String> {
    let mut folders = BTreeMap::new();
    let mut used = BTreeMap::new();
    for f in std::fs::read_dir(&cfg.manifest_dir).into_iter().flatten() {
        let m: Value = f
            .ok()
            .and_then(|f| read_json(&f.path()))
            .unwrap_or_default();
        let (Some(id), Some(rel)) = (m["id"].as_str(), m["source"]["rel"].as_str()) else {
            continue;
        };
        for file in m["outputs"].as_array().into_iter().flatten() {
            let file = Path::new(file.as_str().unwrap_or_default());
            if let Some(key) = file_key(file, &mut folders) {
                let owner = (id.to_string(), rel.to_string(), file.to_path_buf());
                used.entry(key).or_insert_with(Vec::new).push(owner);
            }
        }
    }
    let mut found = BTreeMap::new();
    for i in items {
        let Ok(steps) = cfg.steps_for(&i.rel) else {
            continue;
        };
        let files = output_files(&output_base(cfg, i, &steps), &steps.export);
        let keys = files.iter().filter_map(|f| file_key(f, &mut folders));
        let owners = keys.filter_map(|k| used.get(&k)).flatten();
        // the result of an original that is gone, for example renamed, can be replaced
        let other = owners.into_iter().find(|(id, rel, file)| {
            let original = cfg.input_dir.as_ref().map(|d| d.join(rel));
            id != i.id.as_str() && file.is_file() && original.is_some_and(|o| o.is_file())
        });
        if let Some((_, rel, file)) = other {
            let e = format!(
                "{} is still the result of {rel}: run again when that one has a new result, or \
                 delete the file",
                file.display()
            );
            found.insert(i.rel.clone(), e);
        }
    }
    found
}

/// Groups of images that cannot all be written: they have the same output file, such as `a.jpg` and
/// `a.tif` in one folder (outputs are named after the stem), or one needs a folder where another
/// writes a file. Images with contradicting overrides are left out: they are never written. Names are compared case-insensitively, as on
/// Windows, and links between output folders are followed. An approved image keeps the files it has,
/// whatever the configuration says now.
pub fn output_collisions(cfg: &Config, items: &[Item]) -> Vec<Vec<String>> {
    let mut folders: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();
    let mut by_file: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    for i in items {
        let files = match (approved_outputs(cfg, i), cfg.steps_for(&i.rel)) {
            (Ok(Some(files)), _) => files,
            (_, Ok(steps)) => output_files(&output_base(cfg, i, &steps), &steps.export),
            (_, Err(_)) => continue,
        };
        for key in files.iter().filter_map(|f| file_key(f, &mut folders)) {
            by_file.entry(key).or_default().insert(i.rel.clone());
        }
    }
    // `a.jpg` writes the file `a.tif`, which `a.tif/b.jpg` needs as a folder
    let mut blocked = Vec::new();
    for (file, rels) in &by_file {
        for folder in file.ancestors().skip(1) {
            if by_file.contains_key(folder) {
                blocked.push((folder.to_path_buf(), rels.clone()));
            }
        }
    }
    for (folder, rels) in blocked {
        by_file.entry(folder).or_default().extend(rels);
    }
    // the TIFF and the JPEG usually give the same group
    let groups: BTreeSet<_> = by_file.into_values().filter(|v| v.len() > 1).collect();
    groups.into_iter().map(Vec::from_iter).collect()
}

/// Write the outputs `<out_base>.tif` and `.jpg`. Returns them, the metrics and warnings.
/// Nothing is written if an output would replace `src` or lie in `input_dir`, for example through a
/// link.
pub fn export(
    img: &Rgb32,
    src: &Path,
    input_dir: Option<&Path>,
    out_base: &Path,
    icc: Option<&[u8]>,
    p: &ExportParams,
) -> phr_io::Result<(Vec<PathBuf>, ExportMetrics, Vec<String>)> {
    let outputs = output_files(out_base, p);
    for o in &outputs {
        outside_input(o, input_dir)?;
        outside_input(o, Some(src))?;
    }
    let profile = Some(icc.unwrap_or(SRGB));
    for o in &outputs {
        if o.extension().is_some_and(|e| e == "tif") {
            phr_io::write_tiff16(o, img, profile)?;
        } else {
            phr_io::write_jpeg(o, img, profile, p.jpeg_quality)?;
        }
    }
    let mut warnings = Vec::new();
    if p.copy_metadata {
        let creator = concat!("photo-restorer ", env!("CARGO_PKG_VERSION"));
        // a warning can be about one unreadable tag: the other file still gets its metadata
        warnings.extend(
            outputs
                .iter()
                .filter_map(|o| phr_io::exiftool::copy_metadata(src, o, creator)),
        );
    }
    let icc_profile = icc.is_some();
    Ok((outputs, ExportMetrics { icc_profile }, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::discover;
    use crate::util::tests::link_dir;

    /// Collisions of `files` in an input folder next to the folder `out`.
    fn collisions(dir: &Path, files: &[&str], more: &str) -> Vec<Vec<String>> {
        for f in files {
            phr_io::write_atomic(&dir.join("in").join(f), b"x").unwrap();
        }
        let text = format!("input_dir = \"in\"\noutput_dir = \"out\"\n{more}");
        let cfg = Config::from_toml(&text, &dir.join("c.toml")).unwrap();
        output_collisions(&cfg, &discover(&cfg).items)
    }

    #[test]
    fn finds_images_with_the_same_output() {
        let t = tempfile::tempdir().unwrap();
        let files = [
            "a.jpg",
            "A.tif",
            "b.jpg",
            "sub/a.jpg",
            "x.1.jpg",
            "x.2.jpg",
            "σ.jpg",
            "ς.tif",
            "ß.jpg",
            "ss.jpg",
        ];
        let mut found = collisions(t.path(), &files, "");
        found.iter_mut().for_each(|g| g.sort());
        found.sort();
        assert_eq!(found, [["A.tif", "a.jpg"], ["ς.tif", "σ.jpg"]]);
        let by_id = "steps = { export = { preserve_structure = false } }";
        assert!(collisions(t.path(), &[], by_id).is_empty());
    }

    #[test]
    fn different_formats_of_one_name_do_not_collide() {
        let t = tempfile::tempdir().unwrap();
        let more = "[[overrides]]\nmatch = \"*.jpg\"\nsteps = { export = { jpeg = false } }\n\
                    [[overrides]]\nmatch = \"*.tif\"\nsteps = { export = { tiff16 = false } }\n";
        assert!(collisions(t.path(), &["a.jpg", "a.tif"], more).is_empty());
    }

    #[test]
    fn an_output_file_can_block_an_output_folder() {
        let t = tempfile::tempdir().unwrap();
        let files = ["a.jpg", "A.tif/b.jpg", "A.tif/sub/c.jpg", "a.tiff/d.jpg"];
        let found = collisions(t.path(), &files, "");
        assert_eq!(found, [["A.tif/b.jpg", "A.tif/sub/c.jpg", "a.jpg"]]);
    }

    #[test]
    fn links_between_output_folders_are_followed() {
        let t = tempfile::tempdir().unwrap();
        let out = t.path().join("out");
        std::fs::create_dir_all(out.join("a")).unwrap();
        link_dir(&out.join("a"), &out.join("b"));
        let found = collisions(t.path(), &["a/x.jpg", "b/x.jpg"], "");
        assert_eq!(found, [["a/x.jpg", "b/x.jpg"]]);
    }

    #[test]
    fn a_link_into_the_input_folder_is_not_followed() {
        let t = tempfile::tempdir().unwrap();
        let (input, out) = (t.path().join("in"), t.path().join("out"));
        let src = input.join("sub/a.jpg");
        phr_io::write_atomic(&src, b"original").unwrap();
        std::fs::create_dir(&out).unwrap();
        link_dir(&input.join("sub"), &out.join("sub"));
        let img = Rgb32::from_fn(8, 8, |_, _| [0.5; 3]);
        let p = ExportParams::default();
        assert!(export(&img, &src, Some(&input), &out.join("sub/a"), None, &p).is_err());
        assert_eq!(std::fs::read(&src).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(input.join("sub")).unwrap().count(), 1);
    }

    #[test]
    fn outputs_have_the_original_profile_or_srgb() {
        let t = tempfile::tempdir().unwrap();
        let img = Rgb32::from_fn(64, 64, |x, y| [x as f32 / 63.0, y as f32 / 63.0, 0.5]);
        let p = ExportParams {
            copy_metadata: false,
            ..Default::default()
        };
        let mut own = SRGB.to_vec();
        own[24] ^= 1; // another creation date
        for (icc, expected) in [(None, SRGB), (Some(&own[..]), &own[..])] {
            let src = t.path().join("src.jpg");
            let (outputs, m, _) = export(&img, &src, None, &t.path().join("a"), icc, &p).unwrap();
            assert_eq!((outputs.len(), m.icc_profile), (2, icc.is_some()));
            for o in outputs {
                let (_, info) = phr_io::read_image(&o).unwrap();
                assert_eq!(info.icc_profile.as_deref(), Some(expected), "{o:?}");
                assert!(info.warnings.is_empty(), "{:?}", info.warnings);
            }
        }
    }

    #[test]
    fn the_source_is_never_replaced() {
        let t = tempfile::tempdir().unwrap();
        let src = t.path().join("a.jpg");
        std::fs::write(&src, b"original").unwrap();
        let img = Rgb32::from_fn(8, 8, |_, _| [0.5; 3]);
        let p = ExportParams::default();
        assert!(export(&img, &src, None, &t.path().join("a"), None, &p).is_err());
        assert_eq!(std::fs::read(&src).unwrap(), b"original");
        assert_eq!(std::fs::read_dir(t.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_metadata_problem_of_one_output_does_not_skip_the_next() {
        let t = tempfile::tempdir().unwrap();
        let img = Rgb32::from_fn(8, 8, |_, _| [0.5; 3]);
        let input = t.path().join("in");
        let base = t.path().join("out/a.b");
        let p = ExportParams::default();
        let (outputs, _, warnings) = export(
            &img,
            &input.join("missing.jpg"),
            Some(&input),
            &base,
            None,
            &p,
        )
        .unwrap();
        let expected = ["a.b.tif", "a.b.jpg"].map(|n| t.path().join("out").join(n));
        assert_eq!(outputs, expected);
        assert!(expected.iter().all(|o| o.is_file()));
        assert_eq!(warnings.len(), 2, "{warnings:?}");
    }
}
