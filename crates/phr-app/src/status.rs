//! `phr status`, `phr review` and `phr clean` helpers working on the manifests and work_dir.

use crate::util::read_json;
use phr_io::{IoError, Result};
use serde::Serialize;
use serde_json::{Value, json};
use std::fs::DirEntry;
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize)]
pub struct StatusRow {
    pub id: String,
    pub rel: Option<String>,
    pub status: String,
    pub spots: Value,
    pub dust_coverage_pct: Value,
    pub cast_before: Value,
    pub cast_after: Value,
    pub noise: [Value; 2],
    pub denoise_strength_luma: Value,
    pub exposure: Value,
    pub faces: Option<usize>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
    pub review_sheet: Value,
}

fn at(v: &Value, path: &[&str]) -> Value {
    path.iter()
        .try_fold(v, |v, k| v.get(k))
        .cloned()
        .unwrap_or(Value::Null)
}

/// What is in `dir`, sorted; nothing if it does not exist.
fn entries(dir: &Path) -> Result<Vec<DirEntry>> {
    let list = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        rd => rd.and_then(Iterator::collect::<std::io::Result<Vec<_>>>),
    };
    let mut list = list.map_err(|e| IoError::io(dir, e))?;
    list.sort_by_key(DirEntry::path);
    Ok(list)
}

pub fn manifests(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = entries(dir)?.iter().map(DirEntry::path).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "json"));
    Ok(files)
}

pub fn rows(manifest_dir: &Path, problems_only: bool) -> Result<Vec<StatusRow>> {
    let mut out = Vec::new();
    for p in manifests(manifest_dir)? {
        // a damaged manifest must not look like an image that was never there
        let m = read_json::<Value>(&p).unwrap_or_else(|| {
            let id = p.file_stem().unwrap_or_default().to_string_lossy();
            json!({"id": id, "status": "error", "error": "the manifest cannot be read"})
        });
        let st = |path: &[&str]| {
            let mut full = vec!["steps"];
            full.extend_from_slice(path);
            at(&m, &full)
        };
        let warnings: Vec<String> = m
            .get("warnings")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|w| w.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let status = m
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string();
        if problems_only && status == "ok" && warnings.is_empty() {
            continue;
        }
        out.push(StatusRow {
            id: m
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            rel: m
                .get("source")
                .and_then(|s| s.get("rel"))
                .and_then(Value::as_str)
                .map(String::from),
            status,
            spots: st(&["dust", "metrics", "spots"]),
            dust_coverage_pct: st(&["dust", "metrics", "coverage_pct"]),
            cast_before: st(&["color", "metrics", "cast_before_ab"]),
            cast_after: st(&["color", "metrics", "cast_after_ab"]),
            noise: [
                st(&["denoise", "metrics", "noise_before"]),
                st(&["denoise", "metrics", "noise_after"]),
            ],
            denoise_strength_luma: st(&["denoise", "metrics", "strength_luma"]),
            exposure: st(&["color", "metrics", "exposure"]),
            faces: m.get("steps").and_then(|s| s.get("faces")).map(|f| {
                f.get("metrics")
                    .and_then(|x| x.get("restored"))
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len)
            }),
            warnings,
            error: m
                .get("error")
                .and_then(Value::as_str)
                .and_then(|e| e.lines().next())
                .map(String::from),
            review_sheet: m.get("review_sheet").cloned().unwrap_or(Value::Null),
        });
    }
    Ok(out)
}

fn v(x: &Value) -> String {
    match x {
        Value::Null => "None".into(),
        Value::String(s) => s.clone(),
        o => o.to_string(),
    }
}

pub fn format_row(r: &StatusRow) -> String {
    let (cb, ca, ex) = (&r.cast_before, &r.cast_after, &r.exposure);
    let key = match ex.get("scene_key").and_then(Value::as_str) {
        Some("overexposed") => " (overexposed)".to_string(),
        Some(k) if k != "normal" => format!(" ({k}-key)"),
        _ => String::new(),
    };
    let boost = match at(ex, &["ev"]).as_f64() {
        Some(ev) if ev != 0.0 => format!(" +{ev:.1}EV"),
        _ => String::new(),
    };
    let expo = format!(
        "{}->{}{boost}{key}",
        v(&at(ex, &["median_before"])),
        v(&at(ex, &["median_after"]))
    );
    format!(
        "{:<10} {:<50} spots={:<5} cast a/b {}/{} -> {}/{}  bright {expo}  denoise {}  warn={}{}",
        r.status,
        r.rel.as_deref().unwrap_or(&r.id),
        v(&r.spots),
        v(&at(cb, &["a"])),
        v(&at(cb, &["b"])),
        v(&at(ca, &["a"])),
        v(&at(ca, &["b"])),
        v(&r.denoise_strength_luma),
        r.warnings.len(),
        r.error
            .as_ref()
            .map(|e| format!("  ERROR {e}"))
            .unwrap_or_default()
    )
}

/// Is the folder in work_dir that of an image: with nothing but files of the pipeline? An
/// interrupted run can leave it empty, or temporary files in it.
fn is_cache(dir: &Path) -> Result<bool> {
    let files = entries(dir)?;
    let known = |e: &DirEntry| {
        let name = e.file_name();
        ["source.json", "dust.json", "dust_mask.png", "gpu.json"]
            .iter()
            .chain(&["checkpoint.tif", "finish.json"])
            .chain(&["preview_before.jpg", "preview_after.jpg"])
            .any(|n| name == *n)
            || name
                .to_str()
                .is_some_and(|n| n.starts_with("phr-") && n.ends_with(".tmp"))
    };
    for e in &files {
        let kind = e.file_type().map_err(|x| IoError::io(&e.path(), x))?;
        if !kind.is_file() || !known(e) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// What `phr clean` would delete: GPU checkpoints only, or the folders of all images. Anything else
/// in work_dir is not from the pipeline and stays.
pub fn clean_targets(work_dir: &Path, all: bool) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for e in entries(work_dir)? {
        // never delete behind a link
        if !e.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        if all {
            if is_cache(&e.path())? {
                found.push(e.path());
            }
            continue;
        }
        let checkpoint = e.path().join("checkpoint.tif");
        match checkpoint.symlink_metadata() {
            Ok(m) if m.is_file() => found.push(checkpoint),
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(IoError::io(&checkpoint, e));
            }
            _ => {}
        }
    }
    Ok(found)
}

/// Bytes in a file or folder. Links are neither followed nor deleted with their target.
pub fn size_of(p: &Path) -> Result<u64> {
    let m = p.symlink_metadata().map_err(|e| IoError::io(p, e))?;
    if !m.is_dir() {
        return Ok(m.len());
    }
    entries(p)?.iter().map(|e| size_of(&e.path())).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::tests::link_dir;
    use crate::util::write_json;

    #[test]
    fn rows_tell_what_happened() {
        let t = tempfile::tempdir().unwrap();
        let exposure = json!({"median_before": 0.1, "median_after": 0.3, "ev": 1.2,
                              "scene_key": "low"});
        let a = json!({"id": "a", "source": {"rel": "x/a.jpg"}, "status": "ok", "warnings": [],
            "review_sheet": "s.jpg", "steps": {
                "dust": {"metrics": {"spots": 3}},
                "color": {"metrics": {"cast_before_ab": {"a": 1.5, "b": -2.0},
                                      "cast_after_ab": {"a": 0.1, "b": 0.2},
                                      "exposure": exposure}},
                "faces": {"metrics": {"restored": [{}, {}]}}}});
        let b = json!({"id": "b", "status": "error", "error": "first\nsecond"});
        write_json(&t.path().join("a.json"), &a).unwrap();
        write_json(&t.path().join("b.json"), &b).unwrap();
        std::fs::write(t.path().join("c.json"), b"{").unwrap();
        let all = rows(t.path(), false).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].faces, Some(2));
        let line = format_row(&all[0]);
        for part in [
            "x/a.jpg",
            "spots=3",
            "cast a/b 1.5/-2.0 -> 0.1/0.2",
            "bright 0.1->0.3 +1.2EV (low-key)",
        ] {
            assert!(line.contains(part), "{part} in {line}");
        }
        let problems = rows(t.path(), true).unwrap();
        assert_eq!(problems.len(), 2);
        assert!(format_row(&problems[0]).ends_with("ERROR first"));
        assert!(format_row(&problems[1]).contains(" c "));
        assert!(rows(&t.path().join("missing"), false).unwrap().is_empty());
        assert!(rows(&t.path().join("a.json"), false).is_err());
    }

    #[test]
    fn clean_finds_checkpoints_and_counts_no_links() {
        let t = tempfile::tempdir().unwrap();
        let (work, other) = (t.path().join("work"), t.path().join("other"));
        let targets = |all| clean_targets(&work, all).unwrap();
        assert!(targets(true).is_empty() && targets(false).is_empty());
        for f in ["a/checkpoint.tif", "a/gpu.json", "b/gpu.json"] {
            phr_io::write_atomic(&work.join(f), b"12345").unwrap();
        }
        phr_io::write_atomic(&other.join("checkpoint.tif"), &[0; 1000]).unwrap();
        link_dir(&other, &work.join("link"));
        std::fs::create_dir(work.join("c")).unwrap();
        for f in [
            "photos/a.jpg",
            "mixed/gpu.json",
            "mixed/a.jpg",
            "a/phr-1-2.tmp",
        ] {
            phr_io::write_atomic(&work.join(f), b"12345").unwrap();
        }
        phr_io::write_atomic(&work.join("notes.txt"), b"12345").unwrap();
        assert_eq!(targets(false), [work.join("a/checkpoint.tif")]);
        assert_eq!(targets(true), ["a", "b", "c"].map(|d| work.join(d)));
        link_dir(&work, &work.join("b").join("loop"));
        assert_eq!(targets(true), ["a", "c"].map(|d| work.join(d)));
        assert!((15..1000).contains(&size_of(&work).unwrap()));
        assert!(clean_targets(&work.join("a/gpu.json"), false).is_err());
        assert!(size_of(&work.join("missing")).is_err());
    }
}
