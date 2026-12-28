//! Discovery and selection of the images to process.

use phr_core::config::Config;
use phr_core::glob::{contains, fnmatch};
use phr_core::ids::ImageId;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize)]
pub struct Item {
    pub src: PathBuf,
    /// path relative to the input folder, `/`-separated
    pub rel: String,
    pub id: ImageId,
}

impl Item {
    /// `None` if `src` is not inside `root` or its name is not valid Unicode.
    pub fn new(root: &Path, src: PathBuf) -> Option<Item> {
        let rel = src.strip_prefix(root).ok()?.to_str()?;
        let rel = if cfg!(windows) {
            rel.replace('\\', "/")
        } else {
            rel.to_string()
        };
        let id = ImageId::from_rel(&rel);
        Some(Item { src, rel, id })
    }
}

#[derive(Debug, Default)]
pub struct Discovered {
    pub items: Vec<Item>,
    /// what was left out although it may hold images: unreadable folders, links, odd names
    pub skipped: Vec<String>,
}

fn walk(dir: &Path, recursive: bool, files: &mut Vec<PathBuf>, skipped: &mut Vec<String>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => return skipped.push(format!("{}: {e}", dir.display())),
    };
    for e in entries {
        let (p, kind) = match e.and_then(|e| Ok((e.path(), e.file_type()?))) {
            Ok(e) => e,
            Err(e) => {
                skipped.push(format!("{}: {e}", dir.display()));
                continue;
            }
        };
        let hidden = p
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with('.'));
        if hidden {
            continue;
        }
        if kind.is_dir() {
            if recursive {
                walk(&p, recursive, files, skipped);
            }
        } else if kind.is_file() {
            files.push(p);
        } else if kind.is_symlink() {
            // a link to a parent folder would never end
            skipped.push(format!("{}: links are not followed", p.display()));
        }
    }
}

/// Files below `root` with one of the `extensions` (lower case, with the dot), sorted
/// case-insensitively by path. Files and folders whose name starts with a dot are left out.
pub fn discover_in(root: &Path, extensions: &[String], recursive: bool) -> Discovered {
    let mut found = Discovered::default();
    let mut files = Vec::new();
    walk(root, recursive, &mut files, &mut found.skipped);
    // names that differ only in case need the second key: folders are listed in any order
    files.sort_by_cached_key(|p| (p.to_string_lossy().to_lowercase(), p.clone()));
    for p in files {
        let ext = p
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()));
        if !ext.is_some_and(|e| extensions.contains(&e)) {
            continue;
        }
        match Item::new(root, p.clone()) {
            Some(i) => found.items.push(i),
            None => found
                .skipped
                .push(format!("{}: the name is not valid Unicode", p.display())),
        }
    }
    found
}

pub fn discover(cfg: &Config) -> Discovered {
    match &cfg.input_dir {
        Some(root) => discover_in(root, &cfg.extensions, cfg.raw.recursive),
        None => Discovered::default(),
    }
}

/// `--only` (globs or substrings of the relative path, case-insensitive) and `--sample N`
/// (deterministic, spread over the whole set).
pub fn select(mut items: Vec<Item>, only: &[String], sample: Option<usize>) -> Vec<Item> {
    if !only.is_empty() {
        items.retain(|i| {
            only.iter()
                .any(|p| fnmatch(&i.rel, p) || contains(&i.rel, p))
        });
    }
    if let Some(n) = sample
        && n > 0
        && n < items.len()
    {
        items = (0..n).map(|k| items[k * items.len() / n].clone()).collect();
    }
    items
}

/// Override patterns that match none of `items` (a typo, or a folder renamed since).
pub fn unused_overrides(cfg: &Config, items: &[Item]) -> Vec<String> {
    cfg.raw
        .overrides
        .iter()
        .filter(|o| !items.iter().any(|i| fnmatch(&i.rel, &o.pattern)))
        .map(|o| o.pattern.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exts() -> Vec<String> {
        [".jpg", ".tif", ".png"].map(String::from).to_vec()
    }

    fn rels(items: &[Item]) -> Vec<&str> {
        items.iter().map(|i| i.rel.as_str()).collect()
    }

    fn files(root: &Path, names: &[&str]) {
        for f in names {
            phr_io::write_atomic(&root.join(f), b"x").unwrap();
        }
    }

    #[test]
    fn discover_sorts_filters_and_samples() {
        let t = tempfile::tempdir().unwrap();
        files(
            t.path(),
            &[
                "b.JPG",
                "A.tif",
                ".hidden.jpg",
                ".thumbnails/a.jpg",
                "sub/c.png",
                "notes.txt",
            ],
        );
        let found = discover_in(t.path(), &exts(), true);
        assert!(found.skipped.is_empty(), "{:?}", found.skipped);
        let items = found.items;
        assert_eq!(rels(&items), ["A.tif", "b.JPG", "sub/c.png"]);
        assert_eq!(discover_in(t.path(), &exts(), false).items.len(), 2);
        let only = |p: &str| select(items.clone(), &[p.into()], None);
        assert_eq!(rels(&only("sub/*")), ["sub/c.png"]);
        assert_eq!(rels(&only("B.j")), ["b.JPG"]);
        assert_eq!(
            rels(&select(items.clone(), &[], Some(2))),
            ["A.tif", "b.JPG"]
        );
    }

    #[test]
    fn a_folder_that_cannot_be_read_is_reported() {
        let t = tempfile::tempdir().unwrap();
        let found = discover_in(&t.path().join("gone"), &exts(), true);
        assert!(found.items.is_empty());
        assert_eq!(found.skipped.len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn links_and_odd_names_are_reported() {
        use std::os::unix::ffi::OsStrExt;
        let t = tempfile::tempdir().unwrap();
        files(t.path(), &["a.jpg"]);
        std::os::unix::fs::symlink(t.path(), t.path().join("loop")).unwrap();
        // not every file system takes this name
        let odd = std::fs::write(
            t.path().join(std::ffi::OsStr::from_bytes(b"\xff.jpg")),
            b"x",
        );
        let found = discover_in(t.path(), &exts(), true);
        assert_eq!(rels(&found.items), ["a.jpg"]);
        assert_eq!(found.skipped.len(), 1 + usize::from(odd.is_ok()));
    }

    #[test]
    fn finds_unused_overrides() {
        let t = tempfile::tempdir().unwrap();
        files(&t.path().join("in"), &["a.jpg", "sub/a.jpg"]);
        let text = "input_dir = \"in\"\n[[overrides]]\nmatch = \"sub/*\"\nsteps = {}\n\
                    [[overrides]]\nmatch = \"nope/*\"\nsteps = {}\n";
        let cfg = Config::from_toml(text, &t.path().join("c.toml")).unwrap();
        assert_eq!(unused_overrides(&cfg, &discover(&cfg).items), ["nope/*"]);
    }
}
