//! Metadata copy with ExifTool (EXIF/XMP/IPTC from the original). Orientation is reset to 1
//! because decoding applied it; ICC profiles are embedded by our writers and excluded here.

use crate::atomic::create_tmp;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn exiftool_path() -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "exiftool.exe"
    } else {
        "exiftool"
    };
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join(exe);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    // Windows installer (OliverBetz.ExifTool) default location
    std::env::var_os("LOCALAPPDATA")
        .map(|l| PathBuf::from(l).join("Programs/ExifTool/ExifTool.exe"))
        .filter(|p| p.is_file())
}

pub fn version() -> Option<String> {
    let exe = exiftool_path()?;
    let out = Command::new(exe).arg("-ver").output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Copy metadata from `src` into `dst`. Returns a warning when metadata is missing or incomplete.
///
/// ExifTool gets `src` as an open read-only stream, never as a path: it cannot change the original,
/// and `%` in a file name is not taken for one of its name patterns.
///
/// No other job may write to `dst` at the same time: the metadata would end up in its picture.
pub fn copy_metadata(src: &Path, dst: &Path, creator_tool: &str) -> Option<String> {
    let name = dst
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    try_copy(src, dst, creator_tool)
        .err()
        .map(|e| format!("metadata copy to {name}: {e}"))
}

fn try_copy(src: &Path, dst: &Path, creator_tool: &str) -> Result<(), String> {
    let exe = exiftool_path().ok_or("exiftool not found")?;
    let input = File::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let real = |p: &Path| {
        p.canonicalize()
            .map_err(|e| format!("{}: {e}", p.display()))
    };
    if real(src)? == real(dst)? {
        return Err("the target is the original itself".into());
    }
    // absolute: a name that starts with "-" or "#" would be an option or a comment
    let dst = std::path::absolute(dst).map_err(|e| e.to_string())?;
    let dst = dst.to_str().ok_or("the file name is not valid Unicode")?;
    // Non-ASCII file names on Windows: pass them through a UTF-8 argfile together with
    // "-charset filename=utf8" (exiftool FAQ #18).
    let creator = format!("-XMP-xmp:CreatorTool={creator_tool}");
    let lines = [
        // no "1 image files updated"; a second -q would also hide warnings
        "-q",
        "-overwrite_original",
        "-TagsFromFile",
        "-",
        "-all:all",
        "--ICC_Profile:all",
        // size and embedded previews of the unrestored picture
        "--ExifImageWidth",
        "--ExifImageHeight",
        "--XMP-tiff:ImageWidth",
        "--XMP-tiff:ImageHeight",
        "--IFD1:all",
        "--Preview:all",
        "--PhotoshopThumbnail",
        "-Orientation#=1",
        &creator,
        dst,
    ];
    if lines.iter().any(|l| l.contains(['\n', '\r'])) {
        return Err("line break in the file name".into());
    }
    let (argfile, mut f) = create_tmp(dst.as_ref()).map_err(|e| e.to_string())?;
    let written = f.write_all((lines.join("\n") + "\n").as_bytes());
    drop(f);
    let r = written.and_then(|()| {
        Command::new(&exe)
            .args(["-charset", "filename=utf8", "-@"])
            // by name only: a folder with non-ASCII characters would not be found
            .arg(argfile.file_name().unwrap_or_default())
            .current_dir(argfile.parent().unwrap_or(Path::new("")))
            .stdin(input)
            .output()
    });
    let _ = std::fs::remove_file(&argfile);
    let o = r.map_err(|e| e.to_string())?;
    // an unreadable part of the metadata is only a warning for ExifTool
    let messages = String::from_utf8_lossy(&o.stderr);
    let messages: Vec<&str> = messages
        .lines()
        // the original has no metadata
        .filter(|l| !l.starts_with("Warning: No writable tags set"))
        .collect();
    match (messages.is_empty(), o.status.success()) {
        (true, true) => Ok(()),
        (true, false) => Err(o.status.to_string()),
        _ => Err(messages.join("; ").chars().take(300).collect()),
    }
}
