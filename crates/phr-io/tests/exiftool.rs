//! Metadata copy with the real ExifTool (`mise install`); skipped where it is missing.

use phr_imaging::buffer::Rgb32;
use phr_io::exiftool::{copy_metadata, exiftool_path};
use std::path::Path;
use std::process::Command;

fn exiftool(args: &[&str], file: &Path) -> String {
    let o = Command::new(exiftool_path().unwrap())
        .args(args)
        .arg(file)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

/// A folder with a turned original (metadata, embedded preview) and a restored picture.
fn setup() -> Option<tempfile::TempDir> {
    if exiftool_path().is_none() {
        eprintln!("skipped: exiftool not found");
        return None;
    }
    let t = tempfile::tempdir().unwrap();
    let write = |name: &str, w, h| {
        phr_io::write_jpeg(&t.path().join(name), &Rgb32::new(w, h), None, 90).unwrap()
    };
    write("src.jpg", 64, 32);
    write("dst.jpg", 32, 64);
    write("small.jpg", 16, 8);
    let preview = format!(
        "-ThumbnailImage<={}",
        t.path().join("small.jpg").to_str().unwrap()
    );
    let args = [
        "-q",
        "-overwrite_original",
        "-Orientation#=6",
        "-Artist=Somebody",
        "-ExifImageWidth=64",
        "-ExifImageHeight=32",
        "-XMP-tiff:ImageWidth=64",
        "-XMP-tiff:ImageHeight=32",
        &preview,
    ];
    exiftool(&args, &t.path().join("src.jpg"));
    Some(t)
}

#[test]
fn copies_what_still_fits_and_leaves_the_original_alone() {
    let Some(t) = setup() else { return };
    let (src, dst) = (t.path().join("src.jpg"), t.path().join("dst.jpg"));
    let before = std::fs::read(&src).unwrap();
    assert_eq!(copy_metadata(&src, &dst, "phr test"), None);
    let tags = exiftool(&["-a", "-s", "-n", "-EXIF:all", "-XMP:all"], &dst);
    let has = |tag: &str, value: &str| {
        tags.lines().any(|l| {
            l.split_once(':')
                .is_some_and(|(k, v)| k.trim() == tag && v.trim() == value)
        })
    };
    assert!(has("Artist", "Somebody"), "{tags}");
    assert!(has("Orientation", "1"), "{tags}");
    assert!(has("CreatorTool", "phr test"), "{tags}");
    for size in ["ImageWidth", "ImageHeight"] {
        assert!(!tags.contains(size), "size of the original: {tags}");
    }
    assert!(!tags.contains("Thumbnail"), "old preview: {tags}");
    assert_eq!(std::fs::read(&src).unwrap(), before);
}

#[test]
fn file_names_are_taken_literally() {
    let Some(t) = setup() else { return };
    let dir = t.path().join("Fotos 日本 ü");
    std::fs::create_dir(&dir).unwrap();
    for name in [
        "50%foto.jpg",
        "%d%f.jpg",
        "#1.jpg",
        "-1.jpg",
        "Müller ö.jpg",
    ] {
        let (src, dst) = (dir.join(name), dir.join(format!("{name}.out.jpg")));
        std::fs::copy(t.path().join("src.jpg"), &src).unwrap();
        std::fs::copy(t.path().join("dst.jpg"), &dst).unwrap();
        assert_eq!(copy_metadata(&src, &dst, "x"), None, "{name}");
        let plain = t.path().join("check.jpg");
        std::fs::copy(&dst, &plain).unwrap();
        assert_eq!(
            exiftool(&["-s3", "-Artist"], &plain).trim(),
            "Somebody",
            "{name}"
        );
    }
}

#[test]
fn the_original_is_never_the_target() {
    let Some(t) = setup() else { return };
    let src = t.path().join("src.jpg");
    let before = std::fs::read(&src).unwrap();
    std::fs::create_dir(t.path().join("sub")).unwrap();
    let other_spelling = t.path().join("sub").join("..").join("src.jpg");
    let warning = copy_metadata(&src, &other_spelling, "x").unwrap();
    assert!(warning.contains("original itself"), "{warning}");
    assert_eq!(std::fs::read(&src).unwrap(), before);

    // a second name for the same file: ExifTool replaces that name, not the content
    let link = t.path().join("link.jpg");
    std::fs::hard_link(&src, &link).unwrap();
    assert_eq!(copy_metadata(&src, &link, "x"), None);
    assert_eq!(std::fs::read(&src).unwrap(), before);
}

#[test]
fn unreadable_metadata_is_a_warning() {
    let Some(t) = setup() else { return };
    let (src, dst) = (t.path().join("src.jpg"), t.path().join("dst.jpg"));
    let mut b = std::fs::read(&src).unwrap();
    let tiff = b.windows(6).position(|w| w == b"Exif\0\0").unwrap() + 6;
    // the directory with the tags now lies outside the file
    b[tiff + 4..tiff + 8].fill(0x7f);
    std::fs::write(&src, b).unwrap();
    let warning = copy_metadata(&src, &dst, "x").unwrap();
    assert!(warning.contains("IFD0"), "{warning}");
}

#[test]
fn a_picture_without_metadata_is_no_warning() {
    let Some(t) = setup() else { return };
    let (src, dst) = (t.path().join("mask.png"), t.path().join("dst.jpg"));
    phr_io::write_mask(&src, &phr_imaging::buffer::Mask::new(8, 8)).unwrap();
    assert_eq!(copy_metadata(&src, &dst, "x"), None);
}
