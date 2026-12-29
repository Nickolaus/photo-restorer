//! Unusual and damaged files.

use image::{ExtendedColorType, ImageEncoder};
use phr_imaging::buffer::Rgb32;
use phr_io::decode::decode_bytes;
use phr_io::encode::{jpeg_bytes, tiff16_bytes};

/// Left half red, right half blue, wider than high.
fn img() -> Rgb32 {
    Rgb32::from_fn(64, 32, |x, _| {
        if x < 32 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        }
    })
}

/// A header that says which kind of color the profile is for.
fn profile(space: &[u8; 4]) -> Vec<u8> {
    let mut p = vec![0u8; 200];
    p[16..20].copy_from_slice(space);
    p[36..40].copy_from_slice(b"acsp");
    p
}

/// Overwrite one entry of the TIFF directory.
fn patch_tag(tiff: &mut [u8], tag: u16, new_tag: u16, value: u32) {
    let ifd = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
    let n = u16::from_le_bytes([tiff[ifd], tiff[ifd + 1]]) as usize;
    let at = (0..n)
        .map(|i| ifd + 2 + 12 * i)
        .find(|&p| tiff[p..p + 2] == tag.to_le_bytes())
        .unwrap();
    tiff[at..at + 2].copy_from_slice(&new_tag.to_le_bytes());
    tiff[at + 8..at + 12].copy_from_slice(&value.to_le_bytes());
}

/// Orientation 6: the picture is shown turned clockwise, so the left side ends up at the top.
fn assert_turned(bytes: &[u8]) {
    let (i, _) = decode_bytes(bytes).unwrap();
    assert_eq!(i.dims(), (32, 64));
    assert!(i.px(16, 5)[0] > 0.9, "top is red: {:?}", i.px(16, 5));
    assert!(i.px(16, 58)[2] > 0.9, "bottom is blue: {:?}", i.px(16, 58));
}

#[test]
fn pixels_are_counted_without_decoding() {
    let t = tempfile::tempdir().unwrap();
    let p = t.path().join("a.png");
    let jpeg = jpeg_bytes(&img(), None, 95).unwrap();
    // the name does not matter, and the end can be missing
    std::fs::write(&p, &jpeg[..jpeg.len() - 9]).unwrap();
    let pixels = img().len_px() as u64;
    assert_eq!(phr_io::pixel_count(&p).unwrap(), pixels);
    std::fs::write(&p, b"text").unwrap();
    assert!(phr_io::pixel_count(&p).is_err());
    assert!(phr_io::pixel_count(&t.path().join("missing")).is_err());
}

#[test]
fn orientation_is_applied() {
    let mut exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0".to_vec();
    exif.extend_from_slice(&[0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0]);
    let jpeg = jpeg_bytes(&img(), None, 95).unwrap();
    let mut b = vec![0xff, 0xd8, 0xff, 0xe1, 0, exif.len() as u8 + 2];
    b.extend_from_slice(&exif);
    b.extend_from_slice(&jpeg[2..]);
    assert_turned(&b);

    let mut b = tiff16_bytes(&img(), None, 6).unwrap();
    patch_tag(&mut b, 284, 274, 6);
    assert_turned(&b);
}

#[test]
fn only_an_rgb_profile_is_kept() {
    for space in [b"RGB ", b"GRAY", b"CMYK"] {
        let p = profile(space);
        for b in [
            jpeg_bytes(&img(), Some(&p), 90).unwrap(),
            tiff16_bytes(&img(), Some(&p), 6).unwrap(),
        ] {
            let (_, info) = decode_bytes(&b).unwrap();
            if space == b"RGB " {
                assert_eq!(info.icc_profile.as_deref(), Some(&p[..]));
                assert!(info.warnings.is_empty());
            } else {
                assert_eq!(info.icc_profile, None);
                assert!(info.warnings[0].contains("color profile ignored"));
            }
        }
    }
}

#[test]
fn a_cut_off_file_is_an_error_or_a_warning() {
    let noise = Rgb32::from_fn(200, 200, |x, y| [((x * 31 + y * 17) % 29) as f32 / 28.0; 3]);
    let jpeg = jpeg_bytes(&noise, None, 90).unwrap();
    assert!(decode_bytes(&jpeg).unwrap().1.warnings.is_empty());
    let (_, info) = decode_bytes(&jpeg[..jpeg.len() * 6 / 10]).unwrap();
    assert!(info.warnings[0].contains("ends too early"));

    // bytes after the end marker are not part of the picture
    let mut b = jpeg.clone();
    b.extend_from_slice(&[0xff, 0xda, 1, 2, 3]);
    assert!(decode_bytes(&b).unwrap().1.warnings.is_empty());

    // the end marker of an embedded preview does not count
    let preview = jpeg_bytes(&img(), None, 50).unwrap();
    let mut b = vec![0xff, 0xd8, 0xff, 0xe1];
    b.extend_from_slice(&(preview.len() as u16 + 2).to_be_bytes());
    b.extend_from_slice(&preview);
    b.extend_from_slice(&jpeg[2..jpeg.len() * 6 / 10]);
    assert_eq!(decode_bytes(&b).unwrap().1.warnings.len(), 1);

    let tiff = tiff16_bytes(&noise, None, 6).unwrap();
    assert!(decode_bytes(&tiff[..tiff.len() * 6 / 10]).is_err());
}

#[test]
fn a_header_that_claims_a_huge_picture_is_an_error() {
    let mut b = tiff16_bytes(&img(), None, 6).unwrap();
    patch_tag(&mut b, 256, 256, 4_000_000);
    patch_tag(&mut b, 257, 257, 4_000_000);
    patch_tag(&mut b, 278, 278, 4_000_000);
    assert!(decode_bytes(&b).unwrap_err().contains("too large"));
}

#[test]
fn float_samples_are_finite_and_in_range() {
    let px = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25, 1.5, -0.5];
    let raw: Vec<u8> = px.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut b = std::io::Cursor::new(Vec::new());
    image::codecs::tiff::TiffEncoder::new(&mut b)
        .write_image(&raw, 2, 1, ExtendedColorType::Rgb32F)
        .unwrap();
    let (i, info) = decode_bytes(b.get_ref()).unwrap();
    assert_eq!(info.bit_depth, 32);
    assert_eq!(i.as_slice(), [0.0, 1.0, 0.0, 0.25, 1.0, 0.0]);
}
