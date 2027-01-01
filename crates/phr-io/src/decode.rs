//! Decoding: JPEG/PNG/TIFF, 8 or 16 bit (float TIFF clamped), gray promoted to RGB, EXIF
//! orientation applied (outputs are written with Orientation=1), ICC profile returned.

use crate::{IoError, Result};
use image::{DynamicImage, ImageDecoder, ImageReader};
use phr_imaging::buffer::{Mask, Rgb32};
use std::io::Cursor;
use std::path::Path;

/// The largest picture the TIFF writer can save uncompressed (4 GiB at 6 bytes per pixel). A
/// damaged header that claims more is an error instead of a failed allocation.
const MAX_PIXELS: u64 = u32::MAX as u64 / 6;

#[derive(Clone, Debug, Default)]
pub struct ImageInfo {
    pub bit_depth: u8,
    /// always an RGB profile, so it fits the decoded pixels
    pub icc_profile: Option<Vec<u8>>,
    /// what the user should know about the file although it could be decoded
    pub warnings: Vec<String>,
}

pub fn read_image(path: &Path) -> Result<(Rgb32, ImageInfo)> {
    let bytes = std::fs::read(path).map_err(|e| IoError::io(path, e))?;
    decode_bytes(&bytes).map_err(|m| IoError::decode(path, m))
}

/// Number of pixels according to the header, without decoding the picture.
pub fn pixel_count(path: &Path) -> Result<u64> {
    let (w, h) = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|e| IoError::io(path, e))?
        .into_dimensions()
        .map_err(|e| IoError::decode(path, e))?;
    checked_pixels(w, h).map_err(|e| IoError::decode(path, e))
}

fn checked_pixels(w: u32, h: u32) -> std::result::Result<u64, String> {
    let pixels = w as u64 * h as u64;
    if pixels > MAX_PIXELS {
        return Err(format!("{w}x{h} is too large"));
    }
    Ok(pixels)
}

/// The decoded picture, upright, with what is known about the file (without the bit depth).
pub(crate) fn decode_dynamic(
    bytes: &[u8],
) -> std::result::Result<(DynamicImage, ImageInfo), String> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    reader.no_limits();
    let mut dec = reader.into_decoder().map_err(|e| e.to_string())?;
    let (w, h) = dec.dimensions();
    checked_pixels(w, h)?;
    let mut warnings = Vec::new();
    if jpeg_is_cut_off(bytes) {
        warnings.push("the JPEG file ends too early: part of the picture may be missing".into());
    }
    let mut icc = dec.icc_profile().ok().flatten().filter(|b| !b.is_empty());
    if icc.as_deref().is_some_and(|b| !is_rgb_profile(b)) {
        icc = None;
        warnings.push("color profile ignored: it is not a valid RGB profile".into());
    }
    let orientation = dec.orientation().ok();
    let mut img = DynamicImage::from_decoder(dec).map_err(|e| e.to_string())?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    let info = ImageInfo {
        icc_profile: icc,
        warnings,
        ..ImageInfo::default()
    };
    Ok((img, info))
}

pub fn decode_bytes(bytes: &[u8]) -> std::result::Result<(Rgb32, ImageInfo), String> {
    let (img, mut info) = decode_dynamic(bytes)?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let (data, depth): (Vec<f32>, u8) = match &img {
        DynamicImage::ImageLuma8(_)
        | DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageRgb8(_)
        | DynamicImage::ImageRgba8(_) => (
            img.into_rgb8()
                .into_raw()
                .into_iter()
                .map(|v| v as f32 / 255.0)
                .collect(),
            8,
        ),
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => (
            img.into_rgb32f()
                .into_raw()
                .into_iter()
                // NaN would spread through every filter
                .map(|v| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) })
                .collect(),
            32,
        ),
        _ => (
            img.into_rgb16()
                .into_raw()
                .into_iter()
                .map(|v| v as f32 / 65535.0)
                .collect(),
            16,
        ),
    };
    let rgb = Rgb32::from_vec(w, h, data).ok_or("size mismatch")?;
    info.bit_depth = depth;
    Ok((rgb, info))
}

/// The decoder fills the missing part of a cut-off JPEG with gray and reports no error. A complete
/// file has an end marker (FF D9). One inside a segment, such as an embedded preview, or after the
/// end does not count, so the segments are followed from the start.
fn jpeg_is_cut_off(b: &[u8]) -> bool {
    if !b.starts_with(&[0xff, 0xd8]) {
        return false;
    }
    let mut i = 2;
    while i + 1 < b.len() {
        match (b[i], b[i + 1]) {
            (0xff, 0xd9) => return false,
            // no segment: stuffed byte, restart marker
            (0xff, 0x00 | 0x01 | 0xd0..=0xd7) => i += 2,
            // fill byte
            (0xff, 0xff) => i += 1,
            (0xff, _) => {
                let len = b
                    .get(i + 2..i + 4)
                    .map_or(2, |l| u16::from_be_bytes([l[0], l[1]]));
                i += 2 + len as usize;
            }
            // scan data
            _ => i += 1,
        }
    }
    true
}

/// Decoded pixels are always RGB, so the profile of a gray or CMYK file does not describe them.
/// ICC header: color space at byte 16, signature "acsp" at byte 36.
pub(crate) fn is_rgb_profile(b: &[u8]) -> bool {
    b.len() > 128 && &b[16..20] == b"RGB " && &b[36..40] == b"acsp"
}

pub fn read_mask(path: &Path) -> Result<Mask> {
    let bytes = std::fs::read(path).map_err(|e| IoError::io(path, e))?;
    let img = image::load_from_memory(&bytes)
        .map_err(|e| IoError::decode(path, e))?
        .into_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Mask::from_vec(w, h, img.into_raw().into_iter().map(|v| v > 127).collect())
        .ok_or_else(|| IoError::decode(path, "size"))
}
