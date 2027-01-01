//! Encoders: 16-bit TIFF master, JPEG (4:4:4, optimized Huffman, ICC), previews, PNG masks,
//! lossless checkpoint images (16-bit TIFF, fast Deflate). All writes are atomic.

use crate::atomic::write_atomic;
use crate::tiff_writer::{TiffOptions, encode_rgb16};
use crate::{IoError, Result};
use image::ImageEncoder;
use phr_imaging::buffer::{Mask, Rgb8, Rgb32};
use phr_imaging::resize::resize_max;
use std::path::Path;

pub fn tiff16_bytes(
    img: &Rgb32,
    icc: Option<&[u8]>,
    level: u32,
) -> std::result::Result<Vec<u8>, String> {
    let (w, h) = img.dims();
    encode_rgb16(
        img.to_u16().as_slice(),
        w,
        h,
        &TiffOptions {
            icc,
            level,
            dpi: 300.0,
        },
    )
}

pub fn write_tiff16(path: &Path, img: &Rgb32, icc: Option<&[u8]>) -> Result<()> {
    let b = tiff16_bytes(img, icc, 6).map_err(|e| IoError::encode(path, e))?;
    write_atomic(path, &b)
}

pub fn jpeg_bytes(
    img: &Rgb32,
    icc: Option<&[u8]>,
    quality: u8,
) -> std::result::Result<Vec<u8>, String> {
    jpeg_bytes_u8(&img.to_u8(), icc, quality, true)
}

/// `small`: a smaller file of the same quality, which takes longer.
pub(crate) fn jpeg_bytes_u8(
    px: &Rgb8,
    icc: Option<&[u8]>,
    quality: u8,
    small: bool,
) -> std::result::Result<Vec<u8>, String> {
    use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
    let (w, h) = px.dims();
    if w > u16::MAX as usize || h > u16::MAX as usize {
        return Err(format!("{w}x{h} exceeds the JPEG size limit of 65535"));
    }
    let mut out = Vec::with_capacity(w * h);
    let mut enc = Encoder::new(&mut out, quality.clamp(1, 100));
    enc.set_sampling_factor(SamplingFactor::F_1_1);
    enc.set_optimized_huffman_tables(small);
    if let Some(icc) = icc {
        enc.add_icc_profile(icc).map_err(|e| e.to_string())?;
    }
    enc.encode(px.as_slice(), w as u16, h as u16, ColorType::Rgb)
        .map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn write_jpeg(path: &Path, img: &Rgb32, icc: Option<&[u8]>, quality: u8) -> Result<()> {
    let b = jpeg_bytes(img, icc, quality).map_err(|e| IoError::encode(path, e))?;
    write_atomic(path, &b)
}

/// Down-scaled JPEG for review (no ICC).
pub fn write_preview(path: &Path, img: &Rgb32, max_edge: usize, quality: u8) -> Result<()> {
    if img.len_px() == 0 {
        return Err(IoError::encode(path, "the image is empty"));
    }
    write_jpeg(path, &resize_max(img, max_edge), None, quality)
}

pub fn write_mask(path: &Path, mask: &Mask) -> Result<()> {
    let (w, h) = mask.dims();
    let data: Vec<u8> = mask
        .as_slice()
        .iter()
        .map(|&b| if b { 255 } else { 0 })
        .collect();
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new_with_quality(
        &mut out,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    )
    .write_image(&data, w as u32, h as u32, image::ExtendedColorType::L8)
    .map_err(|e| IoError::encode(path, e))?;
    write_atomic(path, &out)
}

/// 16-bit cache image. Returns the picture as [`read_checkpoint`] would: going on with the more
/// exact one would give another result than starting from the cache.
pub fn write_checkpoint(path: &Path, img: &Rgb32) -> Result<Rgb32> {
    let b = tiff16_bytes(img, None, 1).map_err(|e| IoError::encode(path, e))?;
    write_atomic(path, &b)?;
    Ok(img.to_u16().to_f32())
}

pub fn read_checkpoint(path: &Path) -> Result<Rgb32> {
    crate::decode::read_image(path).map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::read_image;

    fn img() -> Rgb32 {
        Rgb32::from_fn(301, 77, |x, y| {
            [
                x as f32 / 300.0,
                y as f32 / 76.0,
                ((x * y) % 97) as f32 / 96.0,
            ]
        })
    }

    /// Header of an RGB profile, then any bytes.
    fn icc(len: usize) -> Vec<u8> {
        let mut b: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        b[16..20].copy_from_slice(b"RGB ");
        b[36..40].copy_from_slice(b"acsp");
        b
    }

    #[test]
    fn tiff16_roundtrip_is_exact_with_icc() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("ö.tif");
        let icc = icc(600);
        let a = img();
        write_tiff16(&p, &a, Some(&icc)).unwrap();
        let (b, info) = read_image(&p).unwrap();
        assert_eq!(info.bit_depth, 16);
        assert_eq!(info.icc_profile.as_deref(), Some(&icc[..]));
        assert_eq!(a.to_u16().as_slice(), b.to_u16().as_slice());
    }

    #[test]
    fn a_checkpoint_is_read_as_it_was_returned() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a.tif");
        let mut a = img();
        a.set_px(3, 3, [-0.2, 1.3, 0.1234567]);
        let returned = write_checkpoint(&p, &a).unwrap();
        assert!(returned.as_slice() == read_checkpoint(&p).unwrap().as_slice());
    }

    #[test]
    fn jpeg_keeps_icc_and_size() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a.jpg");
        let icc = icc(3000);
        write_jpeg(&p, &img(), Some(&icc), 92).unwrap();
        let (b, info) = read_image(&p).unwrap();
        assert_eq!((b.width(), b.height(), info.bit_depth), (301, 77, 8));
        assert_eq!(info.icc_profile.as_deref(), Some(&icc[..]));
    }

    #[test]
    fn an_empty_or_impossible_size_is_an_error() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("a");
        for empty in [Rgb32::new(0, 10), Rgb32::new(10, 0)] {
            assert!(write_preview(&p, &empty, 5, 90).is_err());
            assert!(write_jpeg(&p, &empty, None, 90).is_err());
            assert!(write_tiff16(&p, &empty, None).is_err());
        }
        assert!(write_mask(&p, &Mask::new(0, 10)).is_err());
        assert!(!p.exists());
        let opt = TiffOptions {
            icc: None,
            level: 1,
            dpi: 300.0,
        };
        for (w, h) in [(usize::MAX, 1), (1 << 31, 1 << 31), (2, 1)] {
            assert!(encode_rgb16(&[], w, h, &opt).is_err());
        }
    }

    #[test]
    fn mask_roundtrip() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("m.png");
        let m = Mask::from_fn(50, 20, |x, y| [(x + y) % 3 == 0]);
        write_mask(&p, &m).unwrap();
        assert_eq!(
            crate::decode::read_mask(&p).unwrap().as_slice(),
            m.as_slice()
        );
    }
}
