//! Pictures for the screen: 8 bit and converted to sRGB. Browsers do not apply a color profile
//! reliably when a picture is drawn in tiles, so it is applied here. Never used for results.

use crate::decode::decode_dynamic;
use crate::encode::jpeg_bytes_u8;
use crate::{IoError, Result};
use image::{ImageDecoder, ImageReader};
use moxcms::{ColorProfile, Layout, TransformOptions};
use phr_imaging::buffer::Rgb8;
use rayon::prelude::*;
use std::path::Path;

/// Decode `path`, upright. `icc` replaces the profile of the file, for previews that were saved
/// without one.
pub fn read_display(path: &Path, icc: Option<&[u8]>) -> Result<Rgb8> {
    let bytes = std::fs::read(path).map_err(|e| IoError::io(path, e))?;
    let (img, info) = decode_dynamic(&bytes).map_err(|e| IoError::decode(path, e))?;
    drop(bytes);
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut img = Rgb8::from_vec(w, h, img.into_rgb8().into_raw())
        .ok_or_else(|| IoError::decode(path, "size"))?;
    if let Some(icc) = icc.or(info.icc_profile.as_deref()) {
        to_srgb(&mut img, icc);
    }
    Ok(img)
}

/// A profile that cannot be used leaves the picture as it is, which is right for sRGB.
fn to_srgb(img: &mut Rgb8, icc: &[u8]) {
    let (srgb, options) = (ColorProfile::new_srgb(), TransformOptions::default());
    let Ok(profile) = ColorProfile::new_from_slice(icc) else {
        return;
    };
    let Ok(t) = profile.create_transform_8bit(Layout::Rgb, &srgb, Layout::Rgb, options) else {
        return;
    };
    img.par_rows_mut().for_each(|(_, row)| {
        let src = row.to_vec();
        // the only error is a wrong length
        let _ = t.transform(&src, row);
    });
}

/// The RGB color profile of a file, without decoding the picture.
pub fn read_profile(path: &Path) -> Option<Vec<u8>> {
    let mut reader = ImageReader::open(path).ok()?.with_guessed_format().ok()?;
    reader.no_limits();
    let icc = reader.into_decoder().ok()?.icc_profile();
    icc.ok()?.filter(|b| crate::decode::is_rgb_profile(b))
}

/// Width and height of the upright picture, without decoding it.
pub fn read_size(path: &Path) -> Result<(usize, usize)> {
    use image::metadata::Orientation::{Rotate90, Rotate90FlipH, Rotate270, Rotate270FlipH};
    let mut dec = ImageReader::open(path)
        .and_then(ImageReader::with_guessed_format)
        .map_err(|e| IoError::io(path, e))?
        .into_decoder()
        .map_err(|e| IoError::decode(path, e))?;
    let (w, h) = dec.dimensions();
    let (w, h) = (w as usize, h as usize);
    Ok(match dec.orientation() {
        Ok(Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH) => (h, w),
        _ => (w, h),
    })
}

/// JPEG without color subsampling, for tiles and small pictures.
pub fn tile_jpeg(img: &Rgb8) -> std::result::Result<Vec<u8>, String> {
    jpeg_bytes_u8(img, None, 93, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use phr_imaging::buffer::Rgb32;

    #[test]
    fn the_profile_is_applied() {
        let t = tempfile::tempdir().unwrap();
        let p3 = ColorProfile::new_display_p3().encode().unwrap();
        let img = Rgb32::from_fn(200, 100, |_, _| [0.8, 0.4, 0.3]);
        let (plain, tagged) = (t.path().join("plain.tif"), t.path().join("p3.tif"));
        crate::write_tiff16(&plain, &img, None).unwrap();
        crate::write_tiff16(&tagged, &img, Some(&p3)).unwrap();
        assert!(read_profile(&plain).is_none());
        assert_eq!(read_profile(&tagged), Some(p3.clone()));

        assert_eq!(read_display(&plain, None).unwrap().px(3, 3), [204, 102, 77]);
        // the same numbers mean a stronger red in Display P3
        let [r, g, _] = read_display(&tagged, None).unwrap().px(3, 3);
        assert!(r > 208 && g < 100, "{r} {g}");
        let given = read_display(&plain, Some(&p3)).unwrap();
        assert_eq!(given.px(3, 3)[0], r);
        assert_eq!(read_size(&tagged).unwrap(), (200, 100));
    }

    #[test]
    fn an_unusable_profile_changes_nothing() {
        let mut img = Rgb8::filled(4, 4, [9, 90, 200]);
        to_srgb(&mut img, b"no profile");
        assert_eq!(img.px(1, 1), [9, 90, 200]);
    }
}
