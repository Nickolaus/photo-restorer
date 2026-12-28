//! LaMa (big-lama, Carve ONNX export): fixed 512x512, dynamic batch. Inputs `image` RGB [0, 1]
//! and `mask` (1 = fill); output RGB 0..255. Runs in fp32: fp16 overflows in the FFT blocks.
//! Crops smaller than 512 are mirrored to that size together with their mask; larger crops are
//! scaled down to fit and the result scaled back up.

use crate::session::{Provider, SessionFactory, SessionSpec};
use crate::tensor::{output, push_planes, read_rgb};
use crate::{InferError, Result};
use ort::session::Session;
use ort::value::Tensor;
use phr_core::ports::{Inpainter, PortResult};
use phr_imaging::buffer::{Gray32, Mask, Rgb32, py_round};
use phr_imaging::resize::resize;
use std::path::Path;

pub const SIZE: usize = 512;

pub struct Lama {
    session: Session,
    max_batch: usize,
    pub provider: Provider,
    pub notes: Vec<String>,
    fingerprint: String,
}

impl Lama {
    /// TensorRT builds its engine for batches of up to `max_batch` crops; larger ones are split.
    pub fn open(
        factory: &SessionFactory,
        model: &Path,
        max_batch: usize,
        sha256: &str,
    ) -> Result<Self> {
        let max_batch = max_batch.max(1);
        let spec = SessionSpec {
            profile: Some((
                "image:1x3x512x512,mask:1x1x512x512".into(),
                format!("image:{max_batch}x3x512x512,mask:{max_batch}x1x512x512"),
            )),
            ..Default::default()
        };
        let (session, provider, notes) = factory.open(model, sha256, &spec)?;
        Ok(Self {
            session,
            max_batch,
            provider,
            notes,
            fingerprint: format!("lama-onnx:{sha256}"),
        })
    }

    fn run_batch(&mut self, crops: &[Rgb32], masks: &[Mask]) -> Result<Vec<Rgb32>> {
        let n = crops.len();
        let mut image = Vec::with_capacity(n * 3 * SIZE * SIZE);
        let mut mask = Vec::with_capacity(n * SIZE * SIZE);
        let mut sizes = Vec::with_capacity(n);
        for (c, m) in crops.iter().zip(masks) {
            sizes.push(push_crop(&mut image, &mut mask, c, m));
        }
        let outputs = self.session.run(ort::inputs! {
            "image" => Tensor::from_array(([n, 3, SIZE, SIZE], image))?,
            "mask" => Tensor::from_array(([n, 1, SIZE, SIZE], mask))?,
        })?;
        let data = output(&outputs, None, n * 3 * SIZE * SIZE)?;
        Ok(crops
            .iter()
            .zip(sizes)
            .enumerate()
            .map(|(i, (crop, size))| {
                let filled = read_rgb(&data, i, (SIZE, SIZE), size, |v| {
                    (v / 255.0).clamp(0.0, 1.0)
                });
                let (w, h) = crop.dims();
                resize(&filled, w, h)
            })
            .collect())
    }
}

fn check(crops: &[Rgb32], masks: &[Mask]) -> Result<()> {
    let sizes = crops.iter().map(Rgb32::dims);
    if !sizes.eq(masks.iter().map(Mask::dims)) {
        let msg = "crops and masks differ in number or size";
        return Err(InferError::Input(msg.into()));
    }
    if crops.iter().any(|c| c.len_px() == 0) {
        return Err(InferError::Input("empty crop".into()));
    }
    Ok(())
}

/// Append a crop and its mask to the model input. Returns the size the crop has in there.
fn push_crop(
    image: &mut Vec<f32>,
    mask: &mut Vec<f32>,
    crop: &Rgb32,
    holes: &Mask,
) -> (usize, usize) {
    let (w, h) = crop.dims();
    let s = (SIZE as f64 / w.max(h) as f64).min(1.0);
    let fit = |n: usize| (py_round(n as f64 * s) as usize).clamp(1, SIZE);
    let (nw, nh) = (fit(w), fit(h));
    let holes: Gray32 = holes.map(|p| [f32::from(p[0])]);
    push_planes(image, &resize(crop, nw, nh), SIZE, SIZE, |v| v);
    // a pixel that mixes in any part of a defect belongs to the hole
    push_planes(mask, &resize(&holes, nw, nh), SIZE, SIZE, |v| {
        f32::from(v > 0.0)
    });
    (nw, nh)
}

impl Inpainter for Lama {
    fn inpaint(
        &mut self,
        crops: &[Rgb32],
        masks: &[Mask],
        batch_size: usize,
    ) -> PortResult<Vec<Rgb32>> {
        check(crops, masks)?;
        let batch = batch_size.clamp(1, self.max_batch);
        let mut out = Vec::with_capacity(crops.len());
        for (c, m) in crops.chunks(batch).zip(masks.chunks(batch)) {
            out.extend(self.run_batch(c, m)?);
        }
        Ok(out)
    }
    fn fingerprint(&self) -> String {
        self.fingerprint.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push(crop: &Rgb32, holes: &Mask) -> (Vec<f32>, Vec<f32>, (usize, usize)) {
        let (mut image, mut mask) = (Vec::new(), Vec::new());
        let size = push_crop(&mut image, &mut mask, crop, holes);
        assert_eq!((image.len(), mask.len()), (3 * SIZE * SIZE, SIZE * SIZE));
        (image, mask, size)
    }

    #[test]
    fn crops_need_a_size_and_their_mask() {
        let (crop, mask) = (|w| Rgb32::new(w, 4), |w| Mask::new(w, 4));
        assert!(check(&[crop(4)], &[mask(4)]).is_ok());
        assert!(check(&[crop(4)], &[]).is_err());
        assert!(check(&[crop(4)], &[mask(5)]).is_err());
        assert!(check(&[crop(0)], &[mask(0)]).is_err());
    }

    #[test]
    fn mirrored_dust_is_a_hole_too() {
        let dust = |x: usize, y: usize| x >= 290 && (50..60).contains(&y);
        let crop = Rgb32::from_fn(300, 200, |x, y| [if dust(x, y) { 1.0 } else { 0.2 }; 3]);
        let (image, mask, size) = push(&crop, &Mask::from_fn(300, 200, |x, y| [dust(x, y)]));
        assert_eq!(size, (300, 200));
        for (i, &m) in mask.iter().enumerate() {
            assert_eq!(m == 1.0, image[i] == 1.0, "pixel {i}");
        }
    }

    #[test]
    fn a_thin_scratch_survives_shrinking() {
        let holes = Mask::from_fn(2000, 1000, |x, _| [x == 1001]);
        let (image, mask, size) = push(&Rgb32::filled(2000, 1000, [0.5; 3]), &holes);
        assert_eq!(size, (512, 256));
        assert!(image.iter().all(|v| (v - 0.5).abs() < 1e-5));
        for row in mask.chunks(SIZE) {
            assert!(row.contains(&1.0));
        }
    }
}
