//! Layout conversion between images (HWC) and model tensors (NCHW).

use crate::{InferError, Result};
use phr_imaging::buffer::{Image, Rgb32, reflect101};

/// Append the channels of `img` as planes of `pw x ph`. An image that is smaller is mirrored at
/// its right and bottom edge.
pub fn push_planes<T: Copy + Default + Send + Sync, const C: usize>(
    out: &mut Vec<f32>,
    img: &Image<T, C>,
    pw: usize,
    ph: usize,
    f: impl Fn(T) -> f32,
) {
    let (w, h) = img.dims();
    for c in 0..C {
        for y in 0..ph {
            let row = img.row(reflect101(y as isize, h));
            out.extend((0..pw).map(|x| f(row[reflect101(x as isize, w) * C + c])));
        }
    }
}

/// Read image `n` of an NCHW batch (plane size `pw x ph`), cropped to `w x h`.
pub fn read_rgb(
    data: &[f32],
    n: usize,
    (pw, ph): (usize, usize),
    (w, h): (usize, usize),
    f: impl Fn(f32) -> f32 + Sync,
) -> Rgb32 {
    let plane = pw * ph;
    let base = n * 3 * plane;
    Rgb32::from_fn(w, h, |x, y| {
        let i = base + y * pw + x;
        [f(data[i]), f(data[i + plane]), f(data[i + 2 * plane])]
    })
}

/// Copy the output `name` (or the first one), which must hold `len` finite numbers.
pub fn output(
    outputs: &ort::session::SessionOutputs,
    name: Option<&str>,
    len: usize,
) -> Result<Vec<f32>> {
    let v = match name {
        Some(n) => outputs
            .get(n)
            .ok_or_else(|| InferError::Output(format!("missing output {n}")))?,
        None => &outputs[0],
    };
    checked(v.try_extract_tensor::<f32>()?.1, len)
}

/// Clamping would turn an infinite value into a valid one, so it is refused here.
fn checked(data: &[f32], len: usize) -> Result<Vec<f32>> {
    if data.len() != len {
        let msg = format!("{} numbers instead of {len}", data.len());
        return Err(InferError::Output(msg));
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(InferError::Output("invalid values".into()));
    }
    Ok(data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_are_mirrored_and_read_back() {
        let img = Rgb32::from_fn(3, 2, |x, y| [x as f32, y as f32, (10 * x + y) as f32]);
        let mut t = vec![0.0; 3 * 5 * 4];
        push_planes(&mut t, &img, 5, 4, |v| v);
        assert_eq!(t.len(), 2 * 3 * 5 * 4);
        let blue = &t[5 * 5 * 4..];
        assert_eq!(blue[..5], [0.0, 10.0, 20.0, 10.0, 0.0]);
        assert_eq!(blue[10..15], blue[..5]);
        assert_eq!(read_rgb(&t, 1, (5, 4), (3, 2), |v| v), img);
    }

    #[test]
    fn wrong_or_infinite_output_is_refused() {
        assert_eq!(checked(&[0.0, 2.0], 2).unwrap(), [0.0, 2.0]);
        assert!(checked(&[0.0], 2).is_err());
        assert!(checked(&[0.0, f32::INFINITY], 2).is_err());
        assert!(checked(&[0.0, f32::NAN], 2).is_err());
    }

    #[test]
    fn one_pixel_fills_the_plane() {
        let mut t = Vec::new();
        push_planes(&mut t, &Rgb32::filled(1, 1, [0.5; 3]), 4, 4, |v| v);
        assert_eq!(t, vec![0.5; 48]);
    }
}
