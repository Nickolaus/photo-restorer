//! Resampling. Down-scaling uses exact pixel-area weights (`cv2.INTER_AREA`); up-scaling uses
//! bilinear interpolation with OpenCV's pixel-centre convention.

use crate::buffer::{Image, py_round};
use rayon::prelude::*;

/// Per output index: `(first source index, weights)`.
fn area_weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f0 = d as f64 * scale;
            let f1 = (f0 + scale).min(src as f64);
            let s0 = f0.floor() as usize;
            let s1 = (f1.ceil() as usize).min(src);
            let w: Vec<f32> = (s0..s1)
                .map(|s| {
                    let a = (s as f64).max(f0);
                    let b = ((s + 1) as f64).min(f1);
                    ((b - a).max(0.0) / scale) as f32
                })
                .collect();
            (s0, w)
        })
        .collect()
}

fn linear_weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5).max(0.0);
            let i0 = (f.floor() as usize).min(src - 1);
            let t = (f - i0 as f64) as f32;
            if i0 + 1 < src {
                (i0, vec![1.0 - t, t])
            } else {
                (i0, vec![1.0])
            }
        })
        .collect()
}

fn weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    if dst <= src {
        area_weights(src, dst)
    } else {
        linear_weights(src, dst)
    }
}

/// Resize to `nw x nh` (area for shrinking, bilinear for enlarging; per axis).
pub fn resize<const C: usize>(img: &Image<f32, C>, nw: usize, nh: usize) -> Image<f32, C> {
    let (w, h) = img.dims();
    assert!(nw > 0 && nh > 0 && w > 0 && h > 0);
    if (nw, nh) == (w, h) {
        return img.clone();
    }
    let wx = weights(w, nw);
    let wy = weights(h, nh);
    // horizontal pass: h rows of nw
    let mut tmp = Image::<f32, C>::new(nw, h);
    tmp.par_rows_mut().for_each(|(y, row)| {
        let s = img.row(y);
        for (x, (s0, ws)) in wx.iter().enumerate() {
            let mut acc = [0f32; C];
            for (k, &wt) in ws.iter().enumerate() {
                let i = (s0 + k) * C;
                for c in 0..C {
                    acc[c] += s[i + c] * wt;
                }
            }
            row[x * C..x * C + C].copy_from_slice(&acc);
        }
    });
    let mut out = Image::<f32, C>::new(nw, nh);
    out.par_rows_mut().for_each(|(y, row)| {
        let (s0, ws) = &wy[y];
        for (k, &wt) in ws.iter().enumerate() {
            let src = tmp.row(s0 + k);
            for (o, &v) in row.iter_mut().zip(src) {
                *o += v * wt;
            }
        }
    });
    out
}

/// Python `resize_max`: shrink so the long edge is at most `max_edge` (never enlarges).
/// Target size `max(1, round(w * s))` with Python's ties-to-even rounding.
pub fn resize_max<const C: usize>(img: &Image<f32, C>, max_edge: usize) -> Image<f32, C> {
    let (w, h) = img.dims();
    let s = max_edge as f64 / w.max(h) as f64;
    if s >= 1.0 {
        return img.clone();
    }
    let nw = py_round(w as f64 * s).max(1) as usize;
    let nh = py_round(h as f64 * s).max(1) as usize;
    resize(img, nw, nh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::Gray32;

    #[test]
    fn area_integer_factor_is_block_mean() {
        let img = Gray32::from_fn(4, 2, |x, y| [(x + 4 * y) as f32]);
        let r = resize(&img, 2, 1);
        assert_eq!(
            r.as_slice(),
            &[(0.0 + 1.0 + 4.0 + 5.0) / 4.0, (2.0 + 3.0 + 6.0 + 7.0) / 4.0]
        );
    }

    #[test]
    fn area_fractional_preserves_mean() {
        let img = Gray32::from_fn(10, 7, |x, y| [(x * 3 + y) as f32 / 40.0]);
        let r = resize(&img, 3, 2);
        let m0: f32 = img.as_slice().iter().sum::<f32>() / 70.0;
        let m1: f32 = r.as_slice().iter().sum::<f32>() / 6.0;
        assert!((m0 - m1).abs() < 1e-5);
    }
}
