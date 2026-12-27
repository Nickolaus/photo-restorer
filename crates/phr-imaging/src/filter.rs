//! Linear filters with OpenCV's default border (`BORDER_REFLECT_101`).

use crate::buffer::{Gray32, Image, reflect101};
use rayon::prelude::*;

/// `cv2.Laplacian(src, CV_32F, ksize=3)`: kernel `[[2,0,2],[0,-8,0],[2,0,2]]`.
pub fn laplacian3(src: &Gray32) -> Gray32 {
    let (w, h) = src.dims();
    let mut out = Gray32::new(w, h);
    out.par_rows_mut().for_each(|(y, row)| {
        let up = src.row(reflect101(y as isize - 1, h));
        let mid = src.row(y);
        let dn = src.row(reflect101(y as isize + 1, h));
        for x in 0..w {
            let xl = reflect101(x as isize - 1, w);
            let xr = reflect101(x as isize + 1, w);
            row[x] = 2.0 * (up[xl] + up[xr] + dn[xl] + dn[xr]) - 8.0 * mid[x];
        }
    });
    out
}

/// OpenCV's sigma for `GaussianBlur(ksize, 0)`.
pub fn gaussian_sigma_for(ksize: usize) -> f64 {
    0.3 * ((ksize as f64 - 1.0) * 0.5 - 1.0) + 0.8
}

/// Normalized 1-D Gaussian kernel of odd size `k`.
pub fn gaussian_kernel(k: usize, sigma: f64) -> Vec<f32> {
    let sigma = if sigma > 0.0 {
        sigma
    } else {
        gaussian_sigma_for(k)
    };
    let c = (k / 2) as f64;
    let raw: Vec<f64> = (0..k)
        .map(|i| (-((i as f64 - c).powi(2)) / (2.0 * sigma * sigma)).exp())
        .collect();
    let s: f64 = raw.iter().sum();
    raw.iter().map(|v| (v / s) as f32).collect()
}

/// Separable convolution of every channel with `kx` (horizontal) and `ky` (vertical).
pub fn separable<const C: usize>(src: &Image<f32, C>, kx: &[f32], ky: &[f32]) -> Image<f32, C> {
    let (w, h) = src.dims();
    let (rx, ry) = ((kx.len() / 2) as isize, (ky.len() / 2) as isize);
    let mut tmp = Image::<f32, C>::new(w, h);
    tmp.par_rows_mut().for_each(|(y, row)| {
        let s = src.row(y);
        for x in 0..w {
            let mut acc = [0f32; C];
            for (k, &wt) in kx.iter().enumerate() {
                let xx = reflect101(x as isize + k as isize - rx, w);
                for c in 0..C {
                    acc[c] += s[xx * C + c] * wt;
                }
            }
            row[x * C..x * C + C].copy_from_slice(&acc);
        }
    });
    let mut out = Image::<f32, C>::new(w, h);
    out.par_rows_mut().for_each(|(y, row)| {
        for (k, &wt) in ky.iter().enumerate() {
            let s = tmp.row(reflect101(y as isize + k as isize - ry, h));
            for (o, &v) in row.iter_mut().zip(s) {
                *o += v * wt;
            }
        }
    });
    out
}

/// `cv2.GaussianBlur(src, (k, k), sigma)` (sigma 0: derived from k like OpenCV).
pub fn gaussian_blur<const C: usize>(src: &Image<f32, C>, k: usize, sigma: f64) -> Image<f32, C> {
    let kern = gaussian_kernel(k, sigma);
    separable(src, &kern, &kern)
}

/// `cv2.blur(src, (k, k))` (normalized box filter).
pub fn box_blur(src: &Gray32, k: usize) -> Gray32 {
    let kern = vec![1.0 / k as f32; k];
    separable(src, &kern, &kern)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn laplacian_of_ramp_is_zero_and_of_peak_negative() {
        let ramp = Gray32::from_fn(6, 5, |x, _| [x as f32]);
        let l = laplacian3(&ramp);
        assert!(l.get(2, 2).abs() < 1e-6);
        let mut peak = Gray32::new(5, 5);
        peak.set(2, 2, 1.0);
        assert_eq!(laplacian3(&peak).get(2, 2), -8.0);
        assert_eq!(laplacian3(&peak).get(1, 1), 2.0);
    }

    #[test]
    fn gaussian_kernel_sums_to_one() {
        let k = gaussian_kernel(7, 0.0);
        assert!((k.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(k[3] > k[2] && k[2] > k[1]);
    }
}
