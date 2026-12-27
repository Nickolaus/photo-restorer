//! Affine warping (`cv2.warpAffine`) with bilinear or Lanczos-4 interpolation.

use crate::buffer::{Image, reflect101};
use rayon::prelude::*;

/// 2x3 affine matrix `[[a, b, tx], [c, d, ty]]` mapping source to destination coordinates.
pub type Affine = [[f64; 3]; 2];

/// `None` when `m` is singular or not finite.
pub fn invert_affine(m: &Affine) -> Option<Affine> {
    let [[a, b, tx], [c, d, ty]] = *m;
    let det = a * d - b * c;
    if det.abs() < 1e-12 {
        return None;
    }
    let (ia, ib, ic, id) = (d / det, -b / det, -c / det, a / det);
    let inv = [
        [ia, ib, -(ia * tx + ib * ty)],
        [ic, id, -(ic * tx + id * ty)],
    ];
    inv.iter().flatten().all(|v| v.is_finite()).then_some(inv)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    Linear,
    Lanczos4,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Border {
    /// `BORDER_REFLECT_101`
    Reflect101,
    /// `BORDER_CONSTANT` with value 0
    Zero,
}

fn lanczos4(t: f64) -> [f64; 8] {
    // OpenCV interpolateLanczos4: taps at t - (-3..=4), normalized
    let mut c = [0f64; 8];
    if t.abs() < 1e-9 {
        c[3] = 1.0;
        return c;
    }
    let mut sum = 0.0;
    for (i, v) in c.iter_mut().enumerate() {
        let x = t + 3.0 - i as f64;
        let px = std::f64::consts::PI * x;
        *v = if x.abs() < 1e-9 {
            1.0
        } else {
            4.0 * (px).sin() * (px / 4.0).sin() / (px * px)
        };
        sum += *v;
    }
    for v in &mut c {
        *v /= sum;
    }
    c
}

#[inline]
fn sample<const C: usize>(
    src: &Image<f32, C>,
    xi: isize,
    yi: isize,
    border: Border,
) -> Option<[f32; C]> {
    let (w, h) = src.dims();
    if xi >= 0 && yi >= 0 && (xi as usize) < w && (yi as usize) < h {
        return Some(src.px(xi as usize, yi as usize));
    }
    match border {
        Border::Zero => None,
        Border::Reflect101 => Some(src.px(reflect101(xi, w), reflect101(yi, h))),
    }
}

/// Warp `src` by `m` into an image of `out_w x out_h`. Only the destination rectangle `roi`
/// (`x0, y0, x1, y1`, exclusive, clipped to the output) is computed; the rest stays 0.
/// Panics when `m` cannot be inverted; check with [`invert_affine`] first.
pub fn warp_affine<const C: usize>(
    src: &Image<f32, C>,
    m: &Affine,
    out_w: usize,
    out_h: usize,
    interp: Interp,
    border: Border,
    roi: Option<(usize, usize, usize, usize)>,
) -> Image<f32, C> {
    let inv = invert_affine(m).expect("singular affine transform");
    let (x0, y0, x1, y1) = roi.unwrap_or((0, 0, out_w, out_h));
    let x1 = x1.min(out_w);
    let mut out = Image::<f32, C>::new(out_w, out_h);
    if src.len_px() == 0 {
        return out;
    }
    out.par_rows_mut().for_each(|(y, row)| {
        if y < y0 || y >= y1 {
            return;
        }
        for x in x0..x1 {
            let sx = inv[0][0] * x as f64 + inv[0][1] * y as f64 + inv[0][2];
            let sy = inv[1][0] * x as f64 + inv[1][1] * y as f64 + inv[1][2];
            let (fx, fy) = (sx.floor(), sy.floor());
            let (tx, ty) = (sx - fx, sy - fy);
            let (ix, iy) = (fx as isize, fy as isize);
            let mut acc = [0f64; C];
            match interp {
                Interp::Linear => {
                    let wx = [1.0 - tx, tx];
                    let wy = [1.0 - ty, ty];
                    for (dy, &wyv) in wy.iter().enumerate() {
                        for (dx, &wxv) in wx.iter().enumerate() {
                            if let Some(p) = sample(src, ix + dx as isize, iy + dy as isize, border)
                            {
                                for c in 0..C {
                                    acc[c] += p[c] as f64 * wxv * wyv;
                                }
                            }
                        }
                    }
                }
                Interp::Lanczos4 => {
                    let wx = lanczos4(tx);
                    let wy = lanczos4(ty);
                    for (dy, &wyv) in wy.iter().enumerate() {
                        for (dx, &wxv) in wx.iter().enumerate() {
                            if let Some(p) =
                                sample(src, ix + dx as isize - 3, iy + dy as isize - 3, border)
                            {
                                for c in 0..C {
                                    acc[c] += p[c] as f64 * wxv * wyv;
                                }
                            }
                        }
                    }
                }
            }
            for c in 0..C {
                row[x * C + c] = acc[c] as f32;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::Gray32;

    #[test]
    fn identity_and_translation() {
        let img = Gray32::from_fn(8, 6, |x, y| [(x + 10 * y) as f32]);
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert_eq!(
            warp_affine(&img, &id, 8, 6, Interp::Linear, Border::Reflect101, None),
            img
        );
        let sh = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]; // dst(x) = src(x - 1)
        let o = warp_affine(&img, &sh, 8, 6, Interp::Lanczos4, Border::Zero, None);
        assert!((o.get(3, 2) - img.get(2, 2)).abs() < 1e-4);
        let inv = invert_affine(&[[2.0, 0.0, 3.0], [0.0, 2.0, -1.0]]).unwrap();
        assert!((inv[0][0] - 0.5).abs() < 1e-12 && (inv[0][2] + 1.5).abs() < 1e-12);
    }

    #[test]
    fn matches_opencv() {
        // cv2.warpAffine (5.1.0) at (x, y) = (0, 0), (5, 4), (6, 5), (11, 9)
        let shift = [[1.0, 0.0, 0.25], [0.0, 1.0, -0.5]];
        let rotate = [[0.75, -0.5, 3.0], [0.5, 0.75, -1.0]];
        let (lin, lan) = (Interp::Linear, Interp::Lanczos4);
        let (refl, zero) = (Border::Reflect101, Border::Zero);
        let cases = [
            (shift, lin, refl, [0.38281, 0.55469, 0.34375, 0.45312]),
            (shift, lin, zero, [0.30469, 0.55469, 0.34375, 0.16406]),
            (shift, lan, refl, [0.29484, 0.6407, 0.23793, 0.41721]),
            (shift, lan, zero, [0.38933, 0.6407, 0.23793, 0.16075]),
            (rotate, lin, refl, [0.25, 0.32692, 0.69046, 0.5]),
            (rotate, lin, zero, [0.0, 0.32692, 0.69046, 0.0]),
        ];
        let img = Gray32::from_fn(12, 10, |x, y| [((x * 7 + y * 13) % 17) as f32 / 16.0]);
        for (m, interp, border, want) in cases {
            let o = warp_affine(&img, &m, 12, 10, interp, border, None);
            let got = [o.get(0, 0), o.get(5, 4), o.get(6, 5), o.get(11, 9)];
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() < 2e-5,
                    "{interp:?} {border:?}: {got:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn non_finite_transforms_are_rejected() {
        for v in [f64::NAN, f64::INFINITY] {
            assert_eq!(invert_affine(&[[1.0, 0.0, v], [0.0, 1.0, 0.0]]), None);
            assert_eq!(invert_affine(&[[v, 0.0, 0.0], [0.0, 1.0, 0.0]]), None);
        }
    }

    #[test]
    fn empty_source_gives_zeros() {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for border in [Border::Reflect101, Border::Zero] {
            let o = warp_affine(&Gray32::new(0, 1), &id, 2, 1, Interp::Linear, border, None);
            assert_eq!(o.as_slice(), [0.0, 0.0]);
        }
    }

    #[test]
    fn roi_is_clipped_to_the_output() {
        let img = Gray32::filled(4, 4, [1.0]);
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let roi = Some((2, 3, 9, 9));
        let o = warp_affine(&img, &id, 4, 4, Interp::Linear, Border::Zero, roi);
        assert_eq!(o.as_slice().iter().sum::<f32>(), 2.0);
    }
}
