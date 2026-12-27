//! Non-local means denoising (Buades et al. 2005) with OpenCV's `fastNlMeansDenoising` weighting:
//! `w = exp(-max(d2, 0) / (h^2 * channels))`, `d2` = mean squared difference per pixel over the
//! template window, weights below 0.001 dropped. Template 7x7, search window 21x21 by default.
//! Implemented per search offset with box-filtered squared differences (parallel over stripes).

use crate::buffer::{Image, reflect101};
use rayon::prelude::*;

const WEIGHT_THRESHOLD: f32 = 0.001;

/// `h`: filter strength; 0 or less returns the image unchanged. `template` and `search` must be odd.
pub fn nlmeans<const C: usize>(
    src: &Image<u8, C>,
    h: f32,
    template: usize,
    search: usize,
) -> Image<u8, C> {
    assert!(
        template % 2 == 1 && search % 2 == 1,
        "nlmeans windows must be odd"
    );
    let (w, hgt) = src.dims();
    let (rt, rs) = ((template / 2) as isize, (search / 2) as isize);
    let inv = 1.0 / (h * h * C as f32);
    if h <= 0.0 || !inv.is_finite() {
        return src.clone(); // no strength, or too small for the weights, which divide by h * h
    }
    let norm = 1.0 / (template * template) as f32;
    let pad = rt + rs;
    const STRIPE: usize = 16;
    let mut out = Image::<u8, C>::new(w, hgt);
    let at = |x: isize, y: isize| -> [u8; C] { src.px(reflect101(x, w), reflect101(y, hgt)) };
    out.as_mut_slice()
        .par_chunks_mut((w * C * STRIPE).max(1))
        .enumerate()
        .for_each(|(si, orows)| {
            let y0 = (si * STRIPE) as isize;
            let rows = orows.len() / (w * C).max(1);
            // padded local copy: rows y0-pad .. y0+rows+pad, cols -pad .. w+pad
            let pw = w + 2 * pad as usize;
            let ph = rows + 2 * pad as usize;
            let mut local = vec![[0f32; C]; pw * ph];
            for yy in 0..ph {
                for xx in 0..pw {
                    local[yy * pw + xx] =
                        at(xx as isize - pad, y0 + yy as isize - pad).map(|v| v as f32);
                }
            }
            let mut num = vec![[0f32; C]; w * rows];
            let mut den = vec![0f32; w * rows];
            // squared differences on the region needed for the box filter: rows + 2rt, w + 2rt
            let dw = w + 2 * rt as usize;
            let dh = rows + 2 * rt as usize;
            let mut d = vec![0f32; dw * dh];
            let mut colsum = vec![0f32; dw];
            for oy in -rs..=rs {
                for ox in -rs..=rs {
                    for yy in 0..dh {
                        let ly = yy as isize + rs; // local row of the template centre region
                        for xx in 0..dw {
                            let lx = xx as isize + rs;
                            let p = local[ly as usize * pw + lx as usize];
                            let q = local[(ly + oy) as usize * pw + (lx + ox) as usize];
                            let mut s = 0.0;
                            for c in 0..C {
                                let e = p[c] - q[c];
                                s += e * e;
                            }
                            d[yy * dw + xx] = s;
                        }
                    }
                    // box filter (template) via running column sums
                    colsum.iter_mut().for_each(|v| *v = 0.0);
                    for yy in 0..(2 * rt as usize + 1) {
                        for xx in 0..dw {
                            colsum[xx] += d[yy * dw + xx];
                        }
                    }
                    for y in 0..rows {
                        if y > 0 {
                            for xx in 0..dw {
                                colsum[xx] +=
                                    d[(y + 2 * rt as usize) * dw + xx] - d[(y - 1) * dw + xx];
                            }
                        }
                        // f64: an f32 sum rounds above 2^24 and carries the error along the row
                        let mut s: f64 = colsum[..2 * rt as usize + 1]
                            .iter()
                            .map(|&v| v as f64)
                            .sum();
                        for x in 0..w {
                            if x > 0 {
                                s += colsum[x + 2 * rt as usize] as f64 - colsum[x - 1] as f64;
                            }
                            let dist = (s as f32 * norm).max(0.0);
                            let mut wgt = (-dist * inv).exp();
                            if wgt < WEIGHT_THRESHOLD {
                                wgt = 0.0;
                            }
                            if wgt > 0.0 {
                                let qq = local[((y as isize + pad + oy) as usize) * pw
                                    + (x as isize + pad + ox) as usize];
                                let n = &mut num[y * w + x];
                                for c in 0..C {
                                    n[c] += wgt * qq[c];
                                }
                                den[y * w + x] += wgt;
                            }
                        }
                    }
                }
            }
            for y in 0..rows {
                for x in 0..w {
                    let dsum = den[y * w + x].max(1e-12);
                    for c in 0..C {
                        orows[(y * w + x) * C + c] =
                            (num[y * w + x][c] / dsum + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::Gray8;

    #[test]
    fn zero_strength_changes_nothing() {
        let img = Gray8::from_fn(12, 9, |x, y| [(x * 20 + y) as u8]);
        assert_eq!(nlmeans(&img, 0.0, 7, 21).as_slice(), img.as_slice());
    }

    #[test]
    fn tiny_strength_changes_nothing() {
        let img = Gray8::from_fn(12, 9, |x, y| [(x * 20 + y) as u8]);
        assert_eq!(nlmeans(&img, 1e-20, 7, 21).as_slice(), img.as_slice());
    }

    #[test]
    fn distant_pixels_do_not_matter() {
        let with_left = |left: fn(usize) -> u8| {
            let img = Gray8::from_fn(120, 40, |x, y| match (x, y) {
                (100, 8) => [121],
                (x, _) if x < 50 => [left(x)],
                _ => [120],
            });
            nlmeans(&img, 0.01, 21, 3).get(100, 8)
        };
        assert_eq!(with_left(|x| (x % 2 * 255) as u8), with_left(|_| 120));
    }

    #[test]
    #[should_panic(expected = "odd")]
    fn even_windows_are_rejected() {
        nlmeans(&Gray8::new(8, 8), 10.0, 6, 21);
    }

    #[test]
    fn removes_noise_keeps_edge() {
        let mut s = 7u64;
        let img = Gray8::from_vec(
            40,
            30,
            (0..1200)
                .map(|i| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let base = if i % 40 < 20 { 60.0 } else { 190.0 };
                    (base + (s % 21) as f32 - 10.0) as u8
                })
                .collect(),
        )
        .unwrap();
        let d = nlmeans(&img, 10.0, 7, 21);
        let var = |im: &Gray8, x0: usize| {
            let v: Vec<f32> = (5..25)
                .flat_map(|y| (x0..x0 + 10).map(move |x| (y, x)))
                .map(|(y, x)| im.get(x, y) as f32)
                .collect();
            let m = v.iter().sum::<f32>() / v.len() as f32;
            v.iter().map(|a| (a - m).powi(2)).sum::<f32>() / v.len() as f32
        };
        assert!(var(&d, 4) < 0.3 * var(&img, 4));
        assert!(d.get(10, 15) < 90 && d.get(30, 15) > 160);
    }
}
