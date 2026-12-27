//! Contrast-limited adaptive histogram equalization for 16-bit images, following OpenCV's
//! `createCLAHE(clipLimit, tileGridSize).apply(u16)` (65536-bin histograms, bilinear LUT blend).

use crate::buffer::{Image, reflect101};
use rayon::prelude::*;

pub fn clahe_u16(src: &Image<u16, 1>, clip_limit: f64, tiles: usize) -> Image<u16, 1> {
    const BINS: usize = 65536;
    let (w, h) = src.dims();
    let tiles = tiles.max(1);
    // Pad (reflect101) each axis to a multiple of the grid. OpenCV (checked: 4.12, 5.1) pads both
    // axes as soon as one needs it, adding a whole grid step to the other, so results differ then.
    let pw = w.div_ceil(tiles) * tiles;
    let ph = h.div_ceil(tiles) * tiles;
    let (tw, th) = (pw / tiles, ph / tiles);
    let at = |x: usize, y: usize| src.get(reflect101(x as isize, w), reflect101(y as isize, h));
    let area = tw * th;
    let clip = if clip_limit > 0.0 {
        ((clip_limit * area as f64 / BINS as f64) as usize).max(1)
    } else {
        usize::MAX
    };
    let lut_scale = (BINS - 1) as f64 / area as f64;
    let luts: Vec<Vec<u16>> = (0..tiles * tiles)
        .into_par_iter()
        .map(|t| {
            let (tx, ty) = (t % tiles, t / tiles);
            let mut hist = vec![0usize; BINS];
            for y in ty * th..(ty + 1) * th {
                for x in tx * tw..(tx + 1) * tw {
                    hist[at(x, y) as usize] += 1;
                }
            }
            if clip != usize::MAX {
                let mut clipped = 0;
                for v in hist.iter_mut() {
                    if *v > clip {
                        clipped += *v - clip;
                        *v = clip;
                    }
                }
                let batch = clipped / BINS;
                let mut residual = clipped - batch * BINS;
                for v in hist.iter_mut() {
                    *v += batch;
                }
                if let Some(step) = BINS.checked_div(residual) {
                    let step = step.max(1);
                    let mut i = 0;
                    while i < BINS && residual > 0 {
                        hist[i] += 1;
                        residual -= 1;
                        i += step;
                    }
                }
            }
            let mut sum = 0usize;
            hist.iter()
                .map(|&v| {
                    sum += v;
                    ((sum as f64 * lut_scale).round_ties_even()).min(65535.0) as u16
                })
                .collect()
        })
        .collect();
    let (inv_tw, inv_th) = (1.0 / tw as f64, 1.0 / th as f64);
    let mut out = Image::<u16, 1>::new(w, h);
    out.par_rows_mut().for_each(|(y, row)| {
        let tyf = y as f64 * inv_th - 0.5;
        let ty1 = tyf.floor() as isize;
        let ya = tyf - ty1 as f64;
        let (ty1c, ty2c) = (ty1.max(0) as usize, ((ty1 + 1) as usize).min(tiles - 1));
        for x in 0..w {
            let txf = x as f64 * inv_tw - 0.5;
            let tx1 = txf.floor() as isize;
            let xa = txf - tx1 as f64;
            let (tx1c, tx2c) = (
                tx1.max(0) as usize,
                ((tx1 + 1).max(0) as usize).min(tiles - 1),
            );
            let v = src.get(x, y) as usize;
            let l = |tx: usize, ty: usize| luts[ty * tiles + tx][v] as f64;
            let r = (l(tx1c, ty1c) * (1.0 - xa) + l(tx2c, ty1c) * xa) * (1.0 - ya)
                + (l(tx1c, ty2c) * (1.0 - xa) + l(tx2c, ty2c) * xa) * ya;
            row[x] = r.round_ties_even().clamp(0.0, 65535.0) as u16;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_low_contrast() {
        let img = Image::<u16, 1>::from_fn(64, 64, |x, y| [(30000 + (x + y) * 20) as u16]);
        let o = clahe_u16(&img, 2.0, 2);
        let range = |im: &Image<u16, 1>| {
            let (mn, mx) = im
                .as_slice()
                .iter()
                .fold((u16::MAX, 0), |(a, b), &v| (a.min(v), b.max(v)));
            mx - mn
        };
        assert!(range(&o) > range(&img));
    }
}
