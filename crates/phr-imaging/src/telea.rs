//! Telea (2004) fast-marching inpainting for float RGB images.
//!
//! The distance field, the marching order and the weights (direction x distance x level-set)
//! follow OpenCV's `cv::inpaint(INPAINT_TELEA)`. The value of a filled pixel follows the paper,
//! `I(p) = sum w (I(q) + grad I(q) . (p - q)) / sum w`. OpenCV's own implementation is only
//! correct for 8-bit images: on float images it adds a constant +0.5 and a normalized gradient
//! term (a flat 0.3 area is "filled" with 1.11).

use crate::buffer::{Mask, Rgb32};
use crate::morph::{Element, dilate};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;
const CHANGE: u8 = 3;

#[derive(Clone, Copy, PartialEq)]
struct Key(f32, u32);
impl Eq for Key {}
impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
    }
}

struct Grid {
    cols: usize, // padded width
    rows: usize,
}

impl Grid {
    #[inline]
    fn at(&self, i: usize, j: usize) -> usize {
        i * self.cols + j
    }
}

fn solve(g: &Grid, f: &[u8], t: &[f32], i1: usize, j1: usize, i2: usize, j2: usize) -> f32 {
    let (a, b) = (g.at(i1, j1), g.at(i2, j2));
    let (a11, a22) = (t[a] as f64, t[b] as f64);
    let m12 = a11.min(a22);
    let sol = if f[a] != INSIDE {
        if f[b] != INSIDE {
            if (a11 - a22).abs() >= 1.0 {
                1.0 + m12
            } else {
                (a11 + a22 + (2.0 - (a11 - a22) * (a11 - a22)).sqrt()) * 0.5
            }
        } else {
            1.0 + a11
        }
    } else if f[b] != INSIDE {
        1.0 + a22
    } else {
        1.0 + m12
    };
    sol as f32
}

fn min4_solve(g: &Grid, f: &[u8], t: &[f32], i: usize, j: usize) -> f32 {
    solve(g, f, t, i - 1, j, i, j - 1)
        .min(solve(g, f, t, i + 1, j, i, j - 1))
        .min(solve(g, f, t, i - 1, j, i, j + 1))
        .min(solve(g, f, t, i + 1, j, i, j + 1))
}

fn neighbours(ii: usize, jj: usize) -> [(usize, usize); 4] {
    [(ii - 1, jj), (ii, jj - 1), (ii + 1, jj), (ii, jj + 1)]
}

/// Fill the set pixels of `mask` in `img` (in place). `radius`: neighbourhood (OpenCV `inpaintRadius`).
/// A mask that covers the whole image leaves it unchanged: there is nothing to fill from.
pub fn inpaint_telea(img: &mut Rgb32, mask: &Mask, radius: usize) {
    let (w, h) = img.dims();
    assert_eq!(mask.dims(), (w, h));
    if !mask.any() {
        return;
    }
    let g = Grid {
        cols: w + 2,
        rows: h + 2,
    };
    let n = g.cols * g.rows;
    let range = radius.clamp(1, w + h) as isize; // w + h already reaches every pixel

    // padded masks (border = 0)
    let mut maskp = Mask::new(g.cols, g.rows);
    for y in 0..h {
        for x in 0..w {
            if mask.get(x, y) {
                maskp.set(x + 1, y + 1, true);
            }
        }
    }
    let dil1 = dilate(&maskp, &Element::cross3());
    let band = dil1.and_not(&maskp);
    let mut f = vec![KNOWN; n];
    let mut t = vec![1.0e6f32; n];
    let mut heap = BinaryHeap::new();
    let border = |i: usize, j: usize| i == 0 || j == 0 || i == g.rows - 1 || j == g.cols - 1;
    for i in 0..g.rows {
        for j in 0..g.cols {
            let k = g.at(i, j);
            if band.get(j, i) && !border(i, j) {
                f[k] = BAND;
                t[k] = 0.0;
                heap.push(Reverse(Key(0.0, k as u32)));
            }
            if maskp.get(j, i) {
                f[k] = INSIDE;
            }
        }
    }

    // distances outside the mask (negative), used by the level-set weight
    {
        let dil_r = dilate(&maskp, &Element::rect(range as usize, range as usize));
        let mut fo = vec![KNOWN; n];
        for i in 1..g.rows - 1 {
            for j in 1..g.cols - 1 {
                if dil_r.get(j, i) && !maskp.get(j, i) && !band.get(j, i) {
                    fo[g.at(i, j)] = INSIDE;
                }
            }
        }
        let mut out_heap = heap.clone();
        while let Some(Reverse(Key(_, idx))) = out_heap.pop() {
            let (ii, jj) = (idx as usize / g.cols, idx as usize % g.cols);
            fo[idx as usize] = CHANGE;
            for (i, j) in neighbours(ii, jj) {
                if i == 0 || j == 0 || i >= g.rows - 1 || j >= g.cols - 1 {
                    continue;
                }
                let k = g.at(i, j);
                if fo[k] == INSIDE {
                    let d = min4_solve(&g, &fo, &t, i, j);
                    t[k] = d;
                    fo[k] = BAND;
                    out_heap.push(Reverse(Key(d, k as u32)));
                }
            }
        }
        for k in 0..n {
            if fo[k] == CHANGE {
                t[k] = -t[k];
            }
        }
    }

    // march into the mask
    let px = |img: &Rgb32, i: usize, j: usize| img.px(j - 1, i - 1); // padded -> image coordinates
    while let Some(Reverse(Key(_, idx))) = heap.pop() {
        let (ii, jj) = (idx as usize / g.cols, idx as usize % g.cols);
        f[idx as usize] = KNOWN;
        for (i, j) in neighbours(ii, jj) {
            if i == 0 || j == 0 || i >= g.rows - 1 || j >= g.cols - 1 {
                continue;
            }
            let k = g.at(i, j);
            if f[k] != INSIDE {
                continue;
            }
            let dist = min4_solve(&g, &f, &t, i, j);
            t[k] = dist;
            let tt = |a: usize, b: usize| t[g.at(a, b)];
            let ins = |a: usize, b: usize| f[g.at(a, b)] == INSIDE;
            let grad_tx = match (ins(i, j + 1), ins(i, j - 1)) {
                (false, false) => (tt(i, j + 1) - tt(i, j - 1)) * 0.5,
                (false, true) => tt(i, j + 1) - tt(i, j),
                (true, false) => tt(i, j) - tt(i, j - 1),
                (true, true) => 0.0,
            };
            let grad_ty = match (ins(i + 1, j), ins(i - 1, j)) {
                (false, false) => (tt(i + 1, j) - tt(i - 1, j)) * 0.5,
                (false, true) => tt(i + 1, j) - tt(i, j),
                (true, false) => tt(i, j) - tt(i - 1, j),
                (true, true) => 0.0,
            };
            let mut acc = [0f64; 3];
            let mut s = 1.0e-20f64;
            let reach = range as usize;
            for kk in i.saturating_sub(reach).max(1)..=(i + reach).min(h) {
                for ll in j.saturating_sub(reach).max(1)..=(j + reach).min(w) {
                    let (dy, dx) = (i as isize - kk as isize, j as isize - ll as isize);
                    if ins(kk, ll) || dx * dx + dy * dy > range * range {
                        continue;
                    }
                    let (rx, ry) = (dx as f32, dy as f32);
                    let len2 = rx * rx + ry * ry;
                    let dst = 1.0 / (len2 * len2.sqrt());
                    let lev = 1.0 / (1.0 + (tt(kk, ll) - t[k]).abs());
                    let mut dir = rx * grad_tx + ry * grad_ty;
                    if dir.abs() <= 0.01 {
                        dir = 0.000001;
                    }
                    let wgt = (dst * lev * dir).abs() as f64;
                    let q = px(img, kk, ll);
                    // image gradient at q from known, in-image neighbours (central where possible)
                    let usable = |a: usize, b: usize| {
                        a > 0 && b > 0 && a < g.rows - 1 && b < g.cols - 1 && !ins(a, b)
                    };
                    let diff = |(a0, b0): (usize, usize), (a1, b1): (usize, usize)| -> [f32; 3] {
                        match (usable(a0, b0), usable(a1, b1)) {
                            (true, true) => {
                                let (p0, p1) = (px(img, a0, b0), px(img, a1, b1));
                                [0, 1, 2].map(|c| (p0[c] - p1[c]) * 0.5)
                            }
                            (true, false) => {
                                let p0 = px(img, a0, b0);
                                [0, 1, 2].map(|c| p0[c] - q[c])
                            }
                            (false, true) => {
                                let p1 = px(img, a1, b1);
                                [0, 1, 2].map(|c| q[c] - p1[c])
                            }
                            (false, false) => [0.0; 3],
                        }
                    };
                    let gx = diff((kk, ll + 1), (kk, ll - 1));
                    let gy = diff((kk + 1, ll), (kk - 1, ll));
                    for c in 0..3 {
                        acc[c] += wgt * (q[c] + gx[c] * rx + gy[c] * ry) as f64;
                    }
                    s += wgt;
                }
            }
            let v = [0, 1, 2].map(|c| ((acc[c] / s) as f32).clamp(0.0, 1.0));
            img.set_px(j - 1, i - 1, v);
            f[k] = BAND;
            heap.push(Reverse(Key(dist, k as u32)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_area_stays_flat() {
        let mut img = Rgb32::filled(20, 20, [0.3, 0.5, 0.7]);
        let mut m = Mask::new(20, 20);
        for y in 8..12 {
            for x in 8..12 {
                m.set(x, y, true);
                img.set_px(x, y, [0.0, 0.0, 0.0]);
            }
        }
        inpaint_telea(&mut img, &m, 3);
        let p = img.px(10, 10);
        assert!(
            (p[0] - 0.3).abs() < 1e-4 && (p[1] - 0.5).abs() < 1e-4 && (p[2] - 0.7).abs() < 1e-4,
            "{p:?}"
        );
    }

    #[test]
    fn ramp_is_continued() {
        let mut img = Rgb32::from_fn(20, 20, |x, _| {
            let v = x as f32 / 19.0;
            [v, v, v]
        });
        let orig = img.clone();
        let mut m = Mask::new(20, 20);
        for y in 8..12 {
            for x in 8..12 {
                m.set(x, y, true);
                img.set_px(x, y, [1.0, 0.0, 0.0]);
            }
        }
        inpaint_telea(&mut img, &m, 3);
        for x in 8..12 {
            let d = (img.px(x, 10)[0] - orig.px(x, 10)[0]).abs();
            assert!(
                d < 0.03,
                "x={x}: {} vs {}",
                img.px(x, 10)[0],
                orig.px(x, 10)[0]
            );
        }
    }

    #[test]
    fn huge_radius_is_bounded_by_the_image() {
        let mut m = Mask::new(12, 8);
        m.set(0, 0, true);
        m.set(6, 4, true);
        let fill = |radius| {
            let mut img = Rgb32::from_fn(12, 8, |x, y| [x as f32 / 11.0, y as f32 / 7.0, 0.5]);
            inpaint_telea(&mut img, &m, radius);
            img
        };
        assert_eq!(fill(30_000).as_slice(), fill(20).as_slice());
    }

    #[test]
    fn full_mask_changes_nothing() {
        let mut img = Rgb32::from_fn(4, 3, |x, y| [x as f32 / 3.0, y as f32 / 2.0, 0.5]);
        let orig = img.clone();
        inpaint_telea(&mut img, &Mask::from_fn(4, 3, |_, _| [true]), 3);
        assert_eq!(img.as_slice(), orig.as_slice());
    }

    #[test]
    fn mask_at_image_border() {
        let mut img = Rgb32::filled(10, 10, [0.4, 0.4, 0.4]);
        let mut m = Mask::new(10, 10);
        m.set(0, 0, true);
        m.set(9, 9, true);
        img.set_px(0, 0, [1.0, 1.0, 1.0]);
        inpaint_telea(&mut img, &m, 3);
        assert!((img.px(0, 0)[0] - 0.4).abs() < 1e-4);
    }
}
