//! Dust / hair / scratch detection (classical, CPU).
//!
//! On a slide scan, dust is a small, high-contrast blob or thin line that a median filter of
//! slightly larger size removes completely. Per scale:
//!  1. compare luminance with its median-filtered background (residual),
//!  2. threshold relative to the robust noise level (seeds) and grow with hysteresis,
//!  3. keep candidates that are narrow enough (shape),
//!  4. are isolated: much stronger than the residual in their surroundings (texture_ratio) and
//!     without other strong structures nearby (max_neighbour_frac; lettering, foliage),
//!  5. sit on a flat background, not on an edge/outline/lettering (edge_ratio),
//!  6. (dark defects) keep the background's hue, as opaque dust does (max_chroma_shift). On a bright
//!     background they must not turn reddish either (max_red_shift): twigs, blossoms and skin do,
//!     dust stays neutral. On a dark one the scanner's black level tints dust as well.
//!  7. have sharp edges: dust lies on the film in the scanner's focal plane, while grain clumps,
//!     twigs and foliage of a soft photo have wider transitions. Scanners differ a lot in
//!     sharpness, so the limit is relative: the sharpest candidates of the same image (10th
//!     percentile of their edge widths) are the reference, and candidates wider than
//!     reference x max_edge_width_ratio are rejected. An image with too few candidates for a
//!     reference (a dark scene, where dust hardly shows) gets a fixed limit instead
//!     (edge_width_fallback_px). In a picture full of soft detail and with little dust the
//!     reference is picture itself; where the sharpness of the scanner is known, a second fixed
//!     limit (max_edge_width_px) applies to every image.
//!  8. are not the edge of the slide frame: a strip along the image border,
//!  9. on a burnt-out background, contrast much more (min_contrast_white): clipping hides most of
//!     the grain there, so the few grains left look isolated.
//! 10. are thin where they are long (max_line_width_px): fibres and scratches are, while seams,
//!     creases, printed lines and gaps between objects are wider.
//!
//! Candidates that only fail 8, 9, 10 or the red shift still count for the sharpness reference: sharp
//! grain must not loosen the limit for soft content by leaving.
//!
//! Two scales (max_spot_px/3 and max_spot_px) are combined, so small specks are judged in a
//! small neighbourhood and large dust still gets removed by a large enough median.
//! Conservative by design: damaging real detail is worse than leaving a speck.

use crate::config::{DustParams, Polarity};
use crate::metrics::{StepReport, round};
use crate::units::{Px, RefPx, Scale};
use phr_imaging::buffer::{Gray8, Gray32, Image, Mask, Rgb32, py_round, to_u8};
use phr_imaging::ccl::{connected_components, count_components};
use phr_imaging::color::luminance;
use phr_imaging::median::median_blur;
use phr_imaging::morph::{Element, dilate};
use phr_imaging::stats::{median, percentiles};
use rayon::prelude::*;
use serde::Serialize;

pub const VERSION: &str = "13";

/// Thresholds for one detection pass (normal or the strict one used inside faces).
#[derive(Clone, Debug)]
struct Criteria {
    polarity: Polarity,
    k_sigma_dark: f64,
    k_sigma_bright: f64,
    min_contrast: f64,
    min_contrast_white: f64,
    texture_ratio: f64,
    max_neighbour_frac: f64,
    max_chroma_shift: f64,
    max_red_shift: f64,
    edge_ratio: f64,
    /// measure the edge width of candidates (some sharpness limit is on)
    edge_widths: bool,
    /// widest core of a long candidate (0 = off), and the length from which it is long
    max_line_width: Px,
    line_length: Px,
    line_cell: Px,
}

impl Criteria {
    fn from(p: &DustParams, scale: Scale) -> Self {
        Self {
            polarity: p.polarity,
            k_sigma_dark: p.k_sigma_dark,
            k_sigma_bright: p.k_sigma_bright,
            min_contrast: p.min_contrast,
            min_contrast_white: p.min_contrast_white,
            texture_ratio: p.texture_ratio,
            max_neighbour_frac: p.max_neighbour_frac,
            max_chroma_shift: p.max_chroma_shift,
            max_red_shift: p.max_red_shift,
            edge_ratio: p.edge_ratio,
            edge_widths: p.max_edge_width_ratio > 0.0 || p.max_edge_width_px.0 > 0.0,
            max_line_width: p.max_line_width_px.at(scale),
            line_length: LINE_LENGTH.at(scale),
            line_cell: LINE_CELL.at(scale),
        }
    }
    /// Inside protected regions (faces): 2x isolation, 0.5x edge tolerance, 1.5x thresholds.
    fn strict(&self) -> Self {
        Self {
            texture_ratio: self.texture_ratio * 2.0,
            edge_ratio: self.edge_ratio * 0.5,
            k_sigma_dark: self.k_sigma_dark * 1.5,
            k_sigma_bright: self.k_sigma_bright * 1.5,
            min_contrast: self.min_contrast * 1.5,
            min_contrast_white: self.min_contrast_white * 1.5,
            ..self.clone()
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct DustStats {
    pub candidates_dark: usize,
    pub candidates_bright: usize,
    pub rejected_shape: usize,
    pub rejected_context: usize,
    /// candidates rejected because their edges are too soft (max_edge_width_ratio)
    pub rejected_soft: usize,
    /// strips along the image border: the edge of the slide frame
    pub rejected_frame: usize,
}

/// A kept candidate of one scale, for the image-wide sharpness filter.
struct Candidate {
    /// pixel indices (y * w + x); empty when it only counts for the reference
    pixels: Vec<u32>,
    /// edge transition width in pixels
    width: f64,
}

/// Minimum number of candidates for a reliable sharpness reference.
const MIN_SHARPNESS_SAMPLES: usize = 20;
/// A frame strip touches the image border (within this many pixels) ...
const FRAME_TOUCH_PX: usize = 2;
/// ... and is at least this many times longer along it than across.
const FRAME_STRIP_RATIO: usize = 4;
/// Length from which a candidate is a line (max_line_width_px). Shorter ones may be round specks.
const LINE_LENGTH: RefPx = RefPx(50.0);
/// The core width of a line is measured once per cell of this size.
const LINE_CELL: RefPx = RefPx(10.5);
/// Mean luminance around a candidate from which the background counts as bright (max_red_shift) ...
const BRIGHT_BACKGROUND: f64 = 0.5;
/// ... and as burnt out (min_contrast_white).
const WHITE_BACKGROUND: f64 = 0.95;

#[derive(Clone, Debug, Serialize)]
pub struct DustMetrics {
    pub spots: usize,
    #[serde(flatten)]
    pub stats: DustStats,
    pub coverage_pct: f64,
    pub noise_sigma: Vec<f64>,
    pub protected_px_spared: usize,
    pub median_kernels: Vec<usize>,
    /// sharpness filter: widest accepted edge transition (None = off)
    pub edge_width_limit_px: Option<f64>,
    /// too few candidates for the image's own reference: edge_width_fallback_px took its place
    pub edge_width_fallback: bool,
    /// Number of faces in the protect mask; set by the caller, `detect` only sees the mask.
    pub faces_protected: usize,
}

fn odd(n: f64) -> usize {
    let n = py_round(n) as usize;
    if n.is_multiple_of(2) { n + 1 } else { n }
}

/// Inputs shared by all scales.
struct Planes<'a> {
    rgb: &'a Rgb32,
    yf: &'a Gray32,
    y8: &'a Gray8,
    /// where these planes lie in the whole image (a crop for the strict face pass) and the
    /// whole image's size: the slide frame is judged against the image border
    origin: (usize, usize),
    full: (usize, usize),
}

/// Edge transition width (pixels) of a candidate: its contrast divided by the steep part of the
/// luminance gradient around it (90th percentile of the Sobel magnitude over the candidate and
/// its rim, robust against single grain pixels). A sharp speck gives ~1-2 px, a defocused blob
/// many.
fn edge_width(yf: &Gray32, x0: usize, y0: usize, own: &Mask, contrast: f64) -> f64 {
    let (w, h) = yf.dims();
    let (ww, wh) = own.dims();
    let y = yf.as_slice();
    let mut grads = Vec::new();
    for oy in 0..wh {
        for ox in 0..ww {
            let (gx, gy) = (x0 + ox, y0 + oy);
            if !own.get(ox, oy) || gx == 0 || gy == 0 || gx + 1 >= w || gy + 1 >= h {
                continue;
            }
            let p = |dx: isize, dy: isize| {
                y[(gy as isize + dy) as usize * w + (gx as isize + dx) as usize] as f64
            };
            let sx = (p(1, -1) + 2.0 * p(1, 0) + p(1, 1)) - (p(-1, -1) + 2.0 * p(-1, 0) + p(-1, 1));
            let sy = (p(-1, 1) + 2.0 * p(0, 1) + p(1, 1)) - (p(-1, -1) + 2.0 * p(0, -1) + p(1, -1));
            grads.push((sx.hypot(sy) / 8.0) as f32);
        }
    }
    if grads.is_empty() {
        return 0.0;
    }
    let g = percentiles(&grads, &[90.0])[0];
    if g <= 1e-9 {
        f64::INFINITY
    } else {
        contrast / g
    }
}

/// Core width (pixels) of a long candidate: the 80th percentile, along its length, of the widest
/// place in each cell of `cell` pixels. The core is where the smoothed contrast `d` (width `w`) is
/// more than half its peak.
fn line_width(d: &[f32], w: usize, x0: usize, y0: usize, own: &Mask, cell: Px) -> f64 {
    let cell = py_round(cell.0).max(4) as usize;
    let (ww, wh) = own.dims();
    let h = d.len() / w;
    // 5 x 5 mean: single grains must not cut the core into pieces
    let mut smooth = vec![0f32; ww * wh];
    let mut inside = Vec::new();
    for y in 0..wh {
        for x in 0..ww {
            if !own.get(x, y) {
                continue;
            }
            let (gx, gy) = (x0 + x, y0 + y);
            let (xs, ys) = (
                gx.saturating_sub(2)..(gx + 3).min(w),
                gy.saturating_sub(2)..(gy + 3).min(h),
            );
            let n = (xs.len() * ys.len()) as f32;
            let v = ys.map(|j| d[j * w + xs.start..j * w + xs.end].iter().sum::<f32>());
            smooth[y * ww + x] = v.sum::<f32>() / n;
            inside.push(smooth[y * ww + x]);
        }
    }
    let half = 0.5 * percentiles(&inside, &[97.0])[0] as f32;
    if half <= 0.0 {
        // a hairline with a bright halo (scanner sharpening): the mean hides it, so it is thin
        return 0.0;
    }
    // chamfer distance (3-4) to the nearest pixel outside the core
    let far = i32::MAX / 2;
    let mut dist: Vec<i32> = smooth
        .iter()
        .map(|&v| if v > half { far } else { 0 })
        .collect();
    let at = |dist: &[i32], x: isize, y: isize| {
        let outside = x < 0 || y < 0 || x >= ww as isize || y >= wh as isize;
        if outside {
            0
        } else {
            dist[y as usize * ww + x as usize]
        }
    };
    let mut relax = |k: usize, sign: isize| {
        let (x, y) = ((k % ww) as isize, (k / ww) as isize);
        let near = [(-1, 0, 3), (0, -1, 3), (-1, -1, 4), (1, -1, 4)]
            .map(|(dx, dy, c)| at(&dist, x + sign * dx, y + sign * dy) + c);
        dist[k] = near.into_iter().fold(dist[k], i32::min);
    };
    (0..ww * wh).for_each(|k| relax(k, 1));
    (0..ww * wh).rev().for_each(|k| relax(k, -1));
    let mut widths = Vec::new();
    for cy in (0..wh).step_by(cell) {
        for cx in (0..ww).step_by(cell) {
            let widest = (cy..(cy + cell).min(wh))
                .flat_map(|y| (cx..(cx + cell).min(ww)).map(move |x| y * ww + x))
                .map(|k| dist[k])
                .max()
                .unwrap_or(0);
            if widest > 0 {
                widths.push(2.0 * widest as f32 / 3.0 - 1.0);
            }
        }
    }
    percentiles(&widths, &[80.0])[0]
}

/// Remove candidates with edges wider than `limit` from `mask`; returns how many.
fn drop_soft(mask: &mut Mask, cands: &[Candidate], limit: f64) -> usize {
    let mut n = 0;
    let m = mask.as_mut_slice();
    for c in cands
        .iter()
        .filter(|c| c.width > limit && !c.pixels.is_empty())
    {
        for &k in &c.pixels {
            m[k as usize] = false;
        }
        n += 1;
    }
    n
}

fn detect_scale(
    pl: &Planes,
    max_spot: Px,
    max_len: Px,
    min_area: usize,
    cr: &Criteria,
    st: &mut DustStats,
) -> (Mask, Vec<Candidate>, f64, usize) {
    let (w, h) = pl.yf.dims();
    let ksize = odd(2.0 * max_spot.0 + 1.0).min(255);
    if w == 0 || h == 0 {
        return (Mask::new(w, h), Vec::new(), 0.0, ksize);
    }
    let bg8 = median_blur(pl.y8, ksize);
    let bg: Gray32 = bg8.map(|p| [p[0] as f32 / 255.0]);
    let diff: Gray32 = Gray32::from_vec(
        w,
        h,
        pl.yf
            .as_slice()
            .par_iter()
            .zip(bg.as_slice())
            .map(|(a, b)| a - b)
            .collect(),
    )
    .expect("size");
    // robust noise level on a subsample (every h//800-th row, w//800-th column)
    let (sy, sx) = ((h / 800).max(1), (w / 800).max(1));
    let mut sample: Vec<f32> = (0..h)
        .step_by(sy)
        .flat_map(|y| (0..w).step_by(sx).map(move |x| (x, y)))
        .map(|(x, y)| diff.get(x, y))
        .collect();
    let med = median(&mut sample) as f32;
    let mut dev: Vec<f32> = sample.iter().map(|v| (v - med).abs()).collect();
    let sigma = 1.4826 * median(&mut dev) + 1e-6;
    let mut found = Mask::new(w, h);
    let mut cands = Vec::new();
    let ring = py_round(max_spot.0.max(4.0)).max(4) as usize;
    let grow = Element::rect(4, 4);
    let pols: &[Polarity] = match cr.polarity {
        Polarity::Both => &[Polarity::Dark, Polarity::Bright],
        Polarity::Dark => &[Polarity::Dark],
        Polarity::Bright => &[Polarity::Bright],
    };
    for &pol in pols {
        let sign = if pol == Polarity::Dark { -1.0f32 } else { 1.0 };
        let k_sigma = if pol == Polarity::Dark {
            cr.k_sigma_dark
        } else {
            cr.k_sigma_bright
        };
        let thr = cr.min_contrast.max(k_sigma * sigma) as f32;
        let d: Vec<f32> = diff.as_slice().par_iter().map(|v| sign * v).collect();
        let seeds = Mask::from_vec(w, h, d.par_iter().map(|&v| v > thr).collect()).expect("size");
        if !seeds.any() {
            continue;
        }
        let weak =
            Mask::from_vec(w, h, d.par_iter().map(|&v| v > 0.5 * thr).collect()).expect("size");
        let cc = connected_components(&weak);
        let n = cc.stats.len();
        let labels = cc.labels.as_slice();
        let mut has_seed = vec![false; n];
        let mut peak = vec![0f32; n];
        for (i, &s) in seeds.as_slice().iter().enumerate() {
            if s {
                let l = labels[i] as usize;
                has_seed[l] = true;
                peak[l] = peak[l].max(d[i]);
            }
        }
        has_seed[0] = false;
        let idx: Vec<usize> = (1..n).filter(|&i| has_seed[i]).collect();
        if idx.is_empty() {
            continue;
        }
        let shape_ok = |i: usize| {
            let s = cc.stats[i];
            let (area, bw, bh) = (s.area as f32, s.width as f32, s.height as f32);
            let width_est = bw.min(bh).min(area / (bw * bw + bh * bh).sqrt().max(1.0));
            area >= min_area as f32
                && width_est as f64 <= max_spot.0
                && bw.max(bh) as f64 <= max_len.0
        };
        // the edge of the slide frame: touches the image border and runs along it. It lies in the
        // focal plane like dust, so it still counts for the sharpness reference, but is not masked.
        let ((ox, oy), (fw, fh)) = (pl.origin, pl.full);
        let frame_strip = |i: usize| {
            let s = cc.stats[i];
            let (left, top) = (ox + s.left, oy + s.top);
            let (right, bottom) = (ox + s.right(), oy + s.bottom());
            let along_x = (top <= FRAME_TOUCH_PX || bottom + FRAME_TOUCH_PX >= fh)
                && s.width >= FRAME_STRIP_RATIO * s.height;
            let along_y = (left <= FRAME_TOUCH_PX || right + FRAME_TOUCH_PX >= fw)
                && s.height >= FRAME_STRIP_RATIO * s.width;
            along_x || along_y
        };
        let rejected_shape = idx.iter().filter(|&&i| !shape_ok(i)).count();
        let mut rejected_frame = 0;
        let decisions: Vec<(usize, bool, bool, f64)> = idx
            .par_iter()
            .filter(|&&i| shape_ok(i))
            .map(|&i| {
                let s = cc.stats[i];
                let (x0, y0) = (s.left.saturating_sub(ring), s.top.saturating_sub(ring));
                let (x1, y1) = ((s.right() + ring).min(w), (s.bottom() + ring).min(h));
                let (ww, wh) = (x1 - x0, y1 - y0);
                let own0 =
                    Mask::from_fn(ww, wh, |x, y| [labels[(y0 + y) * w + x0 + x] as usize == i]);
                let own = dilate(&own0, &grow);
                let mut res_s = Vec::new();
                let mut bgw = Vec::new();
                let mut s_rgb = [0f64; 3];
                for y in 0..wh {
                    for x in 0..ww {
                        if own.get(x, y) {
                            continue;
                        }
                        let k = (y0 + y) * w + x0 + x;
                        res_s.push(diff.as_slice()[k].abs());
                        bgw.push(bg.as_slice()[k]);
                        let p = pl.rgb.px(x0 + x, y0 + y);
                        for c in 0..3 {
                            s_rgb[c] += p[c] as f64;
                        }
                    }
                }
                if res_s.len() < 16 {
                    return (i, false, false, f64::NAN);
                }
                let quiet = res_s.iter().map(|&v| v as f64).sum::<f64>() / res_s.len() as f64;
                let pk = peak[i] as f64;
                let neighbours = res_s.iter().filter(|&&v| v as f64 > 0.5 * pk).count() as f64
                    / res_s.len() as f64;
                let p = percentiles(&bgw, &[5.0, 95.0]);
                let bg_range = p[1] - p[0];
                let s_rgb = s_rgb.map(|v| v / res_s.len() as f64);
                let around = 0.2126 * s_rgb[0] + 0.7152 * s_rgb[1] + 0.0722 * s_rgb[2];
                let mut ok = pk > cr.texture_ratio * quiet.max(sigma as f64)
                    && bg_range < cr.edge_ratio * pk
                    && neighbours < cr.max_neighbour_frac;
                // rejected by one of the next rules: still counts for the sharpness reference
                let mut only_reference = around > WHITE_BACKGROUND && pk < cr.min_contrast_white;
                if ok && pol == Polarity::Dark {
                    // opaque dust darkens towards black: the hue (chromaticity) of the background
                    // is kept; coloured details (lettering, eyes, flowers) change it. Near-black
                    // cores have no hue.
                    let mut c_rgb = [0f64; 3];
                    let mut nc = 0usize;
                    for y in s.top..s.bottom() {
                        for x in s.left..s.right() {
                            let k = y * w + x;
                            if labels[k] as usize == i && seeds.as_slice()[k] {
                                let p = pl.rgb.px(x, y);
                                for c in 0..3 {
                                    c_rgb[c] += p[c] as f64;
                                }
                                nc += 1;
                            }
                        }
                    }
                    let c_rgb = c_rgb.map(|v| v / nc.max(1) as f64);
                    let csum: f64 = c_rgb.iter().sum();
                    if csum > 3.0 * 0.08 {
                        let ssum = s_rgb.iter().sum::<f64>().max(1e-6);
                        let shift = (0..3)
                            .map(|c| (c_rgb[c] / csum - s_rgb[c] / ssum).abs())
                            .fold(0.0, f64::max);
                        let red = (c_rgb[0] * s_rgb[1]) / (c_rgb[1] * s_rgb[0]).max(1e-6) - 1.0;
                        ok = shift < cr.max_chroma_shift || cr.max_chroma_shift >= 1.0;
                        only_reference |= red >= cr.max_red_shift && around > BRIGHT_BACKGROUND;
                    }
                }
                if ok
                    && cr.max_line_width.0 > 0.0
                    && s.width.max(s.height) as f64 >= cr.line_length.0
                {
                    only_reference |=
                        line_width(&d, w, x0, y0, &own0, cr.line_cell) > cr.max_line_width.0;
                }
                let width = if ok && cr.edge_widths {
                    edge_width(pl.yf, x0, y0, &own, pk)
                } else {
                    f64::NAN
                };
                (i, ok, only_reference, width)
            })
            .collect();
        let mut keep = vec![false; n];
        let mut rejected_context = 0;
        let mut widths = vec![f64::NAN; n];
        for (i, ok, only_reference, width) in decisions {
            let frame = ok && frame_strip(i);
            if frame || ok && only_reference {
                if frame {
                    rejected_frame += 1;
                } else {
                    rejected_context += 1;
                }
                if width.is_finite() {
                    cands.push(Candidate {
                        pixels: Vec::new(),
                        width,
                    });
                }
            } else if ok {
                keep[i] = true;
                widths[i] = width;
            } else {
                rejected_context += 1;
            }
        }
        if cr.edge_widths {
            let mut px: Vec<Vec<u32>> = vec![Vec::new(); n];
            for (k, &l) in labels.iter().enumerate() {
                if keep[l as usize] {
                    px[l as usize].push(k as u32);
                }
            }
            for (l, pixels) in px.into_iter().enumerate() {
                if keep[l] && !widths[l].is_nan() {
                    cands.push(Candidate {
                        pixels,
                        width: widths[l],
                    });
                }
            }
        }
        found
            .as_mut_slice()
            .par_iter_mut()
            .zip(labels.par_iter())
            .for_each(|(f, &l)| *f |= keep[l as usize]);
        st.rejected_shape += rejected_shape;
        st.rejected_frame += rejected_frame;
        st.rejected_context += rejected_context;
        let kept = keep.iter().filter(|&&k| k).count();
        match pol {
            Polarity::Dark => st.candidates_dark += kept,
            _ => st.candidates_bright += kept,
        }
    }
    (found, cands, sigma as f64, ksize)
}

/// Detect defects. `protect`: optional mask of sensitive regions (faces); inside them only
/// defects that pass much stricter criteria are kept. It must have the size of `img`.
pub fn detect(
    img: &Rgb32,
    p: &DustParams,
    protect: Option<&Mask>,
) -> (Mask, DustMetrics, Vec<String>) {
    let (w, h) = img.dims();
    let scale = Scale::for_image(w, h, p.reference_long_edge);
    let max_spot = p.max_spot_px.at(scale).max(3.0);
    let max_len = p.max_length_px.at(scale).max(10.0);
    let min_area = (py_round(p.min_area_px.area_at(scale).0).max(2)) as usize;

    let yf = luminance(img);
    let y8: Gray8 = yf.map(|v| [to_u8(v[0])]);
    let pl = Planes {
        rgb: img,
        yf: &yf,
        y8: &y8,
        origin: (0, 0),
        full: (w, h),
    };
    let cr = Criteria::from(p, scale);
    let mut st = DustStats::default();
    let mut full = Mask::new(w, h);
    let mut sigmas = Vec::new();
    let mut kernels = Vec::new();
    let mut spot_sizes = vec![(max_spot.0 / 3.0).max(3.0), max_spot.0];
    spot_sizes.dedup();
    spot_sizes.sort_by(f64::total_cmp);
    spot_sizes.dedup();
    let mut per_scale = Vec::new();
    for &spot in &spot_sizes {
        let (m, c, sigma, k) = detect_scale(&pl, Px(spot), max_len, min_area, &cr, &mut st);
        per_scale.push((m, c));
        sigmas.push(round(sigma, 5));
        kernels.push(k);
    }
    let all: Vec<f32> = per_scale
        .iter()
        .flat_map(|(_, c)| c.iter().map(|c| c.width as f32))
        .filter(|w| w.is_finite())
        .collect();
    let relative = p.max_edge_width_ratio > 0.0;
    let fallback = relative && all.len() < MIN_SHARPNESS_SAMPLES;
    let fixed = |v: RefPx| (v.0 > 0.0).then(|| v.at(scale).0);
    let own = if fallback {
        fixed(p.edge_width_fallback_px)
    } else {
        relative.then(|| percentiles(&all, &[10.0])[0] * p.max_edge_width_ratio)
    };
    let width_limit = own
        .into_iter()
        .chain(fixed(p.max_edge_width_px))
        .reduce(f64::min);
    for (mut m, c) in per_scale {
        if let Some(limit) = width_limit {
            st.rejected_soft += drop_soft(&mut m, &c, limit);
        }
        full.or_assign(&m);
    }

    let grown = |m: &Mask| {
        if p.dilate_px.0 > 0.0 && m.any() {
            let r = (py_round(p.dilate_px.0 * scale.0.max(0.5))).max(1) as usize;
            dilate(m, &Element::ellipse(r))
        } else {
            m.clone()
        }
    };
    let mut protected_px = 0;
    if let Some(prot) = protect
        && let Some((x0, y0, x1, y1)) = prot.bbox()
    {
        let strict = cr.strict();
        let (bw, bh) = (x1 - x0, y1 - y0);
        let sub_rgb = img.crop(x0, y0, bw, bh);
        let sub_y = yf.crop(x0, y0, bw, bh);
        let sub_y8 = y8.crop(x0, y0, bw, bh);
        let spl = Planes {
            rgb: &sub_rgb,
            yf: &sub_y,
            y8: &sub_y8,
            origin: (x0, y0),
            full: (w, h),
        };
        let mut scratch = DustStats::default();
        let mut strict_mask = Mask::new(w, h);
        for &spot in &spot_sizes {
            let (mut m, c, _, _) =
                detect_scale(&spl, Px(spot), max_len, min_area, &strict, &mut scratch);
            if let Some(limit) = width_limit {
                drop_soft(&mut m, &c, limit);
            }
            for y in 0..bh {
                for x in 0..bw {
                    if m.get(x, y) {
                        strict_mask.set(x0 + x, y0 + y, true);
                    }
                }
            }
        }
        // in faces only what both passes accept: the strict one sees a crop, where a part of an
        // oversized structure can look like dust
        let normal = full;
        let inside = strict_mask.and(&normal).and(prot);
        let mut merged = normal.and_not(prot);
        merged.or_assign(&inside);
        // dust beside a face must not grow into it
        let inside = grown(&inside);
        full = grown(&merged).zip_with(&prot.and_not(&inside), |m, spared| m && !spared);
        protected_px = normal.and(prot).and_not(&full).count();
    } else {
        full = grown(&full);
    }

    let spots = count_components(&full);
    let coverage = full.mean();
    let metrics = DustMetrics {
        spots,
        stats: st,
        coverage_pct: round(100.0 * coverage, 4),
        noise_sigma: sigmas,
        protected_px_spared: protected_px,
        median_kernels: kernels,
        edge_width_limit_px: width_limit.map(|v| round(v, 2)),
        edge_width_fallback: fallback && own.is_some(),
        faces_protected: 0,
    };
    let mut warnings = Vec::new();
    if spots > p.max_spots {
        warnings.push(format!(
            "{spots} dust spots (> {}): usually film grain of an overexposed slide; check the review sheet; consider raising min_contrast_white",
            p.max_spots
        ));
    }
    if coverage > p.max_coverage {
        warnings.push(format!(
            "dust mask covers {:.2}% of the image (> {:.1}%): check the review sheet; consider raising texture_ratio or k_sigma_*",
            100.0 * coverage,
            100.0 * p.max_coverage
        ));
    }
    (full, metrics, warnings)
}

/// Mask of expanded face boxes (protection for dust detection).
pub fn face_protect_mask(w: usize, h: usize, faces: &[crate::ports::Face], expand: f32) -> Mask {
    let mut m = Mask::new(w, h);
    for f in faces {
        let (cx, cy) = (f.x + f.w / 2.0, f.y + f.h / 2.0);
        let (hw, hh) = (f.w * expand / 2.0, f.h * expand / 2.0);
        let y0 = ((cy - hh) as isize).max(0) as usize;
        let y1 = ((cy + hh).ceil() as isize).clamp(0, h as isize) as usize;
        let x0 = ((cx - hw) as isize).max(0) as usize;
        let x1 = ((cx + hw).ceil() as isize).clamp(0, w as isize) as usize;
        for y in y0..y1 {
            for x in x0..x1 {
                m.set(x, y, true);
            }
        }
    }
    m
}

pub fn report(metrics: &DustMetrics, warnings: Vec<String>) -> StepReport {
    StepReport::new(metrics).with_warnings(warnings)
}

/// For tests and tools: an 8-bit luma image as the detector sees it.
pub fn luma8(img: &Rgb32) -> Image<u8, 1> {
    luminance(img).map(|v| [to_u8(v[0])])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partly_covered_pixel_is_protected_on_every_side_of_a_face() {
        let face = crate::ports::Face {
            x: 10.3,
            y: 20.3,
            w: 9.4,
            h: 19.4,
            landmarks: [[0.0; 2]; 5],
            score: 1.0,
        };
        // the box covers x 10.3..19.7 and y 20.3..39.7
        let m = face_protect_mask(60, 60, &[face], 1.0);
        assert_eq!(m.bbox(), Some((10, 20, 20, 40)));
    }
}
