//! Grain / noise reduction with separate luma and chroma strength.
//!
//! scunet : SCUNet real-image model (through the [`Denoiser`] port), tiled with feathered overlaps.
//! drunet : DRUNet for noise of sigma 15 (of 255), run in the same way.
//! nlmeans: classical non-local means on Lab (CPU), applied as a delta on the float image so
//!          16-bit sources keep their precision.
//! The denoised result is blended with the input in Lab: strength_luma keeps a natural amount of
//! film grain, strength_chroma removes color noise.
//!
//! Adaptive (default): grain is measured first (in the flattest parts of the image) and both
//! strengths are scaled by how grainy the image is: 0 below noise_floor, full from noise_full,
//! linear in between. A clean image is not denoised at all (and the model is not run). Luma grain
//! drives both strengths: on film, color noise comes with the grain, and chroma measurements are
//! unreliable on JPEG scans; the chroma value is recorded for information only.

use crate::config::{DenoiseMethod, DenoiseParams};
use crate::metrics::round;
use crate::ports::{Denoiser, PortResult};
use phr_imaging::buffer::{Gray32, Image, Rgb32, reflect101, to_u8};
use phr_imaging::color::{Lab, lab_to_rgb, rgb_to_lab, rgb_to_ycrcb};
use phr_imaging::filter::laplacian3;
use phr_imaging::nlmeans::nlmeans;
use phr_imaging::resize::resize;
use phr_imaging::stats::percentile;
use rayon::prelude::*;
use serde::Serialize;
use std::sync::mpsc::sync_channel;

pub const VERSION: &str = "3";
const BLOCK: usize = 32;

/// Side of the measured blocks; smaller for images narrower than one block.
fn block_size(w: usize, h: usize) -> usize {
    BLOCK.min(w).min(h)
}

/// Noise sigma of one channel: robust (mean absolute deviation) Laplacian sigma per block, low
/// percentile over blocks. Texture and edges inflate most blocks; the flattest show the grain.
/// The values are about 3.65 (`sqrt(80 / 6)`) times the sigma of white noise; `noise_floor` and
/// `noise_full` are on the same scale.
fn flat_sigma(ch: &Gray32, valid: Option<&[bool]>) -> f64 {
    let lap = laplacian3(ch);
    let (w, h) = lap.dims();
    let size = block_size(w, h);
    let (hb, wb) = (h / size, w / size);
    let mut ids: Vec<usize> = (0..hb * wb).collect();
    if let Some(v) = valid
        && v.contains(&true)
    {
        ids.retain(|&i| v[i]);
    }
    if ids.len() > 4000 {
        let step = ids.len() / 4000;
        ids = ids.into_iter().step_by(step).collect();
    }
    let mut s: Vec<f32> = ids
        .par_iter()
        .map(|&b| {
            let (by, bx) = (b / wb, b % wb);
            let mut sum = 0f64;
            for y in by * size..(by + 1) * size {
                for x in bx * size..(bx + 1) * size {
                    sum += lap.get(x, y) as f64;
                }
            }
            let mean = sum / (size * size) as f64;
            let mut dev = 0f64;
            for y in by * size..(by + 1) * size {
                for x in bx * size..(bx + 1) * size {
                    dev += (lap.get(x, y) as f64 - mean).abs();
                }
            }
            (1.2533 * dev / (size * size) as f64) as f32
        })
        .collect();
    percentile(&mut s, 10.0) / 6f64.sqrt()
}

/// Blocks that are neither near black nor near white.
fn block_means(y: &Gray32) -> Vec<bool> {
    let (w, h) = y.dims();
    let size = block_size(w, h);
    let (hb, wb) = (h / size, w / size);
    (0..hb * wb)
        .into_par_iter()
        .map(|b| {
            let (by, bx) = (b / wb, b % wb);
            let mut s = 0f64;
            for yy in by * size..(by + 1) * size {
                for xx in bx * size..(bx + 1) * size {
                    s += y.get(xx, yy) as f64;
                }
            }
            let m = s / (size * size) as f64;
            m > 0.04 && m < 0.96
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct NoiseLevels {
    pub luma: f64,
    pub chroma: f64,
}

/// Measured grain (see `flat_sigma` for the scale) for luma and chroma (mean of Cr, Cb). Clipped blocks (near black or
/// white) are ignored: they carry no grain and would make every image look clean.
pub fn noise_levels(img: &Rgb32) -> NoiseLevels {
    if img.len_px() == 0 {
        return NoiseLevels {
            luma: 0.0,
            chroma: 0.0,
        };
    }
    let ycc = rgb_to_ycrcb(img);
    let y = ycc.channel(0);
    let valid = block_means(&y);
    // color noise is blotchy (and JPEG subsamples chroma): measure it at half resolution
    let (w2, h2) = ((img.width() / 2).max(1), (img.height() / 2).max(1));
    let c2: Image<f32, 2> = resize(&ycc.map(|p| [p[1], p[2]]), w2, h2);
    let y2 = resize(&y, w2, h2);
    let valid2 = block_means(&y2);
    let cr = c2.map(|p| [p[0]]);
    let cb = c2.map(|p| [p[1]]);
    NoiseLevels {
        luma: round(flat_sigma(&y, Some(&valid)), 5),
        chroma: round(
            (flat_sigma(&cr, Some(&valid2)) + flat_sigma(&cb, Some(&valid2))) / 2.0,
            5,
        ),
    }
}

fn ramp(x: f64, lo: f64, hi: f64) -> f64 {
    if x >= hi {
        return 1.0;
    }
    ((x - lo) / (hi - lo).max(1e-9)).clamp(0.0, 1.0)
}

/// Effective (luma, chroma) strengths for the measured grain.
pub fn effective_strengths(levels: NoiseLevels, p: &DenoiseParams) -> (f64, f64) {
    let (sl, sc) = (p.strength_luma, p.strength_chroma);
    if !p.adaptive {
        return (sl, sc);
    }
    let r = ramp(levels.luma, p.noise_floor, p.noise_full);
    (sl * r, sc * r)
}

/// Feathering weights along one tile axis (linear ramps in the overlaps, none at image borders).
fn window(n: usize, overlap: usize, at_start: bool, at_end: bool) -> Vec<f32> {
    let mut w = vec![1f32; n];
    if overlap > 0 && n > 2 * overlap {
        // np.linspace(0, 1, overlap + 2)[1:-1]
        let r: Vec<f32> = (1..=overlap)
            .map(|i| i as f32 / (overlap + 1) as f32)
            .collect();
        if !at_start {
            w[..overlap].copy_from_slice(&r);
        }
        if !at_end {
            for (k, v) in r.iter().rev().enumerate() {
                w[n - overlap + k] = *v;
            }
        }
    }
    w
}

/// Tile origins along an axis of length `n`; `overlap` must be less than half a tile.
fn tile_starts(n: usize, tile: usize, overlap: usize) -> Vec<usize> {
    let step = tile.saturating_sub(overlap).max(1);
    (0..n.saturating_sub(overlap).max(1))
        .step_by(step)
        .collect()
}

/// Position of one tile in the image; at the right and bottom border tiles are shifted inwards.
#[derive(Clone, Copy)]
struct Tile {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

/// Cut a tile out as R, G and B planes, padded to `side` by border reflection.
fn tile_planes(img: &Rgb32, t: Tile, side: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(3 * side * side);
    for c in 0..3 {
        for y in 0..side {
            let sy = if y < t.h {
                y
            } else {
                reflect101(y as isize, t.h)
            };
            let row = &img.row(t.y0 + sy)[t.x0 * 3..(t.x0 + t.w) * 3];
            out.extend(row.iter().skip(c).step_by(3));
            out.extend((t.w..side).map(|x| row[reflect101(x as isize, t.w) * 3 + c]));
        }
    }
    out
}

/// Run a tile denoiser over the whole image with feathered blending of overlapping tiles. One
/// thread cuts the next tile and one blends the previous result, so the model never waits for
/// them. Tiles are blended in a fixed order: the float sums do not depend on timing.
pub fn denoise_tiled(
    img: &Rgb32,
    tile: usize,
    overlap: usize,
    model: &mut dyn Denoiser,
) -> PortResult<Rgb32> {
    let (w, h) = img.dims();
    if img.len_px() == 0 {
        return Ok(img.clone());
    }
    let side = model.tile_size();
    let tile = tile.min(side);
    // the model's tile can be smaller than the one the overlap was chosen for
    let overlap = overlap.min(tile.saturating_sub(1) / 2);
    let mut tiles = Vec::new();
    for &y0 in &tile_starts(h, tile, overlap) {
        for &x0 in &tile_starts(w, tile, overlap) {
            let (y1, x1) = ((y0 + tile).min(h), (x0 + tile).min(w));
            let (y0, x0) = (y1.saturating_sub(tile), x1.saturating_sub(tile));
            tiles.push(Tile {
                x0,
                y0,
                w: x1 - x0,
                h: y1 - y0,
            });
        }
    }
    let mut acc = Image::<f32, 3>::new(w, h);
    let mut wsum = Gray32::new(w, h);
    let mut blend = |t: Tile, res: &[f32]| {
        let wy = window(t.h, overlap, t.y0 == 0, t.y0 + t.h == h);
        let wx = window(t.w, overlap, t.x0 == 0, t.x0 + t.w == w);
        let (r, gb) = res.split_at(side * side);
        let (g, b) = gb.split_at(side * side);
        for y in 0..t.h {
            let px = y * side..y * side + t.w;
            let (r, g, b) = (&r[px.clone()], &g[px.clone()], &b[px]);
            let arow = &mut acc.row_mut(t.y0 + y)[t.x0 * 3..(t.x0 + t.w) * 3];
            let wrow = &mut wsum.row_mut(t.y0 + y)[t.x0..t.x0 + t.w];
            for x in 0..t.w {
                let wt = wy[y] * wx[x];
                arow[x * 3] += r[x].clamp(0.0, 1.0) * wt;
                arow[x * 3 + 1] += g[x].clamp(0.0, 1.0) * wt;
                arow[x * 3 + 2] += b[x].clamp(0.0, 1.0) * wt;
                wrow[x] += wt;
            }
        }
    };
    std::thread::scope(|sc| {
        let (tx_in, rx_in) = sync_channel(1);
        let (tx_out, rx_out) = sync_channel::<Vec<f32>>(1);
        let tiles = &tiles;
        sc.spawn(move || {
            for &t in tiles {
                if tx_in.send(tile_planes(img, t, side)).is_err() {
                    break; // the model failed
                }
            }
        });
        sc.spawn(move || {
            for (&t, res) in tiles.iter().zip(rx_out) {
                blend(t, &res);
            }
        });
        for planes in rx_in {
            let res = model.denoise_tile(planes)?;
            if res.len() != 3 * side * side {
                return Err("the denoising model returned a tile of the wrong size".into());
            }
            if !res.par_iter().all(|v| v.is_finite()) {
                return Err("the denoising model returned invalid values".into());
            }
            if tx_out.send(res).is_err() {
                break; // the blending thread panicked: the scope reports it
            }
        }
        PortResult::Ok(())
    })?;
    acc.par_rows_mut().for_each(|(y, row)| {
        let wr = wsum.row(y);
        for x in 0..w {
            let d = wr[x].max(1e-6);
            for c in 0..3 {
                row[x * 3 + c] /= d;
            }
        }
    });
    Ok(acc)
}

/// Classical fallback: non-local means on 8-bit Lab, applied as a delta on the float image.
pub fn nlmeans_denoise(img: &Rgb32, h: f64) -> Rgb32 {
    let x8 = img.to_u8();
    let Lab(lab) = rgb_to_lab(&x8.to_f32());
    // 8-bit Lab like OpenCV: L * 255/100, a + 128, b + 128
    let l8 = lab.map(|p| [to_u8(p[0] / 100.0)]);
    let ab8: Image<u8, 2> = lab.map(|p| {
        [
            ((p[1] + 128.0).round()).clamp(0.0, 255.0) as u8,
            ((p[2] + 128.0).round()).clamp(0.0, 255.0) as u8,
        ]
    });
    let l_d = nlmeans(&l8, h as f32, 7, 21);
    let ab_d = nlmeans(&ab8, h as f32, 7, 21);
    let (w, hh) = img.dims();
    let lab_d = Image::<f32, 3>::from_fn(w, hh, |x, y| {
        let ab = ab_d.px(x, y);
        [
            l_d.get(x, y) as f32 / 255.0 * 100.0,
            ab[0] as f32 - 128.0,
            ab[1] as f32 - 128.0,
        ]
    });
    let d8 = lab_to_rgb(&Lab(lab_d)).to_u8();
    let mut out = img.clone();
    out.as_mut_slice()
        .par_iter_mut()
        .zip(d8.as_slice().par_iter().zip(x8.as_slice()))
        .for_each(|(o, (&d, &x))| {
            *o = (*o + (d as f32 - x as f32) / 255.0).clamp(0.0, 1.0);
        });
    out
}

/// Blend in Lab: L moves `s_luma` of the way to the denoised image, a/b `s_chroma` of the way.
pub fn blend_lab(orig: &Rgb32, den: &Rgb32, s_luma: f64, s_chroma: f64) -> Rgb32 {
    let Lab(mut lo) = rgb_to_lab(orig);
    let Lab(ld) = rgb_to_lab(den);
    let (sl, sc) = (s_luma as f32, s_chroma as f32);
    lo.as_mut_slice()
        .par_chunks_exact_mut(3)
        .zip(ld.as_slice().par_chunks_exact(3))
        .for_each(|(o, d)| {
            o[0] += sl * (d[0] - o[0]);
            o[1] += sc * (d[1] - o[1]);
            o[2] += sc * (d[2] - o[2]);
        });
    let mut out = lab_to_rgb(&Lab(lo));
    out.clamp01();
    out
}

#[derive(Clone, Debug, Serialize)]
pub struct DenoiseMetrics {
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noise_before: Option<NoiseLevels>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength_luma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength_chroma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub noise_after: Option<NoiseLevels>,
}

/// Outcome of the denoise step: `None` image = nothing changed.
pub struct DenoiseOutcome {
    pub image: Option<Rgb32>,
    pub metrics: DenoiseMetrics,
    pub warnings: Vec<String>,
}

/// Model output that is not blended with the input yet.
pub struct Unblended {
    den: Rgb32,
    s_luma: f64,
    s_chroma: f64,
}

/// Outcome of [`run_model`]: `None` = nothing to blend, the image stays as it is.
pub struct ModelOutcome {
    pub unblended: Option<Unblended>,
    pub metrics: DenoiseMetrics,
    pub warnings: Vec<String>,
}

impl ModelOutcome {
    /// Second half of the step (CPU only): blend with `img`, the input of [`run_model`].
    pub fn blend(self, img: &Rgb32) -> DenoiseOutcome {
        let mut metrics = self.metrics;
        let image = self.unblended.map(|mut u| {
            u.den.clamp01();
            let out = blend_lab(img, &u.den, u.s_luma, u.s_chroma);
            metrics.noise_after = Some(noise_levels(&out));
            out
        });
        DenoiseOutcome {
            image,
            metrics,
            warnings: self.warnings,
        }
    }
}

pub fn denoise(
    img: &Rgb32,
    p: &DenoiseParams,
    model: Option<&mut dyn Denoiser>,
) -> PortResult<DenoiseOutcome> {
    Ok(run_model(img, p, model)?.blend(img))
}

/// First half of the step: measure the grain and run the model if there is any.
pub fn run_model(
    img: &Rgb32,
    p: &DenoiseParams,
    model: Option<&mut dyn Denoiser>,
) -> PortResult<ModelOutcome> {
    if p.method == DenoiseMethod::None {
        let metrics = DenoiseMetrics {
            method: "none".into(),
            noise_before: None,
            strength_luma: None,
            strength_chroma: None,
            noise_after: None,
        };
        return Ok(ModelOutcome {
            unblended: None,
            metrics,
            warnings: vec![],
        });
    }
    let before = noise_levels(img);
    let (s_luma, s_chroma) = effective_strengths(before, p);
    let mut metrics = DenoiseMetrics {
        method: String::new(),
        noise_before: Some(before),
        strength_luma: Some(round(s_luma, 3)),
        strength_chroma: Some(round(s_chroma, 3)),
        noise_after: None,
    };
    if s_luma < 0.01 && s_chroma < 0.01 {
        metrics.method = "skipped (clean image)".into();
        return Ok(ModelOutcome {
            unblended: None,
            metrics,
            warnings: vec![],
        });
    }
    let mut warnings = vec![];
    let den = match (p.method.model_name(), model) {
        (Some(name), Some(m)) => {
            metrics.method = name.to_lowercase();
            denoise_tiled(img, p.tile_px, p.tile_overlap_px, m)?
        }
        (Some(name), None) => {
            warnings.push(format!("{name} model unavailable: fell back to nlmeans"));
            metrics.method = "nlmeans".into();
            nlmeans_denoise(img, p.nlmeans_h)
        }
        _ => {
            metrics.method = "nlmeans".into();
            nlmeans_denoise(img, p.nlmeans_h)
        }
    };
    Ok(ModelOutcome {
        unblended: Some(Unblended {
            den,
            s_luma,
            s_chroma,
        }),
        metrics,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Identity(usize);
    impl Denoiser for Identity {
        fn denoise_tile(&mut self, planes: Vec<f32>) -> PortResult<Vec<f32>> {
            Ok(planes)
        }
        fn tile_size(&self) -> usize {
            self.0
        }
        fn fingerprint(&self) -> String {
            "identity".into()
        }
    }

    fn max_diff(a: &Rgb32, b: &Rgb32) -> f32 {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn tiling_with_identity_model_is_lossless() {
        let img = Rgb32::from_fn(700, 450, |x, y| [x as f32 / 700.0, y as f32 / 450.0, 0.5]);
        let out = denoise_tiled(&img, 256, 64, &mut Identity(256)).unwrap();
        let err = max_diff(&img, &out);
        assert!(err < 1e-5, "{err}");
    }

    /// Fails on the third tile.
    struct Failing(usize);
    impl Denoiser for Failing {
        fn denoise_tile(&mut self, planes: Vec<f32>) -> PortResult<Vec<f32>> {
            self.0 += 1;
            if self.0 == 3 {
                return Err("out of memory".into());
            }
            Ok(planes)
        }
        fn tile_size(&self) -> usize {
            256
        }
        fn fingerprint(&self) -> String {
            "failing".into()
        }
    }

    #[test]
    fn a_model_error_ends_the_tiling() {
        let img = Rgb32::from_fn(1500, 900, |_, _| [0.5; 3]);
        let e = denoise_tiled(&img, 256, 64, &mut Failing(0)).unwrap_err();
        assert_eq!(e.to_string(), "out of memory");
    }

    #[test]
    fn small_images_are_padded_by_reflection() {
        let img = Rgb32::from_fn(3, 2, |x, y| [(10 * y + x) as f32; 3]);
        let t = Tile {
            x0: 0,
            y0: 0,
            w: 3,
            h: 2,
        };
        let p = tile_planes(&img, t, 4);
        assert_eq!(p.len(), 48);
        assert_eq!(&p[..8], &[0.0, 1.0, 2.0, 1.0, 10.0, 11.0, 12.0, 11.0]);
        assert_eq!(&p[8..12], &p[..4]);
    }

    #[test]
    fn every_pixel_is_covered_for_any_tile_and_overlap() {
        let img = Rgb32::from_fn(300, 212, |x, y| [x as f32 / 300.0, y as f32 / 212.0, 0.5]);
        for (tile, overlap) in [(64, 0), (64, 31), (100, 40), (127, 63), (256, 127)] {
            let out = denoise_tiled(&img, tile, overlap, &mut Identity(256)).unwrap();
            let err = max_diff(&img, &out);
            assert!(err < 1e-5, "tile {tile}, overlap {overlap}: {err}");
        }
        // a model with smaller tiles than the configured overlap needs
        for side in [32, 64] {
            let out = denoise_tiled(&img, 1024, 64, &mut Identity(side)).unwrap();
            let err = max_diff(&img, &out);
            assert!(err < 1e-5, "model tile {side}: {err}");
        }
    }

    /// Grey with noise of the given sigma (sum of twelve uniform values).
    fn noisy(w: usize, h: usize, sigma: f32) -> Rgb32 {
        let mut s = 1u32;
        let mut uniform = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 24) as f32
        };
        let mut img = Rgb32::new(w, h);
        for px in img.as_mut_slice().as_chunks_mut::<3>().0 {
            let n = (0..12).map(|_| uniform()).sum::<f32>() - 6.0;
            px.fill(0.5 + sigma * n);
        }
        img
    }

    #[test]
    fn the_noise_scale_is_fixed() {
        // noise_floor and noise_full were tuned on this scale
        let level = noise_levels(&noisy(640, 640, 0.004)).luma;
        assert!((0.013..0.0155).contains(&level), "{level}");
    }

    #[test]
    fn grain_is_measured_in_narrow_images_and_inside_a_black_border() {
        for (w, h) in [(31, 500), (500, 20)] {
            let level = noise_levels(&noisy(w, h, 0.02)).luma;
            assert!(level > 0.04, "{w}x{h}: {level}");
        }
        let mut img = Rgb32::new(256, 256);
        img.paste(&noisy(128, 128, 0.02), 64, 64);
        let level = noise_levels(&img).luma;
        assert!(level > 0.04, "{level}");
    }

    #[test]
    fn equal_noise_limits_are_a_step() {
        assert_eq!(ramp(0.0049, 0.005, 0.005), 0.0);
        assert_eq!(ramp(0.005, 0.005, 0.005), 1.0);
        assert!((ramp(0.01, 0.005, 0.015) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn tiny_images_are_denoised() {
        for (w, h) in [(0, 0), (0, 5), (1, 1), (3, 200), (33, 33)] {
            let img = Rgb32::from_fn(w, h, |x, y| [((x * 7 + y * 3) % 10) as f32 / 10.0; 3]);
            for method in [
                DenoiseMethod::Scunet,
                DenoiseMethod::Drunet,
                DenoiseMethod::Nlmeans,
            ] {
                let p = DenoiseParams {
                    method,
                    adaptive: false,
                    ..Default::default()
                };
                let out = denoise(&img, &p, Some(&mut Identity(256))).unwrap();
                assert_eq!(out.image.unwrap().dims(), (w, h));
            }
        }
    }

    #[test]
    fn a_missing_model_is_named_and_replaced() {
        let img = Rgb32::from_fn(64, 64, |x, y| [((x * 7 + y * 3) % 10) as f32 / 10.0; 3]);
        for (method, name) in [
            (DenoiseMethod::Scunet, "SCUNet"),
            (DenoiseMethod::Drunet, "DRUNet"),
        ] {
            let p = DenoiseParams {
                method,
                adaptive: false,
                ..Default::default()
            };
            let with = denoise(&img, &p, Some(&mut Identity(256))).unwrap();
            assert_eq!(with.metrics.method, name.to_lowercase());
            let without = denoise(&img, &p, None).unwrap();
            assert_eq!(without.metrics.method, "nlmeans");
            assert!(without.warnings[0].starts_with(name));
        }
    }

    /// Returns the wrong number of values, or values that are no numbers.
    struct Broken(Option<f32>);
    impl Denoiser for Broken {
        fn denoise_tile(&mut self, mut planes: Vec<f32>) -> PortResult<Vec<f32>> {
            match self.0 {
                Some(v) => planes[7] = v,
                None => planes.truncate(100),
            }
            Ok(planes)
        }
        fn tile_size(&self) -> usize {
            256
        }
        fn fingerprint(&self) -> String {
            "broken".into()
        }
    }

    #[test]
    fn unusable_model_output_is_an_error() {
        let img = Rgb32::from_fn(300, 212, |_, _| [0.5; 3]);
        for bad in [None, Some(f32::NAN), Some(f32::INFINITY)] {
            assert!(
                denoise_tiled(&img, 256, 64, &mut Broken(bad)).is_err(),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn window_ramps() {
        let w = window(10, 3, false, true);
        assert_eq!(&w[..3], &[0.25, 0.5, 0.75]);
        assert_eq!(w[9], 1.0);
    }
}
