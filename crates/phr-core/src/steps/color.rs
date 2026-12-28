//! Color & fading correction (classical, deterministic, CPU).
//!
//! Faded slides lose density unevenly per dye layer (e.g. cyan dye fades first in Ektachrome →
//! red/magenta cast). The correction:
//!  1. per-channel levels: map each channel's black/white point (robust percentiles) to 0/1,
//!     which equalizes the faded channels' dynamic range ("Auto Color" style). Small light
//!     sources (candles, lamps) do not set the white point. If a channel would need more than
//!     `max_gain`, all gains are reduced by the same factor, so the balance is kept;
//!  2. gray balance: near-neutral pixels (chosen again after removing the cast they show) become
//!     neutral, measured separately in five brightness bands and applied as one smooth curve per
//!     channel, because faded film often has a different cast in the shadows than in the
//!     highlights (crossover);
//!  3. exposure: an underexposed subject (low 90th brightness percentile) gets an exposure
//!     boost in linear light with a soft highlight shoulder: blacks stay black, white stays
//!     white, and lights on a dark night scene (no mid-tones) are left alone. Otherwise one gamma
//!     moves the median brightness towards a target (dull or washed-out slides); intentionally
//!     dark (night, stage, silhouette) and bright (snow, beach) scenes are left alone. Whichever
//!     of the two brightens more is used;
//!  4. optional saturation restore, gentle CLAHE local contrast and global gamma.
//!
//! All parameters are measured on a down-scaled, border-cropped copy and applied to the full image.

use crate::config::{ColorParams, LevelsMode, NeutralizeMode};
use crate::metrics::{StepReport, round, round_vec};
use phr_imaging::buffer::{Image, Rgb32};
use phr_imaging::clahe::clahe_u16;
use phr_imaging::color::{
    Lab, lab_to_rgb, linear_to_srgb, luma601, rgb_to_lab, rgb_to_lab_px, srgb_to_linear,
};
use phr_imaging::resize::resize_max;
use phr_imaging::stats::{median, percentile, percentiles};
use rayon::prelude::*;
use serde::Serialize;

pub const VERSION: &str = "24";

fn analysis_view(img: &Rgb32, margin: f64) -> Rgb32 {
    let small = resize_max(img, 1024);
    let (w, h) = small.dims();
    let (my, mx) = ((h as f64 * margin) as usize, (w as f64 * margin) as usize);
    // numpy: small[my : h - my or None, mx : w - mx or None]
    let span = |m: usize, n: usize| {
        let end = if n == m { n } else { n.saturating_sub(m) };
        if end > m { (m, end) } else { (0, n) }
    };
    let ((y0, y1), (x0, x1)) = (span(my, h), span(mx, w));
    small.crop(x0, y0, x1 - x0, y1 - y0)
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct Cast {
    pub a: f64,
    pub b: f64,
}

/// Mean a*/b* of the least-saturated mid-tone pixels: ~0 for a neutral image.
fn neutral_cast(img: &Rgb32) -> Cast {
    let lab = lab_of(img);
    let mid: Vec<[f32; 3]> = lab
        .iter()
        .copied()
        .filter(|l| l[0] > 15.0 && l[0] < 85.0)
        .collect();
    let sel = if mid.len() > 100 { mid } else { lab };
    let mut chroma: Vec<f32> = sel.iter().map(|l| l[1].hypot(l[2])).collect();
    let thr = percentile(&mut chroma, 30.0) as f32;
    let (mut sa, mut sb, mut n) = (0f64, 0f64, 0usize);
    for l in &sel {
        if l[1].hypot(l[2]) <= thr {
            sa += l[1] as f64;
            sb += l[2] as f64;
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    Cast {
        a: round(sa / n, 2),
        b: round(sb / n, 2),
    }
}

/// Mean a*/b* of the least-saturated pixels per tone band (shadows L 8-30, mid-tones 30-65,
/// highlights 65-92). A single mid-tone value hides casts that differ between shadows and
/// highlights.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct CastBands {
    pub shadows: Option<Cast>,
    pub mids: Option<Cast>,
    pub highlights: Option<Cast>,
}

fn banded_cast(img: &Rgb32) -> CastBands {
    let lab = lab_of(img);
    let band = |lo: f32, hi: f32| {
        let sel: Vec<&[f32; 3]> = lab.iter().filter(|l| l[0] >= lo && l[0] < hi).collect();
        if sel.len() < 100 {
            return None;
        }
        let mut chroma: Vec<f32> = sel.iter().map(|l| l[1].hypot(l[2])).collect();
        let thr = percentile(&mut chroma, 30.0) as f32;
        let (mut sa, mut sb, mut n) = (0f64, 0f64, 0usize);
        for l in sel.iter().filter(|l| l[1].hypot(l[2]) <= thr) {
            sa += l[1] as f64;
            sb += l[2] as f64;
            n += 1;
        }
        let n = n.max(1) as f64;
        Some(Cast {
            a: round(sa / n, 2),
            b: round(sb / n, 2),
        })
    };
    CastBands {
        shadows: band(8.0, 30.0),
        mids: band(30.0, 65.0),
        highlights: band(65.0, 92.0),
    }
}

/// Color of all pixels in one tone band: mean a*/b* and the 95th percentile of chroma. Unlike
/// `CastBands` (least-saturated pixels only) this shows a tint over colored areas, such as a dark
/// background turned green, and color lifted out of near-black.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct ColorBand {
    pub a: f64,
    pub b: f64,
    pub chroma_p95: f64,
}

/// `ColorBand` per tone band: near-black L 2-8, shadows 8-30, mid-tones 30-65, highlights 65-92.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct ColorBands {
    pub near_black: Option<ColorBand>,
    pub shadows: Option<ColorBand>,
    pub mids: Option<ColorBand>,
    pub highlights: Option<ColorBand>,
}

fn color_bands(img: &Rgb32) -> ColorBands {
    let lab = lab_of(img);
    let band = |lo: f32, hi: f32| {
        let sel: Vec<&[f32; 3]> = lab.iter().filter(|l| l[0] >= lo && l[0] < hi).collect();
        if sel.len() < 100 {
            return None;
        }
        let n = sel.len() as f64;
        let a = sel.iter().map(|l| l[1] as f64).sum::<f64>() / n;
        let b = sel.iter().map(|l| l[2] as f64).sum::<f64>() / n;
        let mut chroma: Vec<f32> = sel.iter().map(|l| l[1].hypot(l[2])).collect();
        Some(ColorBand {
            a: round(a, 2),
            b: round(b, 2),
            chroma_p95: round(percentile(&mut chroma, 95.0), 2),
        })
    };
    ColorBands {
        near_black: band(2.0, 8.0),
        shadows: band(8.0, 30.0),
        mids: band(30.0, 65.0),
        highlights: band(65.0, 92.0),
    }
}

/// A scan with at least this share of pure white (luma >= SCAN_WHITE) before any correction is
/// overexposed, not a bright scene: snow and beach have texture, a burnt-out slide is blank. In a
/// private set of scans the burnt-out slides had 39-60 %, all others 0-26 %.
pub const OVEREXPOSED_WHITE: f64 = 0.30;
/// Luma of a pixel that counts as pure white in the scan.
const SCAN_WHITE: f32 = 0.98;

/// Share of the scan (analysis view, before any correction) that is pure white.
pub fn white_share(view: &Rgb32) -> f64 {
    let n = (view.as_slice().len() / 3).max(1) as f64;
    view.as_slice()
        .par_chunks_exact(3)
        .filter(|q| luma601([q[0], q[1], q[2]]) >= SCAN_WHITE)
        .count() as f64
        / n
}

/// 'low' (night, stage, silhouette), 'high' (snow, beach, bright sky), 'overexposed' (burnt out
/// in the scan: `scan_white` share of pure white) or 'normal'.
pub fn scene_key(y: &[f32], scan_white: f64) -> &'static str {
    let n = y.len().max(1) as f64;
    let frac =
        |f: &(dyn Fn(f32) -> bool + Sync)| y.par_iter().filter(|&&v| f(v)).count() as f64 / n;
    let deep_dark = frac(&|v| v < 0.04);
    let deep_bright = frac(&|v| v > 0.95);
    if deep_dark >= 0.40 || (deep_dark >= 0.25 && deep_bright >= 0.005) {
        return "low";
    }
    if scan_white >= OVEREXPOSED_WHITE {
        return "overexposed";
    }
    if frac(&|v| v > 0.80) >= 0.50 || deep_bright >= 0.40 {
        return "high";
    }
    "normal"
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Exposure {
    pub median_before: f64,
    /// 90th brightness percentile (as displayed): low = subject too dark
    pub p90_before: f64,
    pub scene_key: &'static str,
    /// share of the scan that is pure white before any correction, in percent
    pub white_in_scan_pct: f64,
    pub gamma: f64,
    /// exposure boost in stops (0 = none)
    pub ev: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub median_after: Option<f64>,
}

/// Gamma that moves the median brightness towards `exposure_target`, only when the median lies
/// outside `[exposure_min, exposure_max]`. `scan_white`: share of pure white in the scan before
/// any correction (an overexposed slide is darkened, not protected as a bright scene).
pub fn exposure_gamma(y: &[f32], scan_white: f64, p: &ColorParams) -> (f64, Exposure, Vec<String>) {
    let med = median(&mut y.to_vec()).clamp(0.01, 0.99);
    let key = scene_key(y, scan_white);
    let mut info = Exposure {
        median_before: round(med, 3),
        p90_before: round(percentile(&mut y.to_vec(), 90.0), 3),
        scene_key: key,
        white_in_scan_pct: round(100.0 * scan_white, 1),
        gamma: 1.0,
        ev: 0.0,
        skipped: None,
        median_after: None,
    };
    let mut warnings = vec![];
    let (lo, hi, target) = (p.exposure_min, p.exposure_max, p.exposure_target);
    let outside = (lo - med).max(med - hi).max(0.0);
    if !p.auto_exposure || outside == 0.0 {
        return (1.0, info, warnings);
    }
    if (key == "low" || key == "high") && p.exposure_protect_key {
        info.skipped = Some(format!("{key}-key scene"));
        return (1.0, info, warnings);
    }
    let weight = (outside / 0.10).min(1.0); // fades in beyond the range: no jump at its edge
    let g_want = 1.0 + (target.ln() / med.ln() - 1.0) * p.exposure_strength * weight;
    let lim = p.max_exposure_shift;
    let g = g_want.clamp(1.0 - lim, 1.0 + lim);
    if g != g_want {
        warnings.push(format!(
            "strongly {}exposed (median {med:.2}): exposure correction limited to gamma {g:.2}",
            if med < lo { "under" } else { "over" }
        ));
    }
    info.gamma = round(g, 3);
    (g, info, warnings)
}

/// Gray balance anchor: the median of near-neutral pixels in one brightness band, before and
/// after the correction.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct GrayAnchor {
    pub band: [f64; 2],
    pub pixels: usize,
    /// share of the full correction: bands with few pixels are weak evidence
    pub weight: f64,
    pub rgb_before: [f64; 3],
    pub rgb_after: [f64; 3],
}

/// Brightness bands (luma as displayed) for the gray balance curves.
const GRAY_BANDS: [[f32; 2]; 5] = [
    [0.03, 0.10],
    [0.10, 0.22],
    [0.22, 0.40],
    [0.40, 0.62],
    [0.62, 0.88],
];

/// A band covering this share of the image gets the full correction; smaller bands get
/// proportionally less (a cast affects everything at that brightness, an object only itself).
const GRAY_FULL_SHARE: f64 = 0.02;

/// Which pixels of a band count as near-neutral.
struct Neutral {
    /// share of the band's pixels, in percent
    share: f64,
    /// how often they are chosen again, with the cast found so far removed
    passes: usize,
}
/// More passes drift towards the main color of the picture (grass, a wall).
const NEUTRAL: Neutral = Neutral {
    share: 40.0,
    passes: 2,
};
/// The brightest band is often mostly sky, and the white point next to it has already removed most
/// of the cast: choosing again would take the pale blue of the sky for a cast and turn it cream.
const NEUTRAL_BRIGHTEST: Neutral = Neutral {
    share: 30.0,
    passes: 0,
};

/// Lab b* from which a yellowish pixel cannot count as gray, below the brightest band, unless it
/// is only slightly green (`GRAY_GREEN_A`). Orange and green are the colors of objects, not of a
/// cast, which is purple, blue or (after a wrong black point) a weak yellow-green. Without this
/// limit a band full of skin, wood or a green pullover is itself made gray, which turns skin
/// green or blue and hair purple. A limit of 0 also excludes true grays and leaves brown shadows.
const YELLOW_MIN_B: f32 = 4.0;
/// Lab a* of a yellowish pixel that can still be gray.
const GRAY_GREEN_A: std::ops::Range<f32> = -8.0..0.0;

fn is_object_color(lab: &[f32; 3]) -> bool {
    lab[2] >= YELLOW_MIN_B && !GRAY_GREEN_A.contains(&lab[1])
}

/// Largest correction of the brightest band (log ratio) beyond what the band below it needs. A
/// cast shows in both bands; a color only the brightest band has is an object (pale jeans made
/// gray turned skin pink and the jeans teal). Holding back a cast they share leaves a jump
/// between the bands, which turned lit skin yellow-green. A brightest band that is itself an
/// object color (lamp light, sunlit wood) never gets more than this.
const BRIGHTEST_MAX_SHIFT: f64 = 0.05;

/// Per-channel medians of the least-colored pixels among `sel` (indices into `img`).
///
/// Under a cast the pixels that look least colored are not the gray ones but objects whose own
/// color hides the cast, such as skin or wood under a blue one: their median shows too little of
/// it. So the choice is repeated with the cast found so far removed (`Neutral::passes`).
fn neutral_medians(img: &Rgb32, lab: &[[f32; 3]], sel: &[usize], n: &Neutral) -> [f64; 3] {
    let rgb = img.as_slice();
    let medians = |chroma: &[f32]| {
        let thr = percentile(&mut chroma.to_vec(), n.share) as f32;
        let mut chans: [Vec<f32>; 3] = [vec![], vec![], vec![]];
        for (&k, _) in sel.iter().zip(chroma).filter(|(_, c)| **c <= thr) {
            for c in 0..3 {
                chans[c].push(rgb[k * 3 + c]);
            }
        }
        [0, 1, 2].map(|c| median(&mut chans[c]))
    };
    let first: Vec<f32> = sel.iter().map(|&k| lab[k][1].hypot(lab[k][2])).collect();
    let mut med = medians(&first);
    for _ in 0..n.passes {
        let m = med.map(|m| m.max(1e-3));
        let gray = (m.iter().map(|m| m.ln()).sum::<f64>() / 3.0).exp();
        let gain = m.map(|m| (gray / m) as f32);
        let chroma: Vec<f32> = sel
            .par_iter()
            .map(|&k| {
                let l = rgb_to_lab_px([0, 1, 2].map(|c| (rgb[k * 3 + c] * gain[c]).min(1.0)));
                l[1].hypot(l[2])
            })
            .collect();
        med = medians(&chroma);
    }
    med
}

fn lab_of(img: &Rgb32) -> Vec<[f32; 3]> {
    img.as_slice()
        .par_chunks_exact(3)
        .map(|q| rgb_to_lab_px([q[0], q[1], q[2]]))
        .collect()
}

/// Gamma mode: one gamma per channel that makes the mid-tones' near-neutral pixels neutral.
fn gray_gamma(img: &Rgb32, p: &ColorParams) -> Option<[f64; 3]> {
    let lab = lab_of(img);
    let sel: Vec<usize> = (0..lab.len())
        .filter(|&k| lab[k][0] > 20.0 && lab[k][0] < 80.0)
        .collect();
    if sel.len() <= 200 {
        return None;
    }
    let med = neutral_medians(img, &lab, &sel, &NEUTRAL).map(|m| m.clamp(0.02, 0.98));
    let target = (med.iter().map(|m| m.ln()).sum::<f64>() / 3.0).exp(); // geometric mean keeps brightness
    Some([0, 1, 2].map(|c| {
        let lim = p.max_gamma_shift.abs();
        let g = (target.ln() / med[c].ln()).clamp(1.0 - lim, 1.0 + lim);
        1.0 + (g - 1.0) * p.neutralize_strength
    }))
}

/// Curve mode: per brightness band, the near-neutral pixels' channel medians and where they
/// should go (towards their geometric mean, which keeps the band's brightness). Bands with too
/// few pixels that can be gray (not `is_object_color`) are skipped.
fn gray_anchors(img: &Rgb32, p: &ColorParams) -> Vec<GrayAnchor> {
    let lab = lab_of(img);
    let rgb = img.as_slice();
    let min_px = (lab.len() / 200).max(200);
    let mut found: Vec<(usize, [f64; 2], usize, [f64; 3])> = Vec::new();
    for (bi, band) in GRAY_BANDS.into_iter().enumerate() {
        let brightest = bi + 1 == GRAY_BANDS.len();
        let sel: Vec<usize> = (0..lab.len())
            .filter(|&k| {
                let y = luma601([rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]]);
                y >= band[0] && y < band[1] && (brightest || !is_object_color(&lab[k]))
            })
            .collect();
        if sel.len() < min_px {
            continue;
        }
        let choice = if brightest {
            &NEUTRAL_BRIGHTEST
        } else {
            &NEUTRAL
        };
        let med = neutral_medians(img, &lab, &sel, choice).map(|m| m.max(1e-3));
        found.push((bi, band.map(|v| round(v as f64, 2)), sel.len(), med));
    }
    // Gray gets brighter in every channel from band to band. A band whose least-colored pixels
    // break that order is one colored object (a red dress filling the mid-tones), not a cast (a
    // cast never makes a channel darker in a brighter band): of each conflicting pair, the more
    // colored band is dropped. The object may well be the bigger band, so pixel counts don't tell.
    let colorfulness = |m: &[f64; 3]| {
        let l = m.map(f64::ln);
        l.iter().copied().fold(f64::MIN, f64::max) - l.iter().copied().fold(f64::MAX, f64::min)
    };
    while let Some(i) = found
        .windows(2)
        .position(|w| (0..3).any(|c| w[1].3[c] <= w[0].3[c]))
    {
        let drop = if colorfulness(&found[i].3) > colorfulness(&found[i + 1].3) {
            i
        } else {
            i + 1
        };
        found.remove(drop);
    }
    let shift_of = |med: &[f64; 3]| {
        let lim = p.max_cast_shift.abs();
        let target = (med.iter().map(|m| m.ln()).sum::<f64>() / 3.0).exp();
        med.map(|m| (target / m).ln().clamp(-lim, lim))
    };
    let mut below: Option<(usize, [f64; 3])> = None;
    found
        .into_iter()
        .map(|(bi, band, pixels, med)| {
            let weight = (pixels as f64 / lab.len() as f64 / GRAY_FULL_SHARE).min(1.0);
            let mut shift = shift_of(&med);
            if bi + 1 == GRAY_BANDS.len() {
                let shared = match below {
                    Some((b, s))
                        if b + 1 == bi
                            && !is_object_color(&rgb_to_lab_px(med.map(|m| m as f32))) =>
                    {
                        s
                    }
                    _ => [0.0; 3],
                };
                for (s, n) in shift.iter_mut().zip(shared) {
                    *s = s.clamp(
                        n.min(0.0) - BRIGHTEST_MAX_SHIFT,
                        n.max(0.0) + BRIGHTEST_MAX_SHIFT,
                    );
                }
            }
            let strength = p.neutralize_strength * weight;
            below = Some((bi, shift.map(|s| s * weight)));
            let after = [0, 1, 2].map(|c| (med[c] * (shift[c] * strength).exp()).min(1.0));
            GrayAnchor {
                band,
                pixels,
                weight: round(weight, 2),
                rgb_before: med.map(|v| round(v, 4)),
                rgb_after: after.map(|v| round(v, 4)),
            }
        })
        .collect()
}

const LUT_SIZE: usize = 4096;

/// Monotone cubic (Fritsch-Carlson) through the points, sampled into a lookup table.
fn monotone_lut(pts: &[(f64, f64)]) -> Vec<f32> {
    let n = pts.len();
    let d: Vec<f64> = pts
        .windows(2)
        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
        .collect();
    let mut m = vec![0f64; n];
    m[0] = d[0];
    m[n - 1] = d[n - 2];
    for i in 1..n - 1 {
        m[i] = if d[i - 1] * d[i] <= 0.0 {
            0.0
        } else {
            (d[i - 1] + d[i]) / 2.0
        };
    }
    for i in 0..n - 1 {
        if d[i] == 0.0 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
            continue;
        }
        let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
        let h = a.hypot(b);
        if h > 3.0 {
            m[i] = 3.0 / h * a * d[i];
            m[i + 1] = 3.0 / h * b * d[i];
        }
    }
    let mut seg = 0;
    (0..LUT_SIZE)
        .map(|j| {
            let x = j as f64 / (LUT_SIZE - 1) as f64;
            while seg < n - 2 && x > pts[seg + 1].0 {
                seg += 1;
            }
            let ((x0, y0), (x1, y1)) = (pts[seg], pts[seg + 1]);
            let h = x1 - x0;
            let t = ((x - x0) / h).clamp(0.0, 1.0);
            let (t2, t3) = (t * t, t * t * t);
            let y = (2.0 * t3 - 3.0 * t2 + 1.0) * y0
                + (t3 - 2.0 * t2 + t) * h * m[seg]
                + (-2.0 * t3 + 3.0 * t2) * y1
                + (t3 - t2) * h * m[seg + 1];
            y.clamp(0.0, 1.0) as f32
        })
        .collect()
}

/// One curve per channel through (0,0), the anchors and (1,1). Anchors that would make a curve
/// fall or bunch up are left out for that channel.
fn gray_curves(anchors: &[GrayAnchor]) -> [Vec<f32>; 3] {
    [0, 1, 2].map(|c| {
        let mut pts = vec![(0.0, 0.0)];
        for a in anchors {
            let (x, y) = (a.rgb_before[c], a.rgb_after[c]);
            let &(px, py) = pts.last().unwrap();
            if x > px + 0.01 && y > py + 0.005 && x < 0.99 && y < 0.995 {
                pts.push((x, y));
            }
        }
        pts.push((1.0, 1.0));
        monotone_lut(&pts)
    })
}

fn apply_luts(img: &mut Rgb32, luts: &[Vec<f32>; 3]) {
    let scale = (LUT_SIZE - 1) as f32;
    img.as_mut_slice().par_chunks_exact_mut(3).for_each(|p| {
        for c in 0..3 {
            let x = p[c].clamp(0.0, 1.0) * scale;
            let i = (x as usize).min(LUT_SIZE - 2);
            let f = x - i as f32;
            p[c] = luts[c][i] * (1.0 - f) + luts[c][i + 1] * f;
        }
    });
}

/// Exposure boost of linear luminance `l` by factor `k` with a soft shoulder (extended Reinhard
/// with white point `k`): ~`l * k` for dark tones, 1 stays 1.
fn shoulder(l: f32, k: f32) -> f32 {
    let x = l * k;
    x * (1.0 + x / (k * k)) / (1.0 + x)
}

/// Apply the exposure boost to every pixel: linear luminance through the shoulder, RGB scaled by
/// the same ratio (keeps the hue).
fn boost(img: &mut Rgb32, k: f32) {
    img.as_mut_slice().par_chunks_exact_mut(3).for_each(|p| {
        let lin = [0, 1, 2].map(|c| srgb_to_linear(p[c].clamp(0.0, 1.0)));
        let l = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        let ratio = if l > 1e-6 { shoulder(l, k) / l } else { k };
        for c in 0..3 {
            p[c] = linear_to_srgb((lin[c] * ratio).min(1.0));
        }
    });
}

/// Tiles per axis for the local contrast. Each tile has a table of 65536 entries, so there are
/// never more tables than the image can fill (this only limits very narrow images).
fn clahe_tiles(w: usize, h: usize) -> usize {
    let tiles = phr_imaging::buffer::py_round(w.max(h) as f64 / 750.0) as usize;
    tiles.min((w * h / 65536).isqrt()).max(2)
}

/// Exposure boost (factor, info) for an underexposed subject, judged on the 90th brightness
/// percentile; `None` if not needed, in a bright scene (key "high") or a night scene (lights on
/// darkness, no mid-tones). The key "low" alone does not stop it: a flash picture before a dark
/// background is low-key, but its subject needs the boost.
fn exposure_boost(
    y: &[f32],
    key: &str,
    p: &ColorParams,
    warnings: &mut Vec<String>,
) -> Option<f64> {
    let p90 = percentile(&mut y.to_vec(), 90.0);
    let weight = ((p.exposure_p90_min - p90) / 0.10).clamp(0.0, 1.0);
    if !p.auto_exposure || weight == 0.0 || p.max_exposure_ev <= 0.0 {
        return None;
    }
    if p.exposure_protect_key && key == "high" {
        return None;
    }
    let n = y.len().max(1) as f64;
    let mids = y.iter().filter(|&&v| v > 0.12 && v < 0.6).count() as f64 / n;
    let lights = y.iter().filter(|&&v| v >= 0.6).count() as f64 / n;
    if p.exposure_protect_key && mids < 0.05 && lights >= 0.005 {
        return None; // night / stage: lights on darkness
    }
    let l90 = srgb_to_linear(p90.clamp(0.0, 1.0) as f32);
    let target = srgb_to_linear(p.exposure_p90_target as f32);
    let k_max = 2f32.powf(p.max_exposure_ev as f32);
    let k = if shoulder(l90, k_max) < target {
        warnings.push(format!(
            "strongly underexposed (90th percentile {p90:.2}): exposure boost limited to +{:.1} EV",
            p.max_exposure_ev
        ));
        k_max
    } else {
        let (mut lo, mut hi) = (1f32, k_max);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if shoulder(l90, mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    let ev = (k as f64).log2().max(0.0) * weight;
    (ev > 0.01).then_some(ev)
}

#[derive(Clone, Debug, Serialize)]
pub struct ColorMetrics {
    pub black_point: Vec<f64>,
    pub white_point: Vec<f64>,
    /// percentile used for the white point (lower than white_percentile when small light
    /// sources would set it)
    pub white_percentile_used: f64,
    pub gain: Vec<f64>,
    /// gamma mode: the per-channel gamma
    pub gamma_rgb: Vec<f64>,
    /// curve mode: the gray anchors per brightness band
    pub gray_anchors: Vec<GrayAnchor>,
    pub exposure: Exposure,
    pub cast_before_ab: Cast,
    pub cast_after_ab: Cast,
    pub cast_bands_after: CastBands,
    pub color_bands_after: ColorBands,
    pub clipped_black_pct: f64,
    pub clipped_white_pct: f64,
}

fn channel(img: &Rgb32, c: usize) -> Vec<f32> {
    img.as_slice().par_chunks_exact(3).map(|p| p[c]).collect()
}

fn powf_img(img: &mut Rgb32, g: [f32; 3]) {
    img.as_mut_slice().par_chunks_exact_mut(3).for_each(|p| {
        for c in 0..3 {
            p[c] = p[c].powf(g[c]);
        }
    });
}

/// Corrected image, what was measured and applied, and warnings.
pub fn correct(img: &Rgb32, p: &ColorParams) -> (Rgb32, ColorMetrics, Vec<String>) {
    if img.len_px() == 0 {
        // nothing to measure: the metrics of a black pixel
        let (_, m, _) = correct(&Rgb32::new(1, 1), p);
        return (img.clone(), m, vec![]);
    }
    let view = analysis_view(img, p.analysis_margin);
    let scan_white = white_share(&view);
    let cast_before = neutral_cast(&view);
    let mut warnings = Vec::new();

    // 1. levels
    // Light sources (a candle, a lamp: well under 0.5 % of the image) are much brighter than the
    // brightest part of the scene itself; then the white point comes from a lower percentile,
    // fading in smoothly with the gap between the two.
    let chans: [Vec<f32>; 3] = [0, 1, 2].map(|c| channel(&view, c));
    let ls_pct = p.light_source_percentile.min(p.white_percentile);
    let gap = chans
        .iter()
        .map(|ch| {
            let q = percentiles(ch, &[ls_pct, p.white_percentile]);
            q[1] - q[0]
        })
        .fold(0.0, f64::max);
    let w = (1.0 - (gap - 0.1) / 0.2).clamp(0.0, 1.0);
    let white_pct = ls_pct + (p.white_percentile - ls_pct) * w;
    let mut lo = [0f64; 3];
    let mut hi = [0f64; 3];
    for c in 0..3 {
        let q = percentiles(&chans[c], &[p.black_percentile, white_pct]);
        (lo[c], hi[c]) = (q[0], q[1]);
    }
    if p.levels_mode == LevelsMode::Linked {
        let (mn, mx) = (
            lo.iter().copied().fold(f64::MAX, f64::min),
            hi.iter().copied().fold(f64::MIN, f64::max),
        );
        lo = [mn; 3];
        hi = [mx; 3];
    }
    let mut gain = [0f64; 3];
    for c in 0..3 {
        if hi[c] - lo[c] < 1e-3 {
            (lo[c], hi[c]) = (0.0, 1.0); // blank channel: nothing to stretch
        }
        gain[c] = 1.0 / (hi[c] - lo[c]);
    }
    if gain.iter().any(|&g| g > p.max_gain) {
        warnings.push(format!(
            "levels gain limited to {} (very weak channel: {:?})",
            p.max_gain,
            gain.map(|g| round(g, 2))
        ));
        // same factor for all channels and black points kept: re-centring each channel on its
        // own range shifted shadows and highlights in opposite directions (green/magenta)
        let f = p.max_gain / gain.iter().copied().fold(0.0, f64::max);
        for g in &mut gain {
            *g *= f;
        }
    }
    let s = p.levels_strength;
    let lo_e = lo.map(|v| (v * s) as f32);
    let gain_e = gain.map(|g| (1.0 + (g - 1.0) * s) as f32);
    let levels = |im: &Rgb32| {
        im.map(|px| [0, 1, 2].map(|c| ((px[c] - lo_e[c]) * gain_e[c]).clamp(0.0, 1.0)))
    };
    let mut out = levels(img);
    let mut v2 = levels(&view);

    // 2. gray balance (measured before the exposure correction: measuring it after a boost made
    // the casts worse on the real slides)
    let mut gammas = [1f64; 3];
    let mut anchors = Vec::new();
    if p.neutralize_strength > 0.0 {
        match p.neutralize_mode {
            NeutralizeMode::Gamma => {
                if let Some(g) = gray_gamma(&v2, p) {
                    gammas = g;
                    let g32 = gammas.map(|g| g as f32);
                    powf_img(&mut out, g32);
                    powf_img(&mut v2, g32);
                }
            }
            NeutralizeMode::Curve => {
                anchors = gray_anchors(&v2, p);
                if !anchors.is_empty() {
                    let luts = gray_curves(&anchors);
                    apply_luts(&mut out, &luts);
                    apply_luts(&mut v2, &luts);
                }
            }
        }
    }

    // 3. exposure
    let y: Vec<f32> = v2
        .as_slice()
        .par_chunks_exact(3)
        .map(|q| luma601([q[0], q[1], q[2]]))
        .collect();
    let (g_exp, mut exposure, w_exp) = exposure_gamma(&y, scan_white, p);
    // a fact about the scan, whichever exposure correction is used (or none)
    if exposure.scene_key == "overexposed" {
        warnings.push(format!(
            "highlights burnt out in the scan ({:.0}% pure white): that detail is lost here; a rescan with less exposure may recover it",
            100.0 * scan_white
        ));
    }
    let mut w_boost = Vec::new();
    let ev = if g_exp > 1.0 {
        None // darkening a washed-out slide
    } else {
        exposure_boost(&y, exposure.scene_key, p, &mut w_boost)
    };
    // whichever brightens more: the boost (dark subject) or the gamma (dull mid-tones)
    let use_boost = ev.is_some_and(|ev| {
        let luma_median = |im: &Rgb32| {
            let mut l: Vec<f32> = im
                .as_slice()
                .par_chunks_exact(3)
                .map(|q| luma601([q[0], q[1], q[2]]))
                .collect();
            median(&mut l)
        };
        let mut vb = v2.clone();
        boost(&mut vb, 2f32.powf(ev as f32));
        let mut vg = v2.clone();
        powf_img(&mut vg, [g_exp as f32; 3]);
        luma_median(&vb) > luma_median(&vg)
    });
    if let (true, Some(ev)) = (use_boost, ev) {
        boost(&mut out, 2f32.powf(ev as f32));
        boost(&mut v2, 2f32.powf(ev as f32));
        exposure.ev = round(ev, 2);
        exposure.gamma = 1.0;
        exposure.skipped = None;
        warnings.extend(w_boost);
    } else {
        warnings.extend(w_exp);
        if g_exp != 1.0 {
            powf_img(&mut out, [g_exp as f32; 3]);
            powf_img(&mut v2, [g_exp as f32; 3]);
        }
    }

    // 4. global gamma, saturation, local contrast
    if p.gamma != 1.0 {
        powf_img(&mut out, [p.gamma as f32; 3]);
    }
    if p.saturation != 1.0 || p.contrast_clahe > 0.0 {
        let Lab(mut lab) = rgb_to_lab(&out);
        if p.contrast_clahe > 0.0 {
            let l16 = Image::<u16, 1>::from_vec(
                lab.width(),
                lab.height(),
                lab.as_slice()
                    .par_chunks_exact(3)
                    .map(|q| ((q[0] / 100.0).clamp(0.0, 1.0) * 65535.0) as u16)
                    .collect(),
            )
            .expect("size");
            let tiles = clahe_tiles(lab.width(), lab.height());
            let eq = clahe_u16(&l16, p.contrast_clahe, tiles);
            lab.as_mut_slice()
                .par_chunks_exact_mut(3)
                .zip(eq.as_slice().par_iter())
                .for_each(|(q, &v)| q[0] = v as f32 / 65535.0 * 100.0);
        }
        if p.saturation != 1.0 {
            let s = p.saturation as f32;
            lab.as_mut_slice().par_chunks_exact_mut(3).for_each(|q| {
                q[1] *= s;
                q[2] *= s;
            });
        }
        out = lab_to_rgb(&Lab(lab));
        out.clamp01();
    }

    let view_after = analysis_view(&out, p.analysis_margin);
    let cast_after = neutral_cast(&view_after);
    let mut ya: Vec<f32> = view_after
        .as_slice()
        .par_chunks_exact(3)
        .map(|q| luma601([q[0], q[1], q[2]]))
        .collect();
    exposure.median_after = Some(round(median(&mut ya), 3));
    let n = out.as_slice().len() as f64;
    let clip_lo = out
        .as_slice()
        .par_iter()
        .filter(|&&v| v <= 1.0 / 65535.0)
        .count() as f64
        / n
        * 100.0;
    let clip_hi = out
        .as_slice()
        .par_iter()
        .filter(|&&v| v >= 1.0 - 1.0 / 65535.0)
        .count() as f64
        / n
        * 100.0;
    if clip_hi > 2.0 || clip_lo > 2.0 {
        warnings.push(format!(
            "clipping: {clip_lo:.1}% black / {clip_hi:.1}% white; consider less extreme percentiles"
        ));
    }
    let metrics = ColorMetrics {
        black_point: round_vec(&lo, 4),
        white_point: round_vec(&hi, 4),
        white_percentile_used: round(white_pct, 2),
        gain: round_vec(&gain_e.map(|g| g as f64), 3),
        gamma_rgb: round_vec(&gammas, 3),
        gray_anchors: anchors,
        exposure,
        cast_before_ab: cast_before,
        cast_after_ab: cast_after,
        cast_bands_after: banded_cast(&view_after),
        color_bands_after: color_bands(&view_after),
        clipped_black_pct: round(clip_lo, 3),
        clipped_white_pct: round(clip_hi, 3),
    };
    (out, metrics, warnings)
}

pub fn report(m: &ColorMetrics, warnings: Vec<String>) -> StepReport {
    StepReport::new(m).with_warnings(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clahe_tables_stay_small_for_narrow_images() {
        assert_eq!(clahe_tiles(400, 300), 2);
        assert_eq!(clahe_tiles(5400, 3600), 7);
        assert_eq!(clahe_tiles(3600, 5400), 7);
        for (w, h) in [(1, 100_000), (100_000, 40), (100_000, 1000)] {
            let tables = clahe_tiles(w, h).pow(2);
            assert!(tables <= (w * h / 65536).max(4), "{w}x{h}: {tables} tables");
        }
    }
}
