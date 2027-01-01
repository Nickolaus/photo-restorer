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
//!     of the two brightens more is used. If a face would get too bright, tones as bright as the
//!     face are brightened less, dark ones as usual. If even the brightest face is still too dark,
//!     the whole picture gets a further, limited boost;
//!  4. local shadow lift: shadows (well below middle gray), judged on their surroundings with an
//!     edge-aware (guided) filter, are brightened in linear light, so detail in shadows opens
//!     up without halos or a flat look; real black stays black and lifted color is damped;
//!  5. optional saturation restore (an increase fades out near full channels), gentle CLAHE local
//!     contrast and global gamma.
//!
//! All parameters are measured on a down-scaled, border-cropped copy and applied to the full image.

use crate::config::{ColorParams, LevelsMode, NeutralizeMode};
use crate::metrics::{StepReport, round, round_vec};
use crate::ports::Face;
use phr_imaging::buffer::reflect101;
use phr_imaging::buffer::{Gray32, Image, Rgb32};
use phr_imaging::clahe::clahe_u16;
use phr_imaging::color::{
    Lab, lab_to_rgb, linear_to_srgb, luma601, rgb_to_lab, rgb_to_lab_px, srgb_to_linear,
};
use phr_imaging::filter::{box_blur, gaussian_kernel, separable};
use phr_imaging::resize::{resize, resize_max};
use phr_imaging::stats::{median, percentile, percentiles};
use rayon::prelude::*;
use serde::Serialize;

pub const VERSION: &str = "32";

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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_limit: Option<FaceLimit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_lift: Option<FaceLift>,
}

/// Bright tones were brightened less, because a face would have become too bright. `ev` and `gamma`
/// of the exposure still hold for dark tones.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct FaceLimit {
    /// boost and gamma for tones as bright as the face
    pub ev: f64,
    pub gamma: f64,
    /// median brightness of the brightest face: before the exposure correction, without the limit
    /// and with it
    pub face_before: f64,
    pub face_unlimited: f64,
    pub face_after: f64,
}

/// The picture was brightened further, after `ev` and `gamma` of the exposure, because even its
/// brightest face was still too dark.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct FaceLift {
    /// the further boost in stops
    pub ev: f64,
    /// median brightness of the brightest face without and with it
    pub face_before: f64,
    pub face_after: f64,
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
        face_limit: None,
        face_lift: None,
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

/// Below the first band, for `near_black_anchor`.
const NEAR_BLACK: [f32; 2] = [0.005, 0.03];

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
fn gray_anchors(img: &Rgb32, lab: &[[f32; 3]], p: &ColorParams) -> Vec<GrayAnchor> {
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
        let med = neutral_medians(img, lab, &sel, choice).map(|m| m.max(1e-3));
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
    let mut below: Option<(usize, [f64; 3])> = None;
    found
        .into_iter()
        .map(|(bi, band, pixels, med)| {
            let weight = band_weight(pixels, lab.len());
            let mut shift = gray_shift(&med, p);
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

fn band_weight(pixels: usize, all: usize) -> f64 {
    (pixels as f64 / all as f64 / GRAY_FULL_SHARE).min(1.0)
}

/// Change per channel (log ratio) that makes `med` gray, within `max_cast_shift`.
fn gray_shift(med: &[f64; 3], p: &ColorParams) -> [f64; 3] {
    let lim = p.max_cast_shift.abs();
    let target = (med.iter().map(|m| m.ln()).sum::<f64>() / 3.0).exp();
    med.map(|m| (target / m).ln().clamp(-lim, lim))
}

/// Without it the curves pass the change of the first anchor on to all blacks. Most blacks share
/// that cast, so fading the change out brings it back; but where they have less of it, dark
/// backgrounds turned green or blue. So near-black is measured too, but each channel only gets
/// between nothing and the change of the first anchor: near-black is often one dark object (a navy
/// jacket), which must not be made gray by more than the cast of its surroundings.
fn near_black_anchor(
    img: &Rgb32,
    lab: &[[f32; 3]],
    first: &GrayAnchor,
    p: &ColorParams,
) -> Option<GrayAnchor> {
    let rgb = img.as_slice();
    let sel: Vec<usize> = (0..lab.len())
        .filter(|&k| {
            let y = luma601([rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]]);
            (NEAR_BLACK[0]..NEAR_BLACK[1]).contains(&y) && !is_object_color(&lab[k])
        })
        .collect();
    if sel.len() < (lab.len() / 200).max(200) {
        return None;
    }
    let med = neutral_medians(img, lab, &sel, &NEUTRAL).map(|m| m.max(1e-3));
    let (own, weight) = (gray_shift(&med, p), band_weight(sel.len(), lab.len()));
    let after = [0, 1, 2].map(|c| {
        let passed_on = (first.rgb_after[c] / first.rgb_before[c]).ln();
        let own = (own[c] * p.neutralize_strength).clamp(passed_on.min(0.0), passed_on.max(0.0));
        med[c] * (passed_on + (own - passed_on) * weight).exp()
    });
    Some(GrayAnchor {
        band: NEAR_BLACK.map(|v| round(v as f64, 3)),
        pixels: sel.len(),
        weight: round(weight, 2),
        rgb_before: med.map(|v| round(v, 4)),
        rgb_after: after.map(|v| round(v, 4)),
    })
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
fn gray_curves(near_black: Option<&GrayAnchor>, anchors: &[GrayAnchor]) -> [Vec<f32>; 3] {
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
        if let Some(a) = near_black {
            let (x, y) = (a.rgb_before[c], a.rgb_after[c]);
            if x + 0.002 < pts[1].0 && y + 0.001 < pts[1].1 {
                pts.insert(1, (x, y));
            }
        }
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

/// Local shadow lift summary (on the lift map).
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ShadowLift {
    /// mean lift over the picture, in stops
    pub mean_ev: f64,
    /// 95th percentile of the lift, in stops
    pub p95_ev: f64,
    /// share of the picture lifted by more than 0.25 stops
    pub lifted_share: f64,
    /// share of the picture that would be lifted but is mostly held back as grain
    pub grain_held_share: f64,
}

/// Long edge of the map on which the surroundings are judged.
const LIFT_MAP_EDGE: usize = 1024;
/// Guided filter regularization (log2 luminance squared): small = strongly edge-preserving.
const LIFT_EPS: f32 = 0.02;
/// The lift fades out between these linear luminances of the surroundings (sRGB ~0.013 to ~0.07):
/// below that, 8-bit scans hold hardly any tonal steps. Grainy dark areas (a flash background,
/// a black suit) are held back by the grain check instead, so dark areas with real detail (a
/// brick wall in shade) can still open up.
const LIFT_BLACK: [f32; 2] = [0.001, 0.006];
/// Long edge of the view on which grain is measured.
const GRAIN_EDGE: usize = 4096;
/// Full lift below this share of `shadow_grain_limit`.
const GRAIN_FULL_RATIO: f32 = 0.56;
/// Floor for the local mean when normalising grain (linear luminance ~ one 8-bit step at black).
const GRAIN_FLOOR: f32 = 1e-4;
/// Held-back areas are spread by this many map cells (k x k max).
const GRAIN_SPREAD: usize = 5;
/// The grain hold-back is smoothed with a Gaussian of this sigma (map cells), only ever lowering
/// the lift, so held-back areas fade out softly instead of as square blocks.
const HOLD_SIGMA: f64 = 2.0;
/// Detail finer than this Gaussian sigma counts as grain: the lift brightens the local mean at this
/// scale by the full gain k, but the deviations from it only by k^(2/3), which keeps their contrast
/// in perceived lightness (L* ~ Y^(1/3)) about as it was. The sigma is 1.5 px on a scan with a
/// `GRAIN_REF_EDGE` long edge (where edges are ~10 px wide) and scales with the scan size, within
/// `GRAIN_SIGMA_RANGE`, so it stays below edge width on smaller scans too.
const GRAIN_SIGMA: f64 = 1.5;
const GRAIN_REF_EDGE: f64 = 13644.0;
const GRAIN_SIGMA_RANGE: [f64; 2] = [0.7, 3.0];
/// Rows per band when applying the lift; bands run in parallel.
const APPLY_BAND: usize = 96;
// a band's halo must come from its direct neighbours only: at least the largest kernel radius
const _: () = assert!(APPLY_BAND >= 9);

/// Gaussian kernel for the grain scale of a picture with this long edge (radius ~2.7 sigma).
fn grain_kernel(long_edge: usize) -> Vec<f32> {
    let sigma = (GRAIN_SIGMA * long_edge as f64 / GRAIN_REF_EDGE)
        .clamp(GRAIN_SIGMA_RANGE[0], GRAIN_SIGMA_RANGE[1]);
    gaussian_kernel(2 * (2.7 * sigma).ceil() as usize + 1, sigma)
}

/// Fine grain relative to brightness per lift-map cell: the RMS of (luminance - its 3x3 mean) /
/// that 3x3 mean, measured on a 4096 px view and pooled over 7x7 map cells. Normalising per pixel
/// keeps a bright subject next to a grainy background from hiding the grain (the background beside
/// it would otherwise get a lit rim); a 5x5 max then carries held-back areas up to the subject.
fn grain_map(img: &Rgb32, sw: usize, sh: usize) -> Option<Gray32> {
    let work = resize_max(img, GRAIN_EDGE);
    let (w, h) = work.dims();
    let l = Gray32::from_vec(
        w,
        h,
        work.as_slice()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|q| lin_luminance([0, 1, 2].map(|c| srgb_to_linear(q[c].clamp(0.0, 1.0)))))
            .collect(),
    )?;
    let mean3 = box_blur(&l, 3);
    let rel2 = Gray32::from_vec(
        w,
        h,
        l.as_slice()
            .iter()
            .zip(mean3.as_slice())
            .map(|(a, b)| {
                let d = (a - b) / b.max(GRAIN_FLOOR);
                d * d
            })
            .collect(),
    )?;
    let m2 = box_blur(&resize(&rel2, sw, sh), 7);
    let cv = Gray32::from_vec(
        sw,
        sh,
        m2.as_slice().iter().map(|v| v.max(0.0).sqrt()).collect(),
    )?;
    Some(max_filter(&cv, GRAIN_SPREAD))
}

/// Separable k x k maximum (k odd), clamped at the borders.
fn max_filter(src: &Gray32, k: usize) -> Gray32 {
    let (w, h) = src.dims();
    let r = k / 2;
    let s = src.as_slice();
    let mut tmp = vec![0f32; s.len()];
    for y in 0..h {
        let row = &s[y * w..(y + 1) * w];
        for x in 0..w {
            tmp[y * w + x] = row[x.saturating_sub(r)..(x + r + 1).min(w)]
                .iter()
                .fold(f32::MIN, |a, &b| a.max(b));
        }
    }
    let mut out = vec![0f32; s.len()];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = (y.saturating_sub(r)..(y + r + 1).min(h))
                .map(|yy| tmp[yy * w + x])
                .fold(f32::MIN, f32::max);
        }
    }
    Gray32::from_vec(w, h, out).expect("same dims")
}

fn lin_luminance(l: [f32; 3]) -> f32 {
    0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]
}

/// Self-guided filter (He et al.): edge-aware local mean of `g` with radius `r`.
fn guided_self(g: &Gray32, r: usize, eps: f32) -> Gray32 {
    let k = 2 * r + 1;
    let (w, h) = g.dims();
    let sq = Gray32::from_vec(w, h, g.as_slice().iter().map(|v| v * v).collect()).expect("size");
    let m = box_blur(g, k);
    let m2 = box_blur(&sq, k);
    let n = g.len_px();
    let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
    for i in 0..n {
        let mi = m.as_slice()[i];
        let var = (m2.as_slice()[i] - mi * mi).max(0.0);
        a[i] = var / (var + eps);
        b[i] = mi - a[i] * mi;
    }
    let ma = box_blur(&Gray32::from_vec(w, h, a).expect("size"), k);
    let mb = box_blur(&Gray32::from_vec(w, h, b).expect("size"), k);
    Gray32::from_vec(
        w,
        h,
        (0..n)
            .map(|i| ma.as_slice()[i] * g.as_slice()[i] + mb.as_slice()[i])
            .collect(),
    )
    .expect("size")
}

/// Lift in stops for a surroundings value `base` (log2 linear luminance).
fn lift_for(base: f32, p: &ColorParams) -> f32 {
    let start = 0.18f32.log2() - p.shadow_lift_below_ev as f32;
    let lift = ((start - base) * p.shadow_lift as f32).clamp(0.0, p.max_shadow_lift_ev as f32);
    let (lo, hi) = (LIFT_BLACK[0].log2(), LIFT_BLACK[1].log2());
    let t = ((base - lo) / (hi - lo)).clamp(0.0, 1.0);
    lift * t * t * (3.0 - 2.0 * t)
}

/// Multiplies linear RGB by the gain map (bilinear per pixel) in a grain-preserving way: the
/// local mean at `GRAIN_SIGMA` gets the full gain k, the grain around it k^(2/3). Lifted areas
/// also lose `damping` of their color per stop. Runs in row bands with a small halo, so no full
/// float copy of the picture is needed.
fn apply_lift(img: &mut Rgb32, gain: &Gray32, damping: f32) {
    apply_lift_in_bands(img, gain, damping, APPLY_BAND);
}

fn apply_lift_in_bands(img: &mut Rgb32, gain: &Gray32, damping: f32, band_rows: usize) {
    let (w, h) = img.dims();
    let (sw, sh) = gain.dims();
    let (fx, fy) = (sw as f32 / w as f32, sh as f32 / h as f32);
    let kern = grain_kernel(w.max(h));
    let r = kern.len() / 2;
    debug_assert!(band_rows >= r);
    let stride = w * 3;
    let bands = h.div_ceil(band_rows);
    // the original rows just outside each band, kept before any band changes
    let halo: Vec<(Vec<f32>, Vec<f32>)> = {
        let src = img.as_slice();
        (0..bands)
            .map(|b| {
                let y0 = b * band_rows;
                let y1 = (y0 + band_rows).min(h);
                (
                    src[y0.saturating_sub(r) * stride..y0 * stride].to_vec(),
                    src[y1 * stride..(y1 + r).min(h) * stride].to_vec(),
                )
            })
            .collect()
    };
    let gain_at = |x: usize, y: usize| {
        let syf = ((y as f32 + 0.5) * fy - 0.5).clamp(0.0, (sh - 1) as f32);
        let (y0, ty) = (syf as usize, syf.fract());
        let y1 = (y0 + 1).min(sh - 1);
        let sxf = ((x as f32 + 0.5) * fx - 0.5).clamp(0.0, (sw - 1) as f32);
        let (x0, tx) = (sxf as usize, sxf.fract());
        let x1 = (x0 + 1).min(sw - 1);
        let top = gain.get(x0, y0) * (1.0 - tx) + gain.get(x1, y0) * tx;
        let bot = gain.get(x0, y1) * (1.0 - tx) + gain.get(x1, y1) * tx;
        top * (1.0 - ty) + bot * ty
    };
    img.as_mut_slice()
        .par_chunks_mut(band_rows * stride)
        .enumerate()
        .for_each(|(b, band)| {
            let y0 = b * band_rows;
            let rows = band.len() / stride;
            let gains: Vec<f32> = (0..rows * w).map(|i| gain_at(i % w, y0 + i / w)).collect();
            if gains.iter().all(|&k| k <= 1.0001) {
                return;
            }
            let (above, below) = &halo[b];
            let na = above.len() / stride;
            let ext = na + rows + below.len() / stride;
            let lin: Vec<f32> = above
                .iter()
                .chain(band.iter())
                .chain(below.iter())
                .map(|&v| srgb_to_linear(v.clamp(0.0, 1.0)))
                .collect();
            let mut tmp = vec![0f32; lin.len()];
            for yy in 0..ext {
                let src = &lin[yy * stride..(yy + 1) * stride];
                let dst = &mut tmp[yy * stride..(yy + 1) * stride];
                for x in 0..w {
                    let mut acc = [0f32; 3];
                    for (t, &wt) in kern.iter().enumerate() {
                        let xx = reflect101(x as isize + t as isize - r as isize, w);
                        for c in 0..3 {
                            acc[c] += src[xx * 3 + c] * wt;
                        }
                    }
                    dst[x * 3..x * 3 + 3].copy_from_slice(&acc);
                }
            }
            for y in 0..rows {
                let yy = na + y;
                for x in 0..w {
                    let k = gains[y * w + x];
                    if k <= 1.0001 {
                        continue;
                    }
                    let mut m = [0f32; 3];
                    for (t, &wt) in kern.iter().enumerate() {
                        let ry = (yy + t).saturating_sub(r).min(ext - 1);
                        for c in 0..3 {
                            m[c] += tmp[ry * stride + x * 3 + c] * wt;
                        }
                    }
                    let i = yy * stride + x * 3;
                    let kd = k.powf(2.0 / 3.0);
                    let mut o = [0, 1, 2].map(|c| k * m[c] + kd * (lin[i + c] - m[c]));
                    if damping > 0.0 {
                        let l = lin_luminance(o);
                        let keep = (1.0 - damping * k.log2()).clamp(0.0, 1.0);
                        o = o.map(|v| l + (v - l) * keep);
                    }
                    let q = &mut band[y * stride + x * 3..y * stride + x * 3 + 3];
                    for c in 0..3 {
                        q[c] = linear_to_srgb(o[c].clamp(0.0, 1.0));
                    }
                }
            }
        });
}

/// Brighten shadows locally (see module docs). The surroundings are judged on a down-scaled
/// map and sampled bilinearly per pixel, so the cost on the full image is one pass.
fn local_shadow_lift(img: &mut Rgb32, p: &ColorParams) -> Option<ShadowLift> {
    let small = resize_max(img, LIFT_MAP_EDGE);
    let (sw, sh) = small.dims();
    let g = Gray32::from_vec(
        sw,
        sh,
        small
            .as_slice()
            .as_chunks::<3>()
            .0
            .iter()
            .map(|q| {
                let l = lin_luminance([0, 1, 2].map(|c| srgb_to_linear(q[c].clamp(0.0, 1.0))));
                l.max(1e-5).log2()
            })
            .collect(),
    )?;
    let r = ((p.shadow_lift_radius * sw.max(sh) as f64).round() as usize).max(1);
    let base = guided_self(&g, r, LIFT_EPS);
    let mut lifts: Vec<f32> = base.as_slice().iter().map(|&b| lift_for(b, p)).collect();
    let n = lifts.len() as f64;
    let mut held_back = 0usize;
    if p.shadow_grain_limit > 0.0 && lifts.iter().any(|&v| v > 0.0) {
        let grain = grain_map(img, sw, sh)?;
        let hi = p.shadow_grain_limit as f32;
        let lo = hi * GRAIN_FULL_RATIO;
        let keep: Vec<f32> = grain
            .as_slice()
            .iter()
            .map(|&cv| {
                let t = ((cv - lo) / (hi - lo)).clamp(0.0, 1.0);
                1.0 - t * t * (3.0 - 2.0 * t)
            })
            .collect();
        let kern = gaussian_kernel(2 * (3.0 * HOLD_SIGMA).ceil() as usize + 1, HOLD_SIGMA);
        let soft = separable(&Gray32::from_vec(sw, sh, keep.clone())?, &kern, &kern);
        // only ever lower the keep: a held-back area fades out softly into its surroundings, but
        // an unheld bright neighbour cannot reopen the dark edge beside it
        for ((v, &hard), &soft) in lifts.iter_mut().zip(&keep).zip(soft.as_slice()) {
            let keep = hard.min(soft);
            if *v > 0.25 && keep < 0.5 {
                held_back += 1;
            }
            *v *= keep;
        }
    }
    let summary = ShadowLift {
        mean_ev: round(lifts.iter().map(|&v| v as f64).sum::<f64>() / n, 2),
        p95_ev: round(percentile(&mut lifts.clone(), 95.0), 2),
        lifted_share: round(lifts.iter().filter(|&&v| v > 0.25).count() as f64 / n, 3),
        grain_held_share: round(held_back as f64 / n, 3),
    };
    if lifts.iter().all(|&v| v <= 0.0) {
        return Some(summary);
    }
    lifts.iter_mut().for_each(|v| *v = v.exp2());
    let gain = Gray32::from_vec(sw, sh, lifts)?;
    apply_lift(img, &gain, p.shadow_color_damping as f32);
    Some(summary)
}

/// More saturation fades out over the last part of the range of a pixel's strongest channel, where it
/// would only clip that channel. Less saturation applies everywhere.
const SATURATION_ROOM: f32 = 0.2;

/// Exposure boost of the linear value `l` by factor `k` with a soft shoulder (extended Reinhard
/// with white point `k`): ~`l * k` for dark tones, 1 stays 1.
fn shoulder(l: f32, k: f32) -> f32 {
    let x = l * k;
    x * (1.0 + x / (k * k)) / (1.0 + x)
}

/// Apply the exposure boost to every pixel: its strongest channel goes through the shoulder, RGB is
/// scaled by the same ratio. So no channel runs full and the color keeps its hue and saturation;
/// judged on the luminance, a strong red or lit skin clipped in the red channel and glared.
fn boost_px(p: [f32; 3], k: f32) -> [f32; 3] {
    let lin = p.map(|v| srgb_to_linear(v.clamp(0.0, 1.0)));
    let top = lin[0].max(lin[1]).max(lin[2]);
    let ratio = if top > 1e-6 {
        shoulder(top, k) / top
    } else {
        k
    };
    lin.map(|l| linear_to_srgb((l * ratio).min(1.0)))
}

fn boost(img: &mut Rgb32, k: f32) {
    map_px(img, |p| boost_px(p, k));
}

fn map_px(img: &mut Rgb32, f: impl Fn([f32; 3]) -> [f32; 3] + Sync) {
    img.as_mut_slice()
        .par_chunks_exact_mut(3)
        .for_each(|p| p.copy_from_slice(&f([p[0], p[1], p[2]])));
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

/// Only sure and large faces limit the exposure: small or doubtful ones are often no face, or
/// nobody the picture is about.
pub const FACE_MIN_SCORE: f32 = 0.8;
/// Smallest face width as a share of the long edge.
const FACE_MIN_WIDTH: f32 = 0.04;

/// The brightening of the exposure correction.
#[derive(Clone, Copy)]
enum Brighten {
    Boost(f64),
    Gamma(f64),
}

impl Brighten {
    fn apply(self, img: &mut Rgb32) {
        match self {
            Self::Boost(ev) => boost(img, 2f32.powf(ev as f32)),
            Self::Gamma(g) => powf_img(img, [g as f32; 3]),
        }
    }

    /// The same for one pixel.
    fn px(self) -> impl Fn([f32; 3]) -> [f32; 3] + Sync {
        let (is_boost, v) = match self {
            Self::Boost(ev) => (true, 2f32.powf(ev as f32)),
            Self::Gamma(g) => (false, g as f32),
        };
        move |p| {
            if is_boost {
                boost_px(p, v)
            } else {
                p.map(|c| c.powf(v))
            }
        }
    }

    /// Boost in stops and gamma, rounded for the metrics.
    fn values(self) -> (f64, f64) {
        match self {
            Self::Boost(ev) => (round(ev, 2), 1.0),
            Self::Gamma(g) => (0.0, round(g, 3)),
        }
    }

    /// `share` of the way from no change (0) to this one (1).
    fn part(self, share: f64) -> Self {
        match self {
            Self::Boost(ev) => Self::Boost(ev * share),
            Self::Gamma(g) => Self::Gamma(1.0 + (g - 1.0) * share),
        }
    }
}

/// Smallest slope of the tone curve of `Held`, against the limited brightening alone. A flatter
/// curve would press tones together, a falling one would swap dark and bright.
const HELD_MIN_SLOPE: f32 = 0.2;

/// Brightening for a slide with a face at its limit: tones as bright as the face get `limited`,
/// dark ones up to `wanted`. With `limited` alone a face in flash light left the room gloomy.
struct Held {
    limited: Brighten,
    wanted: Brighten,
    /// brightness from which on only `limited` applies
    hold: f32,
    /// share of the way to `wanted` for black
    share: f32,
}

impl Held {
    fn new(limited: Brighten, wanted: Brighten, hold: f64) -> Self {
        let mut held = Self {
            limited,
            wanted,
            hold: hold.max(0.01) as f32,
            share: 1.0,
        };
        while held.share > 0.0 && !held.keeps_order() {
            held.share = (held.share - 0.1).max(0.0);
        }
        held
    }

    fn keeps_order(&self) -> bool {
        let (base, held) = (self.limited.px(), self.px());
        // steps get finer towards black, where a strong boost does nearly all of its work
        let ramp = |f: &dyn Fn([f32; 3]) -> [f32; 3]| -> Vec<f32> {
            let gray = |i: i32| (i as f32 / 1024.0).powi(2);
            (0..=1024).map(|i| f([gray(i); 3])[0]).collect()
        };
        let (b, h) = (ramp(&base), ramp(&held));
        let steps = b.windows(2).zip(h.windows(2));
        steps
            .into_iter()
            .all(|(b, h)| h[1] - h[0] >= HELD_MIN_SLOPE * (b[1] - b[0]))
    }

    fn px(&self) -> impl Fn([f32; 3]) -> [f32; 3] + Sync {
        let (limited, wanted) = (self.limited.px(), self.wanted.px());
        let (hold, share) = (self.hold, self.share);
        move |p| {
            let a = limited(p);
            let t = (luma601(a) / hold).clamp(0.0, 1.0);
            let w = share * (1.0 - t * t * (3.0 - 2.0 * t));
            if w == 0.0 {
                return a;
            }
            let b = wanted(p);
            [0, 1, 2].map(|c| a[c] + w * (b[c] - a[c]))
        }
    }

    fn apply(&self, img: &mut Rgb32) {
        map_px(img, self.px());
    }
}

fn luma_median(img: &Rgb32) -> f64 {
    let mut l: Vec<f32> = img
        .as_slice()
        .par_chunks_exact(3)
        .map(|q| luma601([q[0], q[1], q[2]]))
        .collect();
    median(&mut l)
}

/// Pixels from the middle of a face, without most of the hair and background in its box.
fn face_sample(img: &Rgb32, f: &Face) -> Option<Rgb32> {
    let range = |start: f32, len: f32, end: usize| {
        (start.max(0.0) as usize).min(end)..((start + len).max(0.0) as usize).min(end)
    };
    let xs = range(f.x + 0.2 * f.w, 0.6 * f.w, img.width());
    let ys = range(f.y + 0.2 * f.h, 0.65 * f.h, img.height());
    let step = (xs.len().max(ys.len()) / 256).max(1);
    let (w, h) = (xs.len().div_ceil(step), ys.len().div_ceil(step));
    (w > 0 && h > 0).then(|| {
        Rgb32::from_fn(w, h, |x, y| {
            img.px(xs.start + x * step, ys.start + y * step)
        })
    })
}

/// The middle of every sure, large face.
fn face_samples(img: &Rgb32, faces: &[Face]) -> Vec<Rgb32> {
    let min_width = FACE_MIN_WIDTH * img.width().max(img.height()) as f32;
    faces
        .iter()
        .filter(|f| f.score >= FACE_MIN_SCORE && f.w >= min_width)
        .filter_map(|f| face_sample(img, f))
        .collect()
}

/// Median brightness of the brightest face after a correction; 0 without faces.
fn brightest_face(samples: &[Rgb32], apply: &dyn Fn(&mut Rgb32)) -> f64 {
    let median = |s: &Rgb32| {
        let mut s = s.clone();
        apply(&mut s);
        luma_median(&s)
    };
    samples.iter().map(median).fold(0.0, f64::max)
}

/// The boost that brings the brightest face of the exposed picture up to `min_face_brightness`,
/// at most `max_face_lift_ev`; `None` if a face is that bright already or there is none. Judged on
/// the brightest face: a face in the shade beside a well lit one does not count.
fn lift_to_faces(img: &Rgb32, faces: &[Face], p: &ColorParams) -> Option<(Brighten, FaceLift)> {
    let samples = face_samples(img, faces);
    let floor = p.min_face_brightness.min(p.max_face_brightness);
    let brightest = |ev: f64| brightest_face(&samples, &|s| Brighten::Boost(ev).apply(s));
    let before = brightest(0.0);
    if samples.is_empty() || before >= floor {
        return None;
    }
    let (mut lo, mut hi) = (0.0, p.max_face_lift_ev);
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if brightest(mid) < floor {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let info = FaceLift {
        ev: round(hi, 2),
        face_before: round(before, 3),
        face_after: round(brightest(hi), 3),
    };
    (hi > 0.01).then_some((Brighten::Boost(hi), info))
}

/// The part of `wanted` that keeps every sure, large face at or below `max_face_brightness`;
/// `None` if all of it does. For a face that is too bright already it is none. Darker tones than
/// the face still get more (see `Held`).
fn limit_to_faces(
    img: &Rgb32,
    faces: &[Face],
    wanted: Brighten,
    p: &ColorParams,
) -> Option<(Held, FaceLimit)> {
    let samples = face_samples(img, faces);
    let brightest = |b: Brighten| brightest_face(&samples, &|s| b.apply(s));
    let face_wanted = brightest(wanted);
    if face_wanted <= p.max_face_brightness {
        return None;
    }
    // more brightening never makes a pixel darker, so halving the interval finds the limit
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if brightest(wanted.part(mid)) <= p.max_face_brightness {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let limited = wanted.part(lo);
    let held = Held::new(limited, wanted, p.max_face_brightness);
    let (ev, gamma) = limited.values();
    let info = FaceLimit {
        ev,
        gamma,
        face_before: round(brightest(wanted.part(0.0)), 3),
        face_unlimited: round(face_wanted, 3),
        face_after: round(brightest_face(&samples, &|s| held.apply(s)), 3),
    };
    Some((held, info))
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
    /// curve mode: the anchor below them
    #[serde(skip_serializing_if = "Option::is_none")]
    pub near_black_anchor: Option<GrayAnchor>,
    pub exposure: Exposure,
    pub shadow_lift: Option<ShadowLift>,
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
    correct_with_faces(img, p, |_| Vec::new())
}

/// Like `correct`, but brightens less if a face would get too bright, and more if all stay too dark.
/// `find_faces` is only asked if its answer can matter. It gets the picture after levels and gray
/// balance, where more faces are found than in a dark or tinted scan.
pub fn correct_with_faces(
    img: &Rgb32,
    p: &ColorParams,
    find_faces: impl FnOnce(&Rgb32) -> Vec<Face>,
) -> (Rgb32, ColorMetrics, Vec<String>) {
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
    let mut near_black = None;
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
                let lab = lab_of(&v2);
                anchors = gray_anchors(&v2, &lab, p);
                if let Some(first) = anchors.first() {
                    near_black = near_black_anchor(&v2, &lab, first, p);
                    let luts = gray_curves(near_black.as_ref(), &anchors);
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
        let mut vb = v2.clone();
        boost(&mut vb, 2f32.powf(ev as f32));
        let mut vg = v2.clone();
        powf_img(&mut vg, [g_exp as f32; 3]);
        luma_median(&vb) > luma_median(&vg)
    });
    let (change, w_change) = match ev {
        Some(ev) if use_boost => {
            exposure.skipped = None;
            (Brighten::Boost(ev), w_boost)
        }
        _ => (Brighten::Gamma(g_exp), w_exp),
    };
    warnings.extend(w_change);
    (exposure.ev, exposure.gamma) = change.values();
    let limits = p.limits_faces() && (use_boost || g_exp < 1.0);
    let faces = if limits || p.lifts_faces() {
        find_faces(&out)
    } else {
        Vec::new()
    };
    let mut held = None;
    if limits && let Some((h, info)) = limit_to_faces(&out, &faces, change, p) {
        exposure.face_limit = Some(info);
        held = Some(h);
    }
    if let Some(h) = held {
        h.apply(&mut out);
        h.apply(&mut v2);
    } else if use_boost || g_exp != 1.0 {
        change.apply(&mut out);
        change.apply(&mut v2);
    }
    if p.lifts_faces()
        && let Some((lift, info)) = lift_to_faces(&out, &faces, p)
    {
        exposure.face_lift = Some(info);
        lift.apply(&mut out);
    }

    // 4. local shadow lift
    let shadow_lift = (p.shadow_lift > 0.0 && p.max_shadow_lift_ev > 0.0)
        .then(|| local_shadow_lift(&mut out, p))
        .flatten();

    // 5. global gamma, saturation, local contrast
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
            out = lab_to_rgb(&Lab(lab.clone())); // the saturation below looks at the new color
        }
        if p.saturation != 1.0 {
            let s = p.saturation as f32 - 1.0;
            lab.as_mut_slice()
                .par_chunks_exact_mut(3)
                .zip(out.as_slice().par_chunks_exact(3))
                .for_each(|(q, o)| {
                    let room = (1.0 - o[0].max(o[1]).max(o[2])) / SATURATION_ROOM;
                    let k = 1.0 + if s > 0.0 { s * room.clamp(0.0, 1.0) } else { s };
                    q[1] *= k;
                    q[2] *= k;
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
        near_black_anchor: near_black,
        exposure,
        shadow_lift,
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
mod lift_tests {
    use super::*;

    /// Processing in row bands must give the same picture as one band over the whole image.
    /// Dark tones of one color never get brighter than bright ones of it, and gray keeps contrast.
    #[test]
    fn a_held_exposure_keeps_the_order_of_tones() {
        let colors = [
            [1.0, 1.0, 1.0],
            [1.0, 0.8, 0.68],
            [1.0, 0.2, 0.1],
            [0.1, 1.0, 0.2],
            [0.1, 0.2, 1.0],
        ];
        let ramp = |f: &dyn Fn([f32; 3]) -> [f32; 3], color: [f32; 3]| -> Vec<[f32; 3]> {
            (0..=1000)
                .map(|i| f(color.map(|c| c * i as f32 / 1000.0)))
                .collect()
        };
        for wanted in [Brighten::Boost(3.0), Brighten::Gamma(0.6)] {
            for part in [0.0, 0.3, 0.7] {
                let held = Held::new(wanted.part(part), wanted, 0.77);
                assert_eq!(held.share, 1.0, "the defaults need no weaker room");
                for color in colors {
                    for q in ramp(&held.px(), color).windows(2) {
                        assert!(luma601(q[1]) >= luma601(q[0]) - 1e-6, "{color:?} {q:?}");
                    }
                }
            }
        }
        // far stronger than the defaults: less for the room instead of a flat or falling curve
        for ev in [4.0, 4.5, 5.0, 5.5, 6.0] {
            for hold in [0.3, 0.5, 0.77] {
                let held = Held::new(Brighten::Boost(0.0), Brighten::Boost(ev), hold);
                assert!(held.share > 0.0 && held.share < 1.0, "{ev} {hold}");
                for q in ramp(&held.px(), [1.0; 3]).windows(2) {
                    assert!(q[1][0] - q[0][0] >= 0.15 * 0.001, "{ev} {hold} {q:?}");
                }
            }
        }
        // a fall between two dark grays, far narrower than 1/256
        let held = Held::new(Brighten::Boost(6.999512), Brighten::Boost(10.0), 0.3);
        for q in (0..=2000)
            .map(|i| i as f32 * 1e-5)
            .collect::<Vec<_>>()
            .windows(2)
        {
            let (a, b) = (held.px()([q[0]; 3])[0], held.px()([q[1]; 3])[0]);
            assert!(b >= a - 1e-6, "{q:?}: {a} {b}");
        }
    }

    #[test]
    fn banded_lift_matches_whole_image() {
        // deterministic pseudo-random grain from the pixel position
        let noise = |x: usize, y: usize, c: usize| {
            let mut v = (x as u32).wrapping_mul(73_856_093)
                ^ (y as u32).wrapping_mul(19_349_663)
                ^ (c as u32).wrapping_mul(83_492_791);
            v ^= v >> 13;
            v = v.wrapping_mul(0x5bd1_e995);
            v ^= v >> 15;
            (v as f32 / u32::MAX as f32) * 0.1
        };
        let img = Rgb32::from_fn(300, 250, |x, y| {
            let base = if x < 150 { 0.1 } else { 0.6 };
            [0, 1, 2].map(|c| base + noise(x, y, c))
        });
        let gain = Gray32::from_fn(30, 25, |x, y| [1.0 + ((x + y) % 7) as f32 * 0.3]);
        let (mut banded, mut whole) = (img.clone(), img);
        apply_lift_in_bands(&mut banded, &gain, 0.2, 16);
        apply_lift_in_bands(&mut whole, &gain, 0.2, 250);
        let diff = banded
            .as_slice()
            .iter()
            .zip(whole.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(diff < 1e-6, "bands differ from the whole image by {diff}");
    }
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
