//! Scan border: the band along the image edge that holds no picture.
//!
//! Scan services straighten and crop the scan; where the rotated frame leaves a gap, they fill it
//! by smearing the outermost pixels outwards (and a sliver of the black mount may remain). The
//! band is a few dozen to ~200 px deep, often only near a corner and stepped like a staircase. It
//! is barely visible in a dark scan, but the exposure boost and shadow lift turn it into coloured
//! streaks. It is no picture, so it is trimmed before the color step (which then also does not
//! measure it).
//!
//! Detection works on the original scan (denoising destroys the evidence): in a smeared band most
//! pixels repeat the one before them across the band, while picture content changes from line to
//! line with the grain. Per edge, split into segments along it, the share of repeated pixels is
//! followed inwards; the band ends where that share falls by a clear step to the level of the
//! picture further in. Clipped white (which repeats too) does not count, black mount slivers do,
//! and a gradual rise towards the edge (vignetting, soft shadows) is not a band. Nor is a stretch
//! of repeats that starts deeper than an outer strip, behind the band and more picture (a dark
//! stripe parallel to the edge), or a stretch that is almost all near-white (hazy sky just below
//! clipping repeats from saturation).
//!
//! The limits below were measured on a private set of real slide scans, the "reference scans".
//!
//! Two passes: a band along one edge also repeats in the corner of the edges next to it (its
//! copied pixels lie side by side there), so the second pass measures each edge without the
//! stretches that the first found trimmed by its neighbours, and without all of a band that is cut
//! at the limit. Outermost lines that are a copy of
//! the next one along the whole edge (a common one-line seam) are trimmed exactly, without the
//! safety margin a band gets.
//!
//! A third pass looks at the corners of each edge that has a band (not one cut at the limit). Where the straightened frame
//! meets the band, the smear often runs out as a thin diagonal wedge or a staircase, deeper than
//! the band but too narrow to move a segment's repeat rate. There the smeared pixels are found
//! one by one (long runs of repeats across or along the edge), and a connected patch of them that
//! touches the band and reaches deeper extends the trim. A corner whose picture repeats as much
//! further in (flat, out-of-focus areas) is left alone, and a patch reaching far beyond the limit
//! is reported instead of trimmed, as is one joined to the band that spreads into that picture
//! while the rest of it is picture. A patch that is almost all near-white is sky, not smear. When
//! a smear extends both edges that meet in a corner, the cheaper cut is taken first and the other
//! edge is measured again without it.

use crate::config::BorderParams;
use phr_imaging::buffer::{Image, Rgb32};
use phr_imaging::color::luma601;
use rayon::prelude::*;
use serde::Serialize;

pub const VERSION: &str = "9";

/// Segments per edge: a band near one corner must not be diluted by the rest of the edge.
const SEGMENTS: usize = 16;
/// Two pixels "repeat" when they differ by less than half an 8-bit step.
const REPEAT: f32 = 0.5 / 255.0;
/// Clipped white repeats without being smeared (burnt-out sky). Black is counted: slivers of the
/// mount are part of the border.
const CLIP_HI: f32 = 253.5 / 255.0;
/// A band repeats this much more often than the picture further in ...
const EXCESS: f64 = 0.25;
/// ... and ends with a drop of at least this much.
const STEP: f64 = 0.2;
/// A band can start behind an outer strip that repeats like picture (16-65 px on the reference
/// scans); if it starts within this many comparison windows (`win`), its drop is measured against
/// the band's own lines, if it has at least `OWN_LINES` of them. Stretches of repeats that start
/// deeper still are not bands (`BAND_START`).
const OUTER_STRIP: usize = 3;
/// Fewer high lines than the smoothing width are two or so duplicated lines or a thin flat stripe,
/// not a band.
///
/// So a smear of fewer lines behind a noisy outer strip is not found, and strip and smear both
/// stay: such a strip is trimmed only through the band behind it (a constant black one repeats and
/// is a band itself). On the test copies (`eval-border`) that leaves a 4-6 px strip with 1-4 lines
/// of smear behind it on 3 of 180 edges at 3400 and 5800 px; the smear cannot be told from the
/// picture there, and no reference scan has a strip without a deeper band behind it.
/// Neither a shorter minimum (two duplicated lines or a thin flat stripe would count) nor a rule
/// for the strip's inner edge (real strips vary in depth along the edge) is worth it for that.
const OWN_LINES: usize = 5;
/// A stretch of high lines is a band only if it starts within this depth (at the reference long
/// edge, scaled with the image; never less than `OUTER_STRIP` windows), as real outer strips are
/// at most ~65 px deep on the reference scans, or if it continues a band after a gap of at most `win`
/// smoothed lines (a staircase dips between its steps; the smoothing hides up to 4 more lines of
/// picture). A stretch that starts deeper, after more picture,
/// is flat picture parallel to the edge (a dark stripe), however sharply it ends: the drop test
/// alone does not reject it on small scans, where `win` is at its floor and so lies inside it.
const BAND_START: f64 = 75.0;
/// Shallower "bands" are the duplicated outermost line seen through the smoothing window: that
/// one is handled exactly (`copied_lines`), not as a band.
const MIN_BAND: usize = 3;
/// An outermost line counts as copied when this share of it repeats the next line.
const COPIED_LINE: f64 = 0.9;
/// Pixels this dark are black, picture or mount; a dark scene is never cut at the limit.
const DARK: f32 = 8.0 / 255.0;
/// Nor is a near-white one (hazy sky just below clipping): it repeats from saturation, not smear.
const NEAR_WHITE: f32 = 248.0 / 255.0;
/// A stretch of high lines whose pixels are at least this share near-white is no band, wherever it
/// ends, and neither is such a corner patch: hazy sky just below clipping repeats from saturation,
/// and where the source is smooth at its pixel scale it ends with a clear drop at the first picture
/// contour (public-domain test copies at 3400 px: 0.90 and more, cut up to the limit). Smear in it
/// would copy near-white over near-white. On the reference scans at full, half and quarter size, bands
/// measured at most 0.80 near-white (0.67 on a high-key slide whose band is green streaks between
/// the mount and white picture) and real corner smears at most 0.77. Unlike the limit rule
/// (dark or near-white over the last window, `band_depth`), this looks at the whole stretch. Sky
/// that forms one stretch with a real band or a black sliver of more than a few lines in front of it
/// is diluted below the share and still cut with it (a known limit).
const WHITE_STRETCH: f64 = 0.85;
/// Largest `max_trim` honoured (the config allows up to 0.1).
const MAX_TRIM_LIMIT: f64 = 0.25;
/// Window sizes below were measured on scans with this long edge and scale with the image.
const REF_LONG_EDGE: f64 = 13644.0;

// Corner pass (pixel sizes at the reference long edge unless noted).
/// Only edges with a band at least this deep get the corner pass.
const CORNER_MIN_BAND: f64 = 20.0;
/// Length of each corner window along the edge, as a share of the long edge.
const CORNER_WINDOW: f64 = 0.08;
/// Depth looked at beyond the limit `n`, ...
const CORNER_DEPTH: f64 = 300.0;
/// ... of which the part from this far beyond `n` is the picture the corner is compared with.
const CORNER_GATE_START: f64 = 50.0;
/// A pixel is smeared when it lies in a run of this many repeated pairs across the edge, ...
const RUN_ACROSS: f64 = 6.0;
/// ... or of this many along it (stairs: each step repeats one value along the edge). Fewer, at
/// the reference size, lets out-of-focus picture through. Both are lengths of the smear, so they
/// scale with the image, ...
const RUN_ALONG: f64 = 8.0;
/// ... but never below this: shorter runs are common in picture by chance (on the reference scans at
/// half size, runs of 3 trimmed picture on two slides; runs of 4 on none).
const MIN_RUN: usize = 4;
/// Smeared area: at least this share of smeared pixels in a box of the band's window size.
const DENSITY: f64 = 0.5;
/// A corner whose picture further in has more smeared area than this is flat picture, not smear
/// (the real corners measured up to ~0.006, flat picture from ~0.03).
///
/// The share is over all of that picture, clipped white included, which never counts as smear. So
/// a corner whose picture further in is clipped passes, and smooth sky next to the band is trimmed
/// as smear when it reaches `CORNER_MIN_GROWTH` deeper (one corner of the test copies at 3400 px,
/// whose patch is only 2 % near-white), unless the patch is almost all near-white (`WHITE_STRETCH`). Leaving such corners alone would
/// drop the real smears of high-key slides, whose compared picture is all clipped too.
const CORNER_GATE: f64 = 0.01;
/// A corner skipped as flat is reported as a deep smear instead when the smear connected to the band
/// reaches beyond the reach, makes up at least this share of the smeared area further in, ...
const DEEP_JOINED: f64 = 0.1;
/// ... and that area is mostly picture: below this share smeared (a flat sky or a dark field next
/// to the band smears far more; the reference scan with such a smear: 0.06).
const DEEP_FLAT_MAX: f64 = 0.1;
/// A corner extends the trim only by at least this much: below that it is the band's own fringe
/// (the reference scans: fringes grew 10 px, the shallowest real corner smear 13 px).
const CORNER_MIN_GROWTH: f64 = 12.0;
/// ... and never below this on small images (the fringe's chance runs).
const CORNER_MIN_GROWTH_FLOOR: usize = 8;
/// A corner smear is trimmed up to this far beyond the limit (share of the long edge), deeper
/// ones are reported.
const CORNER_REACH: f64 = 0.0025;

/// Pixels to trim from each edge.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
pub struct Trim {
    pub top: usize,
    pub bottom: usize,
    pub left: usize,
    pub right: usize,
}

impl Trim {
    pub fn is_empty(&self) -> bool {
        *self == Trim::default()
    }

    /// (x0, y0, width, height) of what remains of a `w` x `h` image.
    pub fn rect(&self, w: usize, h: usize) -> (usize, usize, usize, usize) {
        (
            self.left,
            self.top,
            w - self.left - self.right,
            h - self.top - self.bottom,
        )
    }

    pub fn apply<T: Copy + Default + Send + Sync, const C: usize>(
        &self,
        img: &Image<T, C>,
    ) -> Image<T, C> {
        let (w, h) = img.dims();
        let (x0, y0, cw, ch) = self.rect(w, h);
        img.crop(x0, y0, cw, ch)
    }

    /// Same as `apply`, reusing the buffer (no second full-size image while cropping).
    pub fn apply_owned<T: Copy + Default + Send + Sync, const C: usize>(
        &self,
        img: Image<T, C>,
    ) -> Image<T, C> {
        if self.is_empty() {
            return img;
        }
        let (w, h) = img.dims();
        let (x0, y0, cw, ch) = self.rect(w, h);
        let mut data = img.into_vec();
        for y in 0..ch {
            let src = ((y0 + y) * w + x0) * C;
            data.copy_within(src..src + cw * C, y * cw * C);
        }
        data.truncate(cw * ch * C);
        data.shrink_to_fit();
        Image::from_vec(cw, ch, data).expect("cropped size")
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BorderMetrics {
    pub trim_px: Trim,
    /// What the band alone trims, before the corner pass.
    pub band_px: Trim,
    /// Corners that extended the trim or were left alone (flat picture, or a smear beyond the
    /// reach).
    pub corners: Vec<CornerMetrics>,
    pub size_before: [usize; 2],
    pub size_after: [usize; 2],
}

impl BorderMetrics {
    pub fn new(trim: Trim, w: usize, h: usize) -> Self {
        let (_, _, cw, ch) = trim.rect(w, h);
        Self {
            trim_px: trim,
            band_px: trim,
            corners: Vec::new(),
            size_before: [w, h],
            size_after: [cw, ch],
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CornerMetrics {
    pub edge: &'static str,
    pub corner: &'static str,
    /// How deep the smear reaches (the trim adds the margin); `None` when skipped as flat.
    pub depth_px: Option<usize>,
    /// "flat": the picture further in repeats as much; "deep": beyond the reach (or spreading
    /// from the band into the picture further in), not trimmed.
    pub skipped: Option<&'static str>,
}

/// Outcome of one corner.
enum Corner {
    Smear(usize),
    Flat,
    Deep(usize),
}

type At<'a> = dyn Fn(usize, usize) -> f32 + Sync + 'a;

/// Whether the pixel pair counts (clipped white repeats without being smeared) and repeats.
#[inline]
fn pair(a: f32, b: f32) -> (bool, bool) {
    (a < CLIP_HI || b < CLIP_HI, (a - b).abs() < REPEAT)
}

/// One segment of an edge, per depth: the repeat rate (`None` where too few pixels count, mostly
/// clipped white) and the share of dark or near-white pixels.
struct Profile {
    rate: Vec<Option<f64>>,
    pale: Vec<f64>,
    white: Vec<f64>,
}

/// Profiles of the segments of positions `lo..hi` along one edge. `at(d, i)`: luma at depth `d`
/// from the edge, position `i` along it.
fn profiles(at: &At, lo: usize, hi: usize, depths: usize) -> Vec<Profile> {
    let along = hi - lo;
    (0..SEGMENTS)
        .into_par_iter()
        .map(|s| {
            let (i0, i1) = (lo + s * along / SEGMENTS, lo + (s + 1) * along / SEGMENTS);
            let min_count = ((i1 - i0) / 4).max(1);
            let (rate, (pale, white)): (Vec<_>, (Vec<_>, Vec<_>)) = (0..depths)
                .map(|d| {
                    let (mut count, mut rep, mut pale, mut white) =
                        (0usize, 0usize, 0usize, 0usize);
                    for i in i0..i1 {
                        let a = at(d, i);
                        let (counts, repeats) = pair(a, at(d + 1, i));
                        count += usize::from(counts);
                        rep += usize::from(counts && repeats);
                        pale += usize::from(a <= DARK || a >= NEAR_WHITE);
                        white += usize::from(a >= NEAR_WHITE);
                    }
                    let len = (i1 - i0).max(1) as f64;
                    (
                        (count >= min_count).then(|| rep as f64 / count as f64),
                        (pale as f64 / len, white as f64 / len),
                    )
                })
                .unzip();
            Profile { rate, pale, white }
        })
        .collect()
}

/// Outermost lines that repeat the next one along the whole edge (positions `lo..hi`). If all
/// `max` lines do, it is no seam but a flat picture, or a band, which `band_depth` finds.
fn copied_lines(at: &At, lo: usize, hi: usize, max: usize) -> usize {
    let n = (0..max)
        .take_while(|&d| {
            let (mut count, mut rep) = (0usize, 0usize);
            for i in lo..hi {
                let (counts, repeats) = pair(at(d, i), at(d + 1, i));
                count += usize::from(counts);
                rep += usize::from(counts && repeats);
            }
            count > 0 && rep as f64 >= COPIED_LINE * count as f64
        })
        .count();
    if n == max { 0 } else { n }
}

/// The picture's own repeat rate in a segment: median over the lines beyond the searched depth.
fn level(p: &Profile, n: usize) -> Option<f64> {
    median_of(p.rate[n..].iter().flatten().copied().collect())
}

fn median_of(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    (!v.is_empty()).then(|| v[v.len() / 2])
}

/// Depth of the band in one segment: the deepest line of a band's stretch (one that starts near
/// the edge or continues a band, `BAND_START`) that repeats far more than the picture and is
/// followed by a clear drop. A segment that is a near-perfect copy all the way to the limit
/// `n` is a band deeper than that: `n` (unless it is dark or near-white: black picture or mount,
/// hazy sky). Smooth,
/// out-of-focus picture repeats a lot too (up to ~0.7 over such a depth on the reference scans),
/// so only near-perfect copies count here.
fn band_depth(p: &Profile, level: f64, n: usize, win: usize, start_max: usize) -> usize {
    let r: Vec<f64> = p.rate.iter().map(|v| v.unwrap_or(level)).collect();
    let mean = |a: usize, b: usize| {
        let b = b.min(r.len()).max(a + 1);
        r[a..b].iter().sum::<f64>() / (b - a) as f64
    };
    let lim = n.saturating_sub(win);
    let pale = p.pale[lim..n].iter().sum::<f64>() / (n - lim).max(1) as f64;
    if mean(lim, n) >= COPIED_LINE && mean(0, n) >= COPIED_LINE && pale < 0.5 {
        return n;
    }
    // smoothed over 5 lines, as the band's own repeat rate is noisy
    let high: Vec<bool> = (0..n)
        .map(|d| mean(d.saturating_sub(2), d + 3) > level + EXCESS)
        .collect();
    // first line of the stretch of high lines that ends at each line
    let mut start = vec![0; n];
    for d in 1..n {
        start[d] = if high[d - 1] { start[d - 1] } else { d };
    }
    // whether each high line belongs to a band's stretch: one that starts near the edge or
    // follows a band's stretch closely
    let mut band = vec![false; n];
    let mut band_end = None;
    for d in (0..n).filter(|&d| high[d]) {
        band[d] = if start[d] < d {
            band[d - 1]
        } else {
            d <= start_max || band_end.is_some_and(|e: usize| d - e <= win)
        };
        if band[d] {
            band_end = Some(d + 1);
        }
    }
    (0..n)
        .rev()
        .find(|&d| {
            // a band behind an outer strip is compared with its own lines only, not the strip's
            let from = if start[d] <= OUTER_STRIP * win && d + 1 - start[d] >= OWN_LINES {
                d.saturating_sub(win).max(start[d])
            } else {
                d.saturating_sub(win)
            };
            band[d]
                && !near_white(p, start[d], d + 1)
                && mean(from, d.saturating_sub(2).max(1)) - mean(d + 3, d + win + 1) >= STEP
        })
        .map_or(0, |d| d + 1)
}

/// Whether lines `a..b` of a segment are sky rather than a band: at least `WHITE_STRETCH` of their
/// pixels are near-white. Dark pixels count against it: a black wedge or mount sliver is smear
/// evidence (one reference scan has a black wedge between near-white highlights).
fn near_white(p: &Profile, a: usize, b: usize) -> bool {
    p.white[a..b].iter().sum::<f64>() >= WHITE_STRETCH * (b - a) as f64
}

/// How deep a band that is cut at the limit `n` really reaches (positions `lo..hi` along the
/// edge, looking up to depth `cap`): the deepest line where a segment that copies near-perfectly
/// up to the limit still does so. Its neighbours must leave all of it out, not only the trimmed
/// part: the band's lines are flat along the neighbouring edge, so chance repeats between them
/// count for the whole segment at once and look like steps of a band.
fn reach_beyond_limit(at: &At, lo: usize, hi: usize, g: &Geometry, cap: usize) -> usize {
    if cap <= g.n {
        return g.n;
    }
    let lim = g.n.saturating_sub(g.win);
    profiles(at, lo, hi, cap)
        .iter()
        .filter_map(|p| {
            let r: Vec<f64> = p.rate.iter().map(|v| v.unwrap_or(0.0)).collect();
            let mean = |a: usize, b: usize| r[a..b].iter().sum::<f64>() / (b - a).max(1) as f64;
            // dark or near-white segments repeat without being smeared, as in `band_depth`
            let pale = p.pale[lim..g.n].iter().sum::<f64>() / (g.n - lim).max(1) as f64;
            (mean(lim, g.n) >= COPIED_LINE && pale < 0.5).then(|| {
                match (g.n..cap).find(|&d| mean(d, (d + g.win).min(cap)) < COPIED_LINE) {
                    // the copies end at the limit
                    Some(d) if d == g.n => g.n,
                    // the last copied line lies inside the first window that drops
                    Some(d) => (d + g.win).min(cap),
                    None => cap,
                }
            })
        })
        .max()
        .unwrap_or(g.n)
}

struct Geometry {
    n: usize,
    base: usize,
    win: usize,
    margin: usize,
    /// Deepest start of a band's stretch (`BAND_START`).
    start_max: usize,
}

/// Trim depth of each edge (top, bottom, left, right); `ranges` are the positions along each edge
/// to look at.
fn pass(
    edges: &[(&str, Box<At>, usize); 4],
    ranges: [(usize, usize); 4],
    g: &Geometry,
) -> [usize; 4] {
    let prof: Vec<Vec<Profile>> = edges
        .iter()
        .zip(ranges)
        .map(|((_, at, _), (lo, hi))| profiles(at.as_ref(), lo, hi, g.n + g.base))
        .collect();
    // a segment that is all clipped white further in (burnt-out sky) has no level of its own:
    // the edge's, else the whole image's is used
    let levels: Vec<Vec<Option<f64>>> = prof
        .iter()
        .map(|e| e.iter().map(|r| level(r, g.n)).collect())
        .collect();
    let image_level = median_of(levels.iter().flatten().flatten().copied().collect());
    let mut out = [0; 4];
    for (k, ((((_, at, _), segs), lv), (lo, hi))) in
        edges.iter().zip(&prof).zip(&levels).zip(ranges).enumerate()
    {
        let edge_level = median_of(lv.iter().flatten().copied().collect()).or(image_level);
        let band = segs
            .iter()
            .zip(lv)
            .filter_map(|(p, l)| {
                l.or(edge_level)
                    .map(|l| band_depth(p, l, g.n, g.win, g.start_max))
            })
            .max()
            .unwrap_or(0);
        let copied = copied_lines(at.as_ref(), lo, hi, g.win).min(g.n);
        // the smoothing makes one or two copied lines look up to two lines deeper
        let seam = (1..MIN_BAND).contains(&copied) && band <= copied + 2;
        let band = if band >= MIN_BAND && !seam {
            (band + g.margin).min(g.n)
        } else {
            0
        };
        out[k] = band.max(copied);
    }
    out
}

/// `eq[k]`: pixels `k` and the next one (down a column if `by_rows`, else along a row) repeat.
/// Marks the pixels of runs of at least `min` such pairs. `eq` is row-major `rows` x `cols`.
fn long_runs(eq: &[bool], rows: usize, cols: usize, by_rows: bool, min: usize) -> Vec<bool> {
    let mut out = vec![false; eq.len()];
    let (lines, len) = if by_rows { (cols, rows) } else { (rows, cols) };
    let idx = |line: usize, k: usize| {
        if by_rows {
            k * cols + line
        } else {
            line * cols + k
        }
    };
    for line in 0..lines {
        let mut k = 0;
        while k < len {
            if !eq[idx(line, k)] {
                k += 1;
                continue;
            }
            let start = k;
            while k < len && eq[idx(line, k)] {
                k += 1;
            }
            if k - start >= min {
                // both pixels of each repeated pair
                for j in start..(k + 1).min(len) {
                    out[idx(line, j)] = true;
                }
            }
        }
    }
    out
}

/// Corner geometry, in pixels.
struct CornerGeometry {
    /// Corner window length along the edge.
    len: usize,
    /// Depth looked at.
    depth: usize,
    /// First row of the comparison picture.
    gate: usize,
    /// Density box size (odd).
    boxw: usize,
    run_across: usize,
    run_along: usize,
    min_growth: usize,
    reach: usize,
}

/// The smear in one corner of an edge: positions `i0..i0 + c.len` along it, of which the
/// `excluded` ones at either end (the neighbours' trims) do not count; `t` is the band trim.
fn corner(
    at: &At,
    i0: usize,
    excluded: (usize, usize),
    t: usize,
    margin: usize,
    c: &CornerGeometry,
) -> Option<Corner> {
    let (rows, cols) = (c.depth, c.len);
    if c.gate >= rows || cols == 0 {
        return None;
    }
    let y: Vec<f32> = (0..rows)
        .flat_map(|d| (0..cols).map(move |j| (d, j)))
        .map(|(d, j)| at(d, i0 + j))
        .collect();
    let clip: Vec<bool> = y.iter().map(|&v| v >= CLIP_HI).collect();
    let eq = |a: usize, b: usize| (y[a] - y[b]).abs() < REPEAT && !(clip[a] && clip[b]);
    // the excluded columns must not make a run of what remains
    let (ex0, ex1) = excluded;
    let kept = |j: usize| j >= ex0 && j + ex1 < cols;
    let across: Vec<bool> = (0..rows * cols)
        .map(|k| k / cols + 1 < rows && kept(k % cols) && eq(k, k + cols))
        .collect();
    let along: Vec<bool> = (0..rows * cols)
        .map(|k| kept(k % cols) && kept(k % cols + 1) && eq(k, k + 1))
        .collect();
    let ra = long_runs(&across, rows, cols, true, c.run_across);
    let rl = long_runs(&along, rows, cols, false, c.run_along);
    let m: Vec<u32> = (0..rows * cols)
        .map(|k| u32::from((ra[k] || rl[k]) && !clip[k]))
        .collect();
    // box mean through an integral image, over the part of the box inside the window
    let mut sum = vec![0u32; (rows + 1) * (cols + 1)];
    for d in 0..rows {
        for j in 0..cols {
            sum[(d + 1) * (cols + 1) + j + 1] =
                m[d * cols + j] + sum[d * (cols + 1) + j + 1] + sum[(d + 1) * (cols + 1) + j]
                    - sum[d * (cols + 1) + j];
        }
    }
    let r = c.boxw / 2;
    let (lo, hi) = (ex0, cols.saturating_sub(ex1));
    if lo >= hi {
        return None;
    }
    // the excluded columns count neither as smear nor in the box
    let f: Vec<bool> = (0..rows * cols)
        .map(|k| {
            let (d, j) = (k / cols, k % cols);
            if j < lo || j >= hi {
                return false;
            }
            let (d0, d1) = (d.saturating_sub(r), (d + r + 1).min(rows));
            let (j0, j1) = (j.saturating_sub(r).max(lo), (j + r + 1).min(hi));
            let s = sum[d1 * (cols + 1) + j1] + sum[d0 * (cols + 1) + j0]
                - sum[d0 * (cols + 1) + j1]
                - sum[d1 * (cols + 1) + j0];
            f64::from(s) >= DENSITY * ((d1 - d0) * (j1 - j0)) as f64
        })
        .collect();
    // smeared area connected (4-neighbours) to the band
    let seed_rows = t.saturating_sub(margin);
    let mut seen = vec![false; rows * cols];
    let mut stack: Vec<usize> = (0..seed_rows.min(rows) * cols).filter(|&k| f[k]).collect();
    for &k in &stack {
        seen[k] = true;
    }
    let mut deepest = None;
    while let Some(k) = stack.pop() {
        let (d, j) = (k / cols, k % cols);
        deepest = deepest.max(Some(d));
        let mut visit = |n: usize| {
            if f[n] && !seen[n] {
                seen[n] = true;
                stack.push(n);
            }
        };
        if d > 0 {
            visit(k - cols);
        }
        if d + 1 < rows {
            visit(k + cols);
        }
        if j > 0 {
            visit(k - 1);
        }
        if j + 1 < cols {
            visit(k + 1);
        }
    }
    let gate = f[c.gate * cols..].iter().filter(|&&v| v).count();
    let flat = gate as f64 / ((rows - c.gate) * (hi - lo)) as f64;
    if flat > CORNER_GATE {
        // a smear joined to the band that spreads into the compared picture (which starts beyond
        // the reach) is reported as deep, if the rest of that picture repeats little and the smear
        // makes a fair share of its smeared area
        let joined = (c.gate * cols..rows * cols)
            .filter(|&k| f[k] && seen[k])
            .count();
        return Some(match deepest {
            Some(d) if flat < DEEP_FLAT_MAX && joined as f64 >= DEEP_JOINED * gate as f64 => {
                Corner::Deep(d + 1)
            }
            _ => Corner::Flat,
        });
    }
    let ne = deepest? + 1;
    // the smeared area connected to the band beyond its seed rows: near-white sky next to the band,
    // as in `near_white`
    let (grown, white) = (seed_rows.min(rows) * cols..rows * cols)
        .filter(|&k| seen[k])
        .fold((0usize, 0usize), |(g, w), k| {
            (g + 1, w + usize::from(y[k] >= NEAR_WHITE))
        });
    if ne < t + c.min_growth || (grown > 0 && white as f64 >= WHITE_STRETCH * grown as f64) {
        None
    } else if ne > c.reach {
        Some(Corner::Deep(ne))
    } else {
        Some(Corner::Smear(ne))
    }
}

/// Find the scan border band on each edge of `img` (the original scan, orientation applied).
pub fn detect(img: &Rgb32, p: &BorderParams) -> (Trim, BorderMetrics, Vec<String>) {
    let (w, h) = img.dims();
    let long = w.max(h) as f64;
    let s = long / REF_LONG_EDGE;
    let frac = if p.max_trim.is_finite() {
        p.max_trim.clamp(0.0, MAX_TRIM_LIMIT)
    } else {
        0.0
    };
    let win = ((15.0 * s) as usize).max(5);
    let g = Geometry {
        n: (frac * long) as usize,
        base: ((100.0 * s) as usize).max(20),
        win,
        margin: (7.0 * s).ceil() as usize,
        start_max: ((BAND_START * s) as usize).max(OUTER_STRIP * win),
    };
    let mut warnings = Vec::new();
    let mut trim = Trim::default();
    let mut d_band = [0; 4];
    let mut corners = Vec::new();
    if g.n > 0 && 2 * (g.n + g.base + 1) < w.min(h) {
        let px = img.as_slice();
        let y = move |x: usize, yy: usize| {
            let o = (yy * w + x) * 3;
            luma601([px[o], px[o + 1], px[o + 2]])
        };
        let edges: [(&str, Box<At>, usize); 4] = [
            ("top", Box::new(move |d, i| y(i, d)), w),
            ("bottom", Box::new(move |d, i| y(i, h - 1 - d)), w),
            ("left", Box::new(y), h),
            ("right", Box::new(move |d, i| y(w - 1 - d, i)), h),
        ];
        let full = [(0, w), (0, w), (0, h), (0, h)];
        let first = pass(&edges, full, &g);
        let at_limit = |d: usize| d > 0 && d + g.win >= g.n;
        // how far the bands cut at the limit really reach
        let mut reach = [0; 4];
        for k in (0..4).filter(|&k| at_limit(first[k])) {
            let (lo, hi) = full[k];
            // at most a quarter of the short side: the neighbours keep at least half their
            // length
            reach[k] = reach_beyond_limit(edges[k].1.as_ref(), lo, hi, &g, w.min(h) / 4);
        }
        // second pass: each edge without the corners its neighbours trim (all of a band that is
        // cut at the limit)
        let [t, b, l, r] = [0, 1, 2, 3].map(|k| first[k].max(reach[k]));
        let d = pass(&edges, [(l, w - r), (l, w - r), (t, h - b), (t, h - b)], &g);
        // the corner pass leaves out a band's full reach only where it is still at the limit
        let reach = [0, 1, 2, 3].map(|k| if at_limit(d[k]) { reach[k] } else { 0 });
        for ((name, _, _), &d) in edges.iter().zip(&d) {
            if at_limit(d) {
                warnings.push(format!(
                    "scan border on the {name} edge reaches the limit ({} px, max_trim): trimmed {d} px, check the edge",
                    g.n
                ));
            }
        }
        d_band = d;
        let mut band = d;
        // third pass: the corners of each edge with a band
        const NAMES: [[&str; 2]; 4] = [
            ["top-left", "top-right"],
            ["bottom-left", "bottom-right"],
            ["top-left", "bottom-left"],
            ["top-right", "bottom-right"],
        ];
        let cut = |k: usize| {
            let across = if k < 2 { h } else { w };
            CornerGeometry {
                len: ((CORNER_WINDOW * long) as usize).min(edges[k].2),
                depth: (g.n + (CORNER_DEPTH * s) as usize).min(across - 1),
                gate: g.n + (CORNER_GATE_START * s) as usize,
                boxw: ((15.0 * s) as usize).max(5) | 1,
                run_across: ((RUN_ACROSS * s).round() as usize).max(MIN_RUN),
                run_along: ((RUN_ALONG * s).round() as usize).max(MIN_RUN),
                min_growth: ((CORNER_MIN_GROWTH * s).ceil() as usize).max(CORNER_MIN_GROWTH_FLOOR),
                reach: g.n + (CORNER_REACH * long) as usize,
            }
        };
        // both corners of edge `k`, without what the neighbours trim (`trims`) at either end
        let run = |k: usize, trims: &[usize; 4]| -> [Option<Corner>; 2] {
            let c = cut(k);
            let (ns, ne) = if k < 2 {
                (trims[2].max(reach[2]), trims[3].max(reach[3]))
            } else {
                (trims[0].max(reach[0]), trims[1].max(reach[1]))
            };
            let at = edges[k].1.as_ref();
            // on a narrow image a window also reaches into what the neighbour at its far end trims
            let rest = edges[k].2 - c.len;
            let (far_s, far_e) = (ns.saturating_sub(rest), ne.saturating_sub(rest));
            let (a, b) = rayon::join(
                || corner(at, 0, (ns, far_e), d[k], g.margin, &c),
                || corner(at, rest, (far_s, ne), d[k], g.margin, &c),
            );
            [a, b]
        };
        // depth with the safety margin, which must not go beyond the reach either
        let with_margin = |k: usize, ne: usize| (ne + g.margin).min(cut(k).reach);
        let grown = |k: usize, cs: &[Option<Corner>; 2]| {
            cs.iter()
                .filter_map(|c| match c {
                    Some(Corner::Smear(ne)) => Some(with_margin(k, *ne)),
                    _ => None,
                })
                .fold(d[k], usize::max)
        };
        // edges with a band, but not one cut at the limit (its depth is unknown)
        let eligible: Vec<usize> = (0..4)
            .filter(|&k| d[k] >= MIN_BAND && d[k] as f64 >= CORNER_MIN_BAND * s && !at_limit(d[k]))
            .collect();
        let mut found: Vec<(usize, [Option<Corner>; 2])> =
            eligible.par_iter().map(|&k| (k, run(k, &d))).collect();
        // One smear in a corner can extend both edges that meet there, while the cut of one of
        // them already removes it. The cheaper cut (fewer pixels) is taken first; each further
        // edge is measured again without what the edges taken before it trim.
        let mut order: Vec<usize> = (0..found.len())
            .filter(|&i| grown(found[i].0, &found[i].1) > d[found[i].0])
            .collect();
        order.sort_by_key(|&i| {
            let k = found[i].0;
            (grown(k, &found[i].1) - d[k]) * edges[k].2
        });
        let mut taken = d;
        for i in order {
            let k = found[i].0;
            let neighbours = if k < 2 { [2, 3] } else { [0, 1] };
            if neighbours.iter().any(|&n| taken[n] > d[n]) {
                found[i].1 = run(k, &taken);
            }
            taken[k] = grown(k, &found[i].1);
        }
        // a corner that was only reported may be gone or reach less deep without what a neighbour
        // trims by now
        for (k, cs) in &mut found {
            let neighbours = if *k < 2 { [2, 3] } else { [0, 1] };
            if neighbours.iter().any(|&n| taken[n] > d[n]) {
                for (c, again) in cs.iter_mut().zip(run(*k, &taken)) {
                    if matches!(c, Some(Corner::Flat | Corner::Deep(_)))
                        && !matches!(again, Some(Corner::Smear(_)))
                    {
                        *c = again;
                    }
                }
            }
        }
        let found: Vec<(usize, usize, Option<Corner>)> = found
            .into_iter()
            .flat_map(|(k, [a, b])| [(k, 0, a), (k, 1, b)])
            .collect();
        for (k, end, c) in found {
            let (edge, name) = (edges[k].0, NAMES[k][end]);
            let (depth_px, skipped) = match c {
                None => continue,
                Some(Corner::Smear(ne)) => {
                    band[k] = band[k].max(with_margin(k, ne));
                    (Some(ne), None)
                }
                Some(Corner::Flat) => (None, Some("flat")),
                Some(Corner::Deep(ne)) => {
                    warnings.push(format!(
                        "smear on the {edge} edge near the {name} corner reaches {}{ne} px, deeper than {} px: not trimmed, check the corner",
                        // the smear may run on beyond the corner window
                        if ne >= cut(k).depth { "at least " } else { "" },
                        cut(k).reach
                    ));
                    (Some(ne), Some("deep"))
                }
            };
            corners.push(CornerMetrics {
                edge,
                corner: name,
                depth_px,
                skipped,
            });
        }
        trim = to_trim(band);
    }
    let mut m = BorderMetrics::new(trim, w, h);
    m.band_px = to_trim(d_band);
    m.corners = corners;
    (trim, m, warnings)
}

fn to_trim(d: [usize; 4]) -> Trim {
    Trim {
        top: d[0],
        bottom: d[1],
        left: d[2],
        right: d[3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_neighbour_trims_does_not_count_as_smear() {
        let c = CornerGeometry {
            len: 96,
            depth: 200,
            gate: 120,
            boxw: 5,
            run_across: 4,
            run_along: 8,
            min_growth: 8,
            reach: 100,
        };
        // picture without repeats, except rows that are flat from column `from` on
        let flat_from = |from: usize| {
            move |d: usize, i: usize| {
                let j = if d < 80 && i >= from { from } else { i };
                ((d * 37 + j * 53) % 101) as f32 / 128.0
            }
        };
        let excluded = (90, 0);
        // six flat columns remain: fewer than a run, whatever the neighbour cuts off beside them
        assert!(corner(&flat_from(90), 0, excluded, 4, 1, &c).is_none());
        assert!(corner(&flat_from(60), 0, excluded, 4, 1, &c).is_none());
        // a long enough run in what remains is smear
        assert!(matches!(
            corner(&flat_from(60), 0, (70, 0), 4, 1, &c),
            Some(Corner::Smear(_))
        ));
    }
}
