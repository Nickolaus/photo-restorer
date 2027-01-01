//! Behaviour of the restoration steps on synthetic images.

use phr_core::config::{
    BorderParams, ColorParams, DenoiseParams, DustParams, LevelsMode, NeutralizeMode, Polarity,
};
use phr_core::ports::Face;
use phr_core::steps::{border, color, denoise, dust};
use phr_core::units::RefPx;
use phr_imaging::buffer::{Mask, Rgb8, Rgb32};
use phr_imaging::ccl::connected_components;
use phr_imaging::draw::draw_text;
use phr_imaging::filter::gaussian_blur;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-12), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() * (hi - lo) as f64) as usize
    }
}

/// Gradient scene with a red block (edges) and dark-blue lettering, plus mild noise.
fn scene(w: usize, h: usize, seed: u64) -> Rgb32 {
    scene_n(w, h, seed, 0.01)
}

fn scene_n(w: usize, h: usize, seed: u64, noise: f32) -> Rgb32 {
    let mut rng = Rng(seed * 7919 + 1);
    let mut text = Rgb8::new(w, h);
    draw_text(
        &mut text,
        (w as f64 * 0.55) as isize,
        (h as f64 * 0.38) as isize,
        "TEXT",
        8,
        [255, 255, 255],
    );
    let mut img = Rgb32::from_fn(w, h, |x, y| {
        let (xf, yf) = (x as f32 / w as f32, y as f32 / h as f32);
        let mut p = [0.3 + 0.4 * xf, 0.35 + 0.3 * yf, 0.5 - 0.2 * xf];
        if (100..=300).contains(&x) && (100..=400).contains(&y) {
            p = [0.8, 0.2, 0.2];
        }
        if text.px(x, y)[0] > 0 {
            p = [0.05, 0.05, 0.3];
        }
        p
    });
    for v in img.as_mut_slice() {
        *v = (*v + noise * rng.normal() as f32).clamp(0.0, 1.0);
    }
    img
}

/// Darkened discs on flat areas; returns the image and the ground-truth mask.
fn add_dust(img: &Rgb32, n: usize, seed: u64) -> (Rgb32, Mask) {
    let mut rng = Rng(seed * 31 + 5);
    let (w, h) = img.dims();
    let mut out = img.clone();
    let mut gt = Mask::new(w, h);
    let mut placed = 0;
    while placed < n {
        let (cy, cx) = (rng.int(20, h - 20), rng.int(20, w - 20));
        if (90..310).contains(&cx) || (480..760).contains(&cx) {
            continue; // keep test dust on flat areas
        }
        let r = rng.int(2, 6) as isize;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    let (x, y) = ((cx as isize + dx) as usize, (cy as isize + dy) as usize);
                    let p = out.px(x, y);
                    out.set_px(x, y, p.map(|v| v * 0.3));
                    gt.set(x, y, true);
                }
            }
        }
        placed += 1;
    }
    (out, gt)
}

#[test]
fn dust_detects_specks_but_not_text_or_edges() {
    let (img, gt) = add_dust(&scene(900, 600, 0), 15, 1);
    let p = DustParams {
        reference_long_edge: 900.0,
        ..Default::default()
    };
    let (mask, metrics, _) = dust::detect(&img, &p, None);
    let cc = connected_components(&gt);
    let mut found = std::collections::HashSet::new();
    for (i, (&g, &m)) in gt.as_slice().iter().zip(mask.as_slice()).enumerate() {
        if g && m {
            found.insert(cc.labels.as_slice()[i]);
        }
    }
    assert!(
        found.len() as f64 >= 0.8 * cc.count() as f64,
        "{} of {}: {metrics:?}",
        found.len(),
        cc.count()
    );
    let mut hits = 0;
    let mut total = 0;
    for y in 200..320 {
        for x in 490..760 {
            total += 1;
            hits += mask.get(x, y) as usize;
        }
    }
    assert!(
        (hits as f64 / total as f64) < 0.01,
        "lettering must not be treated as dust"
    );
}

#[test]
fn inside_faces_only_unmistakable_dust_is_removed() {
    let mut img = grainy_grey(900, 600, 0.6, 5);
    disc(&mut img, 300, 300, 4, 0.87); // faint
    disc(&mut img, 600, 300, 4, 0.4); // unmistakable
    let p = DustParams {
        reference_long_edge: 900.0,
        ..Default::default()
    };
    let found = |protect: Option<&Mask>| {
        let m = dust::detect(&img, &p, protect).0;
        (m.get(300, 300), m.get(600, 300))
    };
    assert_eq!(found(None), (true, true));
    let face = Mask::filled(900, 600, [true]);
    assert_eq!(found(Some(&face)), (false, true));
}

#[test]
fn a_face_box_does_not_let_a_part_of_an_oversized_line_through() {
    let mut img = Rgb32::filled(900, 600, [0.6; 3]);
    for y in 300..303 {
        for x in 50..850 {
            img.set_px(x, y, [0.18; 3]);
        }
    }
    let p = DustParams {
        reference_long_edge: 900.0,
        ..Default::default()
    };
    let face = Mask::from_fn(900, 600, |x, y| {
        [(350..550).contains(&x) && (200..400).contains(&y)]
    });
    assert!(
        !dust::detect(&img, &p, None).0.any(),
        "longer than max_length_px"
    );
    assert!(!dust::detect(&img, &p, Some(&face)).0.any());
}

#[test]
fn growing_the_mask_does_not_reach_into_a_face() {
    let mut img = grainy_grey(900, 600, 0.6, 6);
    disc(&mut img, 300, 300, 4, 0.4);
    let p = DustParams {
        reference_long_edge: 900.0,
        ..Default::default()
    };
    let (free, _, _) = dust::detect(&img, &p, None);
    assert!(free.get(305, 300), "the mask is grown beyond the speck");
    let face = Mask::from_fn(900, 600, |x, _| [x >= 305]);
    let (m, metrics, _) = dust::detect(&img, &p, Some(&face));
    assert!(m.get(300, 300) && !m.and(&face).any(), "{metrics:?}");
    // nor from the gap between two faces
    let faces = Mask::from_fn(900, 600, |x, _| [(100..200).contains(&x) || x >= 305]);
    let (m, metrics, _) = dust::detect(&img, &p, Some(&faces));
    assert!(m.get(300, 300) && !m.and(&faces).any(), "{metrics:?}");
}

/// Flat grey with grain, sharp dark discs (dust on the film) and soft dark Gaussian blobs (an
/// out-of-focus detail) on a grid; returns the image and the grid cells of each kind.
fn sharp_and_soft() -> (Rgb32, Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let (w, h) = (1200, 800);
    let mut rng = Rng(42);
    let mut img = Rgb32::from_fn(w, h, |_, _| [0.6, 0.6, 0.6]);
    for v in img.as_mut_slice() {
        *v = (*v + 0.01 * rng.normal() as f32).clamp(0.0, 1.0);
    }
    let (mut sharp, mut soft) = (Vec::new(), Vec::new());
    for gy in 0..6 {
        for gx in 0..8 {
            let (cx, cy) = (75 + gx * 150, 70 + gy * 130);
            if (gx + gy) % 5 == 0 {
                soft.push((cx, cy));
                for y in cy - 30..cy + 30 {
                    for x in cx - 30..cx + 30 {
                        let d2 = ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2))
                            / (2.0 * 5.0 * 5.0);
                        let p = img.px(x, y);
                        img.set_px(x, y, p.map(|v| v * (1.0 - 0.6 * (-d2).exp())));
                    }
                }
            } else {
                sharp.push((cx, cy));
                let r = 2 + (gx + gy) % 4;
                for y in cy - r..=cy + r {
                    for x in cx - r..=cx + r {
                        if (x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2)) <= r * r {
                            let p = img.px(x, y);
                            img.set_px(x, y, p.map(|v| v * 0.4));
                        }
                    }
                }
            }
        }
    }
    (img, sharp, soft)
}

#[test]
fn sharpness_filter_drops_soft_blobs_but_keeps_sharp_dust() {
    let (img, sharp, soft) = sharp_and_soft();
    let hit = |mask: &Mask, cells: &[(usize, usize)]| {
        cells.iter().filter(|&&(x, y)| mask.get(x, y)).count()
    };
    let base = DustParams {
        reference_long_edge: 1200.0,
        max_edge_width_ratio: 0.0,
        ..Default::default()
    };
    let (off, m_off, _) = dust::detect(&img, &base, None);
    assert!(
        hit(&off, &soft) >= soft.len() - 1,
        "soft blobs must be candidates: {m_off:?}"
    );
    let p = DustParams {
        max_edge_width_ratio: 2.0,
        ..base
    };
    let (on, m_on, _) = dust::detect(&img, &p, None);
    assert_eq!(
        hit(&on, &sharp),
        hit(&off, &sharp),
        "sharp dust must stay: {m_on:?}"
    );
    assert!(hit(&on, &sharp) >= sharp.len() * 9 / 10, "{m_on:?}");
    assert_eq!(hit(&on, &soft), 0, "soft blobs must be dropped: {m_on:?}");
    assert!(m_on.stats.rejected_soft > 0 && m_on.edge_width_limit_px.is_some());
}

/// Flat grey with grain.
fn grainy_grey(w: usize, h: usize, level: f32, seed: u64) -> Rgb32 {
    let mut rng = Rng(seed);
    let mut img = Rgb32::from_fn(w, h, |_, _| [level; 3]);
    for v in img.as_mut_slice() {
        *v = (*v + 0.01 * rng.normal() as f32).clamp(0.0, 1.0);
    }
    img
}

/// Multiply a sharp disc of radius r by `f`.
fn disc(img: &mut Rgb32, cx: usize, cy: usize, r: usize, f: f32) {
    for y in cy - r..=cy + r {
        for x in cx - r..=cx + r {
            if x.abs_diff(cx).pow(2) + y.abs_diff(cy).pow(2) <= r * r {
                let p = img.px(x, y);
                img.set_px(x, y, p.map(|v| (v * f).min(1.0)));
            }
        }
    }
}

#[test]
fn bright_specks_are_left_alone_by_default() {
    // on a slide dust scans dark; bright specks are mostly highlights (lamps, reflections)
    let mut img = grainy_grey(900, 600, 0.4, 7);
    let (dark, bright): (Vec<_>, Vec<_>) = (0..12)
        .map(|i| (100 + 140 * (i % 6), 150 + 300 * (i / 6)))
        .partition(|c| c.1 < 300);
    for &(x, y) in &dark {
        disc(&mut img, x, y, 4, 0.4);
    }
    for &(x, y) in &bright {
        disc(&mut img, x, y, 4, 1.8);
    }
    let hit =
        |m: &Mask, cells: &[(usize, usize)]| cells.iter().filter(|&&(x, y)| m.get(x, y)).count();
    let p = DustParams {
        reference_long_edge: 900.0,
        ..Default::default()
    };
    let (m, metrics, _) = dust::detect(&img, &p, None);
    assert_eq!(hit(&m, &dark), dark.len(), "{metrics:?}");
    assert_eq!(hit(&m, &bright), 0, "{metrics:?}");
    let both = DustParams {
        polarity: Polarity::Both,
        ..p
    };
    let (m, metrics, _) = dust::detect(&img, &both, None);
    assert_eq!(
        hit(&m, &bright),
        bright.len(),
        "opt-in still finds them: {metrics:?}"
    );
}

#[test]
fn a_dark_scene_with_few_specks_still_drops_soft_blobs() {
    // too few candidates for the image's own sharpness reference: the fixed limit applies
    let mut img = grainy_grey(1200, 800, 0.6, 9);
    let sharp = [(200, 200), (600, 200), (1000, 200)];
    let soft = [(200, 600), (600, 600), (1000, 600)];
    // slightly soft dust, as on a dark scene of a soft scan: must survive the fixed limit
    let dusty = [(400, 400), (800, 400)];
    for &(x, y) in &sharp {
        disc(&mut img, x, y, 3, 0.4);
    }
    for &(cx, cy) in &dusty {
        for y in cy - 15..cy + 15 {
            for x in cx - 15..cx + 15 {
                let d2 = ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2)) / 18.0;
                let p = img.px(x, y);
                img.set_px(x, y, p.map(|v| v * (1.0 - 0.6 * (-d2).exp())));
            }
        }
    }
    for &(cx, cy) in &soft {
        for y in cy - 30..cy + 30 {
            for x in cx - 30..cx + 30 {
                let d2 = ((x as f32 - cx as f32).powi(2) + (y as f32 - cy as f32).powi(2)) / 50.0;
                let p = img.px(x, y);
                img.set_px(x, y, p.map(|v| v * (1.0 - 0.6 * (-d2).exp())));
            }
        }
    }
    let hit =
        |m: &Mask, cells: &[(usize, usize)]| cells.iter().filter(|&&(x, y)| m.get(x, y)).count();
    let off = DustParams {
        reference_long_edge: 1200.0,
        edge_width_fallback_px: RefPx(0.0),
        ..Default::default()
    };
    let (m, metrics, _) = dust::detect(&img, &off, None);
    assert_eq!(
        hit(&m, &soft),
        soft.len(),
        "soft blobs are candidates: {metrics:?}"
    );
    assert!(metrics.edge_width_limit_px.is_none());
    let p = DustParams {
        edge_width_fallback_px: DustParams::default().edge_width_fallback_px,
        ..off
    };
    let (m, metrics, _) = dust::detect(&img, &p, None);
    assert_eq!(hit(&m, &soft), 0, "{metrics:?}");
    assert_eq!(hit(&m, &sharp), sharp.len(), "{metrics:?}");
    assert_eq!(
        hit(&m, &dusty),
        dusty.len(),
        "slightly soft dust must stay: {metrics:?}"
    );
    assert!(metrics.edge_width_fallback, "{metrics:?}");
    let strict = DustParams {
        max_edge_width_px: RefPx(4.4),
        ..p
    };
    let (m, metrics, _) = dust::detect(&img, &strict, None);
    assert_eq!(metrics.edge_width_limit_px, Some(4.4));
    // a fallback that is off is not reported, even if another limit applies
    let capped = DustParams {
        edge_width_fallback_px: RefPx(0.0),
        ..strict.clone()
    };
    let (_, capped, _) = dust::detect(&img, &capped, None);
    assert_eq!(capped.edge_width_limit_px, Some(4.4));
    assert!(!capped.edge_width_fallback, "{capped:?}");
    assert_eq!((hit(&m, &dusty), hit(&m, &sharp)), (0, sharp.len()));
}

#[test]
fn on_white_faint_grains_and_reddish_specks_are_not_dust() {
    let p = DustParams {
        reference_long_edge: 1200.0,
        ..Default::default()
    };
    let cells = [(200, 200), (600, 200), (1000, 200)];
    let hits = |level: f32, k: [f32; 3], p: &DustParams| {
        let mut img = grainy_grey(1200, 800, level, 13);
        for &(cx, cy) in &cells {
            for y in cy - 3..=cy + 3 {
                for x in cx - 3..=cx + 3 {
                    let q = img.px(x, y);
                    img.set_px(x, y, [q[0] * k[0], q[1] * k[1], q[2] * k[2]]);
                }
            }
        }
        let m = dust::detect(&img, p, None).0;
        cells.iter().filter(|&&(x, y)| m.get(x, y)).count()
    };
    let faint = [0.91; 3];
    assert_eq!(hits(0.98, faint, &p), 0, "faint on burnt-out white");
    assert_eq!(hits(0.98, [0.7; 3], &p), 3, "dark on burnt-out white");
    assert_eq!(hits(0.8, faint, &p), 3, "faint on light gray");
    let reddish = [0.8, 0.7, 0.7];
    assert_eq!(hits(0.8, reddish, &p), 0, "reddish on a bright background");
    assert_eq!(hits(0.3, reddish, &p), 3, "reddish on a dark background");
    let any_hue = DustParams {
        max_red_shift: 1.0,
        ..p
    };
    assert_eq!(hits(0.8, reddish, &any_hue), 3);
}

#[test]
fn the_slide_frame_edge_is_not_dust() {
    // a dark strip along the image border is the frame's edge; the same strip inside is a hair
    let mut img = grainy_grey(900, 600, 0.6, 11);
    for y in 250..310 {
        for x in (0..3).chain(450..453) {
            let p = img.px(x, y);
            img.set_px(x, y, p.map(|v| v * 0.3));
        }
    }
    let p = DustParams {
        reference_long_edge: 900.0,
        ..Default::default()
    };
    let (m, metrics, _) = dust::detect(&img, &p, None);
    assert!(!m.get(1, 280), "frame edge masked: {metrics:?}");
    assert!(m.get(451, 280), "hair inside must be found: {metrics:?}");
    assert!(metrics.stats.rejected_frame > 0, "{metrics:?}");
    // inside a face box the hair runs along the box's edge, not the image's: still a hair
    let mut protect = Mask::new(900, 600);
    for y in 200..360 {
        for x in 300..453 {
            protect.set(x, y, true);
        }
    }
    let (m, metrics, _) = dust::detect(&img, &p, Some(&protect));
    assert!(m.get(451, 280), "hair along a face box edge: {metrics:?}");
}

/// Fibres, a seam and a hairline, all 300 px long, and a round speck.
fn lines_and_specks() -> Rgb32 {
    let mut img = grainy_grey(1200, 800, 0.6, 12);
    let mut mul = |x: usize, y: usize, f: f32| {
        let p = img.px(x, y);
        img.set_px(x, y, p.map(|v| v * f));
    };
    for i in 0..300 {
        (0..5).for_each(|k| mul(100 + k, 200 + i, 0.4)); // fibre, a little under the limit
        (0..3).for_each(|k| mul(200 + k, 200 + i, 0.4)); // fibre with a clump
        (0..4).for_each(|k| mul(300 + i + k, 200 + i, 0.4)); // diagonal fibre
        (0..11).for_each(|k| mul(800 + k, 200 + i, 0.4)); // seam
        // hairline between bright halos, as scanner sharpening leaves it
        (0..7).for_each(|k| mul(900 + k, 200 + i, if k == 3 { 0.7 } else { 1.12 }));
    }
    disc(&mut img, 201, 350, 6, 0.4);
    disc(&mut img, 1000, 300, 6, 0.4); // a speck as wide as the seam
    img
}

#[test]
fn a_long_marking_with_a_wide_core_is_not_dust() {
    let img = lines_and_specks();
    let at = [
        (101, 300),
        (201, 250),
        (401, 300),
        (903, 300),
        (1000, 300),
        (805, 300),
    ];
    // the same limit of 6 px in the image at two scales
    for (long_edge, limit) in [(1200.0, 6.0), (600.0, 3.0)] {
        let p = |max_line_width_px| DustParams {
            reference_long_edge: long_edge,
            max_line_width_px: phr_core::units::RefPx(max_line_width_px),
            ..Default::default()
        };
        let found = |m: &Mask| at.map(|(x, y)| m.get(x, y));
        let (off, metrics, _) = dust::detect(&img, &p(0.0), None);
        assert_eq!(found(&off), [true; 6], "{long_edge}: {metrics:?}");
        let (on, metrics, _) = dust::detect(&img, &p(limit), None);
        let all_but_the_seam = [true, true, true, true, true, false];
        assert_eq!(found(&on), all_but_the_seam, "{long_edge}: {metrics:?}");
    }
}

#[test]
fn a_rejected_line_still_counts_for_the_sharpness_reference() {
    // just enough candidates for a reference, but not without the seam
    let mut img = grainy_grey(1200, 800, 0.6, 12);
    for y in 200..400 {
        for x in 800..811 {
            let p = img.px(x, y);
            img.set_px(x, y, p.map(|v| v * 0.4));
        }
    }
    (0..9).for_each(|k| disc(&mut img, 60 + 70 * k, 600, 3, 0.4));
    let p = DustParams {
        reference_long_edge: 1200.0,
        max_line_width_px: phr_core::units::RefPx(6.0),
        ..Default::default()
    };
    let (m, metrics, _) = dust::detect(&img, &p, None);
    assert!(!m.get(805, 300), "{metrics:?}");
    assert!(!metrics.edge_width_fallback, "{metrics:?}");
}

#[test]
fn the_fixed_sharpness_limit_works_without_the_relative_one() {
    let (img, sharp, soft) = sharp_and_soft();
    let p = DustParams {
        reference_long_edge: 1200.0,
        max_edge_width_ratio: 0.0,
        max_edge_width_px: RefPx(4.4),
        ..Default::default()
    };
    let (m, metrics, _) = dust::detect(&img, &p, None);
    let hit = |cells: &[(usize, usize)]| cells.iter().filter(|&&(x, y)| m.get(x, y)).count();
    assert_eq!(metrics.edge_width_limit_px, Some(4.4));
    assert!(!metrics.edge_width_fallback);
    assert_eq!(hit(&soft), 0, "{metrics:?}");
    assert!(hit(&sharp) >= sharp.len() * 9 / 10, "{metrics:?}");
}

#[test]
fn dust_detection_survives_tiny_images() {
    for (w, h) in [(0, 0), (1, 1), (3, 2), (1, 40)] {
        let img = Rgb32::filled(w, h, [0.5; 3]);
        let protect = Mask::filled(w, h, [true]);
        let (m, _, _) = dust::detect(&img, &DustParams::default(), Some(&protect));
        assert_eq!((m.dims(), m.any()), ((w, h), false));
    }
}

fn grainy_scan(w: usize, h: usize, seed: u64) -> Rgb32 {
    grainy_scan_sigma(w, h, seed, 0.012)
}

/// A grainy 8-bit scan (values on the 1/255 grid, as from a JPEG) with gentle structure.
fn grainy_scan_sigma(w: usize, h: usize, seed: u64, sigma: f64) -> Rgb32 {
    let mut rng = Rng(seed);
    let mut img = Rgb32::from_fn(w, h, |x, y| {
        let v = 0.35 + 0.1 * ((x as f32 / 97.0).sin() * (y as f32 / 131.0).cos());
        [v, v * 0.95, v * 1.05]
    });
    for v in img.as_mut_slice() {
        *v = ((*v + (sigma * rng.normal()) as f32).clamp(0.0, 1.0) * 255.0).round() / 255.0;
    }
    img
}

fn border_params() -> BorderParams {
    BorderParams {
        max_trim: 0.1,
        ..Default::default()
    }
}

#[test]
fn a_smeared_scan_border_near_a_corner_is_trimmed() {
    // the scan service filled a 40 px gap near the top-left corner by smearing the outermost
    // picture column outwards: every row of the band repeats one value
    let mut img = grainy_scan(1200, 900, 3);
    for y in 0..260 {
        let px = img.px(40, y);
        for x in 0..40 {
            img.set_px(x, y, px);
        }
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert!((40..=46).contains(&trim.left), "{m:?} {w:?}");
    assert_eq!((trim.top, trim.right, trim.bottom), (0, 0, 0), "{m:?}");
    assert_eq!(
        border::Trim::apply(&trim, &img).dims(),
        (1200 - trim.left, 900)
    );
}

#[test]
fn clean_and_clipped_edges_are_not_trimmed() {
    let (trim, m, _) = border::detect(&grainy_scan(1200, 900, 4), &border_params());
    assert!(trim.is_empty(), "grain alone: {m:?}");
    // burnt-out sky along the top: pure white repeats, but it is picture
    let mut img = grainy_scan(1200, 900, 5);
    for y in 0..120 {
        for x in 0..1200 {
            img.set_px(x, y, [1.0; 3]);
        }
    }
    let (trim, m, _) = border::detect(&img, &border_params());
    assert!(trim.is_empty(), "clipped white: {m:?}");
}

/// A band that starts `strip` lines from the top edge of a long scan (9100 px, so the smoothing
/// window is 10 lines, as wide as a real outer strip) and fades out as on real scans: the share of
/// each line copied from the one below is a short strong stretch, a quick fade and a weak tail.
fn fading_band(strip: usize) -> (border::Trim, border::BorderMetrics) {
    let (w, h) = (9100, 600);
    let mut img = grainy_scan_sigma(w, h, 35, 0.004);
    let mut rng = Rng(36);
    let copied = |k: usize| match k {
        0..6 => 0.6,
        6..9 => 0.35,
        _ => 0.15,
    };
    for y in (strip..strip + 24).rev() {
        let p = copied(y - strip);
        for x in 0..w {
            if rng.next() < p {
                let px = img.px(x, y + 1);
                img.set_px(x, y, px);
            }
        }
    }
    let (trim, m, _) = border::detect(&img, &BorderParams::default());
    (trim, m)
}

#[test]
fn a_fading_band_behind_an_outer_strip_is_trimmed() {
    // the outermost 13 lines repeat like picture: the band is compared with its own lines, not
    // with the strip's
    let (trim, m) = fading_band(13);
    assert!((22..=34).contains(&trim.top), "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
}

#[test]
fn a_fading_stretch_of_repeats_deeper_in_is_no_band() {
    // the same stretch 40 lines in (beyond three windows) is flat picture parallel to the edge
    let (trim, m) = fading_band(40);
    assert!(trim.is_empty(), "{m:?}");
}

#[test]
fn a_stretch_of_repeats_behind_the_band_and_some_picture_is_no_band() {
    // a small scan (3400 px: the comparison window is at its floor of 5 lines): a 12-line smear
    // along the top, 12 lines of picture, then 12 lines of flat picture parallel to the edge (a
    // dark stripe) that repeat far more than the picture and end sharply
    let (w, h) = (3400, 600);
    let mut img = grainy_scan_sigma(w, h, 37, 0.004);
    let mut rng = Rng(38);
    for y in (24..36).rev() {
        for x in 0..w {
            if rng.next() < 0.7 {
                let px = img.px(x, y + 1);
                img.set_px(x, y, px);
            }
        }
    }
    for y in (0..12).rev() {
        for x in 0..w {
            let px = img.px(x, y + 1);
            img.set_px(x, y, px);
        }
    }
    let (trim, m, _) = border::detect(&img, &BorderParams::default());
    assert!((12..=16).contains(&trim.top), "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
}

#[test]
fn a_band_that_dips_for_a_few_lines_is_trimmed_to_its_end() {
    // a staircase: an 18-line smear, 6 lines of picture where its steps meet, 12 more smeared
    // lines; the second stretch starts beyond an outer strip's depth but continues the band
    let (w, h) = (3400, 600);
    let mut img = grainy_scan_sigma(w, h, 39, 0.004);
    for rows in [24..36, 0..18] {
        for y in rows.rev() {
            for x in 0..w {
                let px = img.px(x, y + 1);
                img.set_px(x, y, px);
            }
        }
    }
    let (trim, m, _) = border::detect(&img, &BorderParams::default());
    assert!((36..=40).contains(&trim.top), "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
}

#[test]
fn a_few_duplicated_lines_behind_an_outer_strip_are_no_band() {
    // two lines 15 lines in repeat the line below them in full: too short a stretch to be a band
    let mut img = grainy_scan_sigma(9100, 600, 35, 0.004);
    for y in [16, 15] {
        for x in 0..9100 {
            let px = img.px(x, y + 1);
            img.set_px(x, y, px);
        }
    }
    let (trim, m, _) = border::detect(&img, &BorderParams::default());
    assert!(trim.is_empty(), "{m:?}");
}

#[test]
fn near_white_sky_is_not_cut_at_the_limit() {
    // a hazy sky just below clipping: nearly every pixel repeats its neighbour, all the way past
    // the limit, as a band deeper than the limit would
    let mut img = grainy_scan(1200, 900, 33);
    let mut rng = Rng(34);
    for y in 0..400 {
        for x in 0..1200 {
            let v = if rng.next() < 0.03 { 252.0 } else { 251.0 } / 255.0;
            img.set_px(x, y, [v; 3]);
        }
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    // not cut at the limit (120 px); the outermost lines repeat as a one-line seam does, which
    // takes at most the smoothing window
    assert!(trim.top <= 5, "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn near_white_sky_that_ends_at_a_contour_is_no_band() {
    // a small scan (3400 px): hazy sky just below clipping along the top repeats nearly every
    // pixel and ends sharply at the first picture contour, 40 lines in (short of the limit)
    let (w, h) = (3400, 600);
    let mut img = grainy_scan_sigma(w, h, 41, 0.004);
    let mut rng = Rng(42);
    for y in 0..40 {
        for x in 0..w {
            let v = if rng.next() < 0.03 { 252.0 } else { 251.0 } / 255.0;
            img.set_px(x, y, [v; 3]);
        }
    }
    let (trim, m, warnings) = border::detect(&img, &BorderParams::default());
    // the outermost lines repeat as a one-line seam does, which takes at most the smoothing window
    assert!(trim.top <= 5, "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn near_white_sky_next_to_a_band_is_no_corner_smear() {
    // a small scan (3400 px): a 30-line smear along the top; in the top-left corner, hazy sky
    // just below clipping reaches 40 lines deeper and repeats like corner smear
    let (w, h) = (3400, 1200);
    let mut img = grainy_scan(w, h, 43);
    let mut rng = Rng(44);
    for y in 30..70 {
        for x in 100..160 {
            let v = if rng.next() < 0.03 { 252.0 } else { 251.0 } / 255.0;
            img.set_px(x, y, [v; 3]);
        }
    }
    for y in (0..30).rev() {
        for x in 0..w {
            let px = img.px(x, y + 1);
            img.set_px(x, y, px);
        }
    }
    let (trim, m, _) = border::detect(&img, &BorderParams::default());
    assert!((30..=36).contains(&trim.top), "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
}

#[test]
fn a_smeared_band_inside_burnt_out_white_is_trimmed() {
    // the bottom of the slide is burnt out (no level of its own there); the scan service's green
    // stair band near the corner sits inside it
    let mut img = grainy_scan(1200, 900, 6);
    for y in 600..900 {
        for x in 0..1200 {
            img.set_px(x, y, [1.0; 3]);
        }
    }
    let mut rng = Rng(8);
    for x in 900..1200 {
        // smeared along y, but varying along x like the picture it was smeared from
        let g = 0.4 + 0.3 * rng.next() as f32;
        let v = [0.3, g, 0.8 * g].map(|c| (c * 255.0).round() / 255.0);
        for y in 865..900 {
            img.set_px(x, y, v);
        }
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert!((35..=41).contains(&trim.bottom), "{m:?} {w:?}");
    assert_eq!((trim.top, trim.left, trim.right), (0, 0, 0), "{m:?}");
}

/// Copy column `src` over columns `0..src` in rows `y0..y1`: the scan service's smear.
fn smear_left(img: &mut Rgb32, src: usize, y0: usize, y1: usize) {
    for y in y0..y1 {
        let px = img.px(src, y);
        for x in 0..src {
            img.set_px(x, y, px);
        }
    }
}

#[test]
fn a_stepped_band_is_trimmed_to_its_deepest_step() {
    let mut img = grainy_scan(1200, 900, 11);
    smear_left(&mut img, 60, 0, 100);
    smear_left(&mut img, 35, 100, 250);
    let (trim, m, _) = border::detect(&img, &border_params());
    assert!((60..=66).contains(&trim.left), "{m:?}");
    assert_eq!((trim.top, trim.bottom, trim.right), (0, 0, 0), "{m:?}");
}

#[test]
fn a_black_mount_sliver_is_trimmed() {
    let mut img = grainy_scan(1200, 900, 12);
    for y in 0..20 {
        for x in 0..300 {
            img.set_px(x, y, [7.0 / 255.0; 3]);
        }
    }
    let (trim, m, _) = border::detect(&img, &border_params());
    assert!((20..=26).contains(&trim.top), "{m:?}");
    assert_eq!((trim.bottom, trim.left, trim.right), (0, 0, 0), "{m:?}");
}

#[test]
fn vignetting_is_no_band() {
    // the picture darkens gradually towards the edge (lens falloff): no repeats, no trim
    let mut img = grainy_scan(1200, 900, 13);
    for y in 0..900 {
        for x in 0..1200 {
            let e = x.min(y).min(1199 - x).min(899 - y) as f32;
            let f = 0.4 + 0.6 * (e / 150.0).min(1.0);
            let p = img.px(x, y).map(|c| (c * f * 255.0).round() / 255.0);
            img.set_px(x, y, p);
        }
    }
    let (trim, m, _) = border::detect(&img, &border_params());
    assert!(trim.is_empty(), "{m:?}");
}

#[test]
fn a_band_deeper_than_the_limit_is_cut_at_the_limit_with_a_warning() {
    let mut img = grainy_scan(1200, 900, 14);
    smear_left(&mut img, 150, 0, 900);
    let (trim, m, w) = border::detect(&img, &border_params());
    assert_eq!(trim.left, 120, "{m:?}"); // max_trim 0.1 of 1200
    assert!(
        w.iter().any(|w| w.contains("left edge reaches the limit")),
        "{w:?}"
    );
}

#[test]
fn a_band_does_not_make_the_neighbouring_edges_trim() {
    // fine grain: the band's copied columns repeat along the top and bottom edges too
    for seed in [15, 16, 17] {
        let mut img = grainy_scan_sigma(1200, 900, seed, 0.003);
        smear_left(&mut img, 40, 0, 900);
        let (trim, m, _) = border::detect(&img, &border_params());
        assert!((40..=46).contains(&trim.left), "{m:?}");
        assert_eq!((trim.top, trim.bottom, trim.right), (0, 0, 0), "{m:?}");
    }
}

#[test]
fn a_copied_outermost_line_is_trimmed_exactly() {
    let mut img = grainy_scan(1200, 900, 18);
    for x in 0..1200 {
        let px = img.px(x, 1);
        img.set_px(x, 0, px);
    }
    let (trim, m, _) = border::detect(&img, &border_params());
    assert_eq!(
        trim,
        border::Trim {
            top: 1,
            ..Default::default()
        },
        "{m:?}"
    );
}

#[test]
fn border_detection_survives_tiny_images_and_absurd_limits() {
    for (w, h) in [(1, 1), (10, 10), (50, 3000), (3000, 50)] {
        let img = grainy_scan(w, h, 19);
        for t in [f64::INFINITY, f64::NAN, -1.0, 1e300, 0.5] {
            let p = BorderParams {
                max_trim: t,
                ..Default::default()
            };
            let (trim, m, _) = border::detect(&img, &p);
            assert!(
                m.size_after[0] > 0 && m.size_after[1] > 0,
                "{w}x{h} {t}: {trim:?}"
            );
        }
    }
}

#[test]
fn cropping_in_place_matches_cropping_a_copy() {
    let img = grainy_scan(300, 200, 20);
    let t = border::Trim {
        top: 3,
        bottom: 7,
        left: 11,
        right: 2,
    };
    let a = t.apply(&img);
    let b = t.apply_owned(img);
    assert_eq!(a.dims(), (287, 190));
    assert_eq!(a, b);
}

/// Smear row `y` of the left edge `depth` px deep (the scan service's fill).
fn smear_row_left(img: &mut Rgb32, y: usize, depth: usize) {
    let px = img.px(depth, y);
    for x in 0..depth {
        img.set_px(x, y, px);
    }
}

fn corner_on<'a>(m: &'a border::BorderMetrics, edge: &str) -> Vec<&'a border::CornerMetrics> {
    m.corners.iter().filter(|c| c.edge == edge).collect()
}

#[test]
fn a_thin_smear_wedge_in_a_corner_extends_the_trim() {
    // 15 rows reaching ~110 px deep: too narrow to move the band's segment, but smeared
    let mut img = grainy_scan(1200, 900, 30);
    for y in 0..900 {
        smear_row_left(&mut img, y, 30 + y.saturating_sub(885) * 6);
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert!((30..=37).contains(&m.band_px.left), "{m:?}");
    assert!((95..=124).contains(&trim.left), "{m:?} {w:?}");
    assert_eq!((trim.top, trim.bottom, trim.right), (0, 0, 0), "{m:?}");
    let c = corner_on(&m, "left");
    assert_eq!(c.len(), 1, "{m:?}");
    assert_eq!((c[0].corner, c[0].skipped), ("bottom-left", None));
}

#[test]
fn a_stair_fringe_beside_burnt_out_white_extends_the_trim() {
    let mut img = grainy_scan(1200, 900, 31);
    for y in 600..900 {
        for x in 0..1200 {
            img.set_px(x, y, [1.0; 3]);
        }
    }
    let mut rng = Rng(32);
    // the band along the bottom-right half, smeared along y, varying along x ...
    for x in 600..1200 {
        let g = 0.4 + 0.3 * rng.next() as f32;
        let v = [0.3, g, 0.8 * g].map(|c| (c * 255.0).round() / 255.0);
        for y in 865..900 {
            img.set_px(x, y, v);
        }
    }
    // ... and two narrow, flat steps beside the corner reaching deeper
    let steps = [(1180, 1190, 60, 0.5f32), (1190, 1200, 85, 0.55)];
    for (x0, x1, depth, g) in steps {
        let v = [0.3, g, 0.8 * g].map(|c| (c * 255.0).round() / 255.0);
        for x in x0..x1 {
            for y in 900 - depth..900 {
                img.set_px(x, y, v);
            }
        }
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert!((35..=41).contains(&m.band_px.bottom), "{m:?}");
    // every step is cut off, by the bottom trim or (the deepest, narrowest one) by the right one
    for (x0, _, depth, _) in steps {
        assert!(
            trim.bottom >= depth || trim.right >= 1200 - x0,
            "step at x {x0}: {m:?} {w:?}"
        );
    }
    assert!(trim.bottom <= 124 && trim.right <= 124, "{m:?}");
    assert_eq!((trim.top, trim.left), (0, 0), "{m:?}");
}

#[test]
fn flat_dark_or_gradient_picture_in_a_corner_is_left_alone() {
    // the picture in the corner is as smooth as smear, deep beyond the band: no smear but picture
    let flat = |_: usize| 7.0f32 / 255.0;
    // one 8-bit step every 7 px: smooth, but repeating less than a smeared band
    let gradient = |x: usize| (13 + x / 7) as f32 / 255.0;
    for (seed, f) in [(33, &flat as &dyn Fn(usize) -> f32), (34, &gradient)] {
        let mut img = grainy_scan(1200, 900, seed);
        for y in 700..860 {
            for x in 0..300 {
                img.set_px(x, y, [f(x); 3]);
            }
        }
        for y in 0..900 {
            smear_row_left(&mut img, y, 30);
        }
        let (trim, m, w) = border::detect(&img, &border_params());
        assert_eq!(trim, m.band_px, "{m:?} {w:?}");
        assert!((30..=33).contains(&trim.left), "{m:?}");
        let left = corner_on(&m, "left");
        assert!(
            !left.is_empty() && left.iter().all(|c| c.skipped == Some("flat")),
            "{m:?}"
        );
    }
}

#[test]
fn copied_outer_lines_do_not_cut_into_a_flat_patch_below_them() {
    // a narrow flat patch of picture in the corner touches the copied lines: no smear
    for copied in [1, 2] {
        let mut img = grainy_scan(1200, 900, 30);
        for y in 0..70 {
            for x in 30..35 {
                img.set_px(x, y, [0.3; 3]);
            }
        }
        for y in 0..copied {
            for x in 0..1200 {
                let px = img.px(x, copied);
                img.set_px(x, y, px);
            }
        }
        let (trim, m, w) = border::detect(&img, &border_params());
        assert_eq!(trim.top, copied, "{m:?} {w:?}");
    }
}

#[test]
fn a_flat_patch_away_from_the_corners_is_left_alone() {
    let mut img = grainy_scan(1200, 900, 35);
    for y in 420..440 {
        for x in 0..200 {
            img.set_px(x, y, [0.3; 3]);
        }
    }
    for y in 0..900 {
        smear_row_left(&mut img, y, 30);
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert_eq!(trim, m.band_px, "{m:?} {w:?}");
    assert!((30..=33).contains(&trim.left), "{m:?}");
}

#[test]
fn a_corner_smear_without_a_band_is_left_alone() {
    // only the wedge, no band along the edge: the corner pass needs a band to start from
    let mut img = grainy_scan(1200, 900, 36);
    for y in 890..900 {
        smear_row_left(&mut img, y, 6 * (y - 889));
    }
    let (trim, m, _) = border::detect(&img, &border_params());
    assert_eq!(trim.left, 0, "{m:?}");
    assert!(m.corners.is_empty(), "{m:?}");
}

#[test]
fn a_corner_smear_spreading_into_the_picture_further_in_is_reported_not_flat() {
    // a wide wedge reaching through the picture the corner is compared with: that picture then
    // looks smeared, but the smear is joined to the band and the rest of it is picture
    let mut img = grainy_scan(1200, 4000, 38);
    for y in 0..4000usize {
        let depth = 30 + y.saturating_sub(3940) * 6;
        smear_row_left(&mut img, y, depth.min(1100));
    }
    let p = BorderParams {
        max_trim: 0.05,
        ..Default::default()
    };
    let (trim, m, w) = border::detect(&img, &p);
    assert_eq!(trim, m.band_px, "{m:?}");
    let c = corner_on(&m, "left");
    assert_eq!(c.len(), 1, "{m:?}");
    assert_eq!((c[0].corner, c[0].skipped), ("bottom-left", Some("deep")));
    assert!(w.iter().any(|w| w.contains("bottom-left")), "{w:?}");
}

/// A tall scan (on small ones the reach and the picture compared with lie too close together)
/// with a band along the left edge and a smear wedge in its bottom-left corner that reaches beyond
/// the reach, a little way into the picture the corner is compared with.
fn wedge_beyond_the_reach() -> (Rgb32, BorderParams) {
    let mut img = grainy_scan(1200, 4000, 37);
    for y in 0..4000usize {
        let depth = 30 + y.saturating_sub(3930) * 3;
        if y > 3930 {
            // keep neighbouring wedge rows apart: each is flat along the bottom edge, so a few
            // equal ones by chance make a band there whose corner pass cuts the wedge rows away
            // (then nothing is left for the left edge to report: see
            // `one_corner_smear_is_cut_by_one_edge_only`)
            let (a, b) = (img.px(depth, y), img.px(depth - 3, y - 1));
            let luma = |p: [f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            if (luma(a) - luma(b)).abs() < 2.0 / 255.0 {
                img.set_px(depth, y, b.map(|c| c + 4.0 / 255.0));
            }
        }
        smear_row_left(&mut img, y, depth);
    }
    let p = BorderParams {
        max_trim: 0.05,
        ..Default::default()
    };
    (img, p)
}

#[test]
fn a_corner_smear_beyond_the_reach_is_reported_not_trimmed() {
    let (img, p) = wedge_beyond_the_reach();
    let (trim, m, w) = border::detect(&img, &p);
    assert_eq!(trim, m.band_px, "{m:?}");
    assert!((30..=36).contains(&trim.left), "{m:?}");
    let c = corner_on(&m, "left");
    assert_eq!(c.len(), 1, "{m:?}");
    assert_eq!((c[0].corner, c[0].skipped), ("bottom-left", Some("deep")));
    assert!(
        w.iter()
            .any(|w| w.contains("left edge near the bottom-left corner")),
        "{w:?}"
    );
}

#[test]
fn a_flat_patch_beside_a_smear_beyond_the_reach_keeps_the_corner_flat() {
    // a flat patch apart from the wedge, in the picture the corner is compared with: that
    // picture's smeared area is mostly the patch, not the wedge, so the corner is flat picture
    let (mut img, p) = wedge_beyond_the_reach();
    for y in 3690..3690 + 28 {
        for x in 220..280 {
            img.set_px(x, y, [0.3; 3]);
        }
    }
    let (trim, m, w) = border::detect(&img, &p);
    assert_eq!(trim, m.band_px, "{m:?}");
    let c = corner_on(&m, "left");
    assert_eq!(c.len(), 1, "{m:?}");
    assert_eq!((c[0].corner, c[0].skipped), ("bottom-left", Some("flat")));
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn the_neighbouring_band_does_not_count_as_corner_smear() {
    // the left band's copied pixels lie side by side along the bottom edge's corner
    let mut img = grainy_scan(1200, 900, 38);
    for y in 0..900 {
        smear_row_left(&mut img, y, 100);
    }
    for x in 0..1200 {
        let px = img.px(x, 860);
        for y in 860..900 {
            img.set_px(x, y, px);
        }
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert!((40..=43).contains(&trim.bottom), "{m:?} {w:?}");
    assert!(corner_on(&m, "bottom").is_empty(), "{m:?}");
}

#[test]
fn the_band_opposite_does_not_count_as_corner_smear_on_a_narrow_scan() {
    // so narrow that both corner windows of the top edge span its whole width: the band on the
    // right, already cut off, lies in the top-left window too (it pauses where the corner is
    // compared with the picture)
    let mut img = grainy_scan(700, 10000, 41);
    for y in (0..210).chain(430..1000) {
        let px = img.px(599, y);
        for x in 600..700 {
            img.set_px(x, y, px);
        }
    }
    for x in 0..700 {
        let px = img.px(x, 30);
        for y in 0..30 {
            img.set_px(x, y, px);
        }
    }
    let (trim, m, w) = border::detect(&img, &BorderParams::default());
    assert!((100..=110).contains(&trim.right), "{m:?} {w:?}");
    assert!((30..=40).contains(&trim.top), "{m:?} {w:?}");
}

#[test]
fn a_band_cut_at_the_limit_gets_no_corner_pass() {
    // the band's real depth is unknown beyond the limit: its corners say nothing about it
    for depth in [203, 206, 207, 208, 212] {
        let mut img = grainy_scan(1200, 4000, 39);
        for y in 0..4000 {
            smear_row_left(&mut img, y, depth);
        }
        let p = BorderParams {
            max_trim: 0.05,
            ..Default::default()
        };
        let (trim, m, w) = border::detect(&img, &p);
        assert!(trim.left <= 200, "{depth}: {m:?}");
        assert!(corner_on(&m, "left").is_empty(), "{depth}: {m:?}");
        assert!(w.iter().any(|w| w.contains("left edge reaches the limit")));
    }
}

#[test]
fn one_corner_smear_is_cut_by_one_edge_only() {
    // A wedge's rows are flat along the bottom edge; by chance some repeat each other and make a
    // small band there, whose corner pass cuts all wedge rows. The left edge must then not trim
    // the same wedge a second time, deeper and along the whole height.
    let mut both = 0;
    for seed in 100..112 {
        let mut img = grainy_scan(1200, 4000, seed);
        for y in 0..4000usize {
            smear_row_left(&mut img, y, 30 + y.saturating_sub(3930) * 3);
        }
        let p = BorderParams {
            max_trim: 0.05,
            ..Default::default()
        };
        let (trim, m, _) = border::detect(&img, &p);
        if trim.bottom >= 70 {
            both += 1;
            assert_eq!(trim.left, m.band_px.left, "seed {seed}: {m:?}");
        } else {
            assert!(
                trim.left == m.band_px.left || trim.left >= 200,
                "seed {seed}: {m:?}"
            );
        }
    }
    assert!(both > 0, "no seed made the bottom edge cut the wedge");
}

#[test]
fn a_band_deeper_than_the_limit_does_not_make_the_neighbouring_edges_trim() {
    // its lines continue beyond the trim into the neighbours' corners
    for (depth, seed, top) in [(240, 40, 0), (260, 41, 0), (320, 42, 0), (260, 43, 40)] {
        let mut img = grainy_scan(1200, 4000, seed);
        for x in 0..1200 {
            let px = img.px(x, top);
            for y in 0..top {
                img.set_px(x, y, px);
            }
        }
        for y in 0..4000 {
            smear_row_left(&mut img, y, depth);
        }
        let p = BorderParams {
            max_trim: 0.05,
            ..Default::default()
        };
        let (trim, m, _) = border::detect(&img, &p);
        assert_eq!(trim.left, 200, "{depth}: {m:?}");
        assert_eq!((trim.bottom, trim.right), (0, 0), "{depth}: {m:?}");
        if top == 0 {
            assert_eq!(trim.top, 0, "{depth}: {m:?}");
        } else {
            assert!((top..=top + 4).contains(&trim.top), "{depth}: {m:?}");
            assert!(m.corners.is_empty(), "{depth}: {m:?}");
        }
    }
}

#[test]
fn flat_areas_beside_a_band_deeper_than_the_limit_do_not_hide_the_neighbours() {
    let p = BorderParams {
        max_trim: 0.05,
        ..Default::default()
    };
    // black picture repeats as far in as it goes, but it is no part of the band
    let mut img = grainy_scan(2400, 4000, 50);
    for x in 250..550 {
        let px = img.px(x, 60);
        for y in 0..60 {
            img.set_px(x, y, px);
        }
    }
    for y in 1000..1250 {
        for x in 0..1800 {
            img.set_px(x, y, [0.0; 3]);
        }
    }
    for y in 0..4000 {
        smear_row_left(&mut img, y, 240);
    }
    let (trim, m, _) = border::detect(&img, &p);
    assert_eq!(trim.left, 200, "{m:?}");
    assert!(
        (60..=64).contains(&trim.top),
        "the top band is found: {m:?}"
    );
    assert_eq!((trim.bottom, trim.right), (0, 0), "{m:?}");

    // deep bands on both sides and a flat grey area across the whole width: the neighbours keep
    // enough of their length, no false top or bottom trim
    let mut img = grainy_scan(1200, 4000, 51);
    for y in 2000..2300 {
        for x in 0..1200 {
            img.set_px(x, y, [0.3; 3]);
        }
    }
    for y in 0..4000 {
        smear_row_left(&mut img, y, 240);
        let px = img.px(1200 - 241, y);
        for x in 1200 - 240..1200 {
            img.set_px(x, y, px);
        }
    }
    let (trim, m, _) = border::detect(&img, &p);
    assert_eq!((trim.left, trim.right), (200, 200), "{m:?}");
    assert_eq!((trim.top, trim.bottom), (0, 0), "{m:?}");
}

#[test]
fn a_noisy_corner_smear_on_a_small_scan_extends_the_trim() {
    // On a small scan the wedge is only a few pixels deep and wide, and as in real scaled-down
    // ones only about 7 in 10 pixels repeat their neighbour. The runs that mark smear are then
    // at their floor (4): the reference lengths (6 across, 8 along) miss this wedge.
    let mut img = grainy_scan(1200, 900, 52);
    let mut rng = Rng(53);
    for y in 0..900 {
        smear_row_left(&mut img, y, 30);
    }
    for y in 860..900 {
        let depth = 30 + (y - 860) * 2;
        for x in (0..depth).rev() {
            if rng.next() < 0.7 {
                let px = img.px(x + 1, y);
                img.set_px(x, y, px);
            }
        }
    }
    let (trim, m, w) = border::detect(&img, &border_params());
    assert!((30..=37).contains(&m.band_px.left), "{m:?}");
    assert!((70..=120).contains(&trim.left), "{m:?} {w:?}");
}

#[test]
fn copied_lines_are_not_trimmed_beyond_the_limit() {
    let mut img = grainy_scan(1200, 900, 21);
    for y in 0..4 {
        for x in 0..1200 {
            let px = img.px(x, 4);
            img.set_px(x, y, px);
        }
    }
    let p = BorderParams {
        max_trim: 0.002, // 2 px
        ..Default::default()
    };
    assert_eq!(border::detect(&img, &p).0.top, 2);
}

#[test]
fn flat_white_or_black_edges_are_not_a_copied_line() {
    for v in [0.0, 251.0 / 255.0] {
        let img = Rgb32::filled(1200, 900, [v; 3]);
        let (trim, m, _) = border::detect(&img, &border_params());
        assert!(trim.is_empty(), "{v}: {m:?}");
    }
}

#[test]
fn a_corner_trim_stays_within_the_reach() {
    // the limit is 120 px, corners may reach 3 px further
    let mut img = grainy_scan(1200, 900, 22);
    for y in 0..900 {
        smear_row_left(&mut img, y, if y >= 890 { 122 } else { 30 });
    }
    let (trim, m, _) = border::detect(&img, &border_params());
    assert!((122..=123).contains(&trim.left), "{m:?}");
}

#[test]
fn a_deep_corner_smear_that_the_neighbour_cuts_off_is_not_reported() {
    let mut img = grainy_scan(1200, 4000, 100);
    for y in 0..4000 {
        smear_row_left(&mut img, y, 30 + y.saturating_sub(3930) * 4);
    }
    for y in 3994..4000 {
        for x in 0..1200 {
            let px = img.px(x, 3993);
            img.set_px(x, y, px);
        }
    }
    let p = BorderParams {
        max_trim: 0.05,
        ..Default::default()
    };
    let (trim, m, warnings) = border::detect(&img, &p);
    assert!(trim.bottom >= 60, "the wedge is cut off: {m:?}");
    assert!(warnings.is_empty(), "{warnings:?}");
}

fn grainy(sigma: f32, seed: u64) -> Rgb32 {
    let base = gaussian_blur(&scene_n(2400, 1600, 3, 0.0), 3, 0.45);
    let mut rng = Rng(seed);
    let (w, h) = base.dims();
    let g = phr_imaging::buffer::Gray32::from_vec(
        w,
        h,
        (0..w * h).map(|_| rng.normal() as f32 * sigma).collect(),
    )
    .unwrap();
    let g = gaussian_blur(&g, 5, 0.7);
    Rgb32::from_fn(w, h, |x, y| {
        base.px(x, y).map(|v| (v + g.get(x, y)).clamp(0.0, 1.0))
    })
}

#[test]
fn noise_measure_follows_grain() {
    let p = DenoiseParams::default();
    let levels: Vec<f64> = [0.0, 0.006, 0.012, 0.024]
        .iter()
        .map(|&s| denoise::noise_levels(&grainy(s, 1)).luma)
        .collect();
    assert!(levels[0] < p.noise_floor, "{levels:?}");
    assert!(
        levels.windows(2).all(|w| w[0] <= w[1]) && levels[3] > 3.0 * levels[1],
        "{levels:?}"
    );
}

#[test]
fn denoise_strength_scales_with_grain_and_clean_images_are_skipped() {
    let p = DenoiseParams::default();
    let out = denoise::denoise(&grainy(0.0, 1), &p, None).unwrap();
    assert!(out.image.is_none() && out.metrics.method.starts_with("skipped"));
    let (sl_mid, _) = denoise::effective_strengths(denoise::noise_levels(&grainy(0.012, 2)), &p);
    let (sl_hi, sc_hi) = denoise::effective_strengths(denoise::noise_levels(&grainy(0.04, 3)), &p);
    assert!(
        0.0 < sl_mid && sl_mid < sl_hi && sl_hi == p.strength_luma && sc_hi == p.strength_chroma,
        "{sl_mid} {sl_hi}"
    );
    let fixed = denoise::effective_strengths(
        denoise::NoiseLevels {
            luma: 0.0,
            chroma: 0.0,
        },
        &DenoiseParams {
            adaptive: false,
            ..p.clone()
        },
    );
    assert_eq!(fixed, (p.strength_luma, p.strength_chroma));
}

#[test]
fn nlmeans_fallback_reduces_grain() {
    let img = grainy(0.03, 4).crop(0, 0, 400, 300);
    let p = DenoiseParams {
        method: phr_core::config::DenoiseMethod::Nlmeans,
        ..Default::default()
    };
    let out = denoise::denoise(&img, &p, None).unwrap();
    let after = out.metrics.noise_after.unwrap().luma;
    assert!(
        after < 0.8 * out.metrics.noise_before.unwrap().luma,
        "{:?}",
        out.metrics
    );
}

#[test]
fn color_removes_fading_cast() {
    // the scene alone is teal to orange: without the gray strip its own colors would be "the cast"
    let mut clean = scene(900, 600, 0);
    for y in 450..600 {
        for x in 0..900 {
            clean.set_px(x, y, [0.1 + 0.8 * x as f32 / 900.0; 3]);
        }
    }
    let fades = [(0.12f32, 1.0f32), (0.05, 0.78), (0.06, 0.8)];
    let faded = clean.map(|p| [0, 1, 2].map(|c| fades[c].0 + p[c] * (fades[c].1 - fades[c].0)));
    let (out, m, _) = color::correct(&faded, &ColorParams::default());
    let before = m.cast_before_ab.a.hypot(m.cast_before_ab.b);
    let after = m.cast_after_ab.a.hypot(m.cast_after_ab.b);
    assert!(after < 0.5 * before, "{before} -> {after}");
    assert!(out.as_slice().iter().all(|v| (0.0..=1.0).contains(v)));
}

#[test]
fn color_linked_mode_keeps_neutral_image_neutral() {
    let g = Rgb32::from_fn(500, 300, |x, _| {
        let v = 0.2 + 0.6 * x as f32 / 499.0;
        [v, v, v]
    });
    let p = ColorParams {
        levels_mode: LevelsMode::Linked,
        saturation: 1.0,
        ..Default::default()
    };
    let (out, _, _) = color::correct(&g, &p);
    let max_diff = out
        .as_slice()
        .chunks(3)
        .map(|q| (q[0] - q[2]).abs())
        .fold(0f32, f32::max);
    assert!(max_diff < 1e-3, "{max_diff}");
}

fn photo(seed: u64) -> Rgb32 {
    // smooth "photo" with structure at several scales and a median brightness of ~0.42
    let s = seed as f32;
    Rgb32::from_fn(768, 512, |x, y| {
        let (u, v) = (x as f32 / 768.0, y as f32 / 512.0);
        let t = 0.5
            + 0.25 * (6.0 * u + s).sin() * (4.0 * v).cos()
            + 0.2 * (u - 0.5)
            + 0.12 * (31.0 * u + 17.0 * v + s).sin();
        let t = t.clamp(0.02, 0.98).powf(1.25);
        [t * 1.02, t, t * 0.96].map(|c| c.clamp(0.0, 1.0))
    })
}

fn expo(img: &Rgb32) -> (color::Exposure, Vec<String>) {
    let (_, m, w) = color::correct(img, &ColorParams::default());
    (m.exposure, w)
}

#[test]
fn well_exposed_photos_keep_their_brightness() {
    let (e, _) = expo(&photo(1));
    assert!(e.gamma == 1.0 && e.ev == 0.0, "{e:?}");
}

#[test]
fn underexposed_is_brightened_and_overexposed_darkened() {
    let dark = photo(2).map(|p| p.map(|v| v.powf(1.9)));
    let (e, _) = expo(&dark);
    assert!(
        (e.gamma < 0.9 || e.ev > 0.3) && e.median_after.unwrap() > e.median_before + 0.08,
        "{e:?}"
    );
    let bright = photo(3).map(|p| p.map(|v| v.powf(0.35)));
    let (e, _) = expo(&bright);
    assert!(
        e.gamma > 1.1 && e.median_after.unwrap() < e.median_before,
        "{e:?}"
    );
}

#[test]
fn extreme_exposure_is_limited_and_reported() {
    let very_dark = photo(4).map(|p| p.map(|v| v.powf(3.5)));
    let (e, w) = expo(&very_dark);
    assert_eq!(e.ev, 3.0, "{e:?}");
    assert!(w.iter().any(|x| x.contains("underexposed")), "{w:?}");
}

/// Neutral scene (ramp plus structure) as a dense, faded slide records it: every channel has
/// its own black and white point, and green would need far more gain than `max_gain`.
fn dense_neutral() -> Rgb32 {
    let (lo, hi) = ([0.149f32, 0.106, 0.133], [0.43f32, 0.27, 0.39]);
    Rgb32::from_fn(768, 512, |x, y| {
        let (u, v) = (x as f32 / 768.0, y as f32 / 512.0);
        let t =
            (0.5 * u + 0.3 * v + 0.15 * (9.0 * u).sin() * (7.0 * v).cos() + 0.1).clamp(0.0, 1.0);
        [0, 1, 2].map(|c| lo[c] + t * (hi[c] - lo[c]))
    })
}

#[test]
fn gain_limit_keeps_the_color_balance() {
    let (out, m, w) = color::correct(&dense_neutral(), &ColorParams::default());
    assert!(w.iter().any(|x| x.contains("gain limited")), "{w:?}");
    let bands = m.cast_bands_after;
    for (name, c) in [
        ("shadows", bands.shadows),
        ("mids", bands.mids),
        ("highlights", bands.highlights),
    ] {
        if let Some(c) = c {
            assert!(c.a.hypot(c.b) < 2.0, "{name} not neutral: {bands:?}");
        }
    }
    let worst = out
        .as_slice()
        .chunks(3)
        .map(|q| (q[0] - q[1]).abs().max((q[1] - q[2]).abs()))
        .fold(0f32, f32::max);
    assert!(worst < 0.03, "grey ramp got colored: {worst}");
}

#[test]
fn a_candle_does_not_set_the_white_point() {
    // dim neutral room (grey ramp up to 0.45) with a small orange flame (0.2 % of the image)
    let mut img = Rgb32::from_fn(800, 600, |x, y| {
        let t = 0.05 + 0.4 * (x as f32 / 800.0) * (0.6 + 0.4 * y as f32 / 600.0);
        [t, t, t]
    });
    for y in 280..304 {
        for x in 390..410 {
            img.set_px(x, y, [1.0, 0.72, 0.35]);
        }
    }
    let (_, m, _) = color::correct(&img, &ColorParams::default());
    assert!(m.white_percentile_used < 99.6, "{m:?}");
    let c = m.cast_bands_after.mids.expect("mid-tones");
    assert!(
        c.a.hypot(c.b) < 2.0,
        "room got a cast from the flame: {m:?}"
    );
}

#[test]
fn exposure_boost_keeps_black_black() {
    // underexposed subject: mid-tones far too dark, but real black and a little white exist
    let img = Rgb32::from_fn(768, 512, |x, y| {
        let (u, v) = (x as f32 / 768.0, y as f32 / 512.0);
        if u < 0.1 {
            [0.0; 3]
        } else if (0.85..0.875).contains(&u) {
            [1.0; 3]
        } else {
            let t = 0.04 + 0.22 * u * (0.7 + 0.3 * (5.0 * v).sin());
            [t, t * 0.98, t * 0.96]
        }
    });
    let (out, m, _) = color::correct(&img, &ColorParams::default());
    let e = &m.exposure;
    assert!(e.ev > 1.0 && e.gamma == 1.0, "{e:?}");
    assert!(e.median_after.unwrap() > e.median_before + 0.1, "{e:?}");
    assert!(
        out.px(40, 200).iter().all(|&v| v < 0.01),
        "black lifted: {:?}",
        out.px(40, 200)
    );
    assert!(
        out.px(665, 200).iter().all(|&v| v > 0.98),
        "white lost: {:?}",
        out.px(665, 200)
    );
}

#[test]
fn exposure_boost_stops_where_a_channel_is_full() {
    // a dark room with a strongly red object whose red is nearly full already
    let red = [0.9, 0.3, 0.25];
    let img = Rgb32::from_fn(768, 512, |x, y| {
        let u = x as f32 / 768.0;
        if (0.85..0.91).contains(&u) {
            [1.0; 3]
        } else if (300..380).contains(&x) && (200..280).contains(&y) {
            red
        } else {
            [0.02 + 0.22 * u; 3]
        }
    });
    let (out, m, _) = color::correct(&img, &ColorParams::default());
    assert!(m.exposure.ev > 1.0, "{:?}", m.exposure);
    let lin = phr_imaging::color::srgb_to_linear;
    let after = out.px(340, 240);
    assert!(after[0] < 0.999, "red clipped: {after:?}");
    let share = |p: [f32; 3]| lin(p[1]) / lin(p[0]);
    let grown = share([after[0], after[1], after[2]]) / share(red);
    assert!(grown < 1.3, "red washed out by {grown:.2}: {after:?}");
}

#[test]
fn more_saturation_does_not_fill_a_channel() {
    let p = ColorParams {
        levels_strength: 0.0,
        neutralize_strength: 0.0,
        auto_exposure: false,
        shadow_lift: 0.0,
        saturation: 1.5,
        ..Default::default()
    };
    let chroma = |c: [f32; 3]| {
        let lab = phr_imaging::color::rgb_to_lab_px(c);
        lab[1].hypot(lab[2])
    };
    let run = |c: [f32; 3]| color::correct(&Rgb32::filled(60, 60, c), &p).0.px(30, 30);
    let bright = run([0.97, 0.5, 0.4]);
    assert!(bright[0] < 0.999, "red clipped: {bright:?}");
    // a color with room still gets the full increase
    let dull = [0.5, 0.4, 0.35];
    let gain = chroma(run(dull)) / chroma(dull);
    assert!((gain - 1.5).abs() < 0.02, "{gain}");
}

#[test]
fn saturation_is_limited_by_the_color_after_local_contrast() {
    let p = |contrast_clahe, saturation| ColorParams {
        levels_strength: 0.0,
        neutralize_strength: 0.0,
        auto_exposure: false,
        shadow_lift: 0.0,
        contrast_clahe,
        saturation,
        ..Default::default()
    };
    let img = Rgb32::from_fn(300, 300, |x, y| {
        let l = 0.6 + 0.3 * (x + y) as f32 / 600.0;
        [l, 0.8 * l, 0.75 * l]
    });
    let (contrast, ..) = color::correct(&img, &p(2.0, 1.0));
    let (in_turn, ..) = color::correct(&contrast, &p(0.0, 1.5));
    let (at_once, ..) = color::correct(&img, &p(2.0, 1.5));
    let diff = at_once
        .as_slice()
        .iter()
        .zip(in_turn.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(diff < 1e-3, "differs by {diff}");
}

#[test]
fn less_saturation_also_reaches_bright_colors() {
    let img = Rgb32::from_fn(300, 300, |_, _| [0.95, 0.57, 0.475]);
    let p = ColorParams {
        levels_strength: 0.0,
        neutralize_strength: 0.0,
        auto_exposure: false,
        shadow_lift: 0.0,
        saturation: 0.0,
        ..Default::default()
    };
    let (out, ..) = color::correct(&img, &p);
    let lab = phr_imaging::color::rgb_to_lab_px(out.px(150, 150));
    assert!(lab[1].hypot(lab[2]) < 1.0, "{lab:?}");
}

#[test]
fn a_dark_subject_before_a_dark_background_is_boosted() {
    // a flash picture: the background makes it a low-key scene, but unlike at night there are
    // mid-tones, and they belong to the subject
    let img = Rgb32::from_fn(1000, 100, |x, _| {
        [match x {
            0..450 => 0.02,
            450..930 => 0.09,
            930..990 => 0.2,
            _ => 0.7,
        }; 3]
    });
    let p = ColorParams {
        analysis_margin: 0.0,
        levels_strength: 0.0,
        ..Default::default()
    };
    let (_, m, _) = color::correct(&img, &p);
    assert_eq!(m.exposure.scene_key, "low");
    assert!(m.exposure.ev > 1.0, "{:?}", m.exposure);
}

#[test]
fn a_bright_scene_is_not_boosted_even_with_a_high_limit() {
    let img = Rgb32::from_fn(100, 100, |x, _| [if x < 80 { 0.85 } else { 0.4 }; 3]);
    let p = ColorParams {
        analysis_margin: 0.0,
        levels_strength: 0.0,
        exposure_p90_min: 0.95,
        exposure_p90_target: 0.98,
        ..Default::default()
    };
    let (_, m, _) = color::correct(&img, &p);
    assert_eq!((m.exposure.scene_key, m.exposure.ev), ("high", 0.0));
}

#[test]
fn a_channel_without_any_range_does_not_change_the_levels() {
    let (white, ..) = color::correct(&Rgb32::filled(60, 40, [1.0; 3]), &ColorParams::default());
    assert!(
        white.as_slice().iter().all(|&v| v > 0.99),
        "white turned dark"
    );
    // an empty blue channel must not limit the gain of the others
    let img = photo(1).map(|p| [p[0], p[1], 0.0]);
    let (_, m, w) = color::correct(&img, &ColorParams::default());
    assert!(m.gain[0] >= 1.0 && m.gain[1] >= 1.0, "{:?} {w:?}", m.gain);
}

#[test]
fn low_and_high_key_scenes_are_left_alone() {
    let mut rng = Rng(9);
    let mut night = Rgb32::from_fn(
        768,
        512,
        |_, y| if y >= 300 { [0.10; 3] } else { [0.02; 3] },
    );
    for _ in 0..40 {
        let (y, x) = (rng.int(200, 330), rng.int(50, 700));
        for yy in y..y + 12 {
            for xx in x..x + 8 {
                night.set_px(xx, yy, [1.0, 0.85, 0.5]);
            }
        }
    }
    let stage = Rgb32::from_fn(768, 512, |x, y| {
        let (dx, dy) = (x as f32 - 384.0, y as f32 - 256.0);
        if dx * dx + dy * dy <= 110.0 * 110.0 {
            [0.75, 0.6, 0.5]
        } else {
            [0.015; 3]
        }
    });
    let snow = Rgb32::from_fn(768, 512, |x, y| {
        if (200..260).contains(&y) && (100..200).contains(&x) {
            [0.15; 3]
        } else {
            [0.93; 3]
        }
    });
    for (img, key) in [(night, "low"), (stage, "low"), (snow, "high")] {
        let (e, _) = expo(&img);
        assert!(
            e.scene_key == key && e.gamma == 1.0 && e.ev == 0.0,
            "{key}: {e:?}"
        );
    }
}

#[test]
fn a_burnt_out_slide_is_darkened_not_protected_as_a_bright_scene() {
    // half the frame is pure white in the scan (lost highlights), the rest washed out: a bright
    // scene would be left alone, an overexposed slide gets the limited darkening gamma
    let washed = photo(4).map(|p| p.map(|v| v.powf(0.35)));
    let img = Rgb32::from_fn(
        768,
        512,
        |x, y| if x < 400 { [1.0; 3] } else { washed.px(x, y) },
    );
    let (e, w) = expo(&img);
    assert_eq!(e.scene_key, "overexposed", "{e:?}");
    assert!(e.gamma > 1.2 && e.white_in_scan_pct > 45.0, "{e:?}");
    assert!(w.iter().any(|w| w.contains("burnt out")), "{w:?}");
}

#[test]
fn clipped_snow_counts_as_overexposed_but_lights_in_the_dark_stay_low_key() {
    // snow with texture is a bright scene; once a third of it is pure white it has no texture
    // left there and is darkened like any burnt-out slide
    let mut rng = Rng(5);
    let mut snow = Rgb32::from_fn(768, 512, |x, y| {
        if (200..260).contains(&y) && (100..200).contains(&x) {
            [0.15; 3]
        } else if y < 200 {
            [1.0; 3]
        } else {
            [0.88; 3]
        }
    });
    for (i, v) in snow.as_mut_slice().iter_mut().enumerate() {
        if *v < 1.0 && i % 3 == 0 {
            let d = 0.04 * rng.normal() as f32;
            *v = (*v + d).clamp(0.0, 0.97);
        }
    }
    let (e, _) = expo(&snow);
    assert_eq!(e.scene_key, "overexposed", "{e:?}");
    // stage: deep black around clipped lights is still a low-key scene, not an overexposed one
    let stage = Rgb32::from_fn(768, 512, |x, _| {
        if x < 330 {
            [0.01; 3]
        } else if x < 420 {
            [0.5; 3]
        } else {
            [1.0; 3]
        }
    });
    let (e, w) = expo(&stage);
    assert_eq!(e.scene_key, "low", "{e:?}");
    assert!(!w.iter().any(|w| w.contains("burnt out")), "{w:?}");
}

#[test]
fn exposure_can_be_switched_off() {
    let dark = photo(2).map(|p| p.map(|v| v.powf(1.9)));
    let (_, m, _) = color::correct(
        &dark,
        &ColorParams {
            auto_exposure: false,
            ..Default::default()
        },
    );
    assert_eq!(m.exposure.gamma, 1.0);
}

/// Neutral scene recorded with a crossover: shadows bluish, highlights yellowish.
fn crossover() -> Rgb32 {
    Rgb32::from_fn(800, 600, |x, y| {
        let (u, v) = (x as f32 / 800.0, y as f32 / 600.0);
        let t = (0.03 + 0.9 * u * (0.75 + 0.25 * (6.0 * v).sin())).clamp(0.0, 1.0);
        let k = 2.0 * t - 1.0; // -1 shadows .. +1 highlights
        [t * (1.0 + 0.12 * k), t, t * (1.0 - 0.2 * k)].map(|c| c.clamp(0.0, 1.0))
    })
}

fn band_error(b: &color::CastBands) -> f64 {
    [b.shadows, b.mids, b.highlights]
        .iter()
        .flatten()
        .map(|c| c.a.hypot(c.b))
        .fold(0.0, f64::max)
}

/// Dark flash slide on faded film: mostly shadows, a few highlights; the shadows are magenta (the
/// green layer is weak there), the highlights neutral, so levels cannot remove the cast.
fn dark_magenta_shadows() -> Rgb32 {
    Rgb32::from_fn(800, 600, |x, y| {
        let (u, v) = (x as f32 / 800.0, y as f32 / 600.0);
        let t = if u > 0.97 {
            0.92
        } else {
            0.03 + 0.25 * u * (0.75 + 0.25 * (6.0 * v).sin())
        };
        [t, t * (1.0 - 0.45 * (1.0 - t)), t].map(|c| c.clamp(0.0, 1.0))
    })
}

#[test]
fn boosted_dark_slide_keeps_no_cast_from_its_shadows() {
    // The exposure boost lifts the shadows into the mid-tones: whatever cast the gray balance
    // leaves there becomes a visible tint on whites and faces.
    let img = dark_magenta_shadows();
    let base = ColorParams {
        saturation: 1.0,
        shadow_lift: 0.0,
        ..Default::default()
    };
    let (_, m, _) = color::correct(&img, &base);
    assert!(
        m.exposure.ev > 1.0,
        "test image must get the boost: {:?}",
        m.exposure
    );
    let mids = m.cast_bands_after.mids.expect("mid-tones after the boost");
    let (_, partial, _) = color::correct(
        &img,
        &ColorParams {
            neutralize_strength: 0.8,
            ..base
        },
    );
    let left = partial.cast_bands_after.mids.expect("mid-tones");
    assert!(
        mids.a.hypot(mids.b) < 0.5,
        "default leaves a cast: {mids:?}"
    );
    assert!(
        left.a.hypot(left.b) > 0.5,
        "a partial balance leaves a tint: {left:?}"
    );
}

#[test]
fn gray_curves_fix_a_crossover_that_one_gamma_cannot() {
    let base = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        neutralize_strength: 1.0,
        ..Default::default()
    };
    let (_, curve, _) = color::correct(&crossover(), &base);
    let (_, gamma, _) = color::correct(
        &crossover(),
        &ColorParams {
            neutralize_mode: NeutralizeMode::Gamma,
            ..base
        },
    );
    let (ec, eg) = (
        band_error(&curve.cast_bands_after),
        band_error(&gamma.cast_bands_after),
    );
    assert!(curve.gray_anchors.len() >= 4, "{:?}", curve.gray_anchors);
    assert!(
        ec < 2.0,
        "curve leaves a cast: {:?}",
        curve.cast_bands_after
    );
    assert!(eg > 2.0 * ec, "gamma {eg} vs curve {ec}");
}

#[test]
fn warm_objects_do_not_hide_a_blue_cast() {
    // 60 % gray, the rest slightly to clearly warm (skin, wood). Under a blue mid-tone cast some of the
    // warm pixels look neutral; the cast must be read from the gray ones
    let mut rng = Rng(21);
    let warmth: Vec<f32> = (0..600 * 400)
        .map(|_| (rng.normal() as f32 - 0.25).max(0.0) * 0.25)
        .collect();
    let scene = Rgb32::from_fn(600, 400, |x, y| {
        let v = x as f32 / 599.0;
        let t = warmth[y * 600 + x] * 4.0 * v * (1.0 - v);
        [v, v * (1.0 - 0.3 * t), (v * (1.0 - t)).max(0.0)]
    });
    let cast = scene.map(|p| [p[0], p[1], p[2].powf(0.85)]);
    let p = ColorParams {
        auto_exposure: false,
        shadow_lift: 0.0,
        saturation: 1.0,
        ..Default::default()
    };
    let (out, m, _) = color::correct(&cast, &p);
    let mut b = Vec::new();
    for y in 0..400 {
        for x in 150..450 {
            if warmth[y * 600 + x] == 0.0 {
                b.push(phr_imaging::color::rgb_to_lab_px(out.px(x, y))[2]);
            }
        }
    }
    let b = b.iter().sum::<f32>() / b.len() as f32;
    // about -1.5; choosing the pixels only once left -5
    assert!(
        b.abs() < 2.0,
        "gray still tinted: b {b:.2}, {:?}",
        m.gray_anchors
    );
}

#[test]
fn objects_filling_the_mid_tones_are_not_made_gray() {
    // gray ramp with hardly any mid-tones; those are filled by one object from shadow to light.
    // Making it gray turned the edges of faces green and blue, and hair beside a green pullover
    // purple
    for (name, tint) in [("skin", [1.0, 0.66, 0.46]), ("green", [0.84, 1.0, 0.67])] {
        let scene = Rgb32::from_fn(600, 400, |x, y| {
            let u = x as f32 / 599.0;
            if y < 160 {
                tint.map(|t| t * (0.2 + 0.6 * u))
            } else if u < 0.6 {
                [0.15 * u; 3]
            } else {
                [0.5 + 1.1 * (u - 0.6); 3]
            }
        });
        let p = ColorParams {
            auto_exposure: false,
            shadow_lift: 0.0,
            saturation: 1.0,
            ..Default::default()
        };
        let (out, m, _) = color::correct(&scene, &p);
        let chroma = |im: &Rgb32, x: usize| {
            let l = phr_imaging::color::rgb_to_lab_px(im.px(x, 80));
            l[1].hypot(l[2])
        };
        let kept = (60..540)
            .map(|x| chroma(&out, x) / chroma(&scene, x))
            .fold(f32::MAX, f32::min);
        assert!(kept > 0.8, "{name} kept {kept:.2}: {:?}", m.gray_anchors);
    }
}

#[test]
fn a_pale_blue_sky_is_not_taken_for_a_cast() {
    // gray ramp below, above it a sky fading from white haze to pale blue: it fills the brightest band
    let scene = Rgb32::from_fn(600, 400, |x, y| {
        let u = x as f32 / 599.0;
        if y < 240 {
            [0.80 - 0.10 * u, 0.80 - 0.03 * u, 0.80 + 0.04 * u]
        } else {
            [u; 3]
        }
    });
    let p = ColorParams {
        auto_exposure: false,
        shadow_lift: 0.0,
        saturation: 1.0,
        ..Default::default()
    };
    let b = |im: &Rgb32| {
        let px = (300..580).map(|x| phr_imaging::color::rgb_to_lab_px(im.px(x, 120))[2]);
        px.sum::<f32>() / 280.0
    };
    let (out, m, _) = color::correct(&scene, &p);
    let kept = b(&out) / b(&scene);
    // 0.91 without BRIGHTEST_MAX_SHIFT; choosing again in the brightest band too left 0.78
    assert!(kept > 0.85, "sky kept {kept:.2}: {:?}", m.gray_anchors);
}

#[test]
fn the_brightest_band_is_corrected_only_for_a_cast_the_band_below_shares() {
    // (name, tint of the mid-tones, tint of the brightest band, is it a cast?)
    let cyan = [0.84, 1.04, 1.10];
    let warm = [1.15, 1.0, 0.80];
    let lamp_gray = [1.08, 1.0, 0.76]; // weak yellow-green: can be gray, see `GRAY_GREEN_A`
    for (name, mid, top, cast) in [
        ("shared cyan cast", cyan, cyan, true),
        ("pale jeans", [1.0; 3], cyan, false),
        ("lamp light", lamp_gray, warm, false),
    ] {
        // left half: gray ramp up to the mid-tones, with a white patch that fixes the white point;
        // right half: mid-tones above, bright below
        let scene = Rgb32::from_fn(600, 400, |x, y| {
            let u = (x % 300) as f32 / 299.0;
            match (x < 300, y < 200) {
                (true, true) if x < 100 && y < 100 => [1.0; 3],
                (true, _) => [0.33 * u; 3],
                (false, true) => mid.map(|t| t * (0.44 + 0.12 * u)),
                (false, false) => top.map(|t| t * (0.68 + 0.14 * u)),
            }
        });
        let p = ColorParams {
            auto_exposure: false,
            shadow_lift: 0.0,
            saturation: 1.0,
            ..Default::default()
        };
        let chroma = |im: &Rgb32| {
            let l = phr_imaging::color::rgb_to_lab_px(im.px(450, 300));
            l[1].hypot(l[2])
        };
        let (out, m, _) = color::correct(&scene, &p);
        let kept = chroma(&out) / chroma(&scene);
        assert!(
            if cast { kept < 0.3 } else { kept > 0.6 },
            "{name}: kept {kept:.2}, {:?}",
            m.gray_anchors
        );
    }
}

#[test]
fn near_black_gets_no_more_correction_than_it_needs() {
    // gray ramp with a cast in the shadows; below it near-black of another or the same color.
    // (name, color of near-black, largest and smallest share of its chroma that may be left)
    let cast = [1.35f32, 0.85, 0.9];
    for (name, black, most, least) in [
        ("gray", [1.0; 3], f32::INFINITY, 0.0),
        ("the same cast", cast, 0.3, 0.0),
        ("navy", [0.8, 0.8, 2.2], 1.2, 0.4),
    ] {
        let scene = Rgb32::from_fn(600, 400, |x, y| {
            let u = x as f32 / 599.0;
            if y < 10 {
                [0.0; 3]
            } else if y < 150 {
                black.map(|t| t * (0.008 + 0.014 * u))
            } else {
                let v = 0.04 + 0.96 * u;
                let t = ((0.5 - v) / 0.3).clamp(0.0, 1.0);
                cast.map(|c| (v * (1.0 + (c - 1.0) * t)).min(1.0))
            }
        });
        let p = ColorParams {
            auto_exposure: false,
            shadow_lift: 0.0,
            saturation: 1.0,
            ..Default::default()
        };
        let (out, m, _) = color::correct(&scene, &p);
        let chroma = |im: &Rgb32| {
            let l = phr_imaging::color::rgb_to_lab_px(im.px(400, 80));
            l[1].hypot(l[2])
        };
        let (before, after) = (chroma(&scene), chroma(&out));
        let info = format!(
            "{name}: {before:.2} -> {after:.2}, {:?}",
            m.near_black_anchor
        );
        assert!(after <= most * before.max(1e-3), "{info}");
        assert!(after >= least * before, "{info}");
        if name == "gray" {
            // 0.33 without the anchor
            assert!(after < 0.1, "{info}");
        }
    }
}

#[test]
fn gray_curves_leave_a_neutral_scene_alone() {
    let img = Rgb32::from_fn(800, 600, |x, y| {
        let t = (0.02 + 0.96 * x as f32 / 800.0) * (0.8 + 0.2 * y as f32 / 600.0);
        [t; 3]
    });
    let p = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        ..Default::default()
    };
    let (out, m, _) = color::correct(&img, &p);
    for a in &m.gray_anchors {
        let d = (0..3)
            .map(|c| (a.rgb_after[c] - a.rgb_before[c]).abs())
            .fold(0.0, f64::max);
        assert!(d < 1e-3, "{a:?}");
    }
    let worst = out
        .as_slice()
        .chunks(3)
        .map(|q| (q[0] - q[1]).abs().max((q[1] - q[2]).abs()))
        .fold(0f32, f32::max);
    assert!(worst < 0.005, "neutral scene got colored: {worst}");
}

#[test]
fn gray_curves_ignore_a_colored_object_band() {
    // neutral gray ramp below, a flat red object filling 40 % of the frame above: the object's
    // band breaks the gray order and is the larger band, yet it must be the one left out
    let (obj, w, h) = ([0.55f32, 0.2, 0.2], 800, 600);
    let img = Rgb32::from_fn(w, h, |x, y| {
        if y < h * 2 / 5 {
            obj
        } else {
            [0.02 + 0.93 * x as f32 / w as f32; 3]
        }
    });
    let p = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        ..Default::default()
    };
    let (out, m, _) = color::correct(&img, &p);
    let chroma = |q: [f32; 3]| {
        let l = phr_imaging::color::rgb_to_lab_px(q);
        l[1].hypot(l[2])
    };
    let gray_worst = (w / 10..w * 9 / 10)
        .map(|x| chroma(out.px(x, h * 4 / 5)))
        .fold(0f32, f32::max);
    assert!(
        gray_worst < 3.0,
        "gray ramp got colored ({gray_worst}): {:?}",
        m.gray_anchors
    );
    let (before, after) = (chroma(obj), chroma(out.px(w / 2, h / 5)));
    assert!(
        after > 0.8 * before,
        "object lost its color: {before} -> {after}"
    );
}

/// Bright left half; on the right a shadow (sRGB 0.12), below it near-black (0.012) and a strip of
/// real black. Larger than the lift map, so the lift is sampled up from the map.
fn shadow_scene() -> Rgb32 {
    Rgb32::from_fn(2400, 1600, |x, y| {
        if x < 1200 {
            [0.8; 3]
        } else if y < 800 {
            [0.12; 3]
        } else if y < 1200 {
            [0.012; 3]
        } else {
            [0.0; 3]
        }
    })
}

/// Lift in stops between two sRGB values (linear light).
fn stops(before: f32, after: f32) -> f32 {
    let lin = phr_imaging::color::srgb_to_linear;
    (lin(after) / lin(before)).log2()
}

#[test]
fn shadow_lift_opens_shadows_but_keeps_black_and_bright_areas() {
    let p = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        ..Default::default()
    };
    let (out, m, _) = color::correct(&shadow_scene(), &p);
    let lift = m.shadow_lift.expect("lift measured");
    let off = ColorParams {
        shadow_lift: 0.0,
        ..p.clone()
    };
    let (plain, m_off, _) = color::correct(&shadow_scene(), &off);
    assert!(m_off.shadow_lift.is_none());
    let ev = |x, y| stops(plain.px(x, y)[1], out.px(x, y)[1]);
    let shadow = ev(1800, 400);
    assert!(
        (0.5..1.1).contains(&shadow),
        "shadow lift {shadow} EV ({lift:?})"
    );
    let near_black = ev(1800, 1000);
    assert!(
        near_black < 0.3,
        "near-black lifted by {near_black} EV ({lift:?})"
    );
    assert!(
        out.px(1800, 1400)[1] < 0.01,
        "black lifted: {:?}",
        out.px(1800, 1400)
    );
    // edge-aware: bright pixels right next to the shadow stay as they were (no halo)
    for x in [100, 1100, 1190, 1195, 1199] {
        let (a, b) = (out.px(x, 400)[1], plain.px(x, 400)[1]);
        assert!((a - b).abs() < 0.01, "halo at x={x}: {b} -> {a}");
    }
}

#[test]
fn shadow_lift_barely_touches_a_well_exposed_photo() {
    let (_, m, _) = color::correct(&photo(1), &ColorParams::default());
    let lift = m.shadow_lift.expect("lift measured");
    assert!(lift.mean_ev < 0.15 && lift.lifted_share < 0.2, "{lift:?}");
}

#[test]
fn shadow_lift_holds_back_grainy_shadows() {
    // two equally dark shadows on the right: the upper one clean, the lower one mostly grain
    let lin = |v: f32| ((v + 0.055) / 1.055).powf(2.4);
    let enc = |v: f32| 1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055;
    let mut rng = Rng(5);
    let shadow = lin(0.12);
    let img = Rgb32::from_fn(2400, 1600, |x, y| {
        if x < 1200 {
            [0.8; 3]
        } else if y < 800 {
            [0.12; 3]
        } else {
            [0.0; 3] // filled with grain below
        }
    });
    let mut img = img;
    for y in 800..1600 {
        for x in 1200..2400 {
            let v = enc(shadow * (1.0 + 0.5 * rng.normal() as f32).max(0.0));
            img.set_px(x, y, [v; 3]);
        }
    }
    let p = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        neutralize_strength: 0.0,
        ..Default::default()
    };
    let off = ColorParams {
        shadow_lift: 0.0,
        ..p.clone()
    };
    let (out, m, _) = color::correct(&img, &p);
    let (plain, _, _) = color::correct(&img, &off);
    let block_ev = |y0: usize| {
        let mean = |im: &Rgb32| {
            let mut s = 0f64;
            for y in y0 + 200..y0 + 600 {
                for x in 1500..2100 {
                    s += lin(im.px(x, y)[1]) as f64;
                }
            }
            s
        };
        (mean(&out) / mean(&plain)).log2()
    };
    let (clean, grainy) = (block_ev(0), block_ev(800));
    let lift = m.shadow_lift.expect("lift measured");
    assert!(
        clean > 0.5,
        "clean shadow lifted only {clean} EV ({lift:?})"
    );
    assert!(grainy < 0.25, "grainy shadow lifted {grainy} EV ({lift:?})");
    assert!(lift.grain_held_share > 0.1, "{lift:?}");
}

#[test]
fn shadow_lift_leaves_no_lit_rim_beside_a_bright_subject() {
    // a bright block on the left, a grainy dark background (relative grain 0.35, like a flash
    // background) on the right: the background right next to the block must be held back like the
    // rest of it. At this test size the rim a mean-normalised grain measure leaves is ~5 px wide
    // (~0.1 EV); on a full-size scan it is 40-130 px and up to a stop.
    let lin = |v: f32| ((v + 0.055) / 1.055).powf(2.4);
    let enc = |v: f32| 1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055;
    let mut rng = Rng(11);
    let shadow = lin(0.12);
    let mut img = Rgb32::from_fn(
        2400,
        1600,
        |x, _| if x < 1200 { [0.9; 3] } else { [0.0; 3] },
    );
    for y in 0..1600 {
        for x in 1200..2400 {
            let v = enc(shadow * (1.0 + 0.35 * rng.normal() as f32).max(0.0));
            img.set_px(x, y, [v; 3]);
        }
    }
    let p = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        neutralize_strength: 0.0,
        ..Default::default()
    };
    let off = ColorParams {
        shadow_lift: 0.0,
        ..p.clone()
    };
    let (out, _, _) = color::correct(&img, &p);
    let (plain, _, _) = color::correct(&img, &off);
    let band_ev = |x0: usize, x1: usize| {
        let (mut a, mut b) = (0f64, 0f64);
        for y in 400..1200 {
            for x in x0..x1 {
                a += lin(out.px(x, y)[1]) as f64;
                b += lin(plain.px(x, y)[1]) as f64;
            }
        }
        (a / b).log2()
    };
    for (x0, x1) in [(1201, 1206), (1206, 1240), (1700, 2100)] {
        let ev = band_ev(x0, x1);
        assert!(ev < 0.04, "background at x {x0}..{x1} lifted {ev} EV");
    }
}

#[test]
fn shadow_lift_brightens_without_amplifying_grain() {
    // a clean shadow with fine grain (below the grain limit, so fully lifted): the lift must
    // brighten it, but the grain's contrast in perceived lightness (cube root of luminance) must
    // stay about the same; a plain gain k would raise it by k^(1/3)
    let lin = |v: f32| ((v + 0.055) / 1.055).powf(2.4);
    let enc = |v: f32| 1.055 * v.max(0.0).powf(1.0 / 2.4) - 0.055;
    let mut rng = Rng(23);
    let shadow = lin(0.12);
    // a black patch at the bottom left keeps levels from stretching the shadow down to black
    let mut img = Rgb32::from_fn(2400, 1600, |x, y| match (x < 1200, y < 1400) {
        (true, true) => [0.8; 3],
        _ => [0.0; 3],
    });
    for y in 0..1600 {
        for x in 1200..2400 {
            let v = enc(shadow * (1.0 + 0.08 * rng.normal() as f32).max(0.0));
            img.set_px(x, y, [v; 3]);
        }
    }
    let p = ColorParams {
        auto_exposure: false,
        saturation: 1.0,
        neutralize_strength: 0.0,
        ..Default::default()
    };
    let off = ColorParams {
        shadow_lift: 0.0,
        ..p.clone()
    };
    let (out, m, _) = color::correct(&img, &p);
    let (plain, _, _) = color::correct(&img, &off);
    // mean and pixel-to-pixel spread of cube-root luminance in the shadow's centre
    let stats = |im: &Rgb32| {
        let (mut sum, mut lsum, mut d2, mut n) = (0f64, 0f64, 0f64, 0f64);
        for y in 400..1200 {
            for x in 1500..2100 {
                let a = lin(im.px(x, y)[1]) as f64;
                let b = lin(im.px(x + 1, y)[1]) as f64;
                sum += a;
                lsum += a.cbrt();
                d2 += (a.cbrt() - b.cbrt()).powi(2);
                n += 1.0;
            }
        }
        (sum / n, lsum / n, (d2 / n).sqrt())
    };
    let ((mean_o, _, grain_o), (mean_p, _, grain_p)) = (stats(&out), stats(&plain));
    let ev = (mean_o / mean_p).log2();
    let ratio = grain_o / grain_p;
    assert!(ev > 0.5, "shadow lifted only {ev} EV ({:?})", m.shadow_lift);
    assert!(
        ratio < 1.06,
        "grain contrast rose x{ratio} at {ev} EV (a plain gain gives x{})",
        2f64.powf(ev / 3.0)
    );
}

#[test]
fn color_correction_survives_tiny_and_blank_images() {
    for (w, h) in [(0, 0), (0, 5), (1, 1), (1, 300), (300, 1), (9, 9)] {
        for v in [[0.0; 3], [0.4, 0.5, 0.6], [1.0; 3]] {
            for mode in [NeutralizeMode::Curve, NeutralizeMode::Gamma] {
                let p = ColorParams {
                    neutralize_mode: mode,
                    contrast_clahe: 1.5,
                    ..Default::default()
                };
                let (out, ..) = color::correct(&Rgb32::filled(w, h, v), &p);
                assert_eq!(out.dims(), (w, h));
                assert!(
                    out.as_slice().iter().all(|v| (0.0..=1.0).contains(v)),
                    "{w}x{h} {v:?}"
                );
            }
        }
    }
}

/// A dark scene with a lit face of 200 px, and a window that decides which correction is used:
/// without it the boost, with it the gamma.
fn lit_face(window: bool) -> (Rgb32, Face) {
    let mut img = Rgb32::from_fn(1000, 700, |x, y| {
        [0.05 + 0.01 * ((x * 7 + y * 13) % 17) as f32; 3]
    });
    let mut fill = |x0: usize, y0: usize, w: usize, h: usize, c: [f32; 3]| {
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                img.set_px(x, y, c);
            }
        }
    };
    fill(400, 200, 200, 240, [0.70, 0.56, 0.48]);
    fill(40, 40, 80, 80, [1.0; 3]);
    if window {
        fill(700, 100, 250, 500, [0.9; 3]);
    }
    let face = Face {
        x: 400.0,
        y: 200.0,
        w: 200.0,
        h: 240.0,
        landmarks: [[0.0; 2]; 5],
        score: 0.9,
    };
    (img, face)
}

#[test]
fn a_face_limits_the_brightening() {
    let p = ColorParams {
        max_face_brightness: 0.7,
        ..Default::default()
    };
    let no_exposure = ColorParams {
        auto_exposure: false,
        shadow_lift: 0.0,
        ..p.clone()
    };
    let p = ColorParams {
        shadow_lift: 0.0, // measured after the exposure: would hide its effect
        ..p
    };
    for window in [false, true] {
        let (img, face) = lit_face(window);
        let (plain, m_plain, w_plain) = color::correct(&img, &p);
        let found = vec![face.clone()];
        let (out, m, w) = color::correct_with_faces(&img, &p, |_| found);
        assert_eq!(m_plain.exposure.ev > 0.0, !window, "{:?}", m_plain.exposure);
        assert!(m_plain.exposure.face_limit.is_none());
        let limit = m.exposure.face_limit.clone().expect("limited");
        assert!(
            limit.face_before < 0.7 && limit.face_unlimited > 0.7,
            "{limit:?}"
        );
        assert!((limit.face_after - 0.7).abs() < 0.005, "{limit:?}");
        // the room gets the same exposure as without the face, and the same warnings
        assert_eq!(m.exposure.ev, m_plain.exposure.ev);
        assert_eq!(m.exposure.gamma, m_plain.exposure.gamma);
        assert_eq!(w, w_plain);
        assert!(limit.ev < m.exposure.ev || limit.gamma > m.exposure.gamma);
        // between the picture without exposure correction and the one without the limit
        let (dark, ..) = color::correct(&img, &no_exposure);
        for ((d, o), b) in dark
            .as_slice()
            .iter()
            .zip(out.as_slice())
            .zip(plain.as_slice())
        {
            assert!(*o >= d - 1e-3 && *o <= b + 1e-3, "{d} {o} {b}");
        }
        let room = |i: &Rgb32| {
            let row = (0..400).map(|x| i.px(x, 550)[0] as f64);
            row.sum::<f64>() / 400.0
        };
        let kept = (room(&out) - room(&dark)) / (room(&plain) - room(&dark));
        assert!(kept > 0.8, "the room got only {kept:.2} of its brightening");
    }
}

#[test]
fn a_face_that_is_too_bright_already_stays_as_it_is_while_the_dark_room_gets_brighter() {
    let (img, face) = lit_face(false);
    let p = ColorParams {
        max_face_brightness: 0.3,
        ..Default::default()
    };
    let off = ColorParams {
        auto_exposure: false,
        ..p.clone()
    };
    let (out, m, _) = color::correct_with_faces(&img, &p, |_| vec![face]);
    let limit = m.exposure.face_limit.expect("limited");
    assert_eq!((limit.ev, limit.gamma), (0.0, 1.0));
    let (dark, ..) = color::correct(&img, &off);
    let px = |i: &Rgb32, x, y| i.px(x, y)[0];
    assert!(
        (px(&out, 500, 320) - px(&dark, 500, 320)).abs() < 0.02,
        "face"
    );
    assert!(px(&out, 200, 500) > px(&dark, 200, 500) + 0.02, "room");
}

#[test]
fn faces_that_do_not_count_change_nothing() {
    let (img, face) = lit_face(false);
    let p = ColorParams {
        max_face_brightness: 0.7,
        min_face_brightness: 0.0, // a dark face counts there, see below
        ..Default::default()
    };
    let (plain, m_plain, w_plain) = color::correct(&img, &p);
    let with = |p: &ColorParams, faces: Vec<Face>| color::correct_with_faces(&img, p, |_| faces);
    let same = |faces: Vec<Face>| {
        let (out, m, w) = with(&p, faces);
        out.as_slice() == plain.as_slice() && m.exposure == m_plain.exposure && w == w_plain
    };
    assert!(!same(vec![face.clone()]), "the face itself counts");
    let doubtful = Face {
        score: 0.7,
        ..face.clone()
    };
    let small = Face {
        x: 480.0,
        w: 30.0,
        h: 36.0,
        ..face.clone()
    };
    let outside = Face {
        x: 5000.0,
        ..face.clone()
    };
    let dark = Face {
        x: 100.0,
        y: 300.0,
        ..face.clone()
    };
    for f in [doubtful, small, outside, dark.clone()] {
        assert!(same(vec![f.clone()]), "{f:?}");
    }
    // the brightest face counts, in any order
    let (one, ..) = with(&p, vec![face.clone()]);
    let (two, ..) = with(&p, vec![dark, face]);
    assert_eq!(one.as_slice(), two.as_slice());
}

#[test]
fn faces_are_only_looked_for_when_they_can_matter() {
    let never = |_: &Rgb32| -> Vec<Face> { panic!("not needed") };
    let (dark, _) = lit_face(false);
    for off in [
        ColorParams {
            max_face_brightness: 1.0,
            min_face_brightness: 0.0,
            ..Default::default()
        },
        ColorParams {
            auto_exposure: false,
            ..Default::default()
        },
    ] {
        color::correct_with_faces(&dark, &off, never);
    }
    // a slide that is not brightened cannot make a face too bright
    let only_limit = ColorParams {
        min_face_brightness: 0.0,
        ..Default::default()
    };
    color::correct_with_faces(&photo(1), &only_limit, never);
}

/// A bright scene, which the exposure correction leaves alone, with a face of 200 px in the shade.
fn shaded_face(brightness: f32) -> (Rgb32, Face) {
    let (_, face) = lit_face(false);
    let img = Rgb32::from_fn(1000, 700, |x, y| {
        let grain = 0.01 * ((x * 7 + y * 13) % 5) as f32;
        if (400..600).contains(&x) && (200..440).contains(&y) {
            [brightness + grain; 3]
        } else if y >= 600 {
            [x as f32 / 999.0; 3] // from black to white
        } else {
            [0.45 + 0.3 * (x as f32 / 1000.0) + grain; 3]
        }
    });
    (img, face)
}

#[test]
fn a_face_that_stays_dark_brightens_the_picture() {
    let p = ColorParams {
        shadow_lift: 0.0, // measured after the exposure: would hide its effect
        ..Default::default()
    };
    let gray = |i: &Rgb32, x, y| i.px(x, y)[1];
    // (brightness in the scan, does the limit in stops stop it?)
    for (brightness, capped) in [(0.30, false), (0.12, true)] {
        let (img, face) = shaded_face(brightness);
        let (plain, m_plain, _) = color::correct(&img, &p);
        assert_eq!((m_plain.exposure.ev, m_plain.exposure.gamma), (0.0, 1.0));
        assert!(m_plain.exposure.face_lift.is_none());
        let (out, m, _) = color::correct_with_faces(&img, &p, |_| vec![face.clone()]);
        let lift = m.exposure.face_lift.clone().expect("lifted");
        assert!((lift.face_before - gray(&plain, 500, 320) as f64).abs() < 0.03);
        if capped {
            assert_eq!(lift.ev, p.max_face_lift_ev);
            assert!(lift.face_after < p.min_face_brightness, "{lift:?}");
        } else {
            assert!(lift.ev > 0.0 && lift.ev < p.max_face_lift_ev, "{lift:?}");
            assert!((lift.face_after - p.min_face_brightness).abs() < 0.005);
        }
        // what the metrics say is in the picture
        let measured = gray(&out, 500, 320) as f64;
        assert!((measured - lift.face_after).abs() < 0.03, "{measured}");
        assert!(m.exposure.median_after > m_plain.exposure.median_after);
        // black stays black, white stays white, and no tones swap or run full
        assert!(gray(&out, 0, 650) < 0.005 && gray(&out, 999, 650) > 0.995);
        for x in 1..1000 {
            let (a, b) = (gray(&out, x - 1, 650), gray(&out, x, 650));
            assert!(b >= a - 1e-4, "x {x}: {a} {b}");
            assert!(gray(&out, x, 650) >= gray(&plain, x, 650) - 1e-4);
        }
        assert!(gray(&out, 950, 650) < 0.995, "highlights run full");
    }
}

#[test]
fn a_picture_with_one_bright_enough_face_is_not_lifted() {
    let p = ColorParams::default();
    let (mut img, dark) = shaded_face(0.2);
    for y in 100..300 {
        for x in 750..950 {
            img.set_px(x, y, [0.55; 3]);
        }
    }
    let bright = Face {
        x: 750.0,
        y: 100.0,
        h: 200.0,
        ..dark.clone()
    };
    let (plain, m_plain, _) = color::correct(&img, &p);
    let with = |p: &ColorParams, faces: Vec<Face>| color::correct_with_faces(&img, p, |_| faces);
    let lifted = |faces: Vec<Face>| {
        let (out, m, _) = with(&p, faces);
        assert_eq!(m.exposure == m_plain.exposure, out == plain);
        out != plain
    };
    assert!(lifted(vec![dark.clone()]));
    assert!(!lifted(vec![dark.clone(), bright.clone()]));
    assert!(!lifted(vec![bright, dark.clone()]));
    let doubtful = Face {
        score: 0.7,
        ..dark.clone()
    };
    let small = Face {
        w: 30.0,
        h: 36.0,
        ..dark.clone()
    };
    assert!(!lifted(vec![doubtful, small]), "faces that do not count");
    let off = ColorParams {
        min_face_brightness: 0.0,
        ..p.clone()
    };
    assert!(with(&off, vec![dark]).0 == plain, "turned off");
}

#[test]
fn a_face_limit_never_swaps_dark_and_bright() {
    // a gray ramp below the scene, with settings far stronger than the defaults
    let (mut img, face) = lit_face(false);
    for y in 600..700 {
        for x in 0..1000 {
            img.set_px(x, y, [x as f32 / 1000.0 * 0.6; 3]);
        }
    }
    for limit in [0.3, 0.5, 0.77] {
        let p = ColorParams {
            max_face_brightness: limit,
            max_exposure_ev: 6.0,
            exposure_p90_target: 0.95,
            shadow_lift: 0.0,
            ..Default::default()
        };
        let (out, m, _) = color::correct_with_faces(&img, &p, |_| vec![face.clone()]);
        assert!(m.exposure.face_limit.is_some(), "{:?}", m.exposure);
        for x in 1..1000 {
            let (a, b) = (out.px(x - 1, 650)[1], out.px(x, 650)[1]);
            assert!(b >= a - 1e-4, "limit {limit}, x {x}: {a} {b}");
        }
    }
}
