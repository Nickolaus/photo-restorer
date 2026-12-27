//! Behaviour of the restoration steps on synthetic images.

use phr_core::config::{DustParams, Polarity};
use phr_core::steps::dust;
use phr_core::units::RefPx;
use phr_imaging::buffer::{Mask, Rgb8, Rgb32};
use phr_imaging::ccl::connected_components;
use phr_imaging::draw::draw_text;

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
