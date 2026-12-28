//! Fill the dust mask: LaMa (through the [`Inpainter`] port), then Telea for tiny specks.
//! LaMa runs on crops around the defects (context window `crop_px`), batched; only masked pixels
//! are pasted back, so everything else stays bit-identical. Each defect is pasted from one window
//! only, the one that contains it with the most context around it: pasting it from every window
//! that touches it left straight seams where a window cut through it, and a defect close to a
//! window border has too little context for a clean fill.

use crate::config::{InpaintMethod, InpaintParams};
use crate::ports::{Inpainter, PortResult};
use phr_imaging::buffer::{Mask, Rgb32};
use phr_imaging::ccl::{CompStat, connected_components};
use phr_imaging::telea::inpaint_telea;
use rayon::prelude::*;
use serde::Serialize;

pub const VERSION: &str = "5";

/// Greedy cover of mask components with windows `(y0, x0, y1, x1)`; each component lies fully
/// inside one window. Also returns, per component, the index of the window that owns it (the
/// window it is pasted from): of all windows that contain it fully, the one with the largest
/// distance from the component to the window border (sides on the image border count as
/// unlimited), preferring windows of the model's native size on a tie. Index 0 is the background
/// and unused.
pub fn plan_crops(
    stats: &[CompStat],
    w: usize,
    h: usize,
    crop: usize,
) -> (Vec<(usize, usize, usize, usize)>, Vec<usize>) {
    let mut comps: Vec<usize> = (1..stats.len()).collect();
    comps.sort_by_key(|&i| (stats[i].top, stats[i].left));
    let mut done = vec![false; stats.len()];
    let mut owner = vec![usize::MAX; stats.len()];
    let margin = 32;
    let mut windows = Vec::new();
    for &i in &comps {
        if done[i] {
            continue;
        }
        let s = stats[i];
        let size_y = crop.max((s.height + 2 * margin).div_ceil(8) * 8);
        let size_x = crop.max((s.width + 2 * margin).div_ceil(8) * 8);
        let (cy, cx) = (s.top + s.height / 2, s.left + s.width / 2);
        let y0 = (cy as isize - (size_y / 2) as isize).clamp(0, h.saturating_sub(size_y) as isize)
            as usize;
        let x0 = (cx as isize - (size_x / 2) as isize).clamp(0, w.saturating_sub(size_x) as isize)
            as usize;
        let (y1, x1) = ((y0 + size_y).min(h), (x0 + size_x).min(w));
        windows.push((y0, x0, y1, x1));
        let wi = windows.len() - 1;
        for &j in &comps {
            if done[j] {
                continue;
            }
            let t = stats[j];
            if t.left >= x0 + 2 && t.top >= y0 + 2 && t.right() + 2 <= x1 && t.bottom() + 2 <= y1 {
                done[j] = true;
                owner[j] = wi;
            }
        }
        done[i] = true;
        owner[i] = wi;
    }
    for &j in &comps {
        let t = stats[j];
        let best = windows
            .iter()
            .enumerate()
            .filter_map(|(wi, &(y0, x0, y1, x1))| {
                let inside = t.left >= x0 && t.top >= y0 && t.right() <= x1 && t.bottom() <= y1;
                inside.then(|| {
                    let side = |d: usize, at_image_edge: bool| {
                        if at_image_edge { usize::MAX } else { d }
                    };
                    let context = side(t.left - x0, x0 == 0)
                        .min(side(t.top - y0, y0 == 0))
                        .min(side(x1 - t.right(), x1 == w))
                        .min(side(y1 - t.bottom(), y1 == h));
                    let native = x1 - x0 == crop && y1 - y0 == crop;
                    ((context, native, std::cmp::Reverse(wi)), wi)
                })
            })
            .max()
            .map(|(_, wi)| wi);
        if let Some(wi) = best {
            owner[j] = wi;
        }
    }
    // windows no component is pasted from would only cost model time
    let mut used = vec![false; windows.len()];
    for &j in &comps {
        used[owner[j]] = true;
    }
    let mut kept = Vec::new();
    let mut new_index = vec![usize::MAX; windows.len()];
    for (wi, &window) in windows.iter().enumerate().filter(|&(wi, _)| used[wi]) {
        new_index[wi] = kept.len();
        kept.push(window);
    }
    for &j in &comps {
        owner[j] = new_index[owner[j]];
    }
    (kept, owner)
}

#[derive(Clone, Debug, Serialize)]
pub struct InpaintMetrics {
    pub telea_spots: usize,
    pub lama_spots: usize,
    pub lama_crops: usize,
    pub method: &'static str,
}

/// Fill the defects in `mask` (same size as `img`). Without a model all are filled with Telea,
/// which is an error for method `lama`.
pub fn inpaint(
    img: &Rgb32,
    mask: &Mask,
    p: &InpaintParams,
    lama: Option<&mut dyn Inpainter>,
) -> PortResult<(Rgb32, InpaintMetrics)> {
    if !mask.any() {
        let m = InpaintMetrics {
            telea_spots: 0,
            lama_spots: 0,
            lama_crops: 0,
            method: "none",
        };
        return Ok((img.clone(), m));
    }
    if mask.count() == mask.len_px() {
        return Err("the dust mask covers the whole image: nothing to fill from".into());
    }
    if p.method == InpaintMethod::Lama && lama.is_none() {
        return Err("inpaint.method is 'lama' but the LaMa model is not available".into());
    }
    let (w, h) = img.dims();
    let cc = connected_components(mask);
    let n = cc.stats.len();
    let use_lama = p.method != InpaintMethod::Telea && lama.is_some();
    let small: Vec<bool> = (0..n)
        .map(|i| i > 0 && (!use_lama || cc.stats[i].area <= p.telea_max_area_px))
        .collect();
    let labels = cc.labels.as_slice();
    let small_mask = Mask::from_vec(
        w,
        h,
        labels.par_iter().map(|&l| small[l as usize]).collect(),
    )
    .expect("size");
    let big_mask = Mask::from_vec(
        w,
        h,
        labels
            .par_iter()
            .zip(mask.as_slice())
            .map(|(&l, &m)| m && !small[l as usize])
            .collect(),
    )
    .expect("size");
    let mut out = img.clone();
    let mut crops_n = 0;
    if let Some(model) = lama
        && use_lama
        && big_mask.any()
    {
        let big_cc = connected_components(&big_mask);
        let (windows, owner) = plan_crops(&big_cc.stats, w, h, p.crop_px);
        // one batch at a time: the crops of a very dusty slide together take gigabytes
        let batch = p.batch_size.max(1);
        for (bi, windows) in windows.chunks(batch).enumerate() {
            // the model sees every defect in its crop as a hole, so dust is never used as context
            let (crops, masks): (Vec<Rgb32>, Vec<Mask>) = windows
                .iter()
                .map(|&(y0, x0, y1, x1)| {
                    let (cw, ch) = (x1 - x0, y1 - y0);
                    (img.crop(x0, y0, cw, ch), mask.crop(x0, y0, cw, ch))
                })
                .unzip();
            let filled = model.inpaint(&crops, &masks, batch)?;
            if !filled
                .iter()
                .map(Rgb32::dims)
                .eq(crops.iter().map(Rgb32::dims))
            {
                return Err(
                    "the inpainting model returned images of the wrong number or size".into(),
                );
            }
            // only the defects a window owns are pasted back
            for (i, (&(y0, x0, y1, x1), f)) in windows.iter().zip(&filled).enumerate() {
                for y in y0..y1 {
                    for x in x0..x1 {
                        if owner[big_cc.labels.get(x, y) as usize] == bi * batch + i {
                            let px = f.px(x - x0, y - y0);
                            if !px.iter().all(|v| v.is_finite()) {
                                return Err("the inpainting model returned invalid values".into());
                            }
                            out.set_px(x, y, px);
                        }
                    }
                }
            }
        }
        crops_n = windows.len();
    }
    // after the large defects: Telea fills from the pixels around a speck, which must be clean
    if small_mask.any() {
        inpaint_telea(&mut out, &small_mask, p.telea_radius);
    }
    let telea_spots = small.iter().filter(|&&s| s).count();
    let m = InpaintMetrics {
        telea_spots,
        lama_spots: (n - 1) - telea_spots,
        lama_crops: crops_n,
        method: if crops_n > 0 { "lama+telea" } else { "telea" },
    };
    Ok((out, m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_component_is_inside_one_window() {
        let mut m = Mask::new(2000, 1500);
        let pts = [(10, 10), (1990, 1490), (1000, 700), (1010, 705), (1500, 20)];
        for &(x, y) in &pts {
            m.set(x, y, true);
        }
        let cc = connected_components(&m);
        let (wins, owner) = plan_crops(&cc.stats, 2000, 1500, 512);
        for (i, s) in cc.stats.iter().enumerate().skip(1) {
            // the owning window contains the whole component
            let (y0, x0, y1, x1) = wins[owner[i]];
            assert!(s.left >= x0 && s.top >= y0 && s.right() <= x1 && s.bottom() <= y1);
        }
        assert!(wins.len() < pts.len()); // the two close specks share a window
        for &(y0, x0, y1, x1) in &wins {
            assert!(y1 <= 1500 && x1 <= 2000 && y1 - y0 == 512 && x1 - x0 == 512);
        }
    }

    /// Fills every crop with its own grey level, so the fill shows which window it came from.
    struct ByWindow(usize);
    impl Inpainter for ByWindow {
        fn inpaint(
            &mut self,
            crops: &[Rgb32],
            _masks: &[Mask],
            _batch_size: usize,
        ) -> PortResult<Vec<Rgb32>> {
            Ok(crops
                .iter()
                .map(|c| {
                    self.0 += 1;
                    let v = self.0 as f32 * 0.1;
                    Rgb32::from_fn(c.width(), c.height(), |_, _| [v; 3])
                })
                .collect())
        }
        fn fingerprint(&self) -> String {
            "by-window".into()
        }
    }

    #[test]
    fn a_defect_belongs_to_the_window_with_the_most_context() {
        // B lies just inside A's window (near its right border) but is the centre of C's window:
        // C gives it far more context, so C owns it
        let mut m = Mask::new(3000, 2000);
        let mut blob = |x0: usize, y0: usize, n: usize| {
            for y in y0..y0 + n {
                for x in x0..x0 + n {
                    m.set(x, y, true);
                }
            }
        };
        blob(1000, 1000, 10); // A: window x 749..1261
        blob(1240, 1240, 10); // B: 11 px from A's right border
        blob(1250, 1100, 10); // C: plans a window around itself that holds B with ~190 px around
        let cc = connected_components(&m);
        let (wins, owner) = plan_crops(&cc.stats, 3000, 2000, 512);
        let comp_at = |x: usize, y: usize| cc.labels.get(x, y) as usize;
        let (a, b, c) = (
            comp_at(1000, 1000),
            comp_at(1240, 1240),
            comp_at(1250, 1100),
        );
        assert_ne!(
            owner[a], owner[c],
            "A and C need separate windows for this test: {wins:?}"
        );
        assert_eq!(
            owner[b], owner[c],
            "B went to the window with less context: {wins:?}"
        );
    }

    #[test]
    fn a_defect_is_filled_from_one_window_only() {
        // a long defect A, and a small one B whose window cuts through the right end of A
        let mut m = Mask::new(2000, 1500);
        for y in 100..200 {
            for x in 100..400 {
                m.set(x, y, true);
            }
        }
        for y in 300..310 {
            for x in 600..610 {
                m.set(x, y, true);
            }
        }
        let img = Rgb32::from_fn(2000, 1500, |_, _| [0.5; 3]);
        let p = InpaintParams::default();
        let mut model = ByWindow(0);
        let (out, metrics) = inpaint(&img, &m, &p, Some(&mut model)).unwrap();
        assert_eq!(metrics.lama_crops, 2);
        let first = out.px(100, 100);
        for y in 100..200 {
            for x in 100..400 {
                assert_eq!(out.px(x, y), first, "defect A has a seam at x {x}, y {y}");
            }
        }
        assert_ne!(out.px(605, 305), first);
    }

    #[test]
    fn a_speck_is_not_filled_with_the_dust_beside_it() {
        // a dark defect for the model, and a speck for Telea two pixels away from it
        let mut m = Mask::new(300, 200);
        for y in 80..120 {
            for x in 100..140 {
                m.set(x, y, true);
            }
        }
        for y in 98..101 {
            for x in 142..145 {
                m.set(x, y, true);
            }
        }
        let img = Rgb32::from_fn(
            300,
            200,
            |x, y| if m.get(x, y) { [0.0; 3] } else { [0.5; 3] },
        );
        // the model fills with the colour of the background
        struct Grey;
        impl Inpainter for Grey {
            fn inpaint(
                &mut self,
                crops: &[Rgb32],
                _masks: &[Mask],
                _batch_size: usize,
            ) -> PortResult<Vec<Rgb32>> {
                Ok(crops
                    .iter()
                    .map(|c| Rgb32::filled(c.width(), c.height(), [0.5; 3]))
                    .collect())
            }
            fn fingerprint(&self) -> String {
                "grey".into()
            }
        }
        let (out, metrics) = inpaint(&img, &m, &InpaintParams::default(), Some(&mut Grey)).unwrap();
        assert_eq!((metrics.telea_spots, metrics.lama_spots), (1, 1));
        for y in 98..101 {
            for x in 142..145 {
                let v = out.px(x, y)[0];
                assert!((v - 0.5).abs() < 0.01, "{x},{y}: {v}");
            }
        }
    }

    #[test]
    fn tiny_images_are_filled() {
        for (w, h) in [(0, 0), (0, 5), (1, 1), (3, 200), (200, 3)] {
            let img = Rgb32::filled(w, h, [0.5; 3]);
            for m in [Mask::new(w, h), Mask::from_fn(w, h, |x, _| [x > 0])] {
                for method in [InpaintMethod::Auto, InpaintMethod::Telea] {
                    let p = InpaintParams {
                        method,
                        ..Default::default()
                    };
                    let (out, _) = inpaint(&img, &m, &p, Some(&mut ByWindow(0))).unwrap();
                    assert_eq!(out.dims(), (w, h));
                }
            }
        }
    }

    #[test]
    fn a_mask_without_any_clean_pixel_is_an_error() {
        // 3x3 is small enough for Telea, 7x7 goes to the model
        for n in [3, 7] {
            let img = Rgb32::filled(n, n, [0.5; 3]);
            let m = Mask::filled(n, n, [true]);
            let p = InpaintParams::default();
            assert!(inpaint(&img, &m, &p, None).is_err());
            assert!(inpaint(&img, &m, &p, Some(&mut ByWindow(0))).is_err());
        }
    }

    #[test]
    fn defects_on_the_image_edge_share_a_window() {
        let m = Mask::from_fn(512, 512, |x, y| [x < 41 && y % 5 == 2]);
        let cc = connected_components(&m);
        assert!(cc.stats.len() > 100);
        assert_eq!(plan_crops(&cc.stats, 512, 512, 512).0.len(), 1);
    }

    #[test]
    fn the_method_names_the_model_only_if_it_ran() {
        let img = Rgb32::filled(60, 60, [0.5; 3]);
        let mut m = Mask::new(60, 60);
        m.set(30, 30, true);
        let (_, metrics) =
            inpaint(&img, &m, &InpaintParams::default(), Some(&mut ByWindow(0))).unwrap();
        assert_eq!(metrics.method, "telea");
    }

    /// Returns `n` images of the given size (and value) whatever it is asked for.
    struct Fixed(usize, usize, f32);
    impl Inpainter for Fixed {
        fn inpaint(
            &mut self,
            _crops: &[Rgb32],
            _masks: &[Mask],
            _batch_size: usize,
        ) -> PortResult<Vec<Rgb32>> {
            Ok(vec![Rgb32::filled(self.1, self.1, [self.2; 3]); self.0])
        }
        fn fingerprint(&self) -> String {
            "fixed".into()
        }
    }

    #[test]
    fn unusable_model_output_is_an_error() {
        let mut m = Mask::new(600, 600);
        for y in 300..320 {
            for x in 300..320 {
                m.set(x, y, true);
            }
        }
        let img = Rgb32::filled(600, 600, [0.5; 3]);
        let p = InpaintParams::default();
        assert!(inpaint(&img, &m, &p, Some(&mut Fixed(1, 512, 0.5))).is_ok());
        for mut bad in [
            Fixed(0, 512, 0.5),
            Fixed(1, 511, 0.5),
            Fixed(1, 512, f32::NAN),
        ] {
            assert!(inpaint(&img, &m, &p, Some(&mut bad)).is_err());
        }
    }

    #[test]
    fn method_lama_needs_the_model() {
        let mut m = Mask::new(60, 60);
        m.set(30, 30, true);
        let img = Rgb32::filled(60, 60, [0.5; 3]);
        let with = |method| InpaintParams {
            method,
            ..Default::default()
        };
        assert!(inpaint(&img, &m, &with(InpaintMethod::Lama), None).is_err());
        assert!(inpaint(&img, &m, &with(InpaintMethod::Auto), None).is_ok());
    }
}
