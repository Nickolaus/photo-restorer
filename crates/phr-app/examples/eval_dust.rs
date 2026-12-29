//! Measure dust detection against the exact masks of `mise run dust-testdata`, optionally with
//! several settings: `mise run eval-dust --grid texture_ratio=5,7 max_spot_px=30,40`.
//!
//! usage: eval_dust ROOT [--grid key=v1,v2 ...]   (keys of [steps.dust])
//!
//! Averages over the slides:
//! - recall: share of the defects that the mask touches; `visible` counts only those with a local
//!   contrast of at least 0.08;
//! - false spots: spots of the mask that are not within 4 px of any defect;
//! - masked beside defects: share of the picture that the mask covers more than 4 px away from any
//!   defect, also by spots that touch one.

use phr_core::config::{Config, Steps};
use phr_core::steps::dust;
use phr_imaging::buffer::{Gray8, Mask, Rgb32};
use phr_imaging::ccl::{Components, connected_components};
use phr_imaging::median::median_blur;
use phr_imaging::morph::{Element, dilate};
use rayon::prelude::*;
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Setting = Vec<(String, toml::Value)>;

const VISIBLE_CONTRAST: f32 = 0.08;

struct Slide {
    img: Rgb32,
    defects: Mask,
    visible: Mask,
}

/// The defects that stand out against the local median.
fn visible(lum: &Gray8, defects: &Mask) -> Mask {
    let bg = median_blur(lum, 61);
    let cc = connected_components(defects);
    let mut peak = vec![0f32; cc.stats.len()];
    for ((&l, &b), &v) in cc
        .labels
        .as_slice()
        .iter()
        .zip(bg.as_slice())
        .zip(lum.as_slice())
    {
        peak[l as usize] = peak[l as usize].max(b.abs_diff(v) as f32 / 255.0);
    }
    let (w, h) = defects.dims();
    Mask::from_fn(w, h, |x, y| {
        let l = cc.labels.get(x, y) as usize;
        [l > 0 && peak[l] >= VISIBLE_CONTRAST]
    })
}

/// How many components a mask touches.
fn touched(cc: &Components, mask: &Mask) -> usize {
    let labels = cc.labels.as_slice().iter().zip(mask.as_slice());
    let hit: HashSet<u32> = labels
        .filter(|&(&l, &m)| l > 0 && m)
        .map(|(&l, _)| l)
        .collect();
    hit.len()
}

/// Share of the defects that the mask touches.
fn recall(mask: &Mask, defects: &Mask) -> f64 {
    let cc = connected_components(defects);
    touched(&cc, mask) as f64 / cc.count().max(1) as f64
}

/// Spots of the mask away from every defect, and the share of the picture masked away from them.
fn false_spots(mask: &Mask, defects: &Mask) -> (usize, f64) {
    let near = dilate(defects, &Element::rect(4, 4));
    let cc = connected_components(mask);
    (cc.count() - touched(&cc, &near), mask.and_not(&near).mean())
}

/// Every combination of the `key=v1,v2` arguments; one empty setting without any.
fn settings(grid: &[String]) -> Result<Vec<Setting>> {
    let mut all: Vec<Setting> = vec![vec![]];
    for g in grid {
        let (key, values) = g
            .split_once('=')
            .ok_or_else(|| format!("not key=value: {g}"))?;
        // the pipeline acts on these, not the detection: every value would give the same numbers
        if key == "enabled" || key.starts_with("protect_faces") {
            return Err(format!("{key} makes no difference here").into());
        }
        let mut next = Vec::new();
        for s in &all {
            for text in values.split(',') {
                let parsed = format!("v = {text}").parse::<toml::Table>().ok();
                let v = parsed.and_then(|mut t| t.remove("v"));
                let v = v.unwrap_or_else(|| toml::Value::String(text.to_string()));
                next.push([s.clone(), vec![(key.to_string(), v)]].concat());
            }
        }
        all = next;
    }
    Ok(all)
}

fn steps(setting: &Setting) -> Result<Steps> {
    let dust = toml::Value::Table(setting.iter().cloned().collect());
    let steps = toml::Table::from_iter([("dust".to_string(), dust)]);
    // as a config, so the same limits apply; it needs a folder, which is not used
    let steps = toml::Table::from_iter([("steps".to_string(), toml::Value::Table(steps))]);
    let config = format!("inbox.root = \"unused\"\n{steps}");
    let config = Config::from_toml(&config, Path::new("--grid"))?;
    Ok(config.steps().clone())
}

fn load(root: &Path) -> Result<Vec<Slide>> {
    let masks = root.join("masks");
    let mut names: Vec<String> = std::fs::read_dir(&masks)
        .map_err(|e| {
            format!(
                "{}: {e} (run `mise run dust-testdata` first)",
                masks.display()
            )
        })?
        .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_>>()?;
    names.sort();
    if names.is_empty() {
        return Err(format!("no masks in {}", masks.display()).into());
    }
    names
        .par_iter()
        .map(|name| {
            let defects = phr_io::read_mask(&masks.join(name))?;
            let (img, _) =
                phr_io::read_image(&root.join("input").join(name.trim_end_matches(".png")))?;
            if img.dims() != defects.dims() {
                return Err(format!("{name}: slide and mask differ in size").into());
            }
            let visible = visible(&dust::luma8(&img), &defects);
            Ok(Slide {
                img,
                defects,
                visible,
            })
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (root, grid) = match args.as_slice() {
        [root] => (root, &[][..]),
        [root, flag, grid @ ..] if flag == "--grid" && !grid.is_empty() => (root, grid),
        _ => return Err("usage: eval_dust ROOT [--grid key=v1,v2 ...]".into()),
    };
    let settings: Vec<(Setting, Steps)> = settings(grid)?
        .into_iter()
        .map(|s| Ok((s.clone(), steps(&s)?)))
        .collect::<Result<_>>()?;
    let slides = load(Path::new(root))?;
    println!("{} slides", slides.len());
    let mean = |v: &dyn Fn(&(f64, f64, (usize, f64))) -> f64, r: &[(f64, f64, (usize, f64))]| {
        r.iter().map(v).sum::<f64>() / r.len() as f64
    };
    for (setting, steps) in &settings {
        let r: Vec<_> = slides
            .iter()
            .map(|s| {
                let mask = dust::detect(&s.img, &steps.dust, None).0;
                (
                    recall(&mask, &s.visible),
                    recall(&mask, &s.defects),
                    false_spots(&mask, &s.defects),
                )
            })
            .collect();
        let name: Vec<String> = setting.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!(
            "recall visible {:5.1} % (all {:5.1} %)  false spots {:6.1}  masked beside defects {:.3} %  {}",
            100.0 * mean(&|x| x.0, &r),
            100.0 * mean(&|x| x.1, &r),
            mean(&|x| x.2.0 as f64, &r),
            100.0 * mean(&|x| x.2.1, &r),
            name.join(" ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 100 x 100 px with 10 x 10 px squares.
    fn squares(at: &[(usize, usize)]) -> Mask {
        Mask::from_fn(100, 100, |x, y| {
            [at.iter()
                .any(|&(a, b)| (a..a + 10).contains(&x) && (b..b + 10).contains(&y))]
        })
    }

    #[test]
    fn counts_found_defects_and_false_spots() {
        let defects = squares(&[(10, 10), (50, 10)]);
        // on the first defect, 3 px below the second one, and far from both
        let mask = squares(&[(15, 15), (50, 23), (70, 70)]);
        assert_eq!(recall(&mask, &defects), 0.5);
        assert_eq!(false_spots(&mask, &defects), (1, 0.0209));
    }

    #[test]
    fn faint_defects_are_not_visible() {
        let defects = squares(&[(10, 10), (50, 10)]);
        let lum = Gray8::from_fn(100, 100, |x, y| {
            [match (defects.get(x, y), x < 40) {
                (false, _) => 128,
                (true, true) => 128 - 30,
                (true, false) => 128 + 15,
            }]
        });
        assert_eq!(
            visible(&lum, &defects).as_slice(),
            squares(&[(10, 10)]).as_slice()
        );
    }

    #[test]
    fn a_grid_gives_every_combination() {
        let grid = |a: &[&str]| settings(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(grid(&[]).unwrap(), [vec![]]);
        let all = grid(&["texture_ratio=5,7.5", "max_spot_px=30,40"]).unwrap();
        assert_eq!(all.len(), 4);
        assert_eq!(steps(&all[2]).unwrap().dust.texture_ratio, 7.5);
        assert!(grid(&["texture_ratio"]).is_err());
        assert!(steps(&grid(&["texture_ratio="]).unwrap()[0]).is_err());
        assert!(steps(&grid(&["texture_ratio=-1"]).unwrap()[0]).is_err());
        assert!(steps(&grid(&["polarity=dark"]).unwrap()[0]).is_ok());
        assert!(grid(&["enabled=true,false"]).is_err());
        assert!(grid(&["protect_faces_score=0.5"]).is_err());
        assert!(steps(&grid(&["textur_ratio=5"]).unwrap()[0]).is_err());
    }
}
