//! Evaluate scan-border trimming against the exact smear masks of `mise run smear-testdata`.
//!
//! usage: eval_border ROOT [CONTROL_ROOT]
//!
//! Per edge, along the span the two perpendicular trims keep:
//! - need: the deepest smear that came from that picture side;
//! - left: smear left over, need - trim (counted when > 2 px + 3 % of need);
//! - over: trim beyond max(need, outer strip) (counted when > margin + max(6 px, 10 % of need)).
//!
//! CONTROL_ROOT holds the same copies cropped to where the smear ends: an edge whose control copy is already trimmed
//! beyond margin + 6 px is a picture-content false positive and counted as `base`, so smear-specific
//! errors stand apart.

use phr_core::config::BorderParams;
use phr_core::steps::border::{self, Trim};
use phr_imaging::buffer::Mask;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

const EDGES: [&str; 4] = ["top", "bottom", "left", "right"];

fn trim_of(t: &Trim, e: &str) -> usize {
    match e {
        "top" => t.top,
        "bottom" => t.bottom,
        "left" => t.left,
        _ => t.right,
    }
}

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn detect(path: &Path) -> Result<Trim> {
    let (img, _) = phr_io::read_image(path)?;
    Ok(border::detect(&img, &BorderParams::default()).0)
}

#[derive(Deserialize)]
struct Copy {
    file: String,
    size: u64,
    truth: BTreeMap<String, Side>,
}

#[derive(Deserialize)]
struct Side {
    kind: String,
    strip: usize,
}

/// Deepest leading run of smear from edge `e`, over the positions along it that `t` keeps.
fn need(m: &Mask, e: &str, t: &Trim) -> usize {
    let (w, h) = m.dims();
    let px = |x: usize, y: usize| m.as_slice()[y * w + x];
    let run = |n: usize, at: &dyn Fn(usize) -> bool| (0..n).take_while(|&i| at(i)).count();
    match e {
        "top" | "bottom" => {
            let d = (t.left..w.saturating_sub(t.right)).map(|x| {
                if e == "top" {
                    run(h, &|i| px(x, i))
                } else {
                    run(h, &|i| px(x, h - 1 - i))
                }
            });
            d.max().unwrap_or(0)
        }
        _ => {
            let d = (t.top..h.saturating_sub(t.bottom)).map(|y| {
                if e == "left" {
                    run(w, &|i| px(i, y))
                } else {
                    run(w, &|i| px(w - 1 - i, y))
                }
            });
            d.max().unwrap_or(0)
        }
    }
}

/// Picture lost for nothing: what `got` cuts from the area that trimming exactly `must` leaves.
fn over_trimmed(w: usize, h: usize, must: &Trim, got: &Trim) -> usize {
    let area = |t: &Trim| w.saturating_sub(t.left + t.right) * h.saturating_sub(t.top + t.bottom);
    let both = Trim {
        top: must.top.max(got.top),
        bottom: must.bottom.max(got.bottom),
        left: must.left.max(got.left),
        right: must.right.max(got.right),
    };
    area(must) - area(&both)
}

struct Edge {
    line: Option<String>,
    key: (u64, String, &'static str),
    /// what has to go: smear or strip
    must: usize,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = Path::new(
        args.first()
            .ok_or("usage: eval_border ROOT [CONTROL_ROOT]")?,
    );
    let control = args.get(1).map(Path::new);
    // written last: a folder without it is incomplete
    let truth = |dir: &Path| {
        let file = dir.join("truth.jsonl");
        std::fs::read_to_string(&file).map_err(|e| {
            let file = file.display();
            format!("{file}: {e} (run `mise run smear-testdata` first)")
        })
    };
    control.map(truth).transpose()?;
    let copies: Vec<Copy> = truth(root)?
        .lines()
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;

    let per_copy: Vec<(Vec<Edge>, usize, usize, usize)> = copies
        .par_iter()
        .map(|c| {
            let stem = c.file.trim_end_matches(".jpg");
            let tr = detect(&root.join("input").join(&c.file))?;
            let ctrl = control
                .map(|r| detect(&r.join("input").join(&c.file)))
                .transpose()?;
            let side: Vec<Mask> = EDGES
                .iter()
                .map(|e| phr_io::read_mask(&root.join("masks").join(format!("{stem}_{e}.png"))))
                .collect::<std::result::Result<_, _>>()?;
            let (w, h) = side[0].dims();
            // margin as the border step computes it (border.rs: 7 px at the 13644 px reference)
            let margin = (7.0 * w.max(h) as f64 / 13644.0).ceil() as usize;
            let (mut left_px, mut total_px) = (0, 0);
            for y in 0..h {
                for x in 0..w {
                    if side.iter().any(|m| m.as_slice()[y * w + x]) {
                        total_px += 1;
                        let kept = y >= tr.top && y < h - tr.bottom && x >= tr.left && x < w - tr.right;
                        left_px += usize::from(kept);
                    }
                }
            }
            let edges = EDGES
                .iter()
                .zip(&side)
                .map(|(&e, m)| {
                    let truth = c.truth.get(e).ok_or_else(|| format!("{stem}: no {e}"))?;
                    let need = need(m, e, &tr);
                    let strip = truth.strip;
                    let got = trim_of(&tr, e);
                    let leftover = need.saturating_sub(got);
                    let over = got.saturating_sub(need.max(strip));
                    let kind = if need == 0 { "clean" } else { &truth.kind };
                    let mut v = "ok";
                    if leftover as f64 > 2.0 + 0.03 * need as f64 {
                        v = "left";
                    }
                    if over as f64 > margin as f64 + 6f64.max(0.1 * need as f64) {
                        let base = ctrl.as_ref().is_some_and(|t| trim_of(t, e) > margin + 6);
                        v = match (v, base) {
                            ("ok", true) => "base",
                            ("ok", false) => "over",
                            _ => "both",
                        };
                    }
                    let line = (v != "ok").then(|| {
                        format!("{v:5} {stem:28} {e:6} {kind:5} need {need:3} strip {strip:2} got {got:3} left {leftover:3} over {over:3}")
                    });
                    Ok(Edge { line, key: (c.size, kind.to_string(), v), must: need.max(strip) })
                })
                .collect::<Result<Vec<Edge>>>()?;
            let must = Trim {
                top: edges[0].must,
                bottom: edges[1].must,
                left: edges[2].must,
                right: edges[3].must,
            };
            Ok((edges, left_px, total_px, over_trimmed(w, h, &must, &tr)))
        })
        .collect::<Result<_>>()?;

    let mut stats: BTreeMap<(u64, String), BTreeMap<&str, usize>> = BTreeMap::new();
    let (mut left_px, mut total_px, mut over_px) = (0, 0, 0);
    for (edges, l, t, o) in &per_copy {
        left_px += l;
        total_px += t;
        over_px += o;
        for e in edges {
            if let Some(line) = &e.line {
                println!("{line}");
            }
            *stats
                .entry((e.key.0, e.key.1.clone()))
                .or_default()
                .entry(e.key.2)
                .or_default() += 1;
        }
    }
    for ((size, kind), v) in &stats {
        println!("{size} {kind:5} {v:?}");
    }
    println!(
        "leftover smear {left_px} of {total_px} px ({:.1} %), over-trimmed picture {over_px} px",
        100.0 * left_px as f64 / total_px.max(1) as f64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn over_trimmed_picture_counts_corners_once() {
        let trim = |top, left| Trim {
            top,
            left,
            ..Trim::default()
        };
        assert_eq!(over_trimmed(100, 100, &trim(0, 0), &trim(10, 10)), 1900);
        assert_eq!(over_trimmed(100, 100, &trim(10, 0), &trim(10, 5)), 450);
        assert_eq!(over_trimmed(100, 100, &trim(10, 5), &trim(4, 0)), 0);
    }
}
