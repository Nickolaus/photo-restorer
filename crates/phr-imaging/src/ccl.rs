//! Connected components (8-connectivity) with per-component statistics, like
//! `cv2.connectedComponentsWithStats(mask, connectivity=8)`.
//!
//! Run-based two-pass labelling: foreground runs per row (parallel), union of overlapping runs
//! of neighbouring rows, labels numbered in raster order of each component's first pixel.
//! Label 0 is the background.

use crate::buffer::{Image, Mask};
use rayon::prelude::*;

/// Bounding box and area of one component (OpenCV `CC_STAT_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompStat {
    pub left: usize,
    pub top: usize,
    pub width: usize,
    pub height: usize,
    pub area: usize,
}

impl CompStat {
    pub fn right(&self) -> usize {
        self.left + self.width
    }
    pub fn bottom(&self) -> usize {
        self.top + self.height
    }
}

/// Result of labelling: `labels` (0 = background) and `stats[label]` (`stats[0]` unused).
#[derive(Clone, Debug)]
pub struct Components {
    pub labels: Image<u32, 1>,
    pub stats: Vec<CompStat>,
}

impl Components {
    /// Number of components (without the background).
    pub fn count(&self) -> usize {
        self.stats.len() - 1
    }
}

#[derive(Clone, Copy)]
struct Run {
    x0: u32,
    x1: u32, // exclusive
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        parent[i as usize] = parent[parent[i as usize] as usize];
        i = parent[i as usize];
    }
    i
}

fn union(parent: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb {
        // keep the smaller id as root, so the root is the run that comes first in raster order
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        parent[hi as usize] = lo;
    }
}

fn runs_per_row(mask: &Mask) -> Vec<Vec<Run>> {
    (0..mask.height())
        .into_par_iter()
        .map(|y| {
            let row = mask.row(y);
            let mut runs = Vec::new();
            let mut x = 0;
            while x < row.len() {
                if row[x] {
                    let x0 = x;
                    while x < row.len() && row[x] {
                        x += 1;
                    }
                    runs.push(Run {
                        x0: x0 as u32,
                        x1: x as u32,
                    });
                } else {
                    x += 1;
                }
            }
            runs
        })
        .collect()
}

/// Count components without building a label image.
pub fn count_components(mask: &Mask) -> usize {
    let rows = runs_per_row(mask);
    let (parent, _) = link(&rows);
    let mut p = parent;
    (0..p.len() as u32)
        .filter(|&i| find(&mut p, i) == i)
        .count()
}

fn link(rows: &[Vec<Run>]) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut n = 0u32;
    for r in rows {
        offsets.push(n);
        n += r.len() as u32;
    }
    offsets.push(n);
    let mut parent: Vec<u32> = (0..n).collect();
    for y in 1..rows.len() {
        let (prev, cur) = (&rows[y - 1], &rows[y]);
        let (po, co) = (offsets[y - 1], offsets[y]);
        let mut j = 0;
        for (i, r) in cur.iter().enumerate() {
            // 8-connectivity: [x0, x1) touches [p.x0, p.x1) if p.x0 <= x1 && p.x1 >= x0 (one pixel diagonal)
            while j < prev.len() && prev[j].x1 < r.x0 {
                j += 1;
            }
            let mut k = j;
            while k < prev.len() && prev[k].x0 <= r.x1 {
                union(&mut parent, co + i as u32, po + k as u32);
                k += 1;
            }
        }
    }
    (parent, offsets)
}

/// Label the set pixels of `mask`.
pub fn connected_components(mask: &Mask) -> Components {
    let (w, h) = mask.dims();
    let rows = runs_per_row(mask);
    let (mut parent, offsets) = link(&rows);
    let n = parent.len();
    // final labels in order of the root run's index (= raster order of the component's first pixel)
    let mut label_of_root = vec![0u32; n];
    let mut next = 1u32;
    let mut run_label = vec![0u32; n];
    for i in 0..n as u32 {
        let r = find(&mut parent, i);
        if r == i {
            label_of_root[i as usize] = next;
            next += 1;
        }
        run_label[i as usize] = label_of_root[r as usize];
    }
    let mut stats = vec![CompStat::default(); next as usize];
    let mut ext = vec![(usize::MAX, usize::MAX, 0usize, 0usize); next as usize]; // x0, y0, x1, y1
    for (y, rs) in rows.iter().enumerate() {
        for (i, r) in rs.iter().enumerate() {
            let l = run_label[(offsets[y] + i as u32) as usize] as usize;
            let e = &mut ext[l];
            e.0 = e.0.min(r.x0 as usize);
            e.1 = e.1.min(y);
            e.2 = e.2.max(r.x1 as usize);
            e.3 = e.3.max(y + 1);
            stats[l].area += (r.x1 - r.x0) as usize;
        }
    }
    for l in 1..next as usize {
        let e = ext[l];
        stats[l].left = e.0;
        stats[l].top = e.1;
        stats[l].width = e.2 - e.0;
        stats[l].height = e.3 - e.1;
    }
    let mut labels = Image::<u32, 1>::new(w, h);
    labels.par_rows_mut().for_each(|(y, row)| {
        for (i, r) in rows[y].iter().enumerate() {
            let l = run_label[(offsets[y] + i as u32) as usize];
            row[r.x0 as usize..r.x1 as usize].fill(l);
        }
    });
    Components { labels, stats }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(rows: &[&str]) -> Mask {
        let w = rows[0].len();
        let data = rows
            .iter()
            .flat_map(|r| r.chars().map(|c| c == '#'))
            .collect();
        Mask::from_vec(w, rows.len(), data).unwrap()
    }

    #[test]
    fn eight_connectivity_and_stats() {
        let m = mask(&["#..#....", ".#..#...", "......##", "##....##"]);
        let c = connected_components(&m);
        // diagonal chains are connected: {(0,0),(1,1)}, {(3,0),(4,1)}, {(6..8,2..4)}, {(0..2,3)}
        assert_eq!(c.count(), 4);
        assert_eq!(
            c.stats[1],
            CompStat {
                left: 0,
                top: 0,
                width: 2,
                height: 2,
                area: 2
            }
        );
        assert_eq!(
            c.stats[2],
            CompStat {
                left: 3,
                top: 0,
                width: 2,
                height: 2,
                area: 2
            }
        );
        assert_eq!(
            c.stats[3],
            CompStat {
                left: 6,
                top: 2,
                width: 2,
                height: 2,
                area: 4
            }
        );
        assert_eq!(
            c.stats[4],
            CompStat {
                left: 0,
                top: 3,
                width: 2,
                height: 1,
                area: 2
            }
        );
        assert_eq!(c.labels.get(1, 1), 1);
        assert_eq!(count_components(&m), 4);
    }

    #[test]
    fn u_shape_merges() {
        let m = mask(&["#...#", "#...#", "#####"]);
        assert_eq!(connected_components(&m).count(), 1);
    }
}
