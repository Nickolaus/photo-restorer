//! Binary dilation with OpenCV structuring elements.
//!
//! A structuring element is stored as one horizontal half-width per row offset (all OpenCV
//! shapes used here are symmetric), so dilation is "horizontal run dilation per distinct width,
//! then OR of shifted rows".

use crate::buffer::Mask;
use rayon::prelude::*;

/// Symmetric structuring element: `rows[i] = (dy, half_width)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    rows: Vec<(isize, usize)>,
}

impl Element {
    /// `cv2.getStructuringElement(MORPH_RECT, (2rx+1, 2ry+1))`.
    pub fn rect(rx: usize, ry: usize) -> Self {
        Self {
            rows: (-(ry as isize)..=ry as isize).map(|dy| (dy, rx)).collect(),
        }
    }

    /// `cv2.getStructuringElement(MORPH_CROSS, (3, 3))`.
    pub fn cross3() -> Self {
        Self {
            rows: vec![(-1, 0), (0, 1), (1, 0)],
        }
    }

    /// `cv2.getStructuringElement(MORPH_ELLIPSE, (2r+1, 2r+1))`, same rasterization as OpenCV.
    pub fn ellipse(r: usize) -> Self {
        let ri = r as isize;
        let inv_r2 = if r > 0 {
            1.0 / (r as f64 * r as f64)
        } else {
            0.0
        };
        let mut rows = Vec::new();
        for i in 0..=2 * ri {
            let dy = i - ri;
            let dx = if dy.unsigned_abs() <= r {
                // saturate_cast<int>(c * sqrt((r*r - dy*dy) * inv_r2)), cvRound = ties to even
                (r as f64 * (((ri * ri - dy * dy) as f64) * inv_r2).sqrt()).round_ties_even()
                    as usize
            } else {
                continue;
            };
            rows.push((dy, dx.min(r)));
        }
        Self { rows }
    }

    /// Half-widths per row offset (for tests and inspection).
    pub fn rows(&self) -> &[(isize, usize)] {
        &self.rows
    }
}

/// Dilate `src` by `el` (pixels outside the image count as unset).
pub fn dilate(src: &Mask, el: &Element) -> Mask {
    let (w, h) = src.dims();
    if w == 0 || h == 0 {
        return src.clone();
    }
    let mut widths: Vec<usize> = el.rows.iter().map(|r| r.1).collect();
    widths.sort_unstable();
    widths.dedup();
    let hdil: Vec<(usize, Mask)> = widths
        .iter()
        .map(|&r| (r, dilate_horizontal(src, r)))
        .collect();
    let lookup = |r: usize| &hdil.iter().find(|(k, _)| *k == r).expect("width").1;
    let mut out = Mask::new(w, h);
    out.par_rows_mut().for_each(|(y, row)| {
        for &(dy, r) in &el.rows {
            let yy = y as isize + dy;
            if yy < 0 || yy >= h as isize {
                continue;
            }
            let srow = lookup(r).row(yy as usize);
            for (o, &s) in row.iter_mut().zip(srow) {
                *o |= s;
            }
        }
    });
    out
}

/// Each row: `out[x] = any(src[x-r ..= x+r])`.
fn dilate_horizontal(src: &Mask, r: usize) -> Mask {
    let (w, h) = src.dims();
    let r = r.min(w - 1); // keeps the "nothing seen yet" distances below out of reach
    if r == 0 {
        return src.clone();
    }
    let mut out = Mask::new(w, h);
    out.par_rows_mut().for_each(|(y, row)| {
        let s = src.row(y);
        // distance to the last set pixel seen from the left, and from the right
        let mut last: isize = isize::MIN / 2;
        for x in 0..w {
            if s[x] {
                last = x as isize;
            }
            row[x] = (x as isize - last) as usize <= r;
        }
        let mut next: isize = isize::MAX / 2;
        for x in (0..w).rev() {
            if s[x] {
                next = x as isize;
            }
            if (next - x as isize) as usize <= r {
                row[x] = true;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ellipse_matches_opencv() {
        // cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)):
        // [[0,0,1,0,0],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[0,0,1,0,0]]
        assert_eq!(
            Element::ellipse(2).rows(),
            &[(-2, 0), (-1, 2), (0, 2), (1, 2), (2, 0)]
        );
        // (7, 7): rows 0 and 6 -> [0,0,0,1,0,0,0]; rows 1 and 5 -> [0,1,1,1,1,1,0]
        assert_eq!(
            Element::ellipse(3).rows(),
            &[(-3, 0), (-2, 2), (-1, 3), (0, 3), (1, 3), (2, 2), (3, 0)]
        );
    }

    #[test]
    fn huge_width_keeps_an_unset_mask_unset() {
        let el = Element::rect(isize::MAX as usize / 2, 0);
        assert_eq!(dilate(&Mask::new(1, 1), &el).count(), 0);
        let mut m = Mask::new(5, 2);
        assert_eq!(dilate(&m, &el).count(), 0);
        m.set(4, 0, true);
        assert_eq!(dilate(&m, &el).count(), 5); // the whole row, not the other one
    }

    #[test]
    fn dilate_single_pixel() {
        let mut m = Mask::new(9, 9);
        m.set(4, 4, true);
        let d = dilate(&m, &Element::ellipse(2));
        assert_eq!(d.count(), 17); // 1 + 5 + 5 + 5 + 1
    }
}
