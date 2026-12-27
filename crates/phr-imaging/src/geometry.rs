//! Similarity transform estimation (rotation + uniform scale + translation), the replacement for
//! `cv2.estimateAffinePartial2D(src, dst, method=LMEDS)` in face alignment.
//!
//! Least-median-of-squares over all point pairs (deterministic, unlike OpenCV's random sampling),
//! then a least-squares (Umeyama) refit on the inliers.

use crate::warp::Affine;

type Pt = [f64; 2];

/// Least-squares similarity mapping `src` to `dst` (Umeyama 1991, no reflection).
/// `None` when the points do not determine one or are not finite.
pub fn umeyama(src: &[Pt], dst: &[Pt]) -> Option<Affine> {
    let n = src.len();
    if n < 2 || n != dst.len() {
        return None;
    }
    let mean = |p: &[Pt]| {
        let s = p.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
        [s[0] / n as f64, s[1] / n as f64]
    };
    let (ms, md) = (mean(src), mean(dst));
    // for 2-D similarity: [a -b; b a] minimizing sum |A s + t - d|^2
    let (mut sxx, mut sab, mut sba) = (0.0, 0.0, 0.0);
    for (s, d) in src.iter().zip(dst) {
        let (x, y) = (s[0] - ms[0], s[1] - ms[1]);
        let (u, v) = (d[0] - md[0], d[1] - md[1]);
        sxx += x * x + y * y;
        sab += x * u + y * v;
        sba += x * v - y * u;
    }
    if sxx < 1e-12 {
        return None;
    }
    let a = sab / sxx;
    let b = sba / sxx;
    let tx = md[0] - (a * ms[0] - b * ms[1]);
    let ty = md[1] - (b * ms[0] + a * ms[1]);
    let m = [[a, -b, tx], [b, a, ty]];
    m.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

fn residual2(m: &Affine, s: &Pt, d: &Pt) -> f64 {
    let x = m[0][0] * s[0] + m[0][1] * s[1] + m[0][2] - d[0];
    let y = m[1][0] * s[0] + m[1][1] * s[1] + m[1][2] - d[1];
    x * x + y * y
}

/// Robust similarity estimate (LMedS over all pairs, then least squares on inliers).
pub fn estimate_similarity_lmeds(src: &[Pt], dst: &[Pt]) -> Option<Affine> {
    let n = src.len();
    if n < 2 || n != dst.len() {
        return None;
    }
    let mut best: Option<(f64, Affine)> = None;
    for i in 0..n {
        for j in i + 1..n {
            let Some(m) = umeyama(&[src[i], src[j]], &[dst[i], dst[j]]) else {
                continue;
            };
            let mut r: Vec<f64> = src
                .iter()
                .zip(dst)
                .map(|(s, d)| residual2(&m, s, d))
                .collect();
            r.sort_by(f64::total_cmp);
            let med = r[n / 2];
            if best.as_ref().is_none_or(|(b, _)| med < *b) {
                best = Some((med, m));
            }
        }
    }
    let (med, m) = best?;
    // OpenCV-style inlier threshold from the median
    let sigma = 2.5 * 1.4826 * (1.0 + 5.0 / (n as f64 - 2.0).max(1.0)) * med.sqrt();
    let thr = (sigma * sigma).max(1e-6);
    let (s_in, d_in): (Vec<Pt>, Vec<Pt>) = src
        .iter()
        .zip(dst)
        .filter(|(s, d)| residual2(&m, s, d) <= thr)
        .map(|(s, d)| (*s, *d))
        .unzip();
    if s_in.len() >= 2 {
        umeyama(&s_in, &d_in)
    } else {
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_points_are_ignored_or_rejected() {
        let good = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]];
        let mut src = good.to_vec();
        src.insert(0, [f64::NAN, 1.0]);
        let mut dst = good.to_vec();
        dst.insert(0, [1.0, 1.0]);
        assert_eq!(umeyama(&src, &dst), None);
        let m = estimate_similarity_lmeds(&src, &dst).unwrap();
        assert!(
            (m[0][0] - 1.0).abs() < 1e-9 && m[0][2].abs() < 1e-9,
            "{m:?}"
        );
        let nan = [[f64::NAN; 2]; 3];
        assert_eq!(estimate_similarity_lmeds(&nan, &nan), None);
    }

    #[test]
    fn recovers_similarity_with_outlier() {
        let m: Affine = [[0.8, -0.3, 12.0], [0.3, 0.8, -4.0]];
        let src: Vec<Pt> = vec![
            [10.0, 10.0],
            [50.0, 12.0],
            [30.0, 40.0],
            [15.0, 60.0],
            [45.0, 58.0],
        ];
        let mut dst: Vec<Pt> = src
            .iter()
            .map(|s| {
                [
                    m[0][0] * s[0] + m[0][1] * s[1] + m[0][2],
                    m[1][0] * s[0] + m[1][1] * s[1] + m[1][2],
                ]
            })
            .collect();
        let e = umeyama(&src, &dst).unwrap();
        assert!((e[0][0] - 0.8).abs() < 1e-9 && (e[1][2] + 4.0).abs() < 1e-9);
        dst[2] = [500.0, -300.0];
        let r = estimate_similarity_lmeds(&src, &dst).unwrap();
        assert!(
            (r[0][0] - 0.8).abs() < 1e-6 && (r[0][1] + 0.3).abs() < 1e-6,
            "{r:?}"
        );
    }
}
