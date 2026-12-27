//! numpy-compatible order statistics.

/// `np.percentile(values, q)` with the default linear interpolation. Reorders `values`.
pub fn percentile(values: &mut [f32], q: f64) -> f64 {
    assert!(!values.is_empty(), "percentile of an empty set");
    let n = values.len();
    let pos = (q / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let cmp = |a: &f32, b: &f32| a.total_cmp(b);
    let (_, &mut v_lo, right) = values.select_nth_unstable_by(lo, cmp);
    if hi == lo {
        return v_lo as f64;
    }
    let v_hi = right.iter().copied().min_by(cmp).unwrap_or(v_lo);
    let frac = pos - lo as f64;
    v_lo as f64 + (v_hi as f64 - v_lo as f64) * frac
}

/// Several percentiles of the same data (sorts a copy once).
pub fn percentiles(values: &[f32], qs: &[f64]) -> Vec<f64> {
    let mut v = values.to_vec();
    v.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = v.len();
    qs.iter()
        .map(|&q| {
            let pos = (q / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            v[lo] as f64 + (v[hi] as f64 - v[lo] as f64) * (pos - lo as f64)
        })
        .collect()
}

/// `np.median` (mean of the two middle values for even counts). Reorders `values`.
pub fn median(values: &mut [f32]) -> f64 {
    percentile(values, 50.0)
}

/// Mean in f64 (order-independent enough for metrics; sums in chunks).
pub fn mean(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values
        .chunks(65536)
        .map(|c| c.iter().map(|&v| v as f64).sum::<f64>())
        .sum::<f64>()
        / values.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy() {
        let mut v = vec![3.0f32, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        // np.percentile([3,1,4,1,5,9,2,6], [5, 30, 50, 99.9]) = 1.0, 2.1, 3.5, 8.979
        assert!((percentile(&mut v, 5.0) - 1.0).abs() < 1e-9);
        assert!((percentile(&mut v, 30.0) - 2.1).abs() < 1e-6);
        assert!((median(&mut v) - 3.5).abs() < 1e-9);
        assert!((percentile(&mut v, 99.9) - 8.979).abs() < 1e-5);
        let p = percentiles(&v, &[5.0, 30.0, 50.0]);
        assert!((p[1] - 2.1).abs() < 1e-6 && (p[2] - 3.5).abs() < 1e-9);
    }
}
