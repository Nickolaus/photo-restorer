//! Step results as they appear in the manifests.

use serde::Serialize;
use serde_json::Value;

/// Metrics and warnings of one step.
#[derive(Clone, Debug, Default, Serialize)]
pub struct StepReport {
    pub metrics: Value,
    pub warnings: Vec<String>,
}

impl StepReport {
    pub fn new(metrics: impl Serialize) -> Self {
        Self {
            metrics: serde_json::to_value(metrics).unwrap_or(Value::Null),
            warnings: Vec::new(),
        }
    }
    pub fn with_warnings(mut self, w: Vec<String>) -> Self {
        self.warnings = w;
        self
    }
}

/// Round to `n` decimals, ties to even (NaN and infinity become 0, so JSON stays valid).
pub fn round(x: f64, n: i32) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let f = 10f64.powi(n);
    let y = (x * f).round_ties_even() / f;
    if y.is_finite() { y } else { x }
}

pub fn round_vec(v: &[f64], n: i32) -> Vec<f64> {
    v.iter().map(|&x| round(x, n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounded_metrics_are_finite() {
        assert_eq!(round(0.12345, 3), 0.123);
        assert_eq!(round(f64::NAN, 3), 0.0);
        assert_eq!(round(f64::MAX, 3), f64::MAX);
    }
}
