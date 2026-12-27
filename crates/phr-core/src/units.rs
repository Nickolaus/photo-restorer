//! Pixel units. Dust/defect sizes are configured for a scan with a reference long edge
//! (`reference_long_edge`, 6000 px) and scaled to the actual image. [`RefPx`] values cannot be
//! used as pixel sizes until they are scaled with [`RefPx::at`], so forgetting to scale is a
//! compile error.

use serde::{Deserialize, Serialize};

/// A size in pixels of the reference scan.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RefPx(pub f64);

/// A size in pixels of the actual image.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Px(pub f64);

/// Factor from reference pixels to actual pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale(pub f64);

impl Scale {
    /// `max(h, w) / reference_long_edge`.
    pub fn for_image(width: usize, height: usize, reference_long_edge: f64) -> Self {
        Scale(width.max(height) as f64 / reference_long_edge)
    }
}

impl RefPx {
    pub fn at(self, s: Scale) -> Px {
        Px(self.0 * s.0)
    }
    /// For areas: scales with the square of the factor.
    pub fn area_at(self, s: Scale) -> Px {
        Px(self.0 * s.0 * s.0)
    }
}

impl Px {
    pub fn max(self, v: f64) -> Px {
        Px(self.0.max(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_with_the_long_edge() {
        let s = Scale::for_image(2000, 3000, 6000.0);
        assert_eq!(RefPx(40.0).at(s), Px(20.0));
        assert_eq!(RefPx(40.0).area_at(s), Px(10.0));
    }
}
