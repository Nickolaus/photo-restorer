//! Color space conversions with OpenCV's float definitions (sRGB D65).
//!
//! `rgb_to_lab` / `lab_to_rgb` match `cv2.cvtColor(img_f32, COLOR_RGB2Lab / COLOR_Lab2RGB)`:
//! the sRGB transfer curve is applied, L in [0, 100], a/b unscaled. OpenCV approximates the curve
//! with a spline table; here the exact formula is used (differences ~1e-5).

use crate::buffer::{Gray32, Rgb32};

const XN: f32 = 0.950456;
const ZN: f32 = 1.088754;
const T_LIN: f32 = 0.008856;
const K_LIN: f32 = 903.3;

/// sRGB transfer curve: encoded (as displayed) -> linear light.
#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB transfer curve: linear light -> encoded (as displayed).
#[inline]
pub fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn f_lab(t: f32) -> f32 {
    if t > T_LIN {
        t.cbrt()
    } else {
        7.787 * t + 16.0 / 116.0
    }
}

/// One sRGB pixel (0..1) to CIE Lab.
#[inline]
pub fn rgb_to_lab_px(p: [f32; 3]) -> [f32; 3] {
    let r = srgb_to_linear(p[0].clamp(0.0, 1.0));
    let g = srgb_to_linear(p[1].clamp(0.0, 1.0));
    let b = srgb_to_linear(p[2].clamp(0.0, 1.0));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / XN;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / ZN;
    let (fx, fy, fz) = (f_lab(x), f_lab(y), f_lab(z));
    let l = if y > T_LIN {
        116.0 * fy - 16.0
    } else {
        K_LIN * y
    };
    [l, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// One CIE Lab pixel to sRGB (0..1, clipped).
#[inline]
pub fn lab_to_rgb_px(p: [f32; 3]) -> [f32; 3] {
    let [l, a, b] = p;
    let (y, fy) = if l <= T_LIN * K_LIN {
        let y = l / K_LIN;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |f: f32| {
        if f <= 7.787 * T_LIN + 16.0 / 116.0 {
            (f - 16.0 / 116.0) / 7.787
        } else {
            f * f * f
        }
    };
    let x = inv(fy + a / 500.0) * XN;
    let z = inv(fy - b / 200.0) * ZN;
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    [r, g, bl].map(|v| linear_to_srgb(v.clamp(0.0, 1.0)))
}

/// A Lab image (L 0..100). Only produced by [`rgb_to_lab`], so it cannot be confused with RGB.
#[derive(Clone, Debug)]
pub struct Lab(pub Rgb32);

pub fn rgb_to_lab(img: &Rgb32) -> Lab {
    Lab(img.map(rgb_to_lab_px))
}

pub fn lab_to_rgb(lab: &Lab) -> Rgb32 {
    lab.0.map(lab_to_rgb_px)
}

/// Rec.601 luma, evaluated like numpy `r*0.299 + g*0.587 + b*0.114` in f32.
#[inline]
pub fn luma601(p: [f32; 3]) -> f32 {
    p[0] * 0.299 + p[1] * 0.587 + p[2] * 0.114
}

pub fn luminance(img: &Rgb32) -> Gray32 {
    img.map(|p| [luma601(p)])
}

/// OpenCV float `COLOR_RGB2YCrCb`: returns `[Y, Cr, Cb]` (delta 0.5).
#[inline]
pub fn rgb_to_ycrcb_px(p: [f32; 3]) -> [f32; 3] {
    let y = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    [y, (p[0] - y) * 0.713 + 0.5, (p[2] - y) * 0.564 + 0.5]
}

pub fn rgb_to_ycrcb(img: &Rgb32) -> Rgb32 {
    img.map(rgb_to_ycrcb_px)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lab_reference_values() {
        // OpenCV: cvtColor([[1,1,1]], RGB2Lab) = (100, 0, 0); red = (53.24, 80.09, 67.20)
        let w = rgb_to_lab_px([1.0, 1.0, 1.0]);
        assert!(
            (w[0] - 100.0).abs() < 0.01 && w[1].abs() < 0.01 && w[2].abs() < 0.01,
            "{w:?}"
        );
        let r = rgb_to_lab_px([1.0, 0.0, 0.0]);
        assert!(
            (r[0] - 53.24).abs() < 0.05 && (r[1] - 80.09).abs() < 0.1 && (r[2] - 67.20).abs() < 0.1,
            "{r:?}"
        );
    }

    #[test]
    fn lab_roundtrip() {
        for &p in &[
            [0.2f32, 0.5, 0.7],
            [0.01, 0.02, 0.0],
            [0.9, 0.1, 0.4],
            [0.0, 0.0, 0.0],
        ] {
            let back = lab_to_rgb_px(rgb_to_lab_px(p));
            for c in 0..3 {
                assert!((back[c] - p[c]).abs() < 1e-4, "{p:?} -> {back:?}");
            }
        }
    }
}
