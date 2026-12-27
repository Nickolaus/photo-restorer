//! Pure image-processing primitives for photo-restorer.
//!
//! Images are interleaved, row-major buffers ([`Image`]). Pixel values of RGB images are `f32` in
//! `[0, 1]`, profile-encoded (not linear). Where the pipeline's behaviour depends on OpenCV's exact
//! definition of an operation (median border handling, Lab conversion, area resampling), the
//! implementation follows OpenCV.
#![forbid(unsafe_code)]

pub mod buffer;
pub mod ccl;
pub mod clahe;
pub mod color;
pub mod draw;
pub mod filter;
pub mod geometry;
pub mod median;
pub mod morph;
pub mod nlmeans;
pub mod resize;
pub mod stats;
pub mod telea;
pub mod warp;

pub use buffer::{Gray8, Gray32, Image, Mask, Rgb8, Rgb32};
