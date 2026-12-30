//! Ports: what the restoration steps need from models. Implemented by `phr-infer` (ONNX
//! Runtime) and by fakes in tests. All images are RGB f32 in [0, 1].

use phr_imaging::{Mask, Rgb32};

pub type PortError = Box<dyn std::error::Error + Send + Sync>;
pub type PortResult<T> = Result<T, PortError>;

/// Fills masked areas of crops (LaMa).
pub trait Inpainter: Send {
    /// One filled image per crop (same sizes as the inputs). Pixels outside the masks may change;
    /// callers only take masked pixels.
    fn inpaint(
        &mut self,
        crops: &[Rgb32],
        masks: &[Mask],
        batch_size: usize,
    ) -> PortResult<Vec<Rgb32>>;
    /// Model fingerprint for cache keys.
    fn fingerprint(&self) -> String;
}

/// Denoises one square tile (SCUNet, DRUNet) of [`Denoiser::tile_size`] pixels per side.
pub trait Denoiser: Send {
    /// `planes`: the R, G and B planes one after the other. The result has the same layout; its
    /// values can lie slightly outside [0, 1].
    fn denoise_tile(&mut self, planes: Vec<f32>) -> PortResult<Vec<f32>>;
    fn tile_size(&self) -> usize;
    fn fingerprint(&self) -> String;
}

/// A detected face: box and 5 landmarks (right eye, left eye, nose, right/left mouth corner —
/// the subject's right eye is the one on the image's left), in pixels of the detection input.
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

/// Finds faces (YuNet). Shared by parallel workers, so `&self`.
pub trait FaceDetector: Send + Sync {
    /// Faces with a score of at least `score_threshold`, best first.
    fn detect(&self, img: &Rgb32, score_threshold: f32) -> PortResult<Vec<Face>>;
    fn fingerprint(&self) -> String;
}

/// Restores an aligned 512x512 face crop (CodeFormer).
pub trait FaceRestorer: Send + Sync {
    fn restore(&self, aligned: &Rgb32, fidelity: f32) -> PortResult<Rgb32>;
    fn fingerprint(&self) -> String;
}
