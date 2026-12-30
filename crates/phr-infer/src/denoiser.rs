//! Denoising models (SCUNet, DRUNet), exported with a fixed tile. Input and output RGB [0, 1].
//! fp16 inside TensorRT, f32 I/O.

use crate::Result;
use crate::session::{Provider, SessionFactory, SessionSpec};
use crate::tensor::output;
use ort::session::Session;
use ort::value::Tensor;
use phr_core::ports::{Denoiser, PortResult};
use std::path::Path;

/// Tile side of the exported model.
pub const SIZE: usize = 1024;

pub struct DenoiseModel {
    session: Session,
    pub provider: Provider,
    pub notes: Vec<String>,
    fingerprint: String,
}

impl DenoiseModel {
    pub fn open(factory: &SessionFactory, model: &Path, fp16: bool, sha256: &str) -> Result<Self> {
        let spec = SessionSpec {
            fp16,
            ..Default::default()
        };
        let (session, provider, notes) = factory.open(model, sha256, &spec)?;
        Ok(Self {
            session,
            provider,
            notes,
            fingerprint: format!("denoise-onnx:{sha256}:fp16={fp16}"),
        })
    }
}

impl Denoiser for DenoiseModel {
    fn denoise_tile(&mut self, planes: Vec<f32>) -> PortResult<Vec<f32>> {
        let input = Tensor::from_array(([1, 3, SIZE, SIZE], planes))?;
        let outputs = self.session.run(ort::inputs![input])?;
        Ok(output(&outputs, None, 3 * SIZE * SIZE)?)
    }
    fn tile_size(&self) -> usize {
        SIZE
    }
    fn fingerprint(&self) -> String {
        self.fingerprint.clone()
    }
}
