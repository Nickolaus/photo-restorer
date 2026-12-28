//! CodeFormer (exported with the fidelity weight as an input): aligned 512x512 RGB face in
//! [-1, 1] → restored face in [-1, 1].

use crate::session::{Provider, SessionFactory, SessionSpec};
use crate::tensor::{output, push_planes, read_rgb};
use crate::{InferError, Result};
use ort::session::Session;
use ort::value::Tensor;
use phr_core::ports::{FaceRestorer, PortResult};
use phr_imaging::buffer::Rgb32;
use std::path::Path;
use std::sync::Mutex;

pub const SIZE: usize = 512;

pub struct CodeFormer {
    session: Mutex<Session>,
    pub provider: Provider,
    pub notes: Vec<String>,
    fingerprint: String,
}

impl CodeFormer {
    pub fn open(factory: &SessionFactory, model: &Path, sha256: &str) -> Result<Self> {
        let (session, provider, notes) = factory.open(model, sha256, &SessionSpec::default())?;
        Ok(Self {
            session: Mutex::new(session),
            provider,
            notes,
            fingerprint: format!("codeformer-onnx:{sha256}"),
        })
    }
}

impl FaceRestorer for CodeFormer {
    fn restore(&self, aligned: &Rgb32, fidelity: f32) -> PortResult<Rgb32> {
        if aligned.dims() != (SIZE, SIZE) {
            return Err(InferError::Input(format!("a face must be {SIZE}x{SIZE}")).into());
        }
        let mut face = Vec::with_capacity(3 * SIZE * SIZE);
        push_planes(&mut face, aligned, SIZE, SIZE, |v| v * 2.0 - 1.0);
        let mut session = self.session.lock().expect("poisoned");
        let outputs = session.run(ort::inputs! {
            "input" => Tensor::from_array(([1, 3, SIZE, SIZE], face))?,
            "weight" => Tensor::from_array((Vec::<usize>::new(), vec![fidelity]))?,
        })?;
        let data = output(&outputs, None, 3 * SIZE * SIZE)?;
        Ok(read_rgb(&data, 0, (SIZE, SIZE), (SIZE, SIZE), |v| {
            ((v + 1.0) / 2.0).clamp(0.0, 1.0)
        }))
    }
    fn fingerprint(&self) -> String {
        self.fingerprint.clone()
    }
}
