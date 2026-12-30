//! ONNX Runtime adapters for the model ports of `phr-core`, the runtime loader and a session
//! factory that picks the fastest available execution provider (TensorRT → CUDA → CPU).
#![forbid(unsafe_code)]

pub mod codeformer;
pub mod denoiser;
pub mod lama;
pub mod runtime;
pub mod session;
mod tensor;
pub mod yunet;

pub use runtime::{
    RuntimeInfo, default_runtime_dir, find_runtime_dir, init_runtime, runtime_library_name,
};
pub use session::{Provider, SessionFactory, SessionSpec};

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("ONNX Runtime: {0}")]
    Ort(String),
    #[error("{0}")]
    Runtime(String),
    #[error("model input: {0}")]
    Input(String),
    #[error("model output: {0}")]
    Output(String),
}

impl<T> From<ort::Error<T>> for InferError {
    fn from(e: ort::Error<T>) -> Self {
        InferError::Ort(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, InferError>;
