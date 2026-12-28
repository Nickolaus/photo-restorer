//! File adapters.
#![forbid(unsafe_code)]

pub mod atomic;
pub mod hash;

pub use atomic::{AtomicFile, write_atomic};
pub use hash::sha256_file;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("{path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
}

impl IoError {
    pub fn io(path: &std::path::Path, source: std::io::Error) -> Self {
        IoError::Io {
            path: path.display().to_string(),
            source,
        }
    }
}

pub type Result<T> = std::result::Result<T, IoError>;
