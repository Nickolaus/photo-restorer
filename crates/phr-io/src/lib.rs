//! File adapters: image decoding (EXIF orientation applied, ICC kept), 16-bit TIFF and JPEG
//! writers with ICC, PNG masks, checkpoint images, ExifTool metadata copy, atomic writes, hashing.
//!
//! Internal image representation everywhere: RGB f32 in [0, 1], sRGB/profile-encoded (not linear).
#![forbid(unsafe_code)]

pub mod atomic;
pub mod decode;
pub mod display;
pub mod encode;
pub mod exiftool;
pub mod hash;
pub mod tiff_writer;

pub use atomic::{AtomicFile, write_atomic};
pub use decode::{ImageInfo, pixel_count, read_image, read_mask};
pub use encode::{
    read_checkpoint, write_checkpoint, write_jpeg, write_mask, write_preview, write_tiff16,
};
pub use hash::sha256_file;

#[derive(Debug, thiserror::Error)]
pub enum IoError {
    #[error("{path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("cannot decode image {path}: {msg}")]
    Decode { path: String, msg: String },
    #[error("cannot encode {path}: {msg}")]
    Encode { path: String, msg: String },
}

impl IoError {
    pub fn io(path: &std::path::Path, source: std::io::Error) -> Self {
        IoError::Io {
            path: path.display().to_string(),
            source,
        }
    }
    pub fn decode(path: &std::path::Path, msg: impl ToString) -> Self {
        IoError::Decode {
            path: path.display().to_string(),
            msg: msg.to_string(),
        }
    }
    pub fn encode(path: &std::path::Path, msg: impl ToString) -> Self {
        IoError::Encode {
            path: path.display().to_string(),
            msg: msg.to_string(),
        }
    }
}

pub type Result<T> = std::result::Result<T, IoError>;
