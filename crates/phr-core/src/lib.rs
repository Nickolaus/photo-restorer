//! Domain core of photo-restorer: configuration, units and image identifiers. No file access
//! here, except reading the config file and resolving the folders it names.
#![forbid(unsafe_code)]

pub mod glob;
pub mod ids;
pub mod units;

pub use ids::ImageId;
