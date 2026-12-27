//! Domain core of photo-restorer: configuration, units and image identifiers. No file access
//! here, except reading the config file and resolving the folders it names.
#![forbid(unsafe_code)]

pub mod config;
pub mod glob;
pub mod ids;
pub mod units;

pub use config::{Config, ConfigError, Steps};
pub use ids::ImageId;
