//! Domain core of photo-restorer: configuration, units, image identifiers, the restoration steps
//! and the ports (traits) through which they use models. No file or model access here, except
//! reading the config file and resolving the folders it names.
#![forbid(unsafe_code)]

pub mod config;
pub mod glob;
pub mod ids;
pub mod metrics;
pub mod ports;
pub mod steps;
pub mod units;

pub use config::{Config, ConfigError, Steps};
pub use ids::ImageId;
pub use metrics::StepReport;
