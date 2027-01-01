//! What a user interface can do with a set. The desktop app uses this crate, and so will every later
//! interface, so that the rules are the same everywhere. Restoration itself runs in a separate `phr`
//! process, see `docs/adr/0001-gui-in-tauri-with-separate-phr-process.md`.
#![forbid(unsafe_code)]

pub mod display;
pub mod progress;
pub mod runner;
pub mod set;

pub use display::{Side, TILE_SIZE};
pub use progress::RunState;
pub use set::{Changes, Detail, Picture, Set, State, Verdict};
