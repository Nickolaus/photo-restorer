//! Protection of the originals.

use phr_core::config::path_within;
use std::path::Path;

/// Error if `target` is `input` (a folder or one original) or lies in it, also through links. Call it before writing to a folder
/// the user can choose: the check of the configuration does not see links further down.
pub fn outside_input(target: &Path, input: Option<&Path>) -> phr_io::Result<()> {
    if input.is_some_and(|i| path_within(target, i)) {
        let msg = "this path leads to the originals, which are never written to";
        return Err(phr_io::IoError::encode(target, msg));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A folder link that needs no special rights: a junction on Windows, else a symlink.
    pub fn link_dir(target: &Path, link: &Path) {
        #[cfg(unix)]
        std::os::unix::fs::symlink(target, link).unwrap();
        #[cfg(windows)]
        assert!(
            std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .args([link, target])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}
