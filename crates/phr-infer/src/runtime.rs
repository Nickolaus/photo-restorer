//! Loading ONNX Runtime at run time (`load-dynamic`). The GPU libraries (CUDA, cuDNN,
//! TensorRT) live in the same folder; the application puts that folder on the library search
//! path before anything is loaded.

use crate::{InferError, Result};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub fn runtime_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

#[derive(Clone, Debug)]
pub struct RuntimeInfo {
    pub library: PathBuf,
    pub build_info: String,
}

static RUNTIME: OnceLock<std::result::Result<RuntimeInfo, String>> = OnceLock::new();

/// Where the runtime may be: only the configured folder if there is one, else `runtime/` next
/// to the executable or, for `target/<profile>/phr`, in the repository. The working directory is
/// not searched: a library lying next to someone's photos must not be loaded.
fn candidates(configured: Option<&Path>, exe: Option<&Path>) -> Vec<PathBuf> {
    if let Some(d) = configured {
        return vec![d.to_path_buf()];
    }
    let Some(dir) = exe.and_then(Path::parent) else {
        return Vec::new();
    };
    let repository = dir
        .parent()
        .filter(|p| p.file_name().is_some_and(|n| n == "target"))
        .and_then(Path::parent);
    [Some(dir), repository]
        .into_iter()
        .flatten()
        .map(|d| d.join("runtime"))
        .collect()
}

fn search(configured: Option<&Path>) -> std::result::Result<PathBuf, Vec<PathBuf>> {
    let dirs = candidates(configured, std::env::current_exe().ok().as_deref());
    match dirs
        .iter()
        .find(|d| d.join(runtime_library_name()).is_file())
    {
        Some(d) => Ok(std::path::absolute(d).unwrap_or_else(|_| d.clone())),
        None => Err(dirs),
    }
}

/// `runtime/` next to the application, or in the repository it was built in.
pub fn default_runtime_dir() -> Option<PathBuf> {
    candidates(None, std::env::current_exe().ok().as_deref()).pop()
}

/// Find the folder holding the ONNX Runtime library.
pub fn find_runtime_dir(configured: Option<&Path>) -> Option<PathBuf> {
    search(configured).ok()
}

/// Load ONNX Runtime once per process: later calls return the first result.
pub fn init_runtime(configured: Option<&Path>) -> Result<RuntimeInfo> {
    RUNTIME
        .get_or_init(|| {
            let dir = search(configured).map_err(|dirs| {
                let dirs: Vec<_> = dirs.iter().map(|d| d.display().to_string()).collect();
                format!(
                    "ONNX Runtime not found: no {} in {}",
                    runtime_library_name(),
                    dirs.join(", ")
                )
            })?;
            let library = dir.join(runtime_library_name());
            ort::init_from(&library)
                .map_err(|e| e.to_string())?
                .with_name("phr")
                .commit();
            Ok(RuntimeInfo {
                library,
                build_info: ort::info().to_string(),
            })
        })
        .clone()
        .map_err(InferError::Runtime)
}

/// `ort` must not be used before the library is loaded: it would load any ONNX Runtime it finds
/// on the system, or abort the process.
pub(crate) fn is_loaded() -> bool {
    matches!(RUNTIME.get(), Some(Ok(_)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_configured_folder_is_the_only_one() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("phr");
        assert_eq!(
            candidates(Some(Path::new("gpu")), Some(&exe)),
            [Path::new("gpu")]
        );
        assert_eq!(find_runtime_dir(Some(dir.path())), None);
        std::fs::write(dir.path().join(runtime_library_name()), "").unwrap();
        assert_eq!(
            find_runtime_dir(Some(dir.path())).as_deref(),
            Some(dir.path())
        );
    }

    #[test]
    fn only_folders_of_the_application_are_searched() {
        let at = |exe: &str| candidates(None, Some(Path::new(exe)));
        assert_eq!(at("/opt/phr/phr"), [Path::new("/opt/phr/runtime")]);
        assert_eq!(
            at("/src/target/release/phr"),
            [
                Path::new("/src/target/release/runtime"),
                Path::new("/src/runtime")
            ]
        );
    }
}
