//! Session factory: TensorRT (fastest; engines are built once and cached) → CUDA → CPU.
//! Each provider is registered with `error_on_failure`, so a missing GPU library surfaces as a
//! fallback to the next provider that we can report, not as a silent CPU run.

use crate::{InferError, Result, runtime};
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider, ExecutionProvider};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    TensorRt,
    Cuda,
    Cpu,
}

impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Provider::TensorRt => "tensorrt",
            Provider::Cuda => "cuda",
            Provider::Cpu => "cpu",
        })
    }
}

/// How one model should run.
#[derive(Clone, Debug, Default)]
pub struct SessionSpec {
    /// half precision inside TensorRT (I/O stays f32)
    pub fp16: bool,
    /// smallest and largest input shapes for TensorRT if they are dynamic, e.g.
    /// `("image:1x3x512x512,mask:1x1x512x512", "image:8x3x512x512,mask:8x1x512x512")`;
    /// a run outside of them fails
    pub profile: Option<(String, String)>,
    /// skip TensorRT for this model (unsupported ops or precision problems)
    pub no_tensorrt: bool,
}

#[derive(Clone, Debug)]
pub struct SessionFactory {
    /// None = CPU only
    pub device_id: Option<i32>,
    pub tensorrt: bool,
    /// folder for the engines TensorRT builds
    pub trt_cache: PathBuf,
}

fn tf(b: bool) -> &'static str {
    // the TensorRT EP parses booleans as "True"/"False" (verified with ORT 1.28)
    if b { "True" } else { "False" }
}

impl SessionFactory {
    pub fn cpu() -> Self {
        Self {
            device_id: None,
            tensorrt: false,
            trt_cache: PathBuf::new(),
        }
    }

    /// GPU providers (TensorRT, CUDA) in the loaded runtime. Their libraries can still be missing.
    pub fn gpu_available() -> (bool, bool) {
        if !runtime::is_loaded() {
            return (false, false);
        }
        let trt = ep::TensorRT::default().is_available().unwrap_or(false);
        let cuda = ep::CUDA::default().is_available().unwrap_or(false);
        (trt, cuda)
    }

    /// Open `model` with the best provider that works. Returns the session, the provider and why
    /// faster providers were not used.
    pub fn open(
        &self,
        model: &Path,
        sha256: &str,
        spec: &SessionSpec,
    ) -> Result<(Session, Provider, Vec<String>)> {
        if !runtime::is_loaded() {
            return Err(InferError::Runtime("ONNX Runtime is not loaded".into()));
        }
        let mut notes = Vec::new();
        let name = model.file_name().unwrap_or_default().to_string_lossy();
        if let Some(dev) = self.device_id {
            if self.tensorrt && !spec.no_tensorrt {
                match self.open_tensorrt(dev, model, sha256, spec) {
                    Ok(s) => return Ok((s, Provider::TensorRt, notes)),
                    Err(e) => notes.push(format!("TensorRT unavailable for {name}: {e}")),
                }
            }
            let cuda = ep::CUDA::default()
                .with_device_id(dev)
                .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Exhaustive)
                .build();
            match open_with(model, &[cuda.error_on_failure()]) {
                Ok(s) => return Ok((s, Provider::Cuda, notes)),
                Err(e) => notes.push(format!("CUDA unavailable for {name}: {e}")),
            }
        }
        Ok((open_with(model, &[])?, Provider::Cpu, notes))
    }

    fn open_tensorrt(
        &self,
        dev: i32,
        model: &Path,
        sha256: &str,
        spec: &SessionSpec,
    ) -> Result<Session> {
        // a folder per model file: ONNX Runtime names engines after the graph structure only, so
        // changed weights in the same graph would reuse a stale engine
        let engines = self
            .trt_cache
            .join(sha256.chars().take(16).collect::<String>());
        std::fs::create_dir_all(&engines)
            .map_err(|e| InferError::Runtime(format!("{}: {e}", engines.display())))?;
        let mut trt = ep::TensorRT::default()
            .with_device_id(dev)
            .with_arbitrary_config("trt_fp16_enable", tf(spec.fp16))
            .with_arbitrary_config("trt_engine_cache_enable", "True")
            .with_arbitrary_config("trt_engine_cache_path", engines.display().to_string())
            .with_arbitrary_config("trt_timing_cache_enable", "True")
            .with_arbitrary_config(
                "trt_timing_cache_path",
                self.trt_cache.display().to_string(),
            )
            .with_arbitrary_config("trt_max_workspace_size", (8usize << 30).to_string());
        if let Some((min, max)) = &spec.profile {
            trt = trt
                .with_arbitrary_config("trt_profile_min_shapes", min)
                .with_arbitrary_config("trt_profile_opt_shapes", max)
                .with_arbitrary_config("trt_profile_max_shapes", max);
        }
        // CUDA handles the nodes TensorRT does not take; TensorRT cannot be loaded without it
        let cuda = ep::CUDA::default().with_device_id(dev).build();
        open_with(model, &[trt.build(), cuda].map(|p| p.error_on_failure()))
    }
}

fn open_with(model: &Path, providers: &[ep::ExecutionProviderDispatch]) -> Result<Session> {
    Ok(Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_execution_providers(providers)?
        .commit_from_file(model)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_runtime_nothing_is_opened() {
        assert_eq!(SessionFactory::gpu_available(), (false, false));
        let r = SessionFactory::cpu().open(Path::new("model.onnx"), "sha", &SessionSpec::default());
        assert!(matches!(r, Err(InferError::Runtime(_))));
    }
}
