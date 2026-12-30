//! Composition root for the models: resolves the device, loads ONNX Runtime and opens the
//! model sessions lazily. GPU problems never stop a run: a model that cannot be opened is
//! reported, and its step falls back to the classical method or is skipped.

use crate::models::{self, Model, Verified};
use phr_core::config::{Config, Device};
use phr_core::ports::{FaceDetector, FaceRestorer};
use phr_infer::{
    SessionFactory, codeformer::CodeFormer, denoiser::DenoiseModel, lama::Lama, yunet::Yunet,
};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

/// Resolved compute device and runtime. A model that fails there runs on a slower provider and
/// leaves a note ([`Engine::notes`]).
#[derive(Clone, Debug, serde::Serialize)]
pub struct DeviceInfo {
    /// "cuda:0" or "cpu"
    pub device: String,
    /// the loaded ONNX Runtime library
    pub runtime: Option<String>,
    pub tensorrt: bool,
    pub notes: Vec<String>,
}

fn resolve(cfg: &Config) -> (SessionFactory, DeviceInfo) {
    let mut notes = Vec::new();
    let runtime = match phr_infer::init_runtime(cfg.runtime_dir.as_deref()) {
        Ok(i) => Some(i.library.display().to_string()),
        Err(e) => {
            notes.push(format!("{e} (get it with `phr runtime download`)"));
            None
        }
    };
    let (trt, cuda) = SessionFactory::gpu_available();
    let device_id = match cfg.raw.device {
        Device::Cpu => None,
        Device::Auto => cuda.then_some(0),
        Device::Cuda(n) if cuda => Some(n as i32),
        Device::Cuda(_) => {
            notes.push(
                "device cuda requested but no CUDA runtime is available: running on CPU".into(),
            );
            None
        }
    };
    let factory = SessionFactory {
        device_id,
        tensorrt: cfg.raw.runtime.tensorrt && trt && device_id.is_some(),
        trt_cache: cfg.models_dir.join("onnx").join("trt_cache"),
    };
    let info = DeviceInfo {
        device: device_id.map_or_else(|| "cpu".to_string(), |d| format!("cuda:{d}")),
        runtime,
        tensorrt: factory.tensorrt,
        notes,
    };
    (factory, info)
}

/// Opens the models on demand. LaMa and the denoising model belong to the caller (the GPU thread); the face
/// models are opened once and shared by all workers.
pub struct Engine {
    factory: SessionFactory,
    models_dir: PathBuf,
    pub device: DeviceInfo,
    yunet: OnceLock<Option<Arc<Yunet>>>,
    codeformer: OnceLock<Option<Arc<CodeFormer>>>,
    warnings: Mutex<Vec<String>>,
}

impl Engine {
    pub fn new(cfg: &Config) -> Self {
        let (factory, device) = resolve(cfg);
        Self {
            factory,
            models_dir: cfg.models_dir.clone(),
            device,
            yunet: OnceLock::new(),
            codeformer: OnceLock::new(),
            warnings: Mutex::new(vec![]),
        }
    }

    /// What the user should know about the device and the models opened so far, each once.
    pub fn notes(&self) -> Vec<String> {
        let warnings = self.warnings.lock().expect("poisoned");
        self.device
            .notes
            .iter()
            .chain(&*warnings)
            .cloned()
            .collect()
    }

    fn warn(&self, w: String) {
        // the inbox service opens the models again and again
        let mut warnings = self.warnings.lock().expect("poisoned");
        if !warnings.contains(&w) {
            tracing::warn!("{w}");
            warnings.push(w);
        }
    }

    /// Verify a model file, open it and keep the notes about slower providers.
    fn open<T>(
        &self,
        model: Model,
        open: impl FnOnce(&Verified) -> phr_infer::Result<T>,
        notes: impl FnOnce(&T) -> &[String],
    ) -> Result<T, String> {
        let file = models::verify(model, &self.models_dir).map_err(|e| e.to_string())?;
        let opened = open(&file).map_err(|e| e.to_string())?;
        for n in notes(&opened) {
            self.warn(n.clone());
        }
        Ok(opened)
    }

    pub fn detector(&self) -> Option<Arc<dyn FaceDetector>> {
        let yunet = self.yunet.get_or_init(|| {
            let open = |f: &Verified| Yunet::open(&self.factory, &f.path, &f.sha256);
            self.open(Model::Yunet, open, |m| &m.notes)
                .map_err(|e| self.warn(format!("face detector unavailable: {e}")))
                .ok()
                .map(Arc::new)
        });
        yunet.clone().map(|m| m as Arc<dyn FaceDetector>)
    }

    pub fn restorer(&self) -> Option<Arc<dyn FaceRestorer>> {
        let codeformer = self.codeformer.get_or_init(|| {
            let open = |f: &Verified| CodeFormer::open(&self.factory, &f.path, &f.sha256);
            self.open(Model::CodeFormer, open, |m| &m.notes)
                .map_err(|e| self.warn(format!("face restoration unavailable: {e}")))
                .ok()
                .map(Arc::new)
        });
        codeformer.clone().map(|m| m as Arc<dyn FaceRestorer>)
    }

    /// `max_batch`: number of crops filled at once.
    pub fn open_lama(&self, max_batch: usize) -> Result<Lama, String> {
        let open = |f: &Verified| Lama::open(&self.factory, &f.path, max_batch, &f.sha256);
        self.open(Model::Lama, open, |m| &m.notes)
    }

    /// `model`: one of [`Model::denoiser`].
    pub fn open_denoiser(&self, model: Model) -> Result<DenoiseModel, String> {
        let fp16 = matches!(model, Model::Scunet | Model::Drunet);
        let open = |f: &Verified| DenoiseModel::open(&self.factory, &f.path, fp16, &f.sha256);
        self.open(model, open, |m| &m.notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_runtime_everything_is_reported_once() {
        let t = tempfile::tempdir().unwrap();
        let text = "device = \"cuda\"\ninbox = { root = \"lab\" }\nruntime = { dir = \"none\" }\n";
        let cfg = Config::from_toml(text, &t.path().join("c.toml")).unwrap();
        phr_io::write_atomic(&models::path(Model::Yunet, &cfg.models_dir), b"x").unwrap();
        let e = Engine::new(&cfg);
        assert_eq!(e.device.device, "cpu");
        assert!(!e.device.tensorrt && e.device.runtime.is_none());
        assert!(e.detector().is_none() && e.detector().is_none());
        assert!(e.restorer().is_none());
        assert!(e.open_lama(8).is_err() && e.open_denoiser(Model::Scunet).is_err());
        let notes = e.notes();
        for (n, part) in notes.iter().zip([
            "phr runtime download",
            "running on CPU",
            "face detector unavailable: ONNX Runtime",
            "face restoration unavailable: model 'codeformer' missing",
        ]) {
            assert!(n.contains(part), "{n}");
        }
        assert_eq!(notes.len(), 4, "{notes:?}");
    }
}
