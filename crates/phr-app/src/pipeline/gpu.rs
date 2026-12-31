//! GPU stage (one thread, owns the models): inpaint (LaMa/Telea), denoise (SCUNet/DRUNet/
//! NL-means).
//! Blending the denoised image and writing the checkpoint need no GPU: the finish workers do it
//! ([`Run::save_gpu`]), so the GPU can start the next image.

use super::*;
use crate::util::key;
use phr_core::config::{DenoiseMethod, DenoiseParams, InpaintMethod};
use phr_core::ports::{Denoiser, Inpainter};
use phr_core::steps::{denoise, inpaint};
use phr_infer::{denoiser::DenoiseModel, lama::Lama};

/// Part of this stage's cache key: bump it when a change in this file can change results. The
/// steps have their own versions.
pub const VERSION: &str = "2";

/// Fingerprints of the models a result was made with.
#[derive(Default, PartialEq, Serialize)]
pub(super) struct ModelsUsed {
    lama: Option<String>,
    denoiser: Option<String>,
}

pub(super) fn key_for(dust_key: &str, steps: &Steps, used: &ModelsUsed) -> String {
    key(&json!([
        "gpu",
        VERSION,
        inpaint::VERSION,
        denoise::VERSION,
        dust_key,
        steps.inpaint,
        steps.denoise,
        used
    ]))
}

impl Run<'_> {
    /// The models this stage will use if they can be opened.
    pub(super) fn gpu_models(&self, s: &Steps) -> ModelsUsed {
        let lama = s.dust.enabled && s.inpaint.enabled && s.inpaint.method != InpaintMethod::Telea;
        let denoiser = Model::denoiser(s.denoise.method, s.denoise.half_precision)
            .filter(|_| s.denoise.enabled);
        ModelsUsed {
            lama: lama.then(|| self.fingerprint(Model::Lama)).flatten(),
            denoiser: denoiser.and_then(|m| self.fingerprint(m)),
        }
    }

    /// What the stage recorded for `job.gpu_key`. `phr clean` may have deleted the checkpoint.
    pub(super) fn gpu_record(&self, job: &Job) -> Option<GpuFile> {
        read_json::<GpuFile>(&job.wd.join("gpu.json"))
            .filter(|m| !self.opt.force && m.key == job.gpu_key && m.after == job.dust_key)
    }

    /// Is the result for `job.gpu_key` already there?
    pub(super) fn gpu_done(&self, job: &Job) -> bool {
        self.gpu_record(job)
            .is_some_and(|m| m.checkpoint_is_source || job.wd.join("checkpoint.tif").is_file())
    }

    pub(super) fn gpu(&self, mut job: Job, models: &mut GpuModels) -> Result<Job, String> {
        let t0 = Instant::now();
        let s = job.steps.clone();
        let do_inpaint = s.dust.enabled && s.inpaint.enabled;
        let do_denoise = s.denoise.enabled && s.denoise.method != DenoiseMethod::None;
        let (mut lama, mut denoiser) = (None, None);
        if !job.gpu_cached {
            let mut used = self.gpu_models(&s);
            if do_inpaint {
                job.load_mask()?;
                let dusty = job.mask.as_ref().is_some_and(Mask::any);
                if dusty && s.inpaint.method != InpaintMethod::Telea {
                    lama = GpuModels::lama(&mut models.lama, self);
                    used.lama = used.lama.filter(|_| lama.is_some());
                }
            }
            if s.denoise.enabled && s.denoise.method.model_name().is_some() {
                denoiser = GpuModels::denoiser(
                    &mut models.denoiser,
                    &mut models.denoiser_failed,
                    self,
                    &s.denoise,
                );
                used.denoiser = used.denoiser.filter(|_| denoiser.is_some());
            }
            // a model that still cannot be opened: the result without it may be there
            job.gpu_key = key_for(&job.dust_key, &s, &used);
            job.gpu_cached = self.gpu_done(&job) || self.finished(&job);
        }
        if job.gpu_cached {
            self.cached.lock().expect("poisoned").gpu += 1;
            self.progress("gpu", &job.item, true, t0);
            return Ok(job);
        }

        let original = job.load_original()?;
        let mut result = GpuFile {
            key: job.gpu_key.clone(),
            after: job.dust_key.clone(),
            ..Default::default()
        };
        let mut img = None;
        if do_inpaint && let Some(mask) = &job.mask {
            let t = Instant::now();
            let without_lama = lama.is_none();
            let model = lama.map(|l| l as &mut dyn Inpainter);
            let (out, m) =
                inpaint::inpaint(&original, mask, &s.inpaint, model).map_err(|e| e.to_string())?;
            let mut warnings = vec![];
            if s.inpaint.method == InpaintMethod::Auto && without_lama && mask.any() {
                warnings.push("LaMa unavailable: dust filled with Telea only".into());
            }
            img = mask.any().then_some(out);
            let entry = StepEntry::new(&s.inpaint, &m, warnings, t);
            result.steps.insert("inpaint".into(), entry);
        }
        let mut denoised = None;
        if do_denoise {
            let t = Instant::now();
            let model = denoiser.map(|d| d as &mut dyn Denoiser);
            let out = denoise::run_model(img.as_ref().unwrap_or(&original), &s.denoise, model)
                .map_err(|e| e.to_string())?;
            denoised = Some((out, secs(t)));
        }
        job.unsaved = Some(UnsavedGpu {
            img,
            denoised,
            result,
        });
        self.progress("gpu", &job.item, false, t0);
        Ok(job)
    }

    /// Second half of the GPU stage, run by the finish workers: blend the denoised image, write
    /// the checkpoint (if anything changed) and gpu.json. Does nothing if the stage was cached.
    pub(super) fn save_gpu(&self, job: &mut Job) -> Result<(), String> {
        let Some(UnsavedGpu {
            mut img,
            denoised,
            mut result,
        }) = job.unsaved.take()
        else {
            return Ok(());
        };
        if let Some((model_out, model_seconds)) = denoised {
            let t = Instant::now();
            let original = job.load_original()?;
            let out = model_out.blend(img.as_ref().unwrap_or(&original));
            img = out.image.or(img);
            let mut entry = StepEntry::new(&job.steps.denoise, &out.metrics, out.warnings, t);
            entry.seconds = phr_core::metrics::round(entry.seconds + model_seconds, 2);
            result.steps.insert("denoise".into(), entry);
        }
        let meta = job.wd.join("gpu.json");
        let checkpoint = job.wd.join("checkpoint.tif");
        forget(&meta)?;
        match &mut img {
            Some(img) => {
                *img = phr_io::write_checkpoint(&checkpoint, img).map_err(|e| e.to_string())?;
            }
            None => {
                let _ = std::fs::remove_file(&checkpoint); // only takes up space
                result.checkpoint_is_source = true;
            }
        }
        write_json(&meta, &result).map_err(|e| e.to_string())?;
        job.checkpoint = img;
        Ok(())
    }

    /// Open a model and say where it runs. Without it the step uses its classical method.
    fn open_model<T>(
        &self,
        name: &str,
        fallback: &str,
        open: impl FnOnce() -> Result<T, String>,
        provider: impl FnOnce(&T) -> String,
    ) -> Option<T> {
        let t = Instant::now();
        if self.engine.device.tensorrt {
            self.log(format!(
                "  [gpu] opening {name} (the first time with TensorRT takes minutes)"
            ));
        }
        match open() {
            Ok(model) => {
                let p = provider(&model);
                let took = t.elapsed().as_secs_f64();
                self.log(format!("  [gpu] {name} on {p} ({took:.1}s)"));
                let mut providers = self.providers.lock().expect("poisoned");
                providers.insert(name.to_lowercase(), p);
                Some(model)
            }
            Err(e) => {
                self.log(format!("[warn] {name} unavailable ({e}): {fallback}"));
                None
            }
        }
    }
}

/// The GPU-stage models, opened on first use by the GPU thread. One that
/// cannot be opened (LaMa: the inner `None`) is not tried again in this run.
#[derive(Default)]
pub(super) struct GpuModels {
    lama: Option<Option<Lama>>,
    denoiser: Option<(Model, DenoiseModel)>,
    /// denoising models that could not be opened
    denoiser_failed: Vec<Model>,
}

impl GpuModels {
    // functions of a field each, so both models can be borrowed at once
    fn lama<'m>(slot: &'m mut Option<Option<Lama>>, run: &Run) -> Option<&'m mut Lama> {
        slot.get_or_insert_with(|| {
            let open = || run.engine.open_lama(run.lama_batch);
            let fallback = "dust is filled with Telea only";
            run.open_model("LaMa", fallback, open, |m| m.provider.to_string())
        })
        .as_mut()
    }

    fn denoiser<'m>(
        slot: &'m mut Option<(Model, DenoiseModel)>,
        failed: &mut Vec<Model>,
        run: &Run,
        p: &DenoiseParams,
    ) -> Option<&'m mut DenoiseModel> {
        let name = p.method.model_name()?;
        let model = Model::denoiser(p.method, p.half_precision)?;
        if slot.as_ref().is_some_and(|(m, _)| *m != model) {
            *slot = None; // free its memory before the other one is opened
        }
        if slot.is_none() && !failed.contains(&model) {
            let open = || run.engine.open_denoiser(model);
            let fallback = "noise is removed with NL-means";
            match run.open_model(name, fallback, open, |m| m.provider.to_string()) {
                Some(m) => *slot = Some((model, m)),
                None => failed.push(model),
            }
        }
        slot.as_mut().map(|(_, m)| m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn lama_is_opened_for_the_largest_batch() {
        let t = tempfile::tempdir().unwrap();
        let text = "inbox = { root = \"lab\" }\nsteps = { inpaint = { batch_size = 1 } }\n\
                    [[overrides]]\nmatch = \"b*\"\nsteps = { inpaint = { batch_size = 5 } }\n";
        let cfg = Config::from_toml(text, &t.path().join("c.toml"));
        let item = |n| Item::new(Path::new("in"), Path::new("in").join(n)).unwrap();
        assert_eq!(
            lama_batch(&cfg.unwrap(), &[item("a.jpg"), item("b.jpg")]),
            5
        );
    }
}
