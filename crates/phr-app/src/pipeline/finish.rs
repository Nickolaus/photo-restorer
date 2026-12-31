//! Finish stage (CPU, parallel workers): scan border trim, color correction, faces (optional),
//! export, review sheet.

use super::*;
use crate::export;
use crate::util::key;
use phr_core::ports::{FaceDetector, FaceRestorer};
use phr_core::steps::{border, color, faces};

/// Part of this stage's cache key: bump it when a change in this file can change results. The
/// steps have their own versions.
pub const VERSION: &str = "4";

struct FinishPlan {
    key: String,
    done: bool,
    face_models: Option<(Arc<dyn FaceDetector>, Arc<dyn FaceRestorer>)>,
    exposure_detector: Option<Arc<dyn FaceDetector>>,
}

impl Run<'_> {
    /// Fingerprints of the face models, if the step is on and both are usable.
    pub(super) fn face_models(&self, steps: &Steps) -> Option<[String; 2]> {
        if !steps.faces.enabled {
            return None;
        }
        let detector = self.fingerprint(Model::Yunet)?;
        Some([detector, self.fingerprint(Model::CodeFormer)?])
    }

    /// Fingerprint of the face detector, if the exposure looks for faces and it is usable.
    pub(super) fn exposure_model(&self, steps: &Steps) -> Option<String> {
        steps
            .color
            .uses_faces()
            .then(|| self.fingerprint(Model::Yunet))
            .flatten()
    }

    pub(super) fn finish_key(
        &self,
        job: &Job,
        face_models: Option<[String; 2]>,
        exposure_model: Option<String>,
    ) -> String {
        let s = &job.steps;
        let out = export::output_base(self.cfg, &job.item, s);
        key(&json!([
            "finish",
            VERSION,
            border::VERSION,
            color::VERSION,
            faces::VERSION,
            export::VERSION,
            job.gpu_key,
            s.border,
            s.color,
            s.faces,
            s.export,
            face_models,
            exposure_model,
            out.display().to_string()
        ]))
    }

    /// Is the result for `key` already there?
    pub(super) fn finish_done(&self, job: &Job, key: &str) -> bool {
        !self.opt.force
            && read_json::<FinishFile>(&job.wd.join("finish.json")).is_some_and(|m| {
                m.key == key
                    && m.after == job.gpu_key
                    && m.outputs.iter().all(|o| Path::new(o).is_file())
                    && sheet_path(self.cfg, &job.item).is_file()
            })
    }

    /// Is everything done, with these settings? Then the checkpoint is not needed any more.
    pub(super) fn finished(&self, job: &Job) -> bool {
        self.gpu_record(job).is_some() && self.plan_finish(job).done
    }

    /// The key of this stage, whether its result is there, and otherwise the models it needs.
    fn plan_finish(&self, job: &Job) -> FinishPlan {
        let s = &job.steps;
        let key = self.finish_key(job, self.face_models(s), self.exposure_model(s));
        let mut plan = FinishPlan {
            done: self.finish_done(job, &key),
            key,
            face_models: None,
            exposure_detector: None,
        };
        if !plan.done && (s.faces.enabled || s.color.uses_faces()) {
            let detector = self.engine.detector();
            if s.faces.enabled {
                plan.face_models = detector.clone().zip(self.engine.restorer());
            }
            plan.exposure_detector = detector.filter(|_| s.color.uses_faces());
            // files that still cannot be opened: the result without them may be there
            let restoring = plan.face_models.as_ref().and_then(|_| self.face_models(s));
            let limiting = plan.exposure_detector.as_ref();
            let limiting = limiting.and_then(|_| self.exposure_model(s));
            plan.key = self.finish_key(job, restoring, limiting);
            plan.done = self.finish_done(job, &plan.key);
        }
        plan
    }

    pub(super) fn finish(&self, mut job: Job) -> Result<(), String> {
        // before the cache check below: new GPU work is kept in any case
        self.save_gpu(&mut job)?;
        let t0 = Instant::now();
        let s = job.steps.clone();
        let FinishPlan {
            key,
            done,
            face_models,
            exposure_detector,
        } = self.plan_finish(&job);
        if done {
            self.cached.lock().expect("poisoned").finish += 1;
            self.progress("finish", &job.item, true, t0);
            return Ok(());
        }
        let meta = job.wd.join("finish.json");
        forget(&meta)?;

        let mut original = job.load_original()?;
        let info = job.info.take().unwrap_or_default();
        let mut mask = None;
        if s.dust.enabled {
            job.load_mask()?;
            mask = job.mask.take();
        }
        let mut img = self.gpu_result(&mut job, &original)?;
        let mut result = FinishFile {
            key,
            after: job.gpu_key.clone(),
            source_warnings: info.warnings,
            ..Default::default()
        };
        // the scan border is no picture: trimmed before color measures and brightens it. The
        // original (for previews and the review sheet) and the dust mask are trimmed alike.
        if s.border.enabled {
            let t = Instant::now();
            let (trim, m, warn) = border::detect(&original, &s.border);
            if !trim.is_empty() {
                img = trim.apply_owned(img);
                mask = mask.map(|m| trim.apply(&m));
                // the uncropped original is not needed any more: drop every reference to it
                job.original = None;
                original = Arc::new(match Arc::try_unwrap(original) {
                    Ok(full) => trim.apply_owned(full),
                    Err(full) => trim.apply(&full),
                });
            }
            let entry = StepEntry::new(&s.border, &m, warn, t);
            result.steps.insert("border".into(), entry);
        }
        if s.color.enabled {
            let t = Instant::now();
            let mut detected = Ok(vec![]);
            let (out, m, mut warn) = color::correct_with_faces(&img, &s.color, |view| {
                if let Some(d) = &exposure_detector {
                    detected = faces::detect_faces(view, d.as_ref(), 2048, color::FACE_MIN_SCORE);
                }
                detected.as_ref().cloned().unwrap_or_default()
            });
            detected.map_err(|e| e.to_string())?;
            img = out;
            let brightened = m.exposure.ev > 0.0 || m.exposure.gamma < 1.0;
            let matters = s.color.lifts_faces() || brightened;
            if s.color.uses_faces() && exposure_detector.is_none() && matters {
                warn.push(
                    "the face detector is unavailable: faces may be too bright or dark".into(),
                );
            }
            let entry = StepEntry::new(&s.color, &m, warn, t);
            result.steps.insert("color".into(), entry);
        }
        let mut face_boxes = Vec::new();
        if s.faces.enabled {
            let t = Instant::now();
            let entry = if let Some((detector, restorer)) = face_models {
                let (out, m) = faces::restore(&img, &s.faces, detector.as_ref(), restorer.as_ref())
                    .map_err(|e| e.to_string())?;
                img = out;
                face_boxes = m.restored.iter().map(|f| f.bbox).collect();
                StepEntry::new(&s.faces, &m, vec![], t)
            } else {
                let warn = "the face models are unavailable: faces not restored".to_string();
                let m = json!({"detected": 0, "unavailable": true});
                StepEntry::new(&s.faces, &m, vec![warn], t)
            };
            result.steps.insert("faces".into(), entry);
        }
        self.write_results(
            &job,
            &original,
            &img,
            mask.as_ref(),
            &info.icc_profile,
            &face_boxes,
            &mut result,
        )?;
        write_json(&meta, &result).map_err(|e| e.to_string())?;
        self.progress("finish", &job.item, false, t0);
        Ok(())
    }

    /// The picture the GPU stage left, in the size of the original.
    fn gpu_result(&self, job: &mut Job, original: &Rgb32) -> Result<Rgb32, String> {
        if let Some(img) = job.checkpoint.take() {
            return Ok(img);
        }
        let meta = job.wd.join("gpu.json");
        if read_json::<GpuFile>(&meta).is_some_and(|g| g.checkpoint_is_source) {
            return Ok(original.clone());
        }
        match phr_io::read_checkpoint(&job.wd.join("checkpoint.tif")) {
            Ok(img) if img.dims() == original.dims() => Ok(img),
            _ => Err(damaged("checkpoint", &meta)),
        }
    }

    fn write_results(
        &self,
        job: &Job,
        before: &Rgb32,
        after: &Rgb32,
        mask: Option<&Mask>,
        icc: &Option<Vec<u8>>,
        faces: &[[i64; 4]],
        result: &mut FinishFile,
    ) -> Result<(), String> {
        let t = Instant::now();
        let input_dir = self.cfg.input_dir.as_deref();
        let p = &job.steps.export;
        let base = export::output_base(self.cfg, &job.item, &job.steps);
        let icc = icc.as_deref();
        let (outputs, m, warn) = export::export(after, &job.item.src, input_dir, &base, icc, p)
            .map_err(|e| e.to_string())?;
        result.outputs = outputs.iter().map(|o| o.display().to_string()).collect();
        let entry = StepEntry::new(p, &m, warn, t);
        result.steps.insert("export".into(), entry);

        for (name, img) in [("preview_before.jpg", before), ("preview_after.jpg", after)] {
            phr_io::write_preview(&job.wd.join(name), img, 1400, 88).map_err(|e| e.to_string())?;
        }
        let title = format!("{}  [{}]", job.item.rel, job.item.id);
        let sheet = sheet_path(self.cfg, &job.item);
        review::image_sheet(&sheet, input_dir, before, after, mask, &title, faces)
            .map_err(|e| e.to_string())
    }
}
