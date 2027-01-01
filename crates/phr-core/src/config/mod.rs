//! Configuration: TOML file → typed, validated [`Config`] with resolved paths, plus per-image
//! effective step parameters (`overrides`).

mod paths;
mod schema;

pub use paths::{path_within, real_path};
pub use schema::*;

use crate::glob::fnmatch;
use paths::normalize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ConfigError(pub String);

impl ConfigError {
    fn new(msg: impl Into<String>) -> Self {
        ConfigError(msg.into())
    }
}

/// Validated configuration with absolute paths.
#[derive(Clone, Debug)]
pub struct Config {
    pub raw: RawConfig,
    pub config_path: PathBuf,
    pub input_dir: Option<PathBuf>,
    pub work_dir: PathBuf,
    pub output_dir: PathBuf,
    pub review_dir: PathBuf,
    pub manifest_dir: PathBuf,
    pub feedback_dir: PathBuf,
    pub models_dir: PathBuf,
    pub originals_backup: Option<PathBuf>,
    pub inbox_root: Option<PathBuf>,
    pub runtime_dir: Option<PathBuf>,
    /// lower-case extensions including the dot
    pub extensions: Vec<String>,
    /// partial `steps` tables for single images by path, which win over the overrides
    pub adjustments: BTreeMap<String, toml::Table>,
    /// images that are exported as they are
    pub unrestored: BTreeSet<String>,
}

impl Config {
    /// Read, merge with defaults, resolve paths (relative to the file) and validate.
    pub fn load(path: &Path) -> Result<Config, ConfigError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| ConfigError::new(format!("cannot read {}: {e}", path.display())))?;
        Self::from_toml(&text, path)
    }

    /// Parse config text as if it were the file at `path`.
    pub fn from_toml(text: &str, path: &Path) -> Result<Config, ConfigError> {
        let raw: RawConfig = toml::from_str(text)
            .map_err(|e| ConfigError::new(format!("{}: {}", path.display(), e.message())))?;
        Self::from_raw(raw, path)
    }

    pub fn from_raw(raw: RawConfig, path: &Path) -> Result<Config, ConfigError> {
        let config_path =
            normalize(&std::path::absolute(path).map_err(|e| ConfigError::new(e.to_string()))?);
        let base = config_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let res = |p: &Path| paths::resolve(p, &base);
        let cfg = Config {
            input_dir: raw.input_dir.as_deref().map(res),
            work_dir: res(&raw.work_dir),
            output_dir: res(&raw.output_dir),
            review_dir: res(&raw.review_dir),
            manifest_dir: res(&raw.manifest_dir),
            feedback_dir: res(&raw.feedback_dir),
            models_dir: res(&raw.models_dir),
            originals_backup: raw.originals_backup.as_deref().map(res),
            inbox_root: raw.inbox.root.as_deref().map(res),
            runtime_dir: raw.runtime.dir.as_deref().map(res),
            extensions: raw
                .extensions
                .iter()
                .map(|e| format!(".{}", e.trim_start_matches('.').to_lowercase()))
                .collect(),
            adjustments: BTreeMap::new(),
            unrestored: BTreeSet::new(),
            config_path,
            raw,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let (inp, root) = (self.input_dir.as_deref(), self.inbox_root.as_deref());
        if inp.is_none() && root.is_none() {
            return Err(ConfigError::new(
                "set input_dir (batch mode: `phr run`) and/or inbox.root (inbox mode: `phr watch`)",
            ));
        }
        if let Some(inp) = inp {
            if !inp.is_dir() {
                return Err(ConfigError::new(format!(
                    "input_dir does not exist: {}",
                    inp.display()
                )));
            }
            if let Some(root) = root
                && (path_within(root, inp) || path_within(inp, root))
            {
                return Err(ConfigError::new(
                    "inbox.root and input_dir must not contain each other",
                ));
            }
        }
        self.check_folders()?;
        let ib = &self.raw.inbox;
        if !(ib.stable_seconds >= 0.0 && ib.stable_seconds.is_finite())
            || !(ib.poll_seconds > 0.0 && ib.poll_seconds.is_finite())
            || ib.max_per_cycle < 1
        {
            return Err(ConfigError::new(
                "inbox: stable_seconds >= 0, poll_seconds > 0 and max_per_cycle >= 1 are required",
            ));
        }
        if self.raw.review.per_sheet == 0 || self.raw.review.thumb_px == 0 {
            return Err(ConfigError::new(
                "review: per_sheet >= 1 and thumb_px >= 1 are required",
            ));
        }
        let s = &self.raw.steps;
        check_steps(s)?;
        for o in &self.raw.overrides {
            let merged = merge_steps(s, &o.steps)
                .map_err(|e| ConfigError::new(format!("override '{}': {e}", o.pattern)))?;
            check_steps(&merged)
                .map_err(|e| ConfigError::new(format!("override '{}': {e}", o.pattern)))?;
        }
        Ok(())
    }

    /// Folder rules that protect the originals and everything else that must outlive the cache.
    fn check_folders(&self) -> Result<(), ConfigError> {
        let config_dir = self.config_path.parent().map(normalize);
        let others = [
            ("input_dir", self.input_dir.as_ref()),
            ("output_dir", Some(&self.output_dir)),
            ("review_dir", Some(&self.review_dir)),
            ("manifest_dir", Some(&self.manifest_dir)),
            ("feedback_dir", Some(&self.feedback_dir)),
            ("models_dir", Some(&self.models_dir)),
            ("originals_backup", self.originals_backup.as_ref()),
            ("inbox.root", self.inbox_root.as_ref()),
            ("runtime.dir", self.runtime_dir.as_ref()),
            ("the config file's folder", config_dir.as_ref()),
        ];
        for (key, p) in others.iter().chain(&[("work_dir", Some(&self.work_dir))]) {
            // on Windows `D:photos` depends on the current folder of drive D
            if let Some(p) = p
                && !p.is_absolute()
            {
                return Err(ConfigError::new(format!(
                    "{key} ({}) is relative to a drive's current folder: write it with a slash after the colon",
                    p.display()
                )));
            }
        }
        if let Some(inp) = self.input_dir.as_deref() {
            let outs = [
                ("work_dir", Some(&self.work_dir)),
                ("output_dir", Some(&self.output_dir)),
                ("review_dir", Some(&self.review_dir)),
                ("manifest_dir", Some(&self.manifest_dir)),
                ("feedback_dir", Some(&self.feedback_dir)),
                ("models_dir", Some(&self.models_dir)),
                ("runtime.dir", self.runtime_dir.as_ref()),
                ("originals_backup", self.originals_backup.as_ref()),
            ];
            for (key, p) in outs {
                if let Some(p) = p
                    && path_within(p, inp)
                {
                    return Err(ConfigError::new(format!(
                        "{key} ({}) must not be inside input_dir: originals are never written to",
                        p.display()
                    )));
                }
            }
        }
        // these mirror the sub-folders of input_dir (or have an `images` folder), so from outside
        // they could still hit an original: with input_dir `scans/box`, the result of
        // `scans/box/box/a.jpg` in output_dir `scans` would be `scans/box/a.jpg`
        for (key, p) in [
            ("output_dir", Some(&self.output_dir)),
            ("review_dir", Some(&self.review_dir)),
            ("originals_backup", self.originals_backup.as_ref()),
        ] {
            if let (Some(p), Some(inp)) = (p, self.input_dir.as_deref())
                && path_within(inp, p)
            {
                return Err(ConfigError::new(format!(
                    "{key} ({}) must not contain input_dir: originals are never written to",
                    p.display()
                )));
            }
        }
        // `phr clean --all` deletes work_dir as a whole: it must hold nothing but the cache
        for (key, p) in others {
            if let Some(p) = p
                && path_within(p, &self.work_dir)
            {
                return Err(ConfigError::new(format!(
                    "work_dir ({}) must not contain {key} ({}): `phr clean --all` deletes work_dir",
                    self.work_dir.display(),
                    p.display()
                )));
            }
        }
        if path_within(&self.feedback_dir, &self.manifest_dir)
            || path_within(&self.manifest_dir, &self.feedback_dir)
        {
            return Err(ConfigError::new(
                "feedback_dir and manifest_dir must not contain each other: their files have the same names",
            ));
        }
        // results and backups have the names of the originals, which can also be those of cached
        // pictures and review sheets: one could replace the other
        let separate = [
            ("output_dir", Some(&self.output_dir)),
            ("review_dir", Some(&self.review_dir)),
            ("originals_backup", self.originals_backup.as_ref()),
            ("work_dir", Some(&self.work_dir)),
        ];
        for (i, (key_a, a)) in separate.into_iter().enumerate() {
            for (key_b, b) in &separate[i + 1..] {
                if let (Some(a), Some(b)) = (a, b)
                    && (path_within(a, b) || path_within(b, a))
                {
                    return Err(ConfigError::new(format!(
                        "{key_a} and {key_b} must not contain each other: their files could have the same name"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn steps(&self) -> &Steps {
        &self.raw.steps
    }

    /// Effective step parameters for one image (path relative to the input folder): the overrides in
    /// their order, then what was decided for this image alone. Overrides that
    /// are valid one by one can contradict each other, hence the error.
    pub fn steps_for(&self, rel: &str) -> Result<Steps, ConfigError> {
        let mut steps = self.raw.steps.clone();
        for o in &self.raw.overrides {
            if fnmatch(rel, &o.pattern) {
                steps = merge_steps(&steps, &o.steps).expect("validated at load");
            }
        }
        check_steps(&steps)
            .map_err(|e| ConfigError::new(format!("overrides matching '{rel}': {e}")))?;
        if let Some(a) = self.adjustments.get(rel) {
            let wrong = |e: String| ConfigError::new(format!("adjustment of '{rel}': {e}"));
            steps = merge_steps(&steps, a).map_err(wrong)?;
            check_steps(&steps).map_err(|e| wrong(e.to_string()))?;
        }
        if self.unrestored.contains(rel) {
            steps.dust.enabled = false;
            steps.denoise.enabled = false;
            steps.border.enabled = false;
            steps.color.enabled = false;
            steps.faces.enabled = false;
        }
        Ok(steps)
    }

    /// Same configuration with the folders of an inbox layout (see the intake service), checked
    /// by the same rules.
    pub fn with_folders(
        &self,
        input: PathBuf,
        output: PathBuf,
        review: PathBuf,
        work: PathBuf,
        manifest: PathBuf,
        feedback: PathBuf,
    ) -> Result<Config, ConfigError> {
        let mut c = self.clone();
        c.input_dir = Some(normalize(&input));
        c.output_dir = normalize(&output);
        c.review_dir = normalize(&review);
        c.work_dir = normalize(&work);
        c.manifest_dir = normalize(&manifest);
        c.feedback_dir = normalize(&feedback);
        c.originals_backup = None;
        c.check_folders()?;
        Ok(c)
    }
}

/// Deep-merge a partial `steps` table over `base` and re-check it against the schema.
pub fn merge_steps(base: &Steps, patch: &toml::Table) -> Result<Steps, String> {
    let mut v = toml::Value::try_from(base).map_err(|e| e.to_string())?;
    deep_merge(&mut v, &toml::Value::Table(patch.clone()));
    v.try_into()
        .map_err(|e: toml::de::Error| e.message().to_string())
}

fn deep_merge(base: &mut toml::Value, patch: &toml::Value) {
    match (base, patch) {
        (toml::Value::Table(b), toml::Value::Table(p)) => {
            for (k, v) in p {
                match b.get_mut(k) {
                    Some(bv) if bv.is_table() && v.is_table() => deep_merge(bv, v),
                    _ => {
                        b.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (b, p) => *b = p.clone(),
    }
}

/// Step numbers that are a share (0..1).
const SHARES: &[&str] = &[
    "dust.min_contrast",
    "dust.min_contrast_white",
    "dust.max_neighbour_frac",
    "dust.max_chroma_shift",
    "dust.max_coverage",
    "dust.protect_faces_score",
    "denoise.strength_luma",
    "denoise.strength_chroma",
    "denoise.noise_floor",
    "denoise.noise_full",
    "color.levels_strength",
    "color.neutralize_strength",
    "color.exposure_min",
    "color.exposure_max",
    "color.exposure_target",
    "color.exposure_strength",
    "color.exposure_p90_min",
    "color.exposure_p90_target",
    "color.max_face_brightness",
    "color.min_face_brightness",
    "color.shadow_lift_radius",
    "color.shadow_color_damping",
    "faces.fidelity",
    "faces.blend",
    "faces.score_threshold",
];
/// Step numbers that are a percentile (0..100).
const PERCENTILES: &[&str] = &[
    "color.black_percentile",
    "color.white_percentile",
    "color.light_source_percentile",
];
/// Step numbers that must be above 0 (divisors, gains, the gamma exponent).
const POSITIVE: &[&str] = &[
    "dust.reference_long_edge",
    "faces.detect_max_edge",
    "color.max_gain",
    "color.gamma",
    "color.exposure_target",
];

/// All numbers of a `steps` table with their dotted key.
fn numbers(v: &toml::Value, key: &str, out: &mut Vec<(String, f64)>) {
    match v {
        toml::Value::Table(t) => {
            for (k, v) in t {
                let key = if key.is_empty() {
                    k.clone()
                } else {
                    format!("{key}.{k}")
                };
                numbers(v, &key, out);
            }
        }
        toml::Value::Float(f) => out.push((key.to_string(), *f)),
        toml::Value::Integer(i) => out.push((key.to_string(), *i as f64)),
        _ => {}
    }
}

/// Ranges of the step parameters, for the base config and each override merged over it. Wrong
/// values would otherwise surface per image as a panic (NaN or a negative limit in a clamp) or
/// silently invert a correction.
fn check_steps(s: &Steps) -> Result<(), ConfigError> {
    let v = toml::Value::try_from(s).map_err(|e| ConfigError::new(e.to_string()))?;
    let mut nums = Vec::new();
    numbers(&v, "", &mut nums);
    let bad = |k: &str, want: &str| ConfigError::new(format!("steps.{k} must be {want}"));
    for (k, x) in &nums {
        let k = k.as_str();
        if !x.is_finite() || *x < 0.0 {
            return Err(bad(k, "a finite number >= 0"));
        }
        // the steps calculate in f32, where extreme values turn into 0, infinity and NaN
        if *x != 0.0 && !(1e-6..=1e6).contains(x) {
            return Err(bad(k, "0 or between 1e-6 and 1e6"));
        }
        if SHARES.contains(&k) && *x > 1.0 {
            return Err(bad(k, "0..1"));
        }
        if PERCENTILES.contains(&k) && *x > 100.0 {
            return Err(bad(k, "0..100"));
        }
        if POSITIVE.contains(&k) && *x <= 0.0 {
            return Err(bad(k, "> 0"));
        }
    }
    if !(1..=100).contains(&s.export.jpeg_quality) {
        return Err(bad("export.jpeg_quality", "1..100"));
    }
    if s.denoise.tile_px < 64 || s.denoise.tile_overlap_px >= s.denoise.tile_px.div_ceil(2) {
        return Err(ConfigError::new(
            "steps.denoise: tile_px >= 64 and tile_overlap_px < tile_px / 2 are required",
        ));
    }
    if s.inpaint.batch_size == 0 || s.inpaint.crop_px < 64 {
        return Err(ConfigError::new(
            "steps.inpaint: batch_size >= 1 and crop_px >= 64 are required",
        ));
    }
    let t = s.border.max_trim;
    if t > 0.1 {
        return Err(bad("border.max_trim", "0..0.1 (share of the long edge)"));
    }
    if s.color.analysis_margin >= 0.5 {
        return Err(bad(
            "color.analysis_margin",
            "below 0.5 (share cut from each side)",
        ));
    }
    for (k, shift) in [
        ("color.max_gamma_shift", s.color.max_gamma_shift),
        ("color.max_exposure_shift", s.color.max_exposure_shift),
    ] {
        if shift >= 1.0 {
            return Err(bad(k, "below 1 (the gamma stays above 0)"));
        }
    }
    for (k, ev) in [
        ("color.max_exposure_ev", s.color.max_exposure_ev),
        ("color.max_face_lift_ev", s.color.max_face_lift_ev),
        ("color.max_shadow_lift_ev", s.color.max_shadow_lift_ev),
    ] {
        if ev > 10.0 {
            return Err(bad(k, "0..10 stops"));
        }
    }
    if s.color.max_gain < 1.0 {
        return Err(bad("color.max_gain", ">= 1"));
    }
    let pairs = [
        (
            "color.black_percentile < white_percentile",
            s.color.black_percentile < s.color.white_percentile,
        ),
        (
            "color.black_percentile < light_source_percentile",
            s.color.black_percentile < s.color.light_source_percentile,
        ),
        // a target outside this range would darken dark slides or brighten washed-out ones
        (
            "color.exposure_min <= exposure_target <= exposure_max",
            s.color.exposure_min <= s.color.exposure_target
                && s.color.exposure_target <= s.color.exposure_max,
        ),
        (
            "denoise.noise_floor <= noise_full",
            s.denoise.noise_floor <= s.denoise.noise_full,
        ),
        (
            "faces.min_face_px <= max_face_px",
            s.faces.min_face_px <= s.faces.max_face_px,
        ),
    ];
    for (rule, ok) in pairs {
        if !ok {
            return Err(ConfigError::new(format!("steps.{rule} is required")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, text: &str) -> PathBuf {
        let f = dir.join("c.toml");
        std::fs::write(&f, text).unwrap();
        f
    }

    #[test]
    fn merge_and_overrides() {
        let t = tempfile::tempdir().unwrap();
        std::fs::create_dir(t.path().join("in")).unwrap();
        let f = write(
            t.path(),
            r#"
input_dir = "in"
[steps.color]
saturation = 1.3
[[overrides]]
match = "box7/*"
steps = { faces = { enabled = true } }
"#,
        );
        let cfg = Config::load(&f).unwrap();
        assert_eq!(
            cfg.input_dir.as_deref(),
            Some(normalize(&t.path().join("in")).as_path())
        );
        assert_eq!(cfg.steps().color.saturation, 1.3);
        assert_eq!(cfg.steps().color.gamma, 1.0);
        assert!(cfg.steps_for("box7/a.jpg").unwrap().faces.enabled);
        assert!(!cfg.steps_for("box1/a.jpg").unwrap().faces.enabled);
        assert_eq!(cfg.steps_for("box7/a.jpg").unwrap().color.saturation, 1.3);
    }

    #[test]
    fn contradicting_overrides_are_an_error() {
        let t = tempfile::tempdir().unwrap();
        let text = r#"
inbox = { root = "lab" }
[[overrides]]
match = "a/*"
steps = { denoise = { noise_floor = 0.012 } }
[[overrides]]
match = "*/b.jpg"
steps = { denoise = { noise_full = 0.01 } }
"#;
        let cfg = Config::from_toml(text, &t.path().join("c.toml")).unwrap();
        assert!(cfg.steps_for("a/a.jpg").is_ok() && cfg.steps_for("c/b.jpg").is_ok());
        assert!(cfg.steps_for("a/b.jpg").is_err());
    }

    #[test]
    fn rejects_invalid() {
        let bad = [
            "[steps.color]\nsaturaton = 1.2",
            "[steps.denoise]\nmethod = \"magic\"",
            "output_dir = \"in/out\"",
            "work_dir = \".\"",
            "work_dir = \"w\"\noutput_dir = \"w/out\"",
            "work_dir = \"w\"\n[inbox]\nroot = \"w/lab\"",
            "[[overrides]]\nsteps = {}",
            "unknown_key = 1",
            "[[overrides]]\nmatch = \"a/*\"\nsteps = { color = { saturaton = 2 } }",
            "workers = 0",
            "device = \"tpu\"",
            "[steps.border]\nmax_trim = inf",
            "[steps.border]\nmax_trim = 0.5",
            "[[overrides]]\nmatch = \"a/*\"\nsteps = { border = { max_trim = -1.0 } }",
            "[steps.color]\nmax_exposure_shift = -0.1",
            "[steps.color]\ngamma = nan",
            "[steps.color]\nwhite_percentile = 101",
            "[steps.color]\nblack_percentile = 99.95",
            "[steps.denoise]\nstrength_luma = 1.5",
            "[steps.color]\nsaturation = 1e40",
            "[steps.color]\nsaturation = 1e38",
            "[steps.color]\nshadow_grain_limit = 1e-50",
            "[steps.color]\nmax_exposure_ev = 128",
            "[steps.color]\nmax_face_brightness = 1.1",
            "[steps.color]\nmin_face_brightness = -0.1",
            "[steps.color]\nmax_face_lift_ev = 128",
            "[steps.faces]\ndetect_max_edge = 0",
            "[steps.color]\nmax_shadow_lift_ev = 128",
            "[steps.color]\nmax_gamma_shift = 1.0",
            "[steps.color]\nmax_exposure_shift = 1.0",
            "[steps.color]\nexposure_target = 0.2",
            "[steps.color]\nexposure_target = 0.7",
            "[steps.color]\nexposure_min = 0.0\nexposure_target = 0.0",
            "[steps.color]\nlight_source_percentile = 0.05",
            "[steps.dust]\nmax_spot_px = -4.0",
            "[[overrides]]\nmatch = \"a/*\"\nsteps = { color = { exposure_min = 0.9 } }",
            "[inbox]\npoll_seconds = nan",
            "[review]\nper_sheet = 0",
            "models_dir = \"in/models\"",
            "[runtime]\ndir = \"in/runtime\"",
            "output_dir = \"o\"\noriginals_backup = \"o\"",
            "output_dir = \".\"",
            "review_dir = \".\"",
            "output_dir = \"review/images\"",
            "output_dir = \"b/restored\"\noriginals_backup = \"b\"",
            "originals_backup = \"output/originals\"",
            "originals_backup = \"b\"\nwork_dir = \"b/cache\"",
            "output_dir = \"o\"\nwork_dir = \"o/work\"",
            "originals_backup = \".\"",
            "[[overrides]]\nmatch = \"a/*\"\nsteps = { denoise = { tile_px = 10 } }",
            "[[overrides]]\nmatch = \"a/*\"\nsteps = { inpaint = { batch_size = 0 } }",
            "[[overrides]]\nmatch = \"a/*\"\nsteps = { export = { jpeg_quality = 0 } }",
        ];
        for b in bad {
            let t = tempfile::tempdir().unwrap();
            std::fs::create_dir(t.path().join("in")).unwrap();
            let f = write(t.path(), &format!("input_dir = \"in\"\n{b}\n"));
            assert!(Config::load(&f).is_err(), "accepted: {b}");
        }
    }

    /// A folder link that needs no special rights: a junction on Windows, else a symlink.
    fn link_dir(target: &Path, link: &Path) {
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

    #[test]
    fn links_into_the_input_folder_are_rejected() {
        let t = tempfile::tempdir().unwrap();
        std::fs::create_dir(t.path().join("in")).unwrap();
        link_dir(&t.path().join("in"), &t.path().join("link"));
        let load = |out: &str| {
            let text = format!("input_dir = \"in\"\noutput_dir = \"{out}\"\n");
            Config::from_toml(&text, &t.path().join("c.toml"))
        };
        assert!(load("link/new/out").is_err());
        assert!(load("new/out").is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn drive_relative_paths_are_rejected() {
        let t = tempfile::tempdir().unwrap();
        let load = |key: &str| {
            let text = format!("{key} = \"C:photos\"\n[inbox]\nroot = \"lab\"\n");
            Config::from_toml(&text, &t.path().join("c.toml"))
        };
        for key in ["work_dir", "output_dir", "models_dir", "originals_backup"] {
            assert!(load(key).is_err(), "accepted: {key}");
        }
    }

    #[test]
    fn inbox_folders_follow_the_same_rules() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("lab");
        let folders = |models: &str| {
            let text = format!("models_dir = \"{models}\"\n[inbox]\nroot = \"lab\"\n");
            let cfg = Config::from_toml(&text, &t.path().join("c.toml")).unwrap();
            let j = |s: &str| root.join(s);
            cfg.with_folders(
                j("in"),
                j("out"),
                j("review"),
                j("work"),
                j("manifest"),
                j("feedback"),
            )
        };
        assert!(folders("models").is_ok());
        let cfg = folders("models").unwrap();
        let j = |s: &str| root.join(s);
        let c = cfg.with_folders(
            j("in"),
            j("out"),
            j("review"),
            j("x/../work"),
            j("manifest"),
            j("feedback"),
        );
        let work = c.unwrap().work_dir;
        assert!(
            !work.components().any(|c| c.as_os_str() == ".."),
            "{work:?}"
        ); // as checked
        assert!(
            folders("lab/work/models").is_err(),
            "deleted with the cache"
        );
        assert!(folders("lab/in/models").is_err(), "written into the input");
    }

    #[test]
    fn extensions_work_without_the_dot() {
        let t = tempfile::tempdir().unwrap();
        let f = write(
            t.path(),
            "extensions = [\"JPG\", \".tif\"]\n[inbox]\nroot = \"lab\"\n",
        );
        assert_eq!(Config::load(&f).unwrap().extensions, [".jpg", ".tif"]);
    }

    #[test]
    fn inbox_only_is_valid_and_needs_a_target() {
        let t = tempfile::tempdir().unwrap();
        let f = write(t.path(), "[inbox]\nroot = \"lab\"\n");
        let cfg = Config::load(&f).unwrap();
        assert!(
            cfg.input_dir.is_none()
                && cfg.inbox_root.as_deref() == Some(normalize(&t.path().join("lab")).as_path())
        );
        let f = write(t.path(), "models_dir = \"x\"\n");
        assert!(Config::load(&f).is_err());
    }

    #[test]
    fn example_config_documents_every_default() {
        let text = include_str!("../../../../config.example.toml")
            .replace("\"D:/Scans/Slides\"", "\"in\"");
        let t = tempfile::tempdir().unwrap();
        std::fs::create_dir(t.path().join("in")).unwrap();
        let cfg = Config::from_toml(&text, &t.path().join("c.toml")).unwrap();
        assert_eq!(cfg.raw.steps, Steps::default());
        assert_eq!(cfg.raw.review, ReviewCfg::default());
        assert_eq!(cfg.raw.inbox, InboxCfg::default());
        assert_eq!(cfg.raw.runtime, RuntimeCfg::default());
    }
}
