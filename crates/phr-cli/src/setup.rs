//! Getting ready: config, models, GPU runtime and the check of all of them.

use crate::{CmdResult, Failure, load, log, out, usage};
use phr_app::engine::Engine;
use phr_app::intake::{Layout, inbox_config};
use phr_app::models::{self, Model, ModelError, Origin, Source};
use phr_core::config::{
    Config, DenoiseMethod, InpaintMethod, RawConfig, Steps, merge_steps, real_path,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

const TEMPLATE: &str = include_str!("../../../config.example.toml");

/// The folder of the application, or the repository it was built in. `runtime/` and, without a
/// config, `models/` are there.
fn home() -> Result<PathBuf, Failure> {
    phr_infer::default_runtime_dir()
        .and_then(|d| d.parent().map(Path::to_path_buf))
        .ok_or_else(|| Failure(1, "the folder of phr cannot be found".into()))
}

/// The config, or the default settings if there is none yet.
fn load_or_default(path: &Path) -> Result<Config, Failure> {
    if path.exists() {
        return load(path);
    }
    let home = home()?;
    let mut raw = RawConfig {
        models_dir: home.join("models"),
        ..RawConfig::default()
    };
    raw.inbox.root = Some(home.join("inbox")); // one of the two modes is required
    Config::from_raw(raw, &home.join("config.toml")).map_err(usage)
}

/// Replace the value in the line that starts with `start`, and keep the comment behind it.
fn set(text: &mut String, start: &str, key: &str, value: &Path) -> Result<(), Failure> {
    let value = value.to_str().ok_or_else(|| {
        let v = value.display();
        usage(format!("{v}: the name is not valid Unicode"))
    })?;
    let value = if cfg!(windows) {
        value.replace('\\', "/")
    } else {
        value.to_string()
    };
    let lines = text.lines().map(|l| match l.strip_prefix(start) {
        Some(rest) => {
            let comment = rest.split_once("  #").map_or("", |(_, c)| c);
            // a JSON string is also one in TOML
            format!("{key} = {}  #{comment}\n", serde_json::json!(value))
        }
        None => format!("{l}\n"),
    });
    *text = lines.collect();
    Ok(())
}

pub fn init(
    config: &Path,
    input: Option<&Path>,
    inbox: Option<&Path>,
    overwrite: bool,
) -> CmdResult {
    if config.exists() && !overwrite {
        let c = config.display();
        return Err(usage(format!("{c} exists (use --overwrite)")));
    }
    let absolute =
        |p: &Path| std::path::absolute(p).map_err(|e| usage(format!("{}: {e}", p.display())));
    let config = absolute(config)?;
    // paths in the config are relative to its folder, arguments to the current one
    let here = std::env::current_dir().ok();
    let in_config = |p: &Path| match config.parent() == here.as_deref() {
        true => Ok(p.to_path_buf()),
        false => absolute(p),
    };
    let mut text = TEMPLATE.to_string();
    match input {
        Some(i) => set(&mut text, "input_dir = ", "input_dir", &in_config(i)?)?,
        None => text = text.replace("\ninput_dir = ", "\n# input_dir = "),
    }
    if let Some(i) = inbox {
        set(&mut text, "# root = ", "root", &in_config(i)?)?;
    }
    let home = home()?;
    if config.parent() != Some(&home) {
        let models = home.join("models");
        set(&mut text, "models_dir = ", "models_dir", &models)?;
    }

    let cfg = Config::from_toml(&text, &config).map_err(usage)?;
    for (wanted, got) in [(input, &cfg.input_dir), (inbox, &cfg.inbox_root)] {
        if let Some(w) = wanted
            && got.as_deref().map(real_path) != Some(real_path(w))
        {
            let w = w.display();
            return Err(usage(format!(
                "{w}: `$`, `%` and `~` in a path stand for variables in the config; write the \
                 config by hand or rename the folder"
            )));
        }
    }
    if let Some(root) = &cfg.inbox_root {
        inbox_config(&cfg).map_err(usage)?;
        let lay = Layout::create(root)?;
        out(format!("drop scans into {}", lay.inbox.display()));
    }
    phr_io::write_atomic(&config, text.as_bytes()).map_err(|e| e.to_string())?;
    out(format!("wrote {}", config.display()));
    Ok(0)
}

/// The settings of all images: the general ones, and those of each override.
fn all_steps(cfg: &Config) -> Vec<Steps> {
    let base = cfg.steps();
    let overrides = cfg.raw.overrides.iter();
    std::iter::once(base.clone())
        .chain(overrides.filter_map(|o| merge_steps(base, &o.steps).ok()))
        .collect()
}

/// Can the model be used with these settings? Several overrides can apply to one image, so it is
/// enough if each condition is met somewhere.
fn needed(m: Model, steps: &[Steps]) -> bool {
    let any = |f: fn(&Steps) -> bool| steps.iter().any(f);
    let denoiser = |method, half_precision| {
        any(|s| s.denoise.enabled)
            && steps.iter().any(|s| s.denoise.method == method)
            && steps
                .iter()
                .any(|s| s.denoise.half_precision == half_precision)
    };
    match m {
        Model::Lama => {
            any(|s| s.dust.enabled)
                && any(|s| s.inpaint.enabled)
                && any(|s| s.inpaint.method != InpaintMethod::Telea)
        }
        Model::Scunet => denoiser(DenoiseMethod::Scunet, true),
        Model::ScunetFp32 => denoiser(DenoiseMethod::Scunet, false),
        Model::Drunet => denoiser(DenoiseMethod::Drunet, true),
        Model::DrunetFp32 => denoiser(DenoiseMethod::Drunet, false),
        Model::Yunet => {
            any(|s| s.faces.enabled)
                || any(|s| s.color.uses_faces())
                || (any(|s| s.dust.enabled) && any(|s| s.dust.protect_faces))
        }
        Model::CodeFormer => any(|s| s.faces.enabled),
    }
}

fn yes(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn graphics_card() -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next().filter(|_| out.status.success())?;
    Some(first.trim().to_string())
}

pub fn doctor(config: &Path) -> CmdResult {
    let mut ok = true;
    out(format!("phr {}", env!("CARGO_PKG_VERSION")));
    let c = config.display();
    if config.exists() {
        // everything below depends on it
        let cfg = load(config)?;
        out(format!("config: {} (valid)", cfg.config_path.display()));
    } else {
        out(format!(
            "config: {c} not found, checking the default settings"
        ));
    }
    let cfg = load_or_default(config)?;
    let steps = all_steps(&cfg);

    match phr_infer::init_runtime(cfg.runtime_dir.as_deref()) {
        Ok(rt) => {
            let (tensorrt, cuda) = phr_infer::SessionFactory::gpu_available();
            out(format!("onnxruntime: {}", rt.library.display()));
            let (t, c) = (yes(tensorrt), yes(cuda));
            out(format!("supports: tensorrt {t}, cuda {c}"));
            if !cuda {
                out("  the models run on the CPU, which is much slower");
            }
        }
        Err(e) => {
            ok = false;
            out(format!(
                "onnxruntime: PROBLEM {e} (get it with `phr runtime download`)"
            ));
        }
    }
    let card = graphics_card();
    let card = card.as_deref().unwrap_or("no NVIDIA graphics card found");
    out(format!("gpu: {card}"));

    let metadata = steps.iter().any(|s| s.export.copy_metadata);
    match phr_io::exiftool::version() {
        Some(v) => out(format!("exiftool: {v}")),
        None if !metadata => out("exiftool: not found, not needed by this config"),
        None => {
            ok = false;
            out("exiftool: PROBLEM not found, results would have no date and camera data");
        }
    }
    for m in Model::ALL {
        let name = m.spec().name;
        match models::verify(m, &cfg.models_dir) {
            Ok(v) => out(format!("model {name:<12} ok ({}...)", v.fingerprint())),
            Err(_) if !needed(m, &steps) => out(format!(
                "model {name:<12} not there, not needed by this config"
            )),
            Err(e) => {
                ok = false;
                out(format!("model {name:<12} PROBLEM {e}"));
            }
        }
    }
    Ok(if ok { 0 } else { 1 })
}

pub fn download_models(config: &Path, names: &[String], force: bool) -> CmdResult {
    let dir = load_or_default(config)?.models_dir;
    models::download(names, &dir, force, &|s| log(s)).map_err(|e| match e {
        ModelError::Unknown(_) => usage(e),
        _ => Failure(1, e.to_string()),
    })?;
    Ok(0)
}

pub fn models_dir(config: &Path) -> CmdResult {
    out(load_or_default(config)?.models_dir.display());
    Ok(0)
}

pub fn list_models(config: &Path) -> CmdResult {
    let dir = load_or_default(config)?.models_dir;
    let show = |name: &str, file: &str, purpose: &str, more: String| {
        let there = dir.join(file).is_file();
        let state = if there { "present" } else { "missing" };
        out(format!("{name:<12} {state:<8} {file:<44} {purpose}"));
        out(format!("{:<21} {more}", ""));
    };
    for m in Model::ALL {
        let s = m.spec();
        let origin = match s.origin {
            Origin::Download { url, .. } => format!("from {url}"),
            Origin::Export(source) => {
                let source = source.spec();
                format!(
                    "made from {} by `mise run models-export -- --only {}`",
                    source.file, source.name
                )
            }
        };
        show(s.name, s.file, s.purpose, origin);
    }
    out("\nfor the export:");
    for s in Source::ALL.map(Source::spec) {
        show(s.name, s.file, s.purpose, format!("license: {}", s.license));
    }
    Ok(0)
}

pub fn warmup(config: &Path) -> CmdResult {
    let cfg = load_or_default(config)?;
    let steps = all_steps(&cfg);
    let engine = Engine::new(&cfg);
    for n in &engine.device.notes {
        log(format!("warning: {n}"));
    }
    out(format!("device: {}", engine.device.device));
    let batch = steps.iter().map(|s| s.inpaint.batch_size).max();
    let mut ok = true;
    for m in Model::ALL.into_iter().filter(|m| needed(*m, &steps)) {
        let t = Instant::now();
        let opened = match m {
            Model::Lama => engine
                .open_lama(batch.unwrap_or(1))
                .map(|l| l.provider.to_string()),
            Model::Scunet | Model::ScunetFp32 | Model::Drunet | Model::DrunetFp32 => {
                engine.open_denoiser(m).map(|d| d.provider.to_string())
            }
            Model::Yunet => there(engine.detector().is_some()),
            Model::CodeFormer => there(engine.restorer().is_some()),
        };
        ok &= opened.is_ok();
        let state = opened.unwrap_or_else(|e| format!("PROBLEM {e}"));
        let seconds = t.elapsed().as_secs();
        out(format!("{}: {state} ({seconds} s)", m.spec().name));
    }
    Ok(if ok { 0 } else { 1 })
}

/// The engine has already reported why a face model cannot be opened.
fn there(opened: bool) -> Result<String, String> {
    opened
        .then(|| "ok".to_string())
        .ok_or_else(|| "cannot be opened".to_string())
}

pub fn download_runtime(
    config: &Path,
    dir: Option<PathBuf>,
    tensorrt: bool,
    force: bool,
) -> CmdResult {
    let used = match load_or_default(config)?.runtime_dir {
        Some(d) => d,
        None => home()?.join("runtime"),
    };
    let dir = dir.unwrap_or_else(|| used.clone());
    phr_app::runtime::download(&dir, tensorrt, force, &|s| log(s))?;
    if real_path(&dir) != real_path(&used) {
        log(format!(
            "to use it, set `dir` in the section [runtime] of the config to {}",
            real_path(&dir).display()
        ));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrides_decide_too_which_models_are_needed() {
        let t = tempfile::tempdir().unwrap();
        let text = "inbox = { root = \"lab\" }\n[steps.denoise]\nmethod = \"none\"\n\
                    [[overrides]]\nmatch = \"a/*\"\nsteps = { faces = { enabled = true } }\n";
        let cfg = Config::from_toml(text, &t.path().join("c.toml")).unwrap();
        let steps = all_steps(&cfg);
        let all = Model::ALL.into_iter().filter(|m| needed(*m, &steps));
        let all: Vec<_> = all.map(|m| m.spec().name).collect();
        assert_eq!(all, ["lama", "yunet", "codeformer"]);
    }

    #[test]
    fn only_models_that_can_be_used_are_needed() {
        let t = tempfile::tempdir().unwrap();
        let needs = |m, text: &str| {
            let text = format!("inbox = {{ root = \"lab\" }}\n{text}");
            let cfg = Config::from_toml(&text, &t.path().join("c.toml")).unwrap();
            needed(m, &all_steps(&cfg))
        };
        assert!(needs(Model::Lama, ""));
        let no_dust = "steps = { dust = { enabled = false } }";
        assert!(!needs(Model::Lama, no_dust), "nothing to fill");
        // both overrides apply to a/b.jpg
        let two = "steps = { denoise = { enabled = false } }\n\
                   [[overrides]]\nmatch = \"a/*\"\nsteps = { denoise = { enabled = true } }\n\
                   [[overrides]]\nmatch = \"*b*\"\nsteps = { denoise = { half_precision = false } }\n";
        assert!(needs(Model::DrunetFp32, two));
        let other = "steps = { denoise = { method = \"scunet\" } }";
        assert!(needs(Model::Scunet, other) && !needs(Model::Drunet, other));
        assert!(needs(Model::Drunet, "") && !needs(Model::Scunet, ""));
        let color = "steps = { dust = { enabled = false } }";
        assert!(needs(Model::Yunet, color), "faces guide the exposure");
        let neither = "steps = { dust = { enabled = false }, color = { max_face_brightness = 1.0, min_face_brightness = 0.0 } }";
        assert!(!needs(Model::Yunet, neither));
        let dark = neither.replace("min_face_brightness = 0.0", "min_face_brightness = 0.4");
        assert!(
            needs(Model::Yunet, &dark),
            "a dark face alone is reason enough"
        );
    }
}
