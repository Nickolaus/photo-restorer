//! Model registry, download and integrity checks.
//!
//! Runtime models are ONNX files in `models_dir`:
//!  * downloaded and pinned by sha256: LaMa (Carve ONNX export at a fixed revision);
//!  * produced locally by `mise run models-export` from pinned downloads: SCUNet, DRUNet and CodeFormer
//!    (PyTorch weights), YuNet (published ONNX re-saved with a dynamic input size). Their hashes
//!    are recorded by the export in `onnx/onnx.lock.json`.
//!
//! Verification hashes a file once; the result is remembered by size + modification time in
//! `models_dir/.verified.json`, so later runs do not re-hash gigabytes.

use crate::util::{file_stamp, read_json, write_json};
use phr_core::config::DenoiseMethod;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc::sync_channel;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Lama,
    Scunet,
    ScunetFp32,
    Drunet,
    DrunetFp32,
    Yunet,
    CodeFormer,
}

#[derive(Clone, Copy, Debug)]
pub enum Origin {
    /// downloaded from `url`, pinned by `sha256`
    Download {
        url: &'static str,
        sha256: &'static str,
    },
    /// produced by `mise run models-export` from a download
    Export(Source),
}

/// Downloads that the export task converts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Scunet,
    Drunet,
    Yunet,
    CodeFormer,
}

pub struct SourceSpec {
    pub name: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub purpose: &'static str,
    pub license: &'static str,
}

impl Source {
    pub const ALL: [Source; 4] = [
        Source::Scunet,
        Source::Drunet,
        Source::Yunet,
        Source::CodeFormer,
    ];

    pub fn spec(self) -> SourceSpec {
        match self {
            Source::Scunet => SourceSpec {
                name: "scunet",
                file: "scunet_color_real_psnr.pth",
                url: "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
                sha256: "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e",
                purpose: "SCUNet weights (source of the slower denoise ONNX)",
                license: "Apache-2.0 (https://github.com/cszn/SCUNet)",
            },
            Source::Drunet => SourceSpec {
                name: "drunet",
                file: "drunet_color.pth",
                url: "https://github.com/cszn/KAIR/releases/download/v1.0/drunet_color.pth",
                sha256: "479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4",
                purpose: "DRUNet weights (source of the denoise ONNX)",
                license: "MIT (https://github.com/cszn/KAIR)",
            },
            Source::Yunet => SourceSpec {
                name: "yunet",
                file: "face_detection_yunet_2023mar.onnx",
                url: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                purpose: "YuNet as published (fixed 640x640; source of the dynamic-size ONNX)",
                license: "MIT (https://github.com/opencv/opencv_zoo)",
            },
            Source::CodeFormer => SourceSpec {
                name: "codeformer",
                file: "codeformer.pth",
                url: "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
                sha256: "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
                purpose: "CodeFormer weights (source of the face ONNX)",
                license: "S-Lab License 1.0, non-commercial (https://github.com/sczhou/CodeFormer)",
            },
        }
    }
}

pub struct ModelSpec {
    pub name: &'static str,
    pub file: &'static str,
    pub origin: Origin,
    pub purpose: &'static str,
}

impl Model {
    pub const ALL: [Model; 7] = [
        Model::Lama,
        Model::Scunet,
        Model::ScunetFp32,
        Model::Drunet,
        Model::DrunetFp32,
        Model::Yunet,
        Model::CodeFormer,
    ];

    /// The model a denoising method runs, if it runs one.
    pub fn denoiser(method: DenoiseMethod, half_precision: bool) -> Option<Model> {
        match (method, half_precision) {
            (DenoiseMethod::Scunet, true) => Some(Model::Scunet),
            (DenoiseMethod::Scunet, false) => Some(Model::ScunetFp32),
            (DenoiseMethod::Drunet, true) => Some(Model::Drunet),
            (DenoiseMethod::Drunet, false) => Some(Model::DrunetFp32),
            (DenoiseMethod::Nlmeans | DenoiseMethod::None, _) => None,
        }
    }

    pub fn spec(self) -> ModelSpec {
        match self {
            Model::Lama => ModelSpec {
                name: "lama",
                file: "onnx/lama_fp32_512.onnx",
                origin: Origin::Download {
                    url: "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx",
                    sha256: "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
                },
                purpose: "inpainting of dust/scratch masks (big-lama, 512x512; Apache-2.0)",
            },
            Model::Scunet => ModelSpec {
                name: "scunet",
                file: "onnx/scunet_color_real_psnr_1024_fp16.onnx",
                origin: Origin::Export(Source::Scunet),
                purpose: "real-world color denoising, fp16 (half_precision = true)",
            },
            Model::ScunetFp32 => ModelSpec {
                name: "scunet-fp32",
                file: "onnx/scunet_color_real_psnr_1024_fp32.onnx",
                origin: Origin::Export(Source::Scunet),
                purpose: "real-world color denoising, fp32 (half_precision = false)",
            },
            Model::Drunet => ModelSpec {
                name: "drunet",
                file: "onnx/drunet_color_sigma15_1024_fp16.onnx",
                origin: Origin::Export(Source::Drunet),
                purpose: "color denoising, fp16 (half_precision = true)",
            },
            Model::DrunetFp32 => ModelSpec {
                name: "drunet-fp32",
                file: "onnx/drunet_color_sigma15_1024_fp32.onnx",
                origin: Origin::Export(Source::Drunet),
                purpose: "color denoising, fp32 (half_precision = false)",
            },
            Model::Yunet => ModelSpec {
                name: "yunet",
                file: "onnx/yunet_2023mar_dynamic.onnx",
                origin: Origin::Export(Source::Yunet),
                purpose: "face detection with 5 landmarks (OpenCV Zoo YuNet, dynamic input size; MIT)",
            },
            Model::CodeFormer => ModelSpec {
                name: "codeformer",
                file: "onnx/codeformer_512.onnx",
                origin: Origin::Export(Source::CodeFormer),
                purpose: "face restoration of 512x512 aligned faces (S-Lab License 1.0, non-commercial)",
            },
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("model '{name}' missing ({path}): {hint}")]
    Missing {
        name: &'static str,
        path: String,
        hint: String,
    },
    #[error("model '{name}' does not match its recorded sha256 ({path}): {hint}")]
    Mismatch {
        name: &'static str,
        path: String,
        hint: String,
    },
    #[error("unknown model '{0}' (known: lama, yunet, scunet, drunet, codeformer)")]
    Unknown(String),
    #[error("{0}")]
    Other(String),
}

#[derive(Debug, Serialize, Deserialize)]
struct VerifiedEntry {
    bytes: u64,
    mtime_ns: i128,
    sha256: String,
}

/// sha256 of a file, remembered by size + mtime. Finds files that were changed, exchanged or cut
/// off, but not one made to look unchanged.
fn cached_sha256(models_dir: &Path, path: &Path) -> Result<String, ModelError> {
    // one at a time: parallel workers would all hash the same file and overwrite each other's entry
    static BOOK: Mutex<()> = Mutex::new(());
    let _guard = BOOK.lock().expect("poisoned");
    let book = models_dir.join(".verified.json");
    let mut entries: BTreeMap<String, VerifiedEntry> = read_json(&book).unwrap_or_default();
    let key = path
        .strip_prefix(models_dir)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    let (bytes, mtime_ns) =
        file_stamp(path).map_err(|e| ModelError::Other(format!("{}: {e}", path.display())))?;
    if let Some(e) = entries.get(&key)
        && e.bytes == bytes
        && e.mtime_ns == mtime_ns
    {
        return Ok(e.sha256.clone());
    }
    let sha256 = phr_io::sha256_file(path).map_err(|e| ModelError::Other(e.to_string()))?;
    let entry = VerifiedEntry {
        bytes,
        mtime_ns,
        sha256: sha256.clone(),
    };
    entries.insert(key, entry);
    // a models folder without write access only costs time
    let _ = write_json(&book, &entries);
    Ok(sha256)
}

fn export_lock_sha(models_dir: &Path, file: &str) -> Option<String> {
    let lock: serde_json::Value = read_json(&models_dir.join("onnx/onnx.lock.json"))?;
    let name = file.rsplit('/').next()?;
    lock.as_object()?.values().find_map(|v| {
        let sha = v.get("files")?.get(name)?.get("sha256")?;
        sha.as_str().map(String::from)
    })
}

/// A verified model file.
#[derive(Clone, Debug)]
pub struct Verified {
    pub path: PathBuf,
    pub sha256: String,
}

impl Verified {
    /// Short identifier for cache keys.
    pub fn fingerprint(&self) -> &str {
        &self.sha256[..16]
    }
}

pub fn path(model: Model, models_dir: &Path) -> PathBuf {
    models_dir.join(model.spec().file)
}

/// How to get a model that is missing or damaged.
fn hint(spec: &ModelSpec) -> String {
    match spec.origin {
        Origin::Download { .. } => format!("run `phr models download {}`", spec.name),
        Origin::Export(source) => {
            let name = source.spec().name;
            format!(
                "run `phr models download {name}` and then `mise run models-export -- --only {name}`"
            )
        }
    }
}

/// The model file, if it is the pinned or exported one. A model without a recorded hash (made by
/// hand) is accepted.
pub fn verify(model: Model, models_dir: &Path) -> Result<Verified, ModelError> {
    let spec = model.spec();
    let path = path(model, models_dir);
    if !path.is_file() {
        return Err(ModelError::Missing {
            name: spec.name,
            path: path.display().to_string(),
            hint: hint(&spec),
        });
    }
    let sha256 = cached_sha256(models_dir, &path)?;
    let expected = match spec.origin {
        Origin::Download { sha256, .. } => Some(sha256.to_string()),
        Origin::Export(_) => export_lock_sha(models_dir, spec.file),
    };
    if expected.is_some_and(|e| e != sha256) {
        return Err(ModelError::Mismatch {
            name: spec.name,
            path: path.display().to_string(),
            hint: hint(&spec),
        });
    }
    Ok(Verified { path, sha256 })
}

/// Download `url` to `target`; the file is only put in place if its sha256 matches.
pub fn download_file(
    url: &str,
    target: &Path,
    sha256: &str,
    log: &dyn Fn(String),
) -> Result<(), ModelError> {
    download_within(Duration::from_secs(60), url, target, sha256, log)
}

/// `patience`: the longest wait for the next piece of data.
fn download_within(
    patience: Duration,
    url: &str,
    target: &Path,
    sha256: &str,
    log: &dyn Fn(String),
) -> Result<(), ModelError> {
    let failed = |e: &dyn std::fmt::Display| ModelError::Other(format!("download of {url}: {e}"));
    log(format!("downloading {url}"));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .user_agent(concat!("photo-restorer/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(patience))
        .build()
        .into();
    let resp = agent.get(url).call().map_err(|e| failed(&e))?;
    let mut reader = resp.into_body().into_with_config().limit(8 << 30).reader();
    let mut out = phr_io::AtomicFile::create(target).map_err(|e| failed(&e))?;
    // ureq can only limit the time of the whole download, so a thread reads and we watch it. If
    // the server stays silent, the thread is left behind until the connection ends.
    let (tx, rx) = sync_channel::<std::io::Result<Vec<u8>>>(4);
    std::thread::spawn(move || {
        loop {
            let mut buf = vec![0u8; 1 << 20];
            let piece = reader.read(&mut buf).map(|n| {
                buf.truncate(n);
                buf
            });
            let last = !matches!(&piece, Ok(b) if !b.is_empty());
            if tx.send(piece).is_err() || last {
                break;
            }
        }
    });
    let mut hash = Sha256::new();
    let mut total = 0u64;
    loop {
        let piece = rx
            .recv_timeout(patience)
            .map_err(|_| failed(&"the server stopped sending data"))?
            .map_err(|e| failed(&e))?;
        if piece.is_empty() {
            break;
        }
        hash.update(&piece);
        out.write_all(&piece).map_err(|e| failed(&e))?;
        total += piece.len() as u64;
    }
    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if got != sha256 {
        return Err(failed(&format!(
            "sha256 is {got}, expected {sha256}; file discarded"
        )));
    }
    out.commit().map_err(|e| failed(&e))?;
    log(format!(
        "ok: {} ({:.1} MiB)",
        target.display(),
        total as f64 / 1048576.0
    ));
    Ok(())
}

/// Everything the default settings need. SCUNet and CodeFormer must be asked for by name: they are
/// off by default, and the license of CodeFormer forbids commercial use.
const DEFAULT_DOWNLOADS: [&str; 3] = ["lama", "yunet", "drunet"];

/// File, URL and sha256 behind a name of `phr models download`, and the source it is, if any.
fn pinned(name: &str) -> Option<(Option<Source>, &'static str, &'static str, &'static str)> {
    let source = Source::ALL.into_iter().find(|s| s.spec().name == name);
    if let Some(s) = source {
        let spec = s.spec();
        return Some((source, spec.file, spec.url, spec.sha256));
    }
    Model::ALL.iter().find_map(|m| {
        let spec = m.spec();
        match spec.origin {
            Origin::Download { url, sha256 } if spec.name == name => {
                Some((None, spec.file, url, sha256))
            }
            _ => None,
        }
    })
}

/// `phr models download [names]`: models with a pinned download and the sources of the others.
/// Files that are present and intact are only downloaded again with `force`.
pub fn download(
    names: &[String],
    models_dir: &Path,
    force: bool,
    log: &dyn Fn(String),
) -> Result<(), ModelError> {
    let mut names: Vec<&str> = names.iter().map(String::as_str).collect();
    if names.is_empty() {
        names = DEFAULT_DOWNLOADS.to_vec();
    }
    // all names are checked before the first download starts
    let mut wanted = Vec::new();
    for n in names {
        let file = pinned(n).ok_or_else(|| ModelError::Unknown(n.to_string()))?;
        wanted.push((n, file));
    }
    for (n, (source, file, url, sha256)) in wanted {
        let p = models_dir.join(file);
        // really read, not looked up: this command is also how a damaged file is repaired
        if !force && phr_io::sha256_file(&p).is_ok_and(|s| s == sha256) {
            log(format!("{n}: present and verified"));
        } else {
            download_file(url, &p, sha256, log)?;
        }
        let to_convert = Model::ALL.into_iter().any(|m| {
            matches!(m.spec().origin, Origin::Export(s) if Some(s) == source)
                && !path(m, models_dir).is_file()
        });
        if to_convert {
            log(format!(
                "{n}: convert to ONNX with `mise run models-export -- --only {n}`"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    const HELLO: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    #[test]
    fn the_export_script_uses_the_same_sources() {
        let script = include_str!("../../../mise-tasks/export_onnx.py");
        for s in Source::ALL.map(Source::spec) {
            let line = format!("\"{}\": (\"{}\", \"{}\"),", s.name, s.file, s.sha256);
            assert!(script.contains(&line), "{line}");
        }
    }

    #[test]
    fn exported_models_are_checked_against_the_lock_file() {
        let t = tempfile::tempdir().unwrap();
        let md = t.path();
        let check = || verify(Model::ScunetFp32, md);
        assert!(matches!(check(), Err(ModelError::Missing { .. })));
        phr_io::write_atomic(&path(Model::ScunetFp32, md), b"hello").unwrap();
        assert_eq!(check().unwrap().sha256, HELLO, "no lock file");
        let lock = |sha: &str| {
            let name = "scunet_color_real_psnr_1024_fp32.onnx";
            let v = serde_json::json!({"scunet": {"files": {name: {"sha256": sha}}}});
            write_json(&md.join("onnx/onnx.lock.json"), &v).unwrap();
        };
        lock(HELLO);
        assert_eq!(check().unwrap().fingerprint(), &HELLO[..16]);
        lock("other");
        let e = check().unwrap_err().to_string();
        assert!(e.contains("models-export -- --only scunet`"), "{e}");
    }

    #[test]
    fn a_changed_file_is_hashed_again() {
        let t = tempfile::tempdir().unwrap();
        let p = path(Model::Yunet, t.path());
        phr_io::write_atomic(&p, b"hello").unwrap();
        let before = verify(Model::Yunet, t.path()).unwrap().sha256;
        phr_io::write_atomic(&p, b"hello!").unwrap();
        assert_ne!(verify(Model::Yunet, t.path()).unwrap().sha256, before);
    }

    /// Answers one request with `answer`.
    fn serve(answer: &'static str) -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut b = [0];
                s.read_exact(&mut b).unwrap();
                request.push(b[0]);
            }
            s.write_all(answer.as_bytes()).unwrap();
            // keep the connection open until the client closes it
            if answer.ends_with("...") {
                let _ = s.read(&mut [0]);
            }
        });
        url
    }

    #[test]
    fn only_a_complete_download_replaces_the_file() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("m.onnx");
        std::fs::write(&p, "old").unwrap();
        let get = |answer| download_file(&serve(answer), &p, HELLO, &|_| {});
        for bad in [
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\njello",
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhel",
            "HTTP/1.1 404 Not Found\r\nContent-Length: 5\r\n\r\nhello",
        ] {
            assert!(get(bad).is_err(), "accepted: {bad}");
            assert_eq!(std::fs::read(&p).unwrap(), b"old");
            assert_eq!(std::fs::read_dir(t.path()).unwrap().count(), 1);
        }
        get("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"hello");
    }

    #[test]
    fn a_silent_server_is_an_error() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("m.onnx");
        let url = serve("HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nhel...");
        let e = download_within(Duration::from_millis(500), &url, &p, HELLO, &|_| {});
        assert!(e.unwrap_err().to_string().contains("stopped sending"));
        assert_eq!(std::fs::read_dir(t.path()).unwrap().count(), 0);
    }

    #[test]
    fn an_unknown_name_stops_before_any_download() {
        let t = tempfile::tempdir().unwrap();
        let names = ["lama", "lamma"].map(String::from);
        let r = download(&names, t.path(), false, &|m| panic!("{m}"));
        assert!(r.unwrap_err().to_string().contains("'lamma'"));
        assert!(DEFAULT_DOWNLOADS.iter().all(|n| pinned(n).is_some()));
    }
}
