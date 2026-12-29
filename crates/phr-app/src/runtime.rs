//! `phr runtime download`: the GPU runtime (ONNX Runtime with the CUDA, cuDNN and TensorRT
//! libraries), taken from the official Python wheels on PyPI and NVIDIA's package index. A wheel is
//! a zip file; only its shared libraries are kept, Python itself is not needed.
//!
//! The new folder is prepared next to the old one, which it replaces as a whole: libraries of two
//! versions never mix, and an interrupted download leaves the old ones as they are.
//!
//! To upgrade: change the versions, URLs and sha256 values below together. `ort` in `Cargo.toml` is
//! tied to the ONNX Runtime version, and the CUDA packages must be the ones that version needs.

use crate::models::download_file;
use crate::util::{lock, read_json, write_json};
use phr_core::config::real_path;
use phr_infer::runtime::runtime_library_name;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

struct Wheel {
    /// `name-version`, as recorded in `runtime.json`
    package: &'static str,
    url: &'static str,
    sha256: &'static str,
}

const INFO: &str = "runtime.json";

#[cfg(windows)]
const WHEELS: [Wheel; 9] = [
    Wheel {
        package: "onnxruntime_gpu-1.28.0",
        url: "https://files.pythonhosted.org/packages/e5/9e/92554acd080db68f549fd0e653fcf51a9dea7cb31e70c497714a9f2310fc/onnxruntime_gpu-1.28.0-cp312-cp312-win_amd64.whl",
        sha256: "3befb47dabd2843bb606a50abd6f14b1eb1324eb235d5e5f3b01dd8b8034af1f",
    },
    Wheel {
        package: "nvidia_cublas-13.11.0.59",
        url: "https://files.pythonhosted.org/packages/a9/c8/1cffcc871945b15f841dc38b0667cc9c47581e355765f6a334e5718bdf5f/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl",
        sha256: "d588500dea1bbb55139862456cfb9d869c984ffd408a28f04351a47f19eec3b0",
    },
    Wheel {
        package: "nvidia_cuda_nvrtc-13.5.79",
        url: "https://files.pythonhosted.org/packages/9c/ee/fe8d7ad2c5b1622f468679ac61f2d45e046c93e9c53db5a22e8049ce1a02/nvidia_cuda_nvrtc-13.5.79-py3-none-win_amd64.whl",
        sha256: "2c0103d6359b7e4cc772545e61cc0e0c7eb2cc5c20065bd6439293f20eea969f",
    },
    Wheel {
        package: "nvidia_cuda_runtime-13.5.76",
        url: "https://files.pythonhosted.org/packages/37/8c/a1a67a5279c74ee8c81645b7525f20fe9a7470015d5af6c6a0146a9b6977/nvidia_cuda_runtime-13.5.76-py3-none-win_amd64.whl",
        sha256: "424d690b162ede9cfca058fb9f48a195d34cd67a424040a75fceb467b5caf9c8",
    },
    Wheel {
        package: "nvidia_cudnn_cu13-9.29.0.40",
        url: "https://files.pythonhosted.org/packages/72/1f/be49a32a69014d8fb1d11542928deb9bb23c187c8164a3b4d091d33986a4/nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl",
        sha256: "62d58751d449331dd064c94935a8c89b39c8812b27c10b793e1c457f7a87b0c5",
    },
    Wheel {
        package: "nvidia_cufft-12.5.0.65",
        url: "https://files.pythonhosted.org/packages/29/cc/bcf51cdb1086e551c63af58ec0cd2d2bdf97c1e7319f7f751ef7cd028375/nvidia_cufft-12.5.0.65-py3-none-win_amd64.whl",
        sha256: "4c14de5c90208d5d50c1e2edaa2be6777d9bc7938974a55add94606c0ce20ef7",
    },
    Wheel {
        package: "nvidia_curand-10.4.5.76",
        url: "https://files.pythonhosted.org/packages/49/96/71bef818c70455998976d4d45e1d270e1d231e65fa849c681564600ec2fd/nvidia_curand-10.4.5.76-py3-none-win_amd64.whl",
        sha256: "8f74e097b9e3670f5caebf6fe244e89966bbbfb8c1b622da87f0be1b5e9adf1a",
    },
    Wheel {
        package: "nvidia_nvjitlink-13.5.79",
        url: "https://files.pythonhosted.org/packages/8c/e0/386cbba6ed9cf24475c44c4e85275c5e3c07fdc7a398c5dc6468cacadb39/nvidia_nvjitlink-13.5.79-py3-none-win_amd64.whl",
        sha256: "999db16f69b485ca0ce1c81fbdd28a308137662d8f6585790ab75b49510c83b8",
    },
    Wheel {
        package: "tensorrt_cu13_libs-10.16.1.11",
        url: "https://pypi.nvidia.com/tensorrt-cu13-libs/tensorrt_cu13_libs-10.16.1.11-py3-none-win_amd64.whl",
        sha256: "96262c3e8c64a45abd29aa3482d99480fac6845bd420b6de125699bb1ae365ff",
    },
];

// x86-64, glibc 2.28 or newer
#[cfg(not(windows))]
const WHEELS: [Wheel; 9] = [
    Wheel {
        package: "onnxruntime_gpu-1.28.0",
        url: "https://files.pythonhosted.org/packages/f2/18/e4e906d564af3dd84c2816118ce8e0c087d351ef69a819727b940fb01b6b/onnxruntime_gpu-1.28.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        sha256: "3b3a63cecd239d72432cd44569d047de8f4d69e471cd5f60f7ac7fc8769be5ec",
    },
    Wheel {
        package: "nvidia_cublas-13.11.0.59",
        url: "https://files.pythonhosted.org/packages/04/00/2e4c5fea10635a4c722f5d6e6b854ab6846ece521c0f78c6fe873a84e937/nvidia_cublas-13.11.0.59-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
        sha256: "f174229685d908a1c98313d1ac6c9acb7e5072d6c8c3830c237deb8ea3789ad8",
    },
    Wheel {
        package: "nvidia_cuda_nvrtc-13.5.79",
        url: "https://files.pythonhosted.org/packages/8e/1d/dcba3aded6bd4a14f9dea04e701681969a2fdfe59e8e5eeb3c5559dcc294/nvidia_cuda_nvrtc-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        sha256: "6aa9dc4ff34175ec50027965859672e10adeab03aecf8b1cf67ca37b2764b313",
    },
    Wheel {
        package: "nvidia_cuda_runtime-13.5.76",
        url: "https://files.pythonhosted.org/packages/88/50/3e587a53bc63b696945a9d40b61c30d4bf96d811883fd84f0b745a3981ce/nvidia_cuda_runtime-13.5.76-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        sha256: "9b23c3a1cfd00e47ab730c5f74c5ae75521feb803bf4e65b7870e8b6bbff5f13",
    },
    Wheel {
        package: "nvidia_cudnn_cu13-9.29.0.40",
        url: "https://files.pythonhosted.org/packages/b7/93/026d80a7faa58a6df3e2fbefb68f8951362d62d91ef9a7f2cea3d586612f/nvidia_cudnn_cu13-9.29.0.40-py3-none-manylinux_2_27_x86_64.whl",
        sha256: "281e8733cf5fa4b43c062d39b4286a053567ac21f786de87a7c1794bd5e92c82",
    },
    Wheel {
        package: "nvidia_cufft-12.5.0.65",
        url: "https://files.pythonhosted.org/packages/ed/fc/8a5998eb1f67f170f761589ae9b353edc0ae4ebb7ff5270d8a25db4c23f5/nvidia_cufft-12.5.0.65-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
        sha256: "f56d38bf5c3bd3cb31328384f4070700fd145cce6e62efc3e39f587855cae4bc",
    },
    Wheel {
        package: "nvidia_curand-10.4.5.76",
        url: "https://files.pythonhosted.org/packages/ba/87/2019ee052c035e2e7d41bfd2c9eee424972b547113d6f2583d5ffb52dd95/nvidia_curand-10.4.5.76-py3-none-manylinux_2_27_x86_64.whl",
        sha256: "7a1dc0a6779b2a2f16822b420f36b2c6b1e67efb9f498af913cd21a8acfda16b",
    },
    Wheel {
        package: "nvidia_nvjitlink-13.5.79",
        url: "https://files.pythonhosted.org/packages/b6/09/fe593f429d7ebd80c48f62c2f15b8d73020dff8323e7894aa6daec09653a/nvidia_nvjitlink-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl",
        sha256: "a5921ccc7a3b110952e60bfac6b4886d296f526d51c07beeef7e51113651dcf0",
    },
    Wheel {
        package: "tensorrt_cu13_libs-10.16.1.11",
        url: "https://pypi.nvidia.com/tensorrt-cu13-libs/tensorrt_cu13_libs-10.16.1.11-py3-none-manylinux_2_28_x86_64.whl",
        sha256: "91142c8ab3c58bed213cf1a563a6eb4e4f0ac529d05b5f909073acece0e3b712",
    },
];

/// `runtime.json`: what is installed.
#[derive(Debug, Serialize, Deserialize)]
struct Installed {
    packages: Vec<String>,
    /// file name and size
    files: BTreeMap<String, u64>,
}

fn at(p: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", p.display())
}

fn is_library(name: &str) -> bool {
    let name = name.to_lowercase();
    name.ends_with(".dll") || name.ends_with(".so") || name.contains(".so.")
}

/// File name of a wheel entry that belongs in the runtime folder.
fn library_name(entry: &str) -> Option<&str> {
    let wanted = ["onnxruntime/capi/", "nvidia/", "tensorrt_libs/"];
    if !wanted.iter().any(|d| entry.starts_with(d)) {
        return None;
    }
    let name = entry.rsplit(['/', '\\']).next()?;
    // TensorRT for Linux can also build engines for Windows, with another 2 GB of libraries
    let unused = name.contains("pybind") || name.contains("_resource_win_");
    if !is_library(name) || unused {
        return None;
    }
    // named after its version there
    let main = name.starts_with("libonnxruntime.so.");
    Some(if main { "libonnxruntime.so" } else { name })
}

fn extract(wheel: &Path, to: &Path, files: &mut BTreeMap<String, u64>) -> Result<(), String> {
    let file = std::fs::File::open(wheel).map_err(|e| at(wheel, e))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| at(wheel, e))?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| at(wheel, e))?;
        let name = entry.name().map_err(|e| at(wheel, e))?;
        let Some(name) = library_name(&name).map(String::from) else {
            continue;
        };
        let target = to.join(&name);
        // fails if two packages have a library of the same name
        let bytes = std::fs::File::create_new(&target)
            .and_then(|mut out| {
                let n = std::io::copy(&mut entry, &mut out)?;
                out.sync_all()?;
                Ok(n)
            })
            .map_err(|e| at(&target, e))?;
        files.insert(name, bytes);
    }
    Ok(())
}

fn complete(dir: &Path, wheels: &[&Wheel]) -> bool {
    let Some(have) = read_json::<Installed>(&dir.join(INFO)) else {
        return false;
    };
    let size = |f: &String| std::fs::metadata(dir.join(f)).map(|m| m.len()).ok();
    // the packages for Windows and Linux have the same names
    have.files.contains_key(runtime_library_name())
        && wheels
            .iter()
            .all(|w| have.packages.iter().any(|p| p == w.package))
        && have.files.iter().all(|(f, bytes)| size(f) == Some(*bytes))
}

/// Error if there is anything in `dir` that `runtime.json` does not list: replacing the folder
/// would delete it.
fn only_ours(dir: &Path) -> Result<(), String> {
    let entries = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        rd => rd.map_err(|e| at(dir, e))?,
    };
    let ours = read_json::<Installed>(&dir.join(INFO)).map(|i| i.files);
    for e in entries {
        let e = e.map_err(|e| at(dir, e))?;
        let name = e.file_name();
        let listed = |f: &BTreeMap<String, u64>| {
            name == INFO || name.to_str().is_some_and(|n| f.contains_key(n))
        };
        if !ours.as_ref().is_some_and(listed) || !e.file_type().is_ok_and(|t| t.is_file()) {
            return Err(format!(
                "{} holds files that are not from `phr runtime download`, such as {}: choose \
                 another folder or move them away",
                dir.display(),
                name.display()
            ));
        }
    }
    Ok(())
}

/// Delete a folder and the files in it that are `ours`. Error if there is anything else.
fn clear(dir: &Path, ours: fn(&str) -> bool) -> Result<(), String> {
    let entries = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        rd => rd.map_err(|e| at(dir, e))?,
    };
    for e in entries.flatten() {
        if e.file_name().to_str().is_some_and(ours) && e.file_type().is_ok_and(|t| t.is_file()) {
            std::fs::remove_file(e.path()).map_err(|x| at(&e.path(), x))?;
        }
    }
    std::fs::remove_dir(dir).map_err(|e| at(dir, e))
}

/// Delete an installed runtime. `runtime.json` goes last: without it nobody knows whose files these
/// are, should this be interrupted.
fn uninstall(dir: &Path) -> Result<(), String> {
    only_ours(dir)?;
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.file_name() != INFO {
            std::fs::remove_file(e.path()).map_err(|x| at(&e.path(), x))?;
        }
    }
    clear(dir, |f| f == INFO)
}

/// Fill `dir` with the runtime libraries, with or without TensorRT. Does nothing if they are there,
/// unless `force` is set. Packages that are complete survive an interrupted run.
pub fn download(
    dir: &Path,
    tensorrt: bool,
    force: bool,
    log: &dyn Fn(String),
) -> Result<(), String> {
    if !cfg!(all(
        target_arch = "x86_64",
        any(windows, target_os = "linux")
    )) {
        return Err("the GPU runtime is only available for x86-64 Windows and Linux".into());
    }
    let wheels: Vec<&Wheel> = WHEELS
        .iter()
        .filter(|w| tensorrt || !w.package.starts_with("tensorrt"))
        .collect();
    install(dir, &wheels, force, log)
}

fn install(dir: &Path, wheels: &[&Wheel], force: bool, log: &dyn Fn(String)) -> Result<(), String> {
    // the folder itself, even if an interrupted run has moved it away: a link to it stays, and the
    // path must not lead through it (`runtime/../runtime`)
    let dir = &if cfg!(windows) && !dir.is_symlink() {
        std::path::absolute(dir).map_err(|e| at(dir, e))? // without `..` there
    } else {
        real_path(dir)
    };
    if dir.is_symlink() {
        return Err(format!("{} is a link that leads nowhere", dir.display()));
    }
    let (Some(parent), Some(name)) = (dir.parent(), dir.file_name()) else {
        return Err(format!("{} cannot be the runtime folder", dir.display()));
    };
    let beside = |end: &str| {
        let mut n = std::ffi::OsString::from(".");
        n.push(name); // not as text: names that are not valid Unicode could become the same
        n.push(end);
        parent.join(n)
    };
    let staging = beside(".download");
    let (new, old) = (staging.join("new"), staging.join("old"));
    for d in [&staging, &new, &old] {
        if d.is_symlink() {
            // what is deleted there would be missing elsewhere
            return Err(format!("{} is a link: remove it", d.display()));
        }
    }
    let done = || !force && complete(dir, wheels) && !staging.exists();
    if done() {
        log(format!("[runtime] {}: complete", dir.display()));
        return Ok(());
    }
    only_ours(dir)?;
    std::fs::create_dir_all(parent).map_err(|e| at(parent, e))?;
    // not in `staging`, which is deleted while the lock is held
    let _lock = lock(&beside(".lock"), "another download is running")?;
    std::fs::create_dir_all(&staging).map_err(|e| at(&staging, e))?;
    if old.exists() {
        only_ours(&old)?;
        // the last run ended between the two moves below, if there is nothing in `dir`
        let _ = std::fs::remove_dir(dir); // only works for an empty folder
        if !dir.exists() {
            std::fs::rename(&old, dir).map_err(|e| at(&old, e))?;
        }
    }
    if force || !complete(dir, wheels) {
        uninstall(&old)?;
        clear(&new, |f| f == INFO || is_library(f))?;
        std::fs::create_dir(&new).map_err(|e| at(&new, e))?;
        prepare(&staging, &new, wheels, force, log)?;
        if dir.exists() {
            only_ours(dir)?; // the download took a while
            std::fs::rename(dir, &old)
                .map_err(|e| at(dir, format!("{e} (is phr still running?)")))?;
        }
        if let Err(e) = std::fs::rename(&new, dir) {
            let _ = std::fs::rename(&old, dir);
            return Err(at(dir, e));
        }
    }
    // the old libraries, the packages and what is left of interrupted downloads
    let cleared = uninstall(&old)
        .and_then(|()| clear(&new, |f| f == INFO || is_library(f)))
        .and_then(|()| {
            let ours = |f: &str| f == INFO || f.ends_with(".whl") || f.ends_with(".tmp");
            clear(&staging, ours)
        });
    if let Err(e) = cleared {
        log(format!("[runtime] cannot be deleted: {e}"));
    }
    log(format!("[runtime] ok: {}", dir.display()));
    Ok(())
}

/// Download and unpack everything into `new`.
fn prepare(
    staging: &Path,
    new: &Path,
    wheels: &[&Wheel],
    force: bool,
    log: &dyn Fn(String),
) -> Result<(), String> {
    log("[runtime] the libraries come from Microsoft (MIT license) and NVIDIA, whose license terms \
         apply: https://docs.nvidia.com/cuda/eula/"
        .into());
    let mut files = BTreeMap::new();
    for (i, w) in wheels.iter().enumerate() {
        log(format!(
            "[runtime] {}/{}: {}",
            i + 1,
            wheels.len(),
            w.package
        ));
        let whl = staging.join(format!("{}.whl", w.package));
        if force || phr_io::sha256_file(&whl).ok().as_deref() != Some(w.sha256) {
            download_file(w.url, &whl, w.sha256, &|s| log(format!("[runtime] {s}")))
                .map_err(|e| e.to_string())?;
        }
        extract(&whl, new, &mut files)?;
    }
    log(format!(
        "[runtime] {} libraries, {:.2} GB",
        files.len(),
        files.values().sum::<u64>() as f64 / 1e9
    ));
    let packages = wheels.iter().map(|w| w.package.to_string()).collect();
    // written next to `new`, where its temporary file would be in the way of the next run
    let info = staging.join(INFO);
    write_json(&info, &Installed { packages, files }).map_err(|e| e.to_string())?;
    std::fs::rename(&info, new.join(INFO)).map_err(|e| at(&info, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    const LIB: &str = if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    };

    /// `<t>/runtime` and a package with one library, already downloaded: the URL leads nowhere.
    fn package(t: &Path, version: &str) -> (PathBuf, Wheel) {
        let staging = t.join(".runtime.download");
        std::fs::create_dir_all(&staging).unwrap();
        let package = format!("lib-{version}");
        let path = staging.join(format!("{package}.whl"));
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        let opt = zip::write::SimpleFileOptions::default();
        for f in [&format!("onnxruntime/capi/{LIB}"), "nvidia/cu13/readme.txt"] {
            zip.start_file(f, opt).unwrap();
            zip.write_all(version.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        let wheel = Wheel {
            package: package.leak(),
            url: "http://127.0.0.1:1/",
            sha256: phr_io::sha256_file(&path).unwrap().leak(),
        };
        (t.join("runtime"), wheel)
    }

    fn get(dir: &Path, w: &Wheel) -> Result<(), String> {
        install(dir, &[w], false, &|_| {})
    }

    fn version(dir: &Path) -> String {
        std::fs::read_to_string(dir.join(LIB)).unwrap()
    }

    #[test]
    fn keeps_only_the_runtime_libraries() {
        let ext = if cfg!(windows) { "dll" } else { "so" };
        let lib = |p: &str| library_name(&format!("{p}.{ext}")).map(String::from);
        let name = |n: &str| Some(format!("{n}.{ext}"));
        assert_eq!(lib("onnxruntime/capi/onnxruntime"), name("onnxruntime"));
        assert_eq!(lib("nvidia/cu13/bin/x86_64/cublas"), name("cublas"));
        assert_eq!(lib("onnxruntime/capi/onnxruntime_pybind11_state"), None);
        assert_eq!(lib("numpy/core/umath"), None);
        assert_eq!(library_name("nvidia/cu13/include/cudnn.h"), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_names() {
        let main = library_name("onnxruntime/capi/libonnxruntime.so.1.28.0");
        assert_eq!(main, Some(phr_infer::runtime::runtime_library_name()));
        let trt = |f: &str| library_name(&format!("tensorrt_libs/{f}")).is_some();
        assert!(trt("libnvinfer_builder_resource_sm90.so.10.16.1"));
        assert!(!trt("libnvinfer_builder_resource_win_sm90.so.10.16.1"));
    }

    #[test]
    fn an_update_replaces_the_whole_folder() {
        let t = tempfile::tempdir().unwrap();
        for v in ["1", "2"] {
            let (dir, w) = package(t.path(), v);
            get(&dir, &w).unwrap();
            assert_eq!(version(&dir), v);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
            assert!(!t.path().join(".runtime.download").exists());
            get(&dir, &w).unwrap(); // complete: needs no package
            std::fs::write(dir.join(LIB), b"cut off").unwrap();
            assert!(!complete(&dir, &[&w]));
        }
    }

    #[test]
    fn a_failed_update_keeps_the_old_libraries() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        get(&dir, &w).unwrap();
        let (_, mut w) = package(t.path(), "2");
        w.sha256 = "other";
        assert!(get(&dir, &w).is_err());
        assert_eq!(version(&dir), "1");
    }

    #[test]
    fn files_of_others_are_never_deleted() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("photo.jpg"), b"x").unwrap();
        assert!(get(&dir, &w).unwrap_err().contains("photo.jpg"));
        std::fs::remove_file(dir.join("photo.jpg")).unwrap();
        get(&dir, &w).unwrap();
        std::fs::write(dir.join("photo.jpg"), b"x").unwrap();
        let (_, w) = package(t.path(), "2");
        assert!(get(&dir, &w).unwrap_err().contains("photo.jpg"));
        assert_eq!(version(&dir), "1");
    }

    #[test]
    fn a_run_that_ended_while_replacing_is_repaired() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        get(&dir, &w).unwrap();
        let staging = t.path().join(".runtime.download");
        std::fs::create_dir(&staging).unwrap();
        std::fs::rename(&dir, staging.join("old")).unwrap();
        get(&dir, &w).unwrap();
        assert_eq!(version(&dir), "1");
        assert!(!staging.exists());
    }

    #[test]
    fn an_empty_new_folder_does_not_cost_the_old_libraries() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        get(&dir, &w).unwrap();
        let (_, mut w) = package(t.path(), "2");
        std::fs::rename(&dir, t.path().join(".runtime.download/old")).unwrap();
        std::fs::create_dir(&dir).unwrap();
        w.sha256 = "other";
        assert!(get(&dir, &w).is_err());
        assert_eq!(version(&dir), "1");
    }

    #[test]
    fn an_unknown_runtime_json_is_not_ours() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join(INFO), b"{}").unwrap();
        assert!(get(&dir, &w).is_err());
        assert!(dir.join(INFO).exists());
        std::fs::remove_file(dir.join(INFO)).unwrap();
        std::fs::create_dir(dir.join(INFO)).unwrap();
        assert!(get(&dir, &w).is_err());
        assert!(dir.join(INFO).exists());
    }

    #[test]
    fn files_of_others_next_to_the_packages_are_kept() {
        for place in ["", "new", "old"] {
            let t = tempfile::tempdir().unwrap();
            let (dir, w) = package(t.path(), "1");
            let photo = t.path().join(".runtime.download").join(place).join("a.jpg");
            phr_io::write_atomic(&photo, b"x").unwrap();
            let _ = get(&dir, &w);
            assert!(photo.exists(), "{place}");
        }
    }

    #[test]
    fn libraries_of_another_system_do_not_count() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        let files = BTreeMap::from([("other.lib".to_string(), 1)]);
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("other.lib"), b"x").unwrap();
        let packages = vec![w.package.to_string()];
        write_json(&dir.join(INFO), &Installed { packages, files }).unwrap();
        assert!(!complete(&dir, &[&w]));
    }

    #[test]
    fn force_does_not_use_what_is_already_there() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        let e = install(&dir, &[&w], true, &|_| {});
        assert!(e.is_err(), "nothing to download from");
    }

    /// What another system left behind: a library with an unusual name and its `runtime.json`.
    fn foreign(dir: &Path) {
        let name = if cfg!(windows) { "libx.so.1" } else { "x.dll" };
        let files = BTreeMap::from([(name.to_string(), 1)]);
        phr_io::write_atomic(&dir.join(name), b"x").unwrap();
        let packages = vec![];
        write_json(&dir.join(INFO), &Installed { packages, files }).unwrap();
    }

    #[test]
    fn leftovers_never_block_a_download() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        let staging = t.path().join(".runtime.download");
        foreign(&dir);
        foreign(&staging.join("new"));
        std::fs::write(staging.join(INFO), b"{").unwrap(); // not yet moved to `new`
        get(&dir, &w).unwrap();
        assert_eq!(version(&dir), "1");
        assert!(!staging.exists());
        // the last run ended while it deleted `old`
        foreign(&staging.join("old"));
        for f in ["x.dll", "libx.so.1"] {
            let _ = std::fs::remove_file(staging.join("old").join(f));
        }
        get(&dir, &w).unwrap();
        assert!(!staging.exists());
    }

    #[test]
    fn a_damaged_list_deletes_nothing_elsewhere() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        std::fs::write(t.path().join("a.jpg"), b"x").unwrap();
        let files = BTreeMap::from([("../a.jpg".to_string(), 1)]);
        let packages = vec![];
        std::fs::create_dir(&dir).unwrap();
        write_json(&dir.join(INFO), &Installed { packages, files }).unwrap();
        get(&dir, &w).unwrap();
        assert_eq!(version(&dir), "1");
        assert!(t.path().join("a.jpg").exists());
    }

    #[cfg(windows)]
    #[test]
    fn the_list_of_files_is_deleted_last() {
        use std::os::windows::fs::OpenOptionsExt;
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        get(&dir, &w).unwrap();
        let old = t.path().join(".runtime.download").join("old");
        foreign(&old);
        // after `runtime.json` in the order of the folder
        std::fs::write(old.join("z.dll"), b"x").unwrap();
        let files = BTreeMap::from([("z.dll".into(), 1), ("libx.so.1".into(), 1)]);
        let packages = vec![];
        write_json(&old.join(INFO), &Installed { packages, files }).unwrap();
        let mut options = std::fs::OpenOptions::new();
        let used = options.read(true).share_mode(1).open(old.join("z.dll"));
        get(&dir, &w).unwrap();
        assert!(old.join(INFO).exists());
        drop(used);
        get(&dir, &w).unwrap();
        assert!(!old.exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn folders_with_odd_names_do_not_share_anything() {
        use std::os::unix::ffi::OsStrExt;
        let t = tempfile::tempdir().unwrap();
        let (_, mut w) = package(t.path(), "1");
        w.sha256 = "other";
        for name in [b"r\xfe", b"r\xff"] {
            let dir = t.path().join(std::ffi::OsStr::from_bytes(name));
            assert!(get(&dir, &w).is_err());
        }
        // the package, and a lock and a folder for each
        assert_eq!(std::fs::read_dir(t.path()).unwrap().count(), 5);
    }

    #[test]
    fn a_run_through_a_link_is_repaired_too() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        get(&dir, &w).unwrap();
        let link = t.path().join("link");
        crate::util::tests::link_dir(&dir, &link);
        let staging = t.path().join(".runtime.download");
        std::fs::create_dir(&staging).unwrap();
        std::fs::rename(&dir, staging.join("old")).unwrap();
        get(&link, &w).unwrap(); // the link leads nowhere until then
        assert_eq!(version(&link), "1");
        assert!(link.is_symlink() && !staging.exists());
    }

    #[test]
    fn a_link_among_the_packages_is_not_followed() {
        for (place, damaged) in [("old", false), ("old", true), ("new", true)] {
            let t = tempfile::tempdir().unwrap();
            let (dir, w) = package(t.path(), "1");
            get(&dir, &w).unwrap();
            let other = t.path().join("other");
            foreign(&other);
            let (_, w) = package(t.path(), if damaged { "2" } else { "1" });
            let link = t.path().join(".runtime.download").join(place);
            crate::util::tests::link_dir(&other, &link);
            assert!(get(&dir, &w).is_err(), "{place}");
            assert_eq!(std::fs::read_dir(&other).unwrap().count(), 2, "{place}");
            assert_eq!(version(&dir), "1");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_through_a_link_and_back_is_repaired_too() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(&t.path().join("physical"), "1");
        crate::util::tests::link_dir(&dir, &t.path().join("alias"));
        let way = t.path().join("alias/../runtime");
        std::fs::create_dir(&dir).unwrap();
        get(&way, &w).unwrap();
        let staging = t.path().join("physical/.runtime.download");
        std::fs::create_dir(&staging).unwrap();
        std::fs::rename(&dir, staging.join("old")).unwrap();
        get(&way, &w).unwrap();
        assert_eq!(version(&dir), "1");
    }

    #[test]
    fn a_way_through_the_folder_itself_works() {
        let t = tempfile::tempdir().unwrap();
        for v in ["1", "2"] {
            let (dir, w) = package(t.path(), v);
            get(&dir.join("..").join("runtime"), &w).unwrap();
            assert_eq!(version(&dir), v);
        }
    }

    #[test]
    fn a_linked_folder_stays_a_link() {
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        std::fs::create_dir(&dir).unwrap();
        let link = t.path().join("link");
        crate::util::tests::link_dir(&dir, &link);
        get(&link, &w).unwrap();
        assert!(link.is_symlink());
        assert_eq!(version(&dir), "1");
    }

    #[cfg(windows)]
    #[test]
    fn libraries_in_use_are_not_replaced() {
        use std::os::windows::fs::OpenOptionsExt;
        let t = tempfile::tempdir().unwrap();
        let (dir, w) = package(t.path(), "1");
        get(&dir, &w).unwrap();
        let (_, w) = package(t.path(), "2");
        let mut like_loaded = std::fs::OpenOptions::new();
        let used = like_loaded.read(true).share_mode(1).open(dir.join(LIB));
        assert!(get(&dir, &w).unwrap_err().contains("still running"));
        assert_eq!(version(&dir), "1");
        drop(used);
        get(&dir, &w).unwrap();
        assert_eq!(version(&dir), "2");
    }

    #[test]
    fn every_package_is_pinned() {
        for w in &WHEELS {
            assert!(
                w.url.starts_with("https://") && w.url.contains(w.package),
                "{}",
                w.url
            );
            assert_eq!(w.sha256.len(), 64);
        }
    }
}
