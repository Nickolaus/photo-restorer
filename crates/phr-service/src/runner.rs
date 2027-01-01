//! Starts `phr run` as a process of its own, which goes on if this one ends.

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

/// `phr` in the folder of this program.
pub fn default_program() -> PathBuf {
    let here = std::env::current_exe().unwrap_or_default();
    here.with_file_name(if cfg!(windows) { "phr.exe" } else { "phr" })
}

/// The process that was started last.
#[derive(Clone, Default)]
pub struct Started(Arc<Mutex<Inner>>);

#[derive(Default)]
struct Inner {
    alive: bool,
    /// what a run that ended with an error said last
    problem: Option<String>,
}

impl Started {
    pub fn is_alive(&self) -> bool {
        self.0.lock().expect("poisoned").alive
    }

    pub fn problem(&self) -> Option<String> {
        self.0.lock().expect("poisoned").problem.clone()
    }

    fn set(&self, alive: bool, problem: Option<String>) {
        *self.0.lock().expect("poisoned") = Inner { alive, problem };
    }

    /// `false` if the process before is still there.
    fn claim(&self) -> bool {
        let mut inner = self.0.lock().expect("poisoned");
        let free = !inner.alive;
        if free {
            *inner = Inner {
                alive: true,
                problem: None,
            };
        }
        free
    }
}

fn log_file(work_dir: &Path) -> std::io::Result<File> {
    std::fs::create_dir_all(work_dir)?;
    let path = work_dir.join("run.log");
    // not emptied: it could be a link to an original
    match std::fs::remove_file(&path) {
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    File::options()
        .create_new(true)
        .read(true)
        .write(true)
        .open(path)
}

#[cfg(windows)]
fn spawn(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    use std::os::windows::process::CommandExt;
    const NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    const NO_WINDOW: u32 = 0x0800_0000;
    let flags = NEW_PROCESS_GROUP | NO_WINDOW;
    // some launchers end all processes of their job with the first one, and may forbid to leave it
    cmd.creation_flags(flags | BREAKAWAY_FROM_JOB)
        .spawn()
        .or_else(|_| cmd.creation_flags(flags).spawn())
}

#[cfg(unix)]
fn spawn(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    use std::os::unix::process::CommandExt;
    cmd.process_group(0).spawn()
}

/// The error message in the output of `phr`, which comes last. It can have many lines.
fn last_error(log: &mut File) -> Option<String> {
    log.seek(SeekFrom::Start(0)).ok()?;
    let mut bytes = Vec::new();
    log.read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let begin = text.strip_prefix("error: ");
    let message = text.rsplit_once("\nerror: ").map(|(_, m)| m).or(begin)?;
    Some(message.trim().to_string())
}

/// Start a run over all pictures of `config`. `started` tells whether it is at work and why it could
/// not begin.
pub fn start(
    program: &Path,
    config: &Path,
    work_dir: &Path,
    started: &Started,
) -> Result<(), String> {
    // it takes a moment until the process has its lock
    if !started.claim() {
        return Err("a run is already at work".into());
    }
    launch(program, config, work_dir, started).inspect_err(|_| started.set(false, None))
}

fn launch(program: &Path, config: &Path, work_dir: &Path, started: &Started) -> Result<(), String> {
    let mut log = log_file(work_dir).map_err(|e| format!("run.log: {e}"))?;
    let out = || log.try_clone().map_err(|e| e.to_string());
    let mut cmd = Command::new(program);
    cmd.arg("-c").arg(config).arg("run");
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(out()?);
    let mut child = spawn(&mut cmd).map_err(|e| format!("{}: {e}", program.display()))?;
    let started = started.clone();
    std::thread::spawn(move || {
        let failed = child.wait().is_ok_and(|s| s.code() != Some(0));
        started.set(false, last_error(&mut log).filter(|_| failed));
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn the_whole_message_is_found() {
        let t = tempfile::tempdir().unwrap();
        let said = |text: &str| {
            let mut log = log_file(t.path()).unwrap();
            log.write_all(text.as_bytes()).unwrap();
            last_error(&mut log)
        };
        let list = "  a.jpg, a.png\n".repeat(1000);
        let long = format!("names:\n{list}");
        assert_eq!(said(&format!("error: {long}")).unwrap(), long.trim());
        assert_eq!(said("== 3 images\nerror: no space\n").unwrap(), "no space");
        // pictures failed, but the run itself did not
        assert_eq!(said("  ERROR   a.jpg: decoder error: cut off\n"), None);
    }

    #[test]
    fn only_one_process_is_started() {
        let (t, started) = (tempfile::tempdir().unwrap(), Started::default());
        assert!(started.claim() && !started.claim());
        started.set(false, Some("no space".into()));
        // one that cannot be started does not count as at work
        let missing = t.path().join("phr");
        assert!(start(&missing, &missing, t.path(), &started).is_err());
        assert!(!started.is_alive() && started.problem().is_none());
    }
}
