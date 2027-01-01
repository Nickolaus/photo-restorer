//! Follows a run through its events file, see `phr_app::control`.

use phr_app::control::{events_file, is_held, lock_file, stop_requested};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The last or current run.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct RunState {
    /// a process is at work
    pub active: bool,
    /// it has not told anything about its pictures yet
    pub starting: bool,
    /// it was asked to stop
    pub stopping: bool,
    pub started: Option<String>,
    /// pictures of this run, and how many have a result or an error
    pub images: u64,
    pub settled: u64,
    pub failed: u64,
    /// path of each picture in progress and its stage
    pub working_on: BTreeMap<String, String>,
    pub ended: bool,
    /// stopped by the user
    pub interrupted: bool,
    /// why the run stopped by itself: a drive is almost full
    pub stopped: Option<String>,
}

impl RunState {
    /// The process ended without saying so: it was killed, or the PC was switched off.
    pub fn broken_off(&self) -> bool {
        self.started.is_some() && !self.active && !self.ended
    }

    /// Take over one event. Returns the id of a picture that is through.
    fn apply(&mut self, e: &Value) -> Option<String> {
        let text = |k: &str| e[k].as_str().map(String::from);
        match e["event"].as_str()? {
            "run" => {
                *self = RunState {
                    started: text("time"),
                    images: e["images"].as_u64().unwrap_or(0),
                    ..RunState::default()
                };
            }
            "stage" if e["state"] == "started" => {
                self.working_on.insert(text("rel")?, text("stage")?);
            }
            "image" => {
                self.working_on.remove(e["rel"].as_str()?);
                self.settled = self.settled.max(e["settled"].as_u64().unwrap_or(0));
                self.failed += (e["result"] == "error") as u64;
                return text("id");
            }
            "end" => {
                self.ended = true;
                self.working_on.clear();
                self.interrupted = e["interrupted"] == true;
                self.stopped = text("stopped");
            }
            _ => {}
        }
        None
    }
}

/// Reads on where it stopped the last time.
pub struct Follower {
    work_dir: PathBuf,
    /// first line of the file: another one is another run
    head: Vec<u8>,
    offset: u64,
    pub state: RunState,
}

impl Follower {
    pub fn new(work_dir: &Path) -> Self {
        Self {
            work_dir: work_dir.to_path_buf(),
            head: Vec::new(),
            offset: 0,
            state: RunState::default(),
        }
    }

    /// Read what is new. Returns the ids of the pictures that got through.
    pub fn poll(&mut self) -> Vec<String> {
        // until the event `run` is read, the others are those of the run before
        self.state.starting |= !self.state.active;
        let first = self.head.is_empty();
        // before the file: a run that ends in between has then written everything
        let mut active = is_held(&lock_file(&self.work_dir));
        let done = self.read().unwrap_or_default();
        // or it has begun in between, and its first events are already read
        active = active || is_held(&lock_file(&self.work_dir));
        self.state.active = active;
        self.state.stopping = active && stop_requested(&self.work_dir);
        if !active {
            self.state.working_on.clear();
            self.state.starting = false;
        } else if first && self.state.ended {
            // opened while a new run has the lock, but not its own events yet
            self.state.starting = true;
        }
        done
    }

    fn read(&mut self) -> std::io::Result<Vec<String>> {
        let mut file = std::fs::File::open(events_file(&self.work_dir))?;
        let mut head = vec![0; self.head.len()];
        if self.head.is_empty() || file.read_exact(&mut head).is_err() || head != self.head {
            self.head.clear();
            self.offset = 0;
            self.state = RunState {
                starting: true,
                ..RunState::default()
            };
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut new = Vec::new();
        file.read_to_end(&mut new)?;
        // the last line can still be incomplete
        let end = new.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        new.truncate(end);
        if self.offset == 0 {
            self.head = new
                .split_inclusive(|b| *b == b'\n')
                .next()
                .unwrap_or_default()
                .to_vec();
        }
        self.offset += end as u64;
        let events = new
            .split(|b| *b == b'\n')
            .filter_map(|l| serde_json::from_slice(l).ok());
        Ok(events.filter_map(|e: Value| self.state.apply(&e)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn append(dir: &Path, text: &str) {
        let mut f = std::fs::File::options();
        let mut f = f.create(true).append(true).open(events_file(dir)).unwrap();
        f.write_all(text.as_bytes()).unwrap();
    }

    const RUN: &str = r#"{"event":"run","images":3,"time":"T1"}"#;

    #[test]
    fn reads_on_and_notices_a_new_run() {
        let t = tempfile::tempdir().unwrap();
        let mut f = Follower::new(t.path());
        assert!(f.poll().is_empty() && f.state == RunState::default());

        append(
            t.path(),
            &format!("{RUN}\n{{\"event\":\"stage\",\"state\":\"started\","),
        );
        f.poll();
        assert_eq!((f.state.images, f.state.broken_off()), (3, true));
        append(t.path(), "\"stage\":\"gpu\",\"rel\":\"a.jpg\"}\n");
        let lock = phr_app::control::lock_cache(t.path()).unwrap();
        f.poll();
        assert_eq!(f.state.working_on["a.jpg"], "gpu");
        assert!(f.state.active && !f.state.broken_off());
        append(
            t.path(),
            "{\"event\":\"image\",\"id\":\"a-1\",\"rel\":\"a.jpg\",\"result\":\"error\",\"settled\":1}\n",
        );
        assert_eq!(f.poll(), ["a-1"]);
        assert!(f.state.working_on.is_empty());
        assert_eq!((f.state.settled, f.state.failed), (1, 1));
        append(t.path(), "{\"event\":\"end\",\"interrupted\":true}\n");
        // not only dropped: on Linux a process that another test starts has a copy for a moment
        lock.unlock().unwrap();
        f.poll();
        assert!(f.state.ended && f.state.interrupted && !f.state.active);

        // another run, whose file is even longer
        let lock = phr_app::control::lock_cache(t.path()).unwrap();
        f.poll();
        assert!(f.state.active && f.state.starting);
        let mut opened_now = Follower::new(t.path());
        opened_now.poll();
        assert!(opened_now.state.active && opened_now.state.starting);
        std::fs::remove_file(events_file(t.path())).unwrap();
        f.poll();
        assert!(f.state.starting);
        append(t.path(), &RUN.replace("T1", "T2"));
        append(t.path(), &format!("\n{}", "{\"event\":\"x\"}\n".repeat(50)));
        f.poll();
        assert_eq!(f.state.started.as_deref(), Some("T2"));
        assert!(!f.state.ended && f.state.settled == 0 && !f.state.starting);
        f.poll();
        assert!(f.state.active && !f.state.starting);
        lock.unlock().unwrap();
    }
}
