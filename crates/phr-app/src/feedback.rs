//! What people and agents decided about single pictures: one file per picture in `feedback_dir`, with
//! the whole history. It is the only thing beside the originals that cannot be made again, so it
//! never lies in the cache, and a file that cannot be read is an error instead of no feedback.
//!
//! An approval belongs to one exact result, named by the key of the last stage. See
//! `docs/adr/0002-approval-belongs-to-one-result.md`.

use crate::items::Item;
use crate::util::{lock, now};
use phr_core::config::Config;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Duration;

const VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    Approved,
    /// declined: it needs a change
    Rework,
    /// export the original without restoring it
    OriginalKept,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "change", rename_all = "kebab-case")]
pub enum Change {
    Verdict {
        verdict: Verdict,
        /// key of the result that was looked at; none if there was no result
        result: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<String>,
    },
    /// the verdict before is taken back
    Reopened,
    /// Settings for this picture, a part of `[steps]` as in the config. They replace the adjustment
    /// before; an empty table removes it.
    Adjustment { steps: toml::Table, why: String },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Entry {
    pub time: String,
    /// `user` or the name of an agent
    pub by: String,
    #[serde(flatten)]
    pub change: Change,
}

/// The feedback about one picture.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Feedback {
    version: u32,
    pub id: String,
    pub rel: String,
    /// oldest first
    pub history: Vec<Entry>,
}

impl Feedback {
    /// The verdict that counts, with the result it is about and the note.
    pub fn verdict(&self) -> Option<(Verdict, Option<&str>, Option<&str>)> {
        let last = self.history.iter().rev().find_map(|e| match &e.change {
            Change::Verdict {
                verdict,
                result,
                note,
            } => Some(Some((*verdict, result.as_deref(), note.as_deref()))),
            Change::Reopened => Some(None),
            Change::Adjustment { .. } => None,
        });
        last.flatten()
    }

    pub fn adjustment(&self) -> Option<&toml::Table> {
        let last = self.history.iter().rev().find_map(|e| match &e.change {
            Change::Adjustment { steps, .. } => Some(steps),
            _ => None,
        });
        last.filter(|steps| !steps.is_empty())
    }
}

fn file(cfg: &Config, id: &str) -> PathBuf {
    cfg.feedback_dir.join(format!("{id}.json"))
}

fn read(path: &Path) -> Result<Option<Feedback>, String> {
    let text = match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        text => text.map_err(|e| format!("{}: {e}", path.display()))?,
    };
    let f: Feedback = serde_json::from_str(&text).map_err(|e| {
        format!(
            "{} is damaged, restore it from a backup: {e}",
            path.display()
        )
    })?;
    if f.version > VERSION {
        return Err(format!("{} was written by a newer phr", path.display()));
    }
    Ok(Some(f))
}

pub fn load(cfg: &Config, id: &str) -> Result<Option<Feedback>, String> {
    read(&file(cfg, id))
}

/// All feedback of a set by picture id.
pub fn load_all(cfg: &Config) -> Result<BTreeMap<String, Feedback>, String> {
    let dir = &cfg.feedback_dir;
    let files = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        files => files.map_err(|e| format!("{}: {e}", dir.display()))?,
    };
    let mut all = BTreeMap::new();
    for f in files {
        let path = f.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        if path.extension().is_some_and(|e| e == "json")
            && let Some(f) = read(&path)?
        {
            all.insert(f.id.clone(), f);
        }
    }
    Ok(all)
}

/// Keeps other processes from changing the feedback at the same time.
pub fn lock_feedback(cfg: &Config) -> Result<File, String> {
    let dir = &cfg.feedback_dir;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join("feedback.lock");
    for _ in 0..100 {
        if let Ok(f) = lock(&path, "") {
            return Ok(f);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    lock(&path, "another program is changing the feedback")
}

/// Add one change to the history of a picture.
pub fn add(
    cfg: &Config,
    id: &str,
    rel: &str,
    by: &str,
    change: Change,
) -> Result<Feedback, String> {
    add_locked(&lock_feedback(cfg)?, cfg, id, rel, by, change)
}

/// Like [`add`], for those who hold the lock already.
pub fn add_locked(
    _lock: &File,
    cfg: &Config,
    id: &str,
    rel: &str,
    by: &str,
    change: Change,
) -> Result<Feedback, String> {
    let mut f = load(cfg, id)?.unwrap_or_else(|| Feedback {
        id: id.into(),
        rel: rel.into(),
        ..Feedback::default()
    });
    f.version = VERSION;
    f.history.push(Entry {
        time: now(),
        by: by.into(),
        change,
    });
    crate::util::write_json(&file(cfg, id), &f).map_err(|e| e.to_string())?;
    Ok(f)
}

/// The same configuration with what was decided for single pictures. Everything that asks for the
/// steps of a picture then gets them.
pub fn with_feedback(cfg: &Config, all: &BTreeMap<String, Feedback>) -> Config {
    let mut cfg = cfg.clone();
    for f in all.values() {
        if let Some(steps) = f.adjustment() {
            cfg.adjustments.insert(f.rel.clone(), steps.clone());
        }
        if matches!(f.verdict(), Some((Verdict::OriginalKept, ..))) {
            cfg.unrestored.insert(f.rel.clone());
        }
    }
    cfg
}

/// The files of the approved result of this picture, if all are still there. Then no run may replace
/// them.
pub fn approved_outputs(cfg: &Config, item: &Item) -> Result<Option<Vec<PathBuf>>, String> {
    let id = item.id.as_str();
    let Some(f) = load(cfg, id)? else {
        return Ok(None);
    };
    let Some((Verdict::Approved, Some(result), _)) = f.verdict() else {
        return Ok(None);
    };
    let manifest = cfg.manifest_dir.join(format!("{id}.json"));
    let m: Value = crate::util::read_json(&manifest).unwrap_or_default();
    if m["status"] != "ok" || m["keys"]["finish"] != result {
        return Ok(None);
    }
    let outputs = m["outputs"].as_array().into_iter().flatten();
    let outputs = outputs.map(|o| o.as_str().map(PathBuf::from).filter(|o| o.is_file()));
    Ok(outputs.collect())
}

/// [`approved_outputs`] for a run that has just told that it starts this picture: people approve
/// while it is at work. Either it sees their approval here, or they see that the picture was started.
pub fn is_approved_at_start(cfg: &Config, item: &Item) -> Result<bool, String> {
    // whoever makes the folder looks at the events after that
    let _lock = match cfg.feedback_dir.is_dir() {
        true => Some(lock_feedback(cfg)?),
        false => None,
    };
    Ok(approved_outputs(cfg, item)?.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(dir: &Path) -> Config {
        std::fs::create_dir_all(dir.join("in")).unwrap();
        Config::from_toml("input_dir = \"in\"", &dir.join("config.toml")).unwrap()
    }

    fn verdict(verdict: Verdict) -> Change {
        Change::Verdict {
            verdict,
            result: Some("k1".into()),
            note: None,
        }
    }

    fn adjustment(text: &str) -> Change {
        Change::Adjustment {
            steps: toml::from_str(text).unwrap(),
            why: "too dark".into(),
        }
    }

    #[test]
    fn the_last_change_counts_and_the_history_stays() {
        let t = tempfile::tempdir().unwrap();
        let cfg = config(t.path());
        assert!(load_all(&cfg).unwrap().is_empty());
        let add = |c| add(&cfg, "a-1", "box/a.jpg", "user", c).unwrap();
        add(verdict(Verdict::Rework));
        add(adjustment(
            "color = { gamma = 1.2 }\ndust = { enabled = false }",
        ));
        let f = add(verdict(Verdict::Approved));
        assert_eq!(f.verdict(), Some((Verdict::Approved, Some("k1"), None)));
        assert_eq!(load_all(&cfg).unwrap()["a-1"], f);

        let steps = |f: &Feedback| {
            let all = BTreeMap::from([("a-1".to_string(), f.clone())]);
            with_feedback(&cfg, &all).steps_for("box/a.jpg").unwrap()
        };
        assert_eq!(steps(&f).color.gamma, 1.2);
        assert!(!steps(&f).dust.enabled && steps(&f).denoise.enabled);
        assert_eq!(cfg.steps_for("box/a.jpg").unwrap().color.gamma, 1.0);

        let f = add(Change::Reopened);
        assert_eq!(f.verdict(), None);
        assert!(f.adjustment().is_some());
        let f = add(adjustment(""));
        assert!(f.adjustment().is_none());
        assert_eq!(f.history.len(), 5);

        let s = steps(&add(verdict(Verdict::OriginalKept)));
        let on = [
            s.dust.enabled,
            s.denoise.enabled,
            s.border.enabled,
            s.color.enabled,
        ];
        assert_eq!(on, [false; 4]);
    }

    #[test]
    fn a_damaged_file_is_an_error() {
        let t = tempfile::tempdir().unwrap();
        let cfg = config(t.path());
        add(&cfg, "a-1", "a.jpg", "user", Change::Reopened).unwrap();
        let path = file(&cfg, "a-1");
        std::fs::write(&path, [0; 200]).unwrap();
        assert!(load_all(&cfg).unwrap_err().contains("damaged"));
        assert!(add(&cfg, "a-1", "a.jpg", "user", Change::Reopened).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), [0; 200]);

        std::fs::write(
            &path,
            r#"{"version":9,"id":"a-1","rel":"a.jpg","history":[]}"#,
        )
        .unwrap();
        assert!(load(&cfg, "a-1").unwrap_err().contains("newer"));
    }
}
