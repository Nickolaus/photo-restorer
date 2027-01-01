//! An open set: its pictures, its runs, and what changed since somebody last asked.

use crate::display::{Display, Files, Key, Side, TILE_SIZE, max_level};
use crate::progress::{Follower, RunState};
use crate::runner::{self, Started};
use phr_app::control;
pub use phr_app::feedback::Verdict;
use phr_app::feedback::{self, Change, Feedback};
use phr_app::items::{Item, discover};
use phr_app::util::read_json;
use phr_core::config::Config;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum State {
    Waiting,
    ToReview,
    Rework,
    Approved,
    OriginalKept,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Picture {
    pub id: String,
    /// path in the set, with `/`
    pub path: String,
    pub state: State,
    pub warnings: Vec<String>,
    pub error: Option<String>,
    /// changes with the result
    pub version: Option<String>,
    /// there is a verdict that can be taken back, also if its result is gone
    pub decided: bool,
    /// what was said with the last verdict
    pub note: Option<String>,
    /// another result than this one was approved
    pub changed_since_approval: bool,
    /// it has settings of its own
    pub adjusted: bool,
    /// [`Changes::revision`] at which this picture changed last
    pub revision: u64,
}

/// What changed after a revision. The first one has all pictures, in their order.
#[derive(Debug, Serialize)]
pub struct Changes {
    pub revision: u64,
    pub pictures: Vec<Picture>,
    pub run: RunState,
    pub broken_off: bool,
    /// why the last run could not start
    pub problem: Option<String>,
}

/// What the viewer needs to know about one picture.
#[derive(Debug, Serialize)]
pub struct Detail {
    pub width: usize,
    pub height: usize,
    pub tile_size: usize,
    pub max_level: u32,
}

struct Index {
    items: Vec<Item>,
    pictures: Vec<Picture>,
    feedback: BTreeMap<String, Feedback>,
    by_id: HashMap<String, usize>,
    revision: u64,
    run: Follower,
}

/// A finished picture and where its two sides are.
struct Shown {
    id: String,
    version: String,
    before: Files,
    after: Files,
}

impl Shown {
    fn files(&self, side: Side) -> &Files {
        match side {
            Side::Before => &self.before,
            Side::After => &self.after,
        }
    }
}

pub struct Set {
    cfg: Config,
    program: PathBuf,
    index: Mutex<Index>,
    shown: Mutex<Vec<Arc<Shown>>>,
    display: Display,
    started: Started,
}

fn manifest(cfg: &Config, id: &str) -> Option<Value> {
    read_json(&cfg.manifest_dir.join(format!("{id}.json")))
}

/// Where an open set looks for everything.
fn folders(cfg: &Config) -> [Option<&PathBuf>; 4] {
    let [work, manifest] = [&cfg.work_dir, &cfg.manifest_dir];
    let feedback = Some(&cfg.feedback_dir);
    [cfg.input_dir.as_ref(), Some(work), Some(manifest), feedback]
}

/// Was this result made without restoring anything?
fn is_original(manifest: &Value) -> bool {
    let on = |step: &str| manifest["steps"][step]["params"]["enabled"] == true;
    !["dust", "denoise", "border", "color", "faces"]
        .into_iter()
        .any(on)
}

fn state(m: &Value, verdict: Option<(Verdict, Option<&str>, Option<&str>)>) -> State {
    let result = m["keys"]["finish"].as_str();
    match (m["status"].as_str(), verdict) {
        (Some("error"), _) => State::Failed,
        (Some("ok"), Some((Verdict::OriginalKept, ..))) if is_original(m) => State::OriginalKept,
        // the next run exports it
        (_, Some((Verdict::OriginalKept, ..))) => State::Waiting,
        (Some("ok"), Some((Verdict::Approved, of, _))) if of == result => State::Approved,
        (Some("ok"), Some((Verdict::Rework, of, _))) if of == result => State::Rework,
        (Some("ok"), _) => State::ToReview,
        _ => State::Waiting,
    }
}

fn picture(cfg: &Config, item: &Item, feedback: Option<&Feedback>, revision: u64) -> Picture {
    let m = manifest(cfg, item.id.as_str()).unwrap_or_default();
    let verdict = feedback.and_then(Feedback::verdict);
    let state = state(&m, verdict);
    let warnings = m["warnings"].as_array().into_iter().flatten();
    Picture {
        id: item.id.to_string(),
        path: item.rel.clone(),
        state,
        decided: verdict.is_some(),
        note: verdict.and_then(|(_, _, note)| note.map(String::from)),
        changed_since_approval: state == State::ToReview
            && matches!(verdict, Some((Verdict::Approved, ..))),
        adjusted: feedback.is_some_and(|f| f.adjustment().is_some()),
        warnings: warnings
            .filter_map(|w| w.as_str().map(String::from))
            .collect(),
        error: m["error"].as_str().map(String::from),
        version: m["keys"]["finish"].as_str().map(String::from),
        revision,
    }
}

impl Index {
    /// Look at all pictures again, after more than single ones may have changed.
    fn judge_again(&mut self, cfg: &Config) {
        let revision = self.revision + 1;
        for (item, p) in self.items.iter().zip(&mut self.pictures) {
            let new = picture(cfg, item, self.feedback.get(&p.id), p.revision);
            if new != *p {
                *p = Picture { revision, ..new };
                self.revision = revision;
            }
        }
    }

    fn show(&mut self, cfg: &Config, items: Vec<Item>) {
        self.revision += 1;
        let of = |i: &Item| self.feedback.get(i.id.as_str());
        let all = items.iter().map(|i| picture(cfg, i, of(i), self.revision));
        self.pictures = all.collect();
        let ids = items.iter().enumerate();
        self.by_id = ids.map(|(n, i)| (i.id.to_string(), n)).collect();
        self.items = items;
    }

    /// Take over what the run has done since. Nobody else may read its news: they come only once.
    fn follow(&mut self, cfg: &Config) {
        let (was_active, before) = (self.run.state.active, self.run.state.started.clone());
        let done = self.run.poll();
        if done.iter().any(|id| !self.by_id.contains_key(id)) {
            // added to the folder since it was opened
            self.show(cfg, discover(cfg).items);
        } else if !done.is_empty() {
            self.revision += 1;
            for i in done.iter().filter_map(|id| self.by_id.get(id)) {
                let item = &self.items[*i];
                let feedback = self.feedback.get(item.id.as_str());
                self.pictures[*i] = picture(cfg, item, feedback, self.revision);
            }
        }
        // at its end a run also writes about pictures it did not finish
        if !self.run.state.active && (was_active || before != self.run.state.started) {
            self.judge_again(cfg);
        }
    }
}

impl Set {
    /// Open the set of a config file. `program` is `phr`.
    pub fn open(config: &Path, program: PathBuf) -> Result<Set, String> {
        let cfg = Config::load(config).map_err(|e| e.to_string())?;
        if cfg.input_dir.is_none() {
            return Err("this config has no input_dir; inboxes cannot be opened yet".into());
        }
        let items = discover(&cfg).items;
        let mut run = Follower::new(&cfg.work_dir);
        run.poll(); // before the manifests: what gets through later is a change
        let feedback = feedback::load_all(&cfg)?;
        let of = |i: &Item| feedback.get(i.id.as_str());
        let pictures: Vec<_> = items.iter().map(|i| picture(&cfg, i, of(i), 1)).collect();
        let by_id = pictures.iter().enumerate();
        let index = Index {
            by_id: by_id.map(|(i, p)| (p.id.clone(), i)).collect(),
            items,
            pictures,
            feedback,
            revision: 1,
            run,
        };
        Ok(Set {
            cfg,
            program,
            index: Mutex::new(index),
            shown: Mutex::default(),
            display: Display::default(),
            started: Started::default(),
        })
    }

    pub fn config(&self) -> &Path {
        &self.cfg.config_path
    }

    /// The name of the input folder.
    pub fn name(&self) -> String {
        let dir = self.cfg.input_dir.as_deref().unwrap_or(Path::new(""));
        let name = dir.file_name().unwrap_or(dir.as_os_str());
        name.to_string_lossy().into_owned()
    }

    pub fn changes(&self, since: u64) -> Changes {
        let mut guard = self.index.lock().expect("poisoned");
        let ix = &mut *guard;
        ix.follow(&self.cfg);
        // the events are still those of the run before
        let state = &ix.run.state;
        let starting = state.starting || (self.started.is_alive() && !state.active);
        let run = match starting {
            true => RunState {
                active: true,
                starting: true,
                stopping: state.stopping,
                ..RunState::default()
            },
            false => state.clone(),
        };
        let changed = ix.pictures.iter().filter(|p| p.revision > since);
        Changes {
            revision: ix.revision,
            pictures: changed.cloned().collect(),
            broken_off: !starting && state.broken_off(),
            run,
            problem: self.started.problem(),
        }
    }

    /// Restore all pictures that have no up-to-date result.
    pub fn start_run(&self) -> Result<(), String> {
        if control::is_held(&control::lock_file(&self.cfg.work_dir)) {
            return Err("a run is already at work".into());
        }
        // `phr` reads the file again; it also reports a mistake in it
        if let Ok(now) = Config::load(self.config())
            && folders(&now) != folders(&self.cfg)
        {
            return Err("the config names other folders now: open the set again".into());
        }
        runner::start(
            &self.program,
            &self.cfg.config_path,
            &self.cfg.work_dir,
            &self.started,
        )
    }

    /// Let the run end after the pictures in progress.
    pub fn stop_run(&self) -> Result<(), String> {
        // a process that was just started cannot be asked yet
        for _ in 0..100 {
            if control::stop(&self.cfg.work_dir)? || !self.started.is_alive() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Err("the run is still starting: try again in a moment".into())
    }

    /// Add a change to the feedback of a picture. `check` gets the picture as it is now.
    fn decide(
        &self,
        id: &str,
        by: &str,
        check: impl FnOnce(&Picture) -> Result<Change, String>,
    ) -> Result<(), String> {
        let mut guard = self.index.lock().expect("poisoned");
        let ix = &mut *guard;
        ix.follow(&self.cfg);
        // Again with the lock, where little is left to read: a run either sees this change, or it has
        // told before that it starts this picture.
        let lock = feedback::lock_feedback(&self.cfg)?;
        ix.follow(&self.cfg);
        let i = *ix.by_id.get(id).ok_or("no such picture")?;
        let item = &ix.items[i];
        if ix.run.state.working_on.contains_key(&item.rel) {
            return Err("this picture is being restored at the moment: wait for its result".into());
        }
        // a result that came in between has not been seen by anybody
        let now = picture(&self.cfg, item, ix.feedback.get(id), ix.revision);
        let new = feedback::add_locked(&lock, &self.cfg, id, &item.rel, by, check(&now)?)?;
        ix.revision += 1;
        ix.pictures[i] = picture(&self.cfg, item, Some(&new), ix.revision);
        ix.feedback.insert(id.to_string(), new);
        Ok(())
    }

    /// Give a verdict on the result `version`.
    pub fn judge(
        &self,
        id: &str,
        by: &str,
        verdict: Verdict,
        version: Option<&str>,
        note: Option<&str>,
    ) -> Result<(), String> {
        let note = note.map(str::trim).filter(|n| !n.is_empty());
        self.decide(id, by, |p| {
            if verdict != Verdict::OriginalKept {
                if p.version.is_none() {
                    return Err("this picture has no result yet".into());
                }
                if p.version.as_deref() != version {
                    return Err("this picture has a new result: look at it first".into());
                }
            }
            if verdict == Verdict::Rework && note.is_none() {
                return Err("say what should change".into());
            }
            Ok(Change::Verdict {
                verdict,
                result: p.version.clone(),
                note: note.map(String::from),
            })
        })
    }

    /// Take the last verdict back.
    pub fn reopen(&self, id: &str, by: &str) -> Result<(), String> {
        self.decide(id, by, |_| Ok(Change::Reopened))
    }

    /// Give a picture settings of its own: a part of `[steps]`. An empty table removes them. The next
    /// run uses them, unless the picture is approved.
    pub fn adjust(&self, id: &str, by: &str, steps: toml::Table, why: &str) -> Result<(), String> {
        self.decide(id, by, |p| {
            let mut cfg = self.cfg.clone();
            cfg.adjustments.insert(p.path.clone(), steps.clone());
            cfg.steps_for(&p.path).map_err(|e| e.to_string())?;
            let why = why.to_string();
            Ok(Change::Adjustment { steps, why })
        })
    }

    /// The files of a finished picture. Reading the head of a large JPEG takes longer than making a
    /// tile, so they are remembered.
    fn shown(&self, id: &str) -> Result<Arc<Shown>, String> {
        let (item, version) = {
            let ix = self.index.lock().expect("poisoned");
            let i = *ix.by_id.get(id).ok_or("no such picture")?;
            (ix.items[i].clone(), ix.pictures[i].version.clone())
        };
        let version = version.ok_or("no result yet")?;
        let mut shown = self.shown.lock().expect("poisoned");
        if let Some(s) = shown.iter().find(|s| s.id == id && s.version == version) {
            return Ok(s.clone());
        }
        let new = Arc::new(self.look_up(&item, version)?);
        if shown.len() == 50 {
            shown.remove(0);
        }
        shown.push(new.clone());
        Ok(new)
    }

    fn look_up(&self, item: &Item, version: String) -> Result<Shown, String> {
        let m = manifest(&self.cfg, item.id.as_str()).unwrap_or_default();
        let outputs = m["outputs"].as_array().into_iter().flatten();
        let outputs: Vec<&str> = outputs.filter_map(Value::as_str).collect();
        // the JPEG is read several times faster than the TIFF
        let after = outputs.iter().find(|o| o.ends_with(".jpg"));
        let after = after.or(outputs.first()).ok_or("no result file")?;
        let after = PathBuf::from(after);
        let size = phr_io::display::read_size(&after).map_err(|e| e.to_string())?;
        let trim = &m["steps"]["border"]["metrics"]["trim_px"];
        let px = |k: &str| trim[k].as_u64().unwrap_or(0) as usize;
        let crop = [px("left"), px("top"), size.0, size.1];
        let profile = phr_io::display::read_profile(&item.src);
        let files = |full: PathBuf, crop, preview: &str| Files {
            full,
            crop,
            preview: self.cfg.work_dir.join(item.id.as_str()).join(preview),
            profile: profile.clone(),
            size,
        };
        Ok(Shown {
            id: item.id.to_string(),
            version,
            before: files(item.src.clone(), Some(crop), "preview_before.jpg"),
            after: files(after, None, "preview_after.jpg"),
        })
    }

    pub fn detail(&self, id: &str) -> Result<Detail, String> {
        let size = self.shown(id)?.after.size;
        Ok(Detail {
            width: size.0,
            height: size.1,
            tile_size: TILE_SIZE,
            max_level: max_level(size),
        })
    }

    /// One tile of a picture as JPEG.
    pub fn tile(
        &self,
        id: &str,
        side: Side,
        level: u32,
        x: usize,
        y: usize,
    ) -> Result<Vec<u8>, String> {
        let shown = self.shown(id)?;
        let key = Key {
            id,
            version: &shown.version,
            side,
        };
        self.display.tile(&key, shown.files(side), level, x, y)
    }

    /// Did the files of the picture that were just read belong to the result `version`? A run replaces
    /// them before it names the new result, and it may have been started a moment ago outside.
    pub fn is_settled(&self, id: &str, version: &str) -> bool {
        let cfg = &self.cfg;
        // gone before the files are replaced, also if the run is killed then
        let finish = || read_json::<Value>(&cfg.work_dir.join(id).join("finish.json"));
        let known = self.index.lock().expect("poisoned").by_id.contains_key(id);
        known
            && !control::is_held(&control::lock_file(&cfg.work_dir))
            && finish().is_some_and(|f| f["key"] == version)
    }

    /// A small picture for lists: at most 512 pixels wide and high.
    pub fn thumbnail(&self, id: &str, side: Side) -> Result<Vec<u8>, String> {
        let shown = self.shown(id)?;
        let img = self.display.preview(shown.files(side))?;
        phr_io::display::tile_jpeg(&phr_imaging::resize::resize_max(&img.to_f32(), 512).to_u8())
    }
}
