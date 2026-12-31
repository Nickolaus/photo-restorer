//! The inbox service without any model: which files are taken, where they end up, name collisions,
//! interrupted runs and the lock.

use phr_app::engine::Engine;
use phr_app::intake::{CycleResult, Intake, Layout, status};
use phr_core::config::Config;
use phr_imaging::buffer::Rgb32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn jpg(path: &Path, brightness: f32) {
    let img = Rgb32::from_fn(64, 48, |x, y| [brightness + (x + y) as f32 / 400.0; 3]);
    phr_io::write_jpeg(path, &img, None, 90).unwrap();
}

struct Env {
    _dir: tempfile::TempDir,
    cfg: Config,
    lay: Layout,
}

fn env(inbox: &str) -> Env {
    let dir = tempfile::tempdir().unwrap();
    let text = format!(
        "models_dir = \"no-models\"\ndevice = \"cpu\"\n[runtime]\ndir = \"no-runtime\"\n\
         [inbox]\nroot = \"lab\"\n{inbox}\n[steps.inpaint]\nmethod = \"telea\"\n\
         [steps.denoise]\nmethod = \"nlmeans\"\n[steps.export]\ncopy_metadata = false\n"
    );
    let cfg = Config::from_toml(&text, &dir.path().join("config.toml")).unwrap();
    let lay = Layout::create(cfg.inbox_root.as_deref().unwrap()).unwrap();
    Env {
        _dir: dir,
        cfg,
        lay,
    }
}

const NOW: &str = "stable_seconds = 0\npoll_seconds = 0.05";

impl Env {
    fn with<T>(
        &self,
        cancel: &Arc<AtomicBool>,
        log: &(dyn Fn(String) + Sync),
        f: impl FnOnce(&Intake) -> T,
    ) -> T {
        f(&Intake {
            cfg: &self.cfg,
            engine: &Engine::new(&self.cfg),
            workers: 1,
            cancel: cancel.clone(),
            log,
            recheck: Duration::from_millis(30),
            free_space: &phr_app::pipeline::free_space,
        })
    }

    fn try_once(&self) -> Result<Option<CycleResult>, String> {
        self.with(&Arc::default(), &|_| {}, |i| i.once())
    }

    fn once(&self) -> CycleResult {
        self.try_once().unwrap().expect("something to do")
    }
}

fn names(dir: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dir).unwrap().flatten();
    let mut n: Vec<_> = entries
        .map(|e| e.file_name().into_string().unwrap())
        .collect();
    n.sort();
    n
}

#[test]
fn everything_ends_up_in_the_right_place() {
    let e = env(NOW);
    let l = &e.lay;
    jpg(&l.inbox.join("Box Ä/a.jpg"), 0.3);
    jpg(&l.inbox.join("Box Ä/b.jpg"), 0.4);
    std::fs::write(l.inbox.join("Thumbs.db"), b"x").unwrap();
    std::fs::write(l.inbox.join("c.jpg.part"), b"x").unwrap();
    let r = e.once();
    assert_eq!((r.processed, r.failed.len()), (2, 0), "{r:?}");
    assert!(
        !r.notes.iter().any(|n| n.contains("stays")),
        "{:?}",
        r.notes
    );
    assert_eq!(
        names(&l.outbox.join("Box Ä")),
        ["a.jpg", "a.tif", "b.jpg", "b.tif"]
    );
    assert_eq!(names(&l.originals.join("Box Ä")), ["a.jpg", "b.jpg"]);
    let original = std::fs::metadata(l.originals.join("Box Ä/a.jpg")).unwrap();
    assert!(original.permissions().readonly());
    assert!(names(&l.processing).is_empty());
    assert_eq!(names(&l.inbox), ["Box Ä", "Thumbs.db", "c.jpg.part"]);
    assert!(Path::new(&r.overview_sheets[0]).starts_with(&l.review));
    let log = std::fs::read_to_string(l.state.join("intake.log.jsonl")).unwrap();
    assert_eq!(log.matches("\"event\":\"done\"").count(), 2);
    let s = status(&e.cfg).unwrap();
    assert_eq!(
        (s.waiting_in_inbox, s.done_originals, s.outbox_files),
        (0, 2, 4)
    );
    assert!(s.last_cycle.is_some() && s.problems.is_empty());
    assert!(e.try_once().unwrap().is_none(), "nothing left");
}

#[test]
fn a_new_file_waits() {
    let e = env("stable_seconds = 3600");
    jpg(&e.lay.inbox.join("new.jpg"), 0.3);
    assert!(e.try_once().unwrap().is_none());
    assert!(e.lay.inbox.join("new.jpg").exists());
}

#[cfg(windows)]
#[test]
fn a_file_someone_writes_to_does_not_block_the_others() {
    use std::os::windows::fs::OpenOptionsExt;
    let e = env(&format!("{NOW}\nmax_per_cycle = 1"));
    let busy = e.lay.inbox.join("a.jpg");
    jpg(&busy, 0.3);
    jpg(&e.lay.inbox.join("b.jpg"), 0.4);
    // like Explorer or a scanner program: others may read and write, but not move
    let _writer = std::fs::OpenOptions::new()
        .append(true)
        .share_mode(0x1 | 0x2)
        .open(&busy)
        .unwrap();
    assert_eq!(e.once().processed, 1);
    assert!(busy.exists());
    assert_eq!(names(&e.lay.originals), ["b.jpg"]);
}

#[test]
fn an_interrupted_run_is_resumed() {
    let e = env(NOW);
    jpg(&e.lay.inbox.join("a.jpg"), 0.3);
    let cancel = Arc::new(AtomicBool::new(false));
    let log = |m: String| {
        if m.contains("prepare") {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let r = e.with(&cancel, &log, |i| i.once()).unwrap().unwrap();
    assert!(r.interrupted && r.processed == 0 && r.failed.is_empty());
    assert_eq!(names(&e.lay.processing), ["a.jpg"]);
    assert_eq!(e.once().processed, 1);
    assert_eq!(names(&e.lay.originals), ["a.jpg"]);
}

#[test]
fn an_earlier_result_does_not_count_for_an_interrupted_run() {
    let e = env(NOW);
    jpg(&e.lay.inbox.join("a.jpg"), 0.3);
    e.once();
    jpg(&e.lay.inbox.join("a.jpg"), 0.3);
    let cancel = Arc::new(AtomicBool::new(false));
    let log = |m: String| {
        if m.starts_with("==") {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let r = e.with(&cancel, &log, |i| i.once()).unwrap().unwrap();
    assert_eq!(r.processed, 0);
    assert_eq!(names(&e.lay.processing), ["a.jpg"]);
}

#[test]
fn a_failed_file_is_kept_with_the_reason() {
    let e = env(NOW);
    jpg(&e.lay.inbox.join("good.jpg"), 0.3);
    std::fs::write(e.lay.inbox.join("broken.jpg"), b"not a jpeg at all").unwrap();
    std::fs::write(e.lay.inbox.join("empty.jpg"), b"").unwrap();
    let r = e.once();
    assert_eq!(r.processed, 1);
    assert_eq!(r.failed, ["broken.jpg", "empty.jpg"]);
    let reason = std::fs::read_to_string(e.lay.failed.join("broken.jpg.error.txt")).unwrap();
    assert!(reason.contains("cannot decode"), "{reason}");
    // the same name fails again: both files are kept
    std::fs::write(e.lay.inbox.join("broken.jpg"), b"another one").unwrap();
    e.once();
    let kept = std::fs::read(e.lay.failed.join("broken.jpg")).unwrap();
    assert_eq!(kept, b"not a jpeg at all");
    assert!(e.lay.failed.join("broken_2.jpg.error.txt").exists());
}

#[test]
fn another_picture_with_the_same_name_gets_a_new_one() {
    let e = env(NOW);
    let l = &e.lay;
    for brightness in [0.3, 0.5, 0.3] {
        jpg(&l.inbox.join("x.jpg"), brightness); // the third one is the first one again
        assert_eq!(e.once().processed, 1);
    }
    assert_eq!(names(&l.originals), ["x.jpg", "x_2.jpg"]);
    assert_eq!(names(&l.outbox), ["x.jpg", "x.tif", "x_2.jpg", "x_2.tif"]);
}

#[test]
fn a_result_is_kept_when_its_original_is_gone() {
    let e = env(NOW);
    let l = &e.lay;
    jpg(&l.inbox.join("x.jpg"), 0.3);
    e.once();
    let first = std::fs::read(l.outbox.join("x.tif")).unwrap();
    std::fs::rename(l.originals.join("x.jpg"), l.state.join("elsewhere.jpg")).unwrap();
    jpg(&l.inbox.join("x.jpg"), 0.5);
    e.once();
    assert!(std::fs::read(l.outbox.join("x.tif")).unwrap() == first);
    assert_eq!(names(&l.originals), ["x_2.jpg"]);
}

#[test]
fn names_that_differ_only_in_the_extension_or_case_get_their_own_results() {
    let e = env(NOW);
    let l = &e.lay;
    jpg(&l.inbox.join("1/y.jpg"), 0.3);
    jpg(&l.inbox.join("1/Y.jpeg"), 0.4);
    let r = e.once();
    assert_eq!((r.processed, r.failed.len()), (2, 0), "{r:?}");
    assert_eq!(names(&l.originals.join("1")), ["Y.jpeg", "y_2.jpg"]);
    assert_eq!(names(&l.outbox.join("1")).len(), 4);
}

#[test]
fn a_missing_folder_does_not_end_the_service() {
    let e = env(NOW);
    let (inbox, away) = (&e.lay.inbox, e.lay.state.join("away"));
    jpg(&inbox.join("a.jpg"), 0.3);
    std::fs::rename(inbox, &away).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let lines = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        let log = |m: String| {
            // created again by the service: only at the start, so it is still missing here
            if m.contains("watching") {
                std::fs::remove_dir(inbox).unwrap();
            } else if m.contains("ERROR") && !inbox.exists() {
                std::fs::rename(&away, inbox).unwrap();
            } else if m.contains("\"processed\": 1") {
                cancel.store(true, Ordering::Relaxed);
            }
            lines.lock().unwrap().push(m);
        };
        let (e, cancel) = (&e, &cancel);
        let t = sc.spawn(move || e.with(cancel, &log, |i| i.watch()));
        for _ in 0..600 {
            if t.is_finished() {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let ended = t.is_finished();
        cancel.store(true, Ordering::Relaxed);
        t.join().unwrap().unwrap();
        assert!(ended);
    });
    assert_eq!(names(&e.lay.originals), ["a.jpg"], "{lines:?}");
    assert!(lines.lock().unwrap().iter().any(|l| l.contains("ERROR")));
}

#[test]
fn only_one_service_per_inbox() {
    let e = env(NOW);
    let path = e.lay.state.join("intake.lock");
    let lock = std::fs::File::create(&path).unwrap();
    lock.lock().unwrap();
    assert!(e.try_once().unwrap_err().contains("already working"));
    drop(lock);
    assert!(e.try_once().unwrap().is_none());
}
