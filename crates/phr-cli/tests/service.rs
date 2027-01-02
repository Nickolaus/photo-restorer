//! A user interface at work: `phr-service` with the real `phr` process.

use phr_imaging::buffer::Rgb32;
use phr_service::{Changes, Set, Side, State, Verdict};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const CONFIG: &str = "
input_dir = \"Slides 1974\"
workers = 2
device = \"cpu\"
[steps]
inpaint = { method = \"telea\" }
denoise = { method = \"nlmeans\" }
export = { copy_metadata = false }
";

fn set(dir: &Path, pictures: usize) -> Set {
    for i in 0..pictures {
        let img = Rgb32::from_fn(700, 500, |x, y| {
            let grain = ((x * 7919 + y * 104_729 + i) as u32).wrapping_mul(2_654_435_761) >> 24;
            [0.3 + x as f32 / 2000.0, 0.5, 0.4].map(|c| c + grain as f32 / 4000.0)
        });
        let path = dir.join(format!("Slides 1974/Box {}/{i:02}.jpg", i % 2));
        phr_io::write_jpeg(&path, &img, None, 92).unwrap();
    }
    std::fs::write(dir.join("config.toml"), CONFIG).unwrap();
    open(dir)
}

fn open(dir: &Path) -> Set {
    Set::open(
        &dir.join("config.toml"),
        PathBuf::from(env!("CARGO_BIN_EXE_phr")),
    )
    .unwrap()
}

fn wait(set: &Set, what: &str, until: impl Fn(&Changes) -> bool) -> Changes {
    let t = Instant::now();
    loop {
        let c = set.changes(0);
        if until(&c) {
            return c;
        }
        assert!(t.elapsed().as_secs() < 60, "no {what}: {:?}", c.run);
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_run_goes_on_without_the_interface_and_is_found_again() {
    let t = tempfile::tempdir().unwrap();
    let first = set(t.path(), 24);
    assert_eq!(first.name(), "Slides 1974");
    let c = first.changes(0);
    assert_eq!(c.pictures.len(), 24);
    assert!(c.pictures.iter().all(|p| p.state == State::Waiting));
    assert!(first.changes(c.revision).pictures.is_empty());

    first.start_run().unwrap();
    wait(&first, "result", |c| c.run.settled >= 2);
    assert!(first.start_run().unwrap_err().contains("already"));
    drop(first);

    let again = open(t.path());
    let c = wait(&again, "run", |c| c.run.active);
    assert!(c.run.settled >= 2 && c.run.images == 24, "{:?}", c.run);
    again.stop_run().unwrap();
    let c = wait(&again, "end", |c| !c.run.active);
    assert!(
        c.run.ended && c.run.interrupted && !c.broken_off,
        "{:?}",
        c.run
    );
    let done = c.pictures.iter().filter(|p| p.state == State::ToReview);
    assert_eq!(done.count() as u64, c.run.settled);
    assert!(c.run.settled < 24);

    again.start_run().unwrap();
    let c = wait(&again, "rest", |c| c.run.ended && !c.run.interrupted);
    assert!(c.pictures.iter().all(|p| p.state == State::ToReview));

    let id = &c.pictures[0].id;
    let d = again.detail(id).unwrap();
    assert!(d.width <= 700 && d.max_level == 10, "{d:?}");
    for side in [Side::Before, Side::After] {
        assert!(again.tile(id, side, d.max_level, 1, 0).unwrap().len() > 1000);
        assert!(
            again
                .thumbnail(id, side)
                .unwrap()
                .starts_with(&[0xff, 0xd8])
        );
    }
    assert!(again.tile("../config", Side::Before, 0, 0, 0).is_err());
    let version = c.pictures[0].version.as_deref().unwrap();
    assert!(again.is_settled(id, version) && !again.is_settled(id, "older"));
    // another program starts a run; nobody has asked for changes since
    let lock = phr_app::control::lock_cache(&t.path().join("work")).unwrap();
    assert!(!again.is_settled(id, version));
    lock.unlock().unwrap();
    // it was killed while it replaced the files
    std::fs::remove_file(t.path().join("work").join(id).join("finish.json")).unwrap();
    assert!(!again.is_settled(id, version));
}

#[test]
fn a_run_that_cannot_start_says_why() {
    let t = tempfile::tempdir().unwrap();
    let set = set(t.path(), 1);
    std::fs::write(t.path().join("config.toml"), "no toml").unwrap();
    set.start_run().unwrap();
    let c = wait(&set, "problem", |c| c.problem.is_some());
    assert!(c.problem.unwrap().contains("config"));
}

#[test]
fn a_run_that_just_started_can_be_stopped() {
    let t = tempfile::tempdir().unwrap();
    let set = set(t.path(), 24);
    set.start_run().unwrap();
    assert!(set.start_run().unwrap_err().contains("already"));
    assert!(set.changes(0).run.active);
    set.stop_run().unwrap();
    let c = wait(&set, "end", |c| c.run.ended && !c.run.active);
    assert!(c.run.interrupted && c.run.settled < 24, "{:?}", c.run);
    set.stop_run().unwrap(); // nothing to do
}

#[test]
fn an_open_set_follows_what_changes_around_it() {
    let t = tempfile::tempdir().unwrap();
    let set = set(t.path(), 2);
    let one = t.path().join("Slides 1974/Box 0/00.jpg");
    std::fs::copy(&one, one.with_file_name("new.jpg")).unwrap();
    set.start_run().unwrap();
    let c = wait(&set, "end", |c| c.run.ended && !c.run.active);
    assert_eq!(c.pictures.len(), 3);
    assert!(c.pictures.iter().all(|p| p.state == State::ToReview));

    // `phr clean --all` deletes the previews
    let id = &c.pictures[0].id;
    std::fs::remove_dir_all(t.path().join("work").join(id)).unwrap();
    for side in [Side::Before, Side::After] {
        assert!(set.thumbnail(id, side).unwrap().len() > 1000);
    }

    // another run was broken off while it made the picture again
    let manifest = t.path().join(format!("manifest/{id}.json"));
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(
        &manifest,
        text.replace("\"status\": \"ok\"", "\"status\": \"incomplete\""),
    )
    .unwrap();
    let events = t.path().join("work/run.events.jsonl");
    let run = "{\"event\":\"run\",\"images\":3,\"time\":\"later\"}\n{\"event\":\"end\"}\n";
    std::fs::write(events, run).unwrap();
    let now = set.changes(c.revision);
    assert_eq!(now.pictures.len(), 1, "{:?}", now.pictures);
    assert_eq!(now.pictures[0].state, State::Waiting);

    let config = format!("work_dir = \"elsewhere\"\n{CONFIG}");
    std::fs::write(t.path().join("config.toml"), config).unwrap();
    assert!(set.start_run().unwrap_err().contains("other folders"));
}

fn run(set: &Set) -> Changes {
    let before = set.changes(0).run.started;
    std::thread::sleep(Duration::from_millis(1100)); // the start is noted in seconds
    set.start_run().unwrap();
    wait(set, "end", |c| {
        c.run.ended && c.run.started != before && !c.run.active
    })
}

/// The results of a picture with their content.
fn results(dir: &Path, path: &str) -> Vec<Vec<u8>> {
    let base = dir.join("output").join(path);
    let files = ["tif", "jpg"].map(|ext| base.with_extension(ext));
    files.iter().map(|f| std::fs::read(f).unwrap()).collect()
}

#[test]
fn decisions_survive_changed_settings_and_a_deleted_cache() {
    let t = tempfile::tempdir().unwrap();
    let dir = t.path();
    let first = set(dir, 5);
    let c = run(&first);
    let p = &c.pictures;
    let (id, version) = (
        |i: usize| p[i].id.as_str(),
        |i: usize| p[i].version.as_deref(),
    );
    let old: Vec<_> = p.iter().map(|p| results(dir, &p.path)).collect();

    // nobody can approve a result they have not seen, or decline without a reason
    let judge = |i, v, version, note| first.judge(id(i), "user", v, version, note);
    assert!(
        judge(0, Verdict::Approved, Some("old"), None)
            .unwrap_err()
            .contains("new result")
    );
    assert!(judge(1, Verdict::Rework, version(1), Some(" ")).is_err());
    judge(0, Verdict::Approved, version(0), None).unwrap();
    judge(1, Verdict::Rework, version(1), Some("too dark")).unwrap();
    judge(2, Verdict::OriginalKept, None, None).unwrap();
    judge(3, Verdict::Approved, version(3), None).unwrap();
    first.reopen(id(3), "user").unwrap();
    let table = |text: &str| text.parse().unwrap();
    assert!(
        first
            .adjust(id(1), "user", table("color = { gama = 1.2 }"), "")
            .is_err()
    );
    first
        .adjust(id(1), "user", table("color = { gamma = 1.3 }"), "too dark")
        .unwrap();
    use State::*;
    let states = |c: &Changes| c.pictures.iter().map(|p| p.state).collect::<Vec<_>>();
    assert_eq!(
        states(&first.changes(0)),
        [Approved, Rework, Waiting, ToReview, ToReview]
    );
    drop(first);

    // another base setting and no cache: everything would be made again
    let config = CONFIG.replace("[steps]", "[steps]\ncolor = { gamma = 1.1 }");
    std::fs::write(dir.join("config.toml"), config).unwrap();
    std::fs::remove_dir_all(dir.join("work")).unwrap();
    let again = open(dir);
    let c = run(&again);
    assert_eq!(c.run.images, 4);
    assert_eq!(
        states(&c),
        [Approved, ToReview, OriginalKept, ToReview, ToReview]
    );
    assert_eq!(c.pictures[1].note.as_deref(), Some("too dark"));
    assert!(c.pictures[1].adjusted && !c.pictures[0].changed_since_approval);
    let new: Vec<_> = c.pictures.iter().map(|p| results(dir, &p.path)).collect();
    assert!(old[0] == new[0], "the approved result was changed");
    assert!((1..5).all(|i| old[i] != new[i]));

    // the kept original only went through the export
    let original = dir.join("Slides 1974").join(&c.pictures[2].path);
    let (original, _) = phr_io::read_image(&original).unwrap();
    let kept = dir
        .join("output")
        .join(&c.pictures[2].path)
        .with_extension("tif");
    let (kept, _) = phr_io::read_image(&kept).unwrap();
    assert_eq!(kept.dims(), original.dims());
    let differs = |x, y| (0..3).any(|i| (kept.px(x, y)[i] - original.px(x, y)[i]).abs() > 1e-4);
    assert!(!(0..100).any(|i| differs(i * 7, i * 5)));
}

#[test]
fn a_decision_does_not_swallow_the_news_of_a_run() {
    let t = tempfile::tempdir().unwrap();
    let set = set(t.path(), 2);
    let c = run(&set);
    let [a, b] = [0, 1].map(|i| &c.pictures[i]);
    let manifest = t.path().join(format!("manifest/{}.json", b.id));
    let text = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(&manifest, text.replacen("\"ok\"", "\"error\"", 1)).unwrap();
    let events = t.path().join("work/run.events.jsonl");
    let mut events = std::fs::File::options().append(true).open(events).unwrap();
    let event = format!(
        "{{\"event\":\"image\",\"id\":\"{}\",\"rel\":\"b\"}}\n",
        b.id
    );
    std::io::Write::write_all(&mut events, event.as_bytes()).unwrap();

    set.judge(&a.id, "user", Verdict::Approved, a.version.as_deref(), None)
        .unwrap();
    let states = |c: Changes| c.pictures.iter().map(|p| p.state).collect::<Vec<_>>();
    assert_eq!(
        states(set.changes(c.revision)),
        [State::Approved, State::Failed]
    );
}

#[test]
fn a_picture_that_a_run_starts_meanwhile_is_not_approved() {
    let t = tempfile::tempdir().unwrap();
    let set = set(t.path(), 1);
    let p = &run(&set).pictures[0];
    let cfg = phr_core::config::Config::load(&t.path().join("config.toml")).unwrap();
    let running = phr_app::control::lock_cache(&cfg.work_dir).unwrap();
    // the run reads the approval with this lock, after it told about the start
    let lock = phr_app::feedback::lock_feedback(&cfg).unwrap();
    std::thread::scope(|s| {
        let verdict =
            s.spawn(|| set.judge(&p.id, "user", Verdict::Approved, p.version.as_deref(), None));
        std::thread::sleep(Duration::from_millis(300));
        let events = t.path().join("work/run.events.jsonl");
        let mut events = std::fs::File::options().append(true).open(events).unwrap();
        let event = serde_json::json!({"event": "stage", "state": "started", "stage": "prepare",
                                       "id": p.id, "rel": p.path});
        std::io::Write::write_all(&mut events, format!("{event}\n").as_bytes()).unwrap();
        // not only dropped: on Linux a process that another test starts has a copy for a moment
        lock.unlock().unwrap();
        assert!(
            verdict
                .join()
                .unwrap()
                .unwrap_err()
                .contains("being restored")
        );
    });
    running.unlock().unwrap();
    assert_eq!(phr_app::feedback::load(&cfg, &p.id).unwrap(), None);
}

#[test]
fn a_decision_can_be_taken_back_without_a_result() {
    let t = tempfile::tempdir().unwrap();
    let set = set(t.path(), 1);
    let id = &set.changes(0).pictures[0].id;
    set.judge(id, "user", Verdict::OriginalKept, None, None)
        .unwrap();
    let p = &set.changes(0).pictures[0];
    assert!(p.version.is_none() && p.decided);
    set.reopen(id, "user").unwrap();
    assert!(!set.changes(0).pictures[0].decided);

    let config = format!("feedback_dir = \"elsewhere\"\n{CONFIG}");
    std::fs::write(t.path().join("config.toml"), config).unwrap();
    assert!(set.start_run().unwrap_err().contains("other folders"));
}
