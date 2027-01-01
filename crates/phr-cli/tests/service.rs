//! A user interface at work: `phr-service` with the real `phr` process.

use phr_imaging::buffer::Rgb32;
use phr_service::{Changes, Set, Side, State};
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
