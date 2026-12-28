//! The face step with stand-ins for the two models.

use phr_core::config::FacesParams;
use phr_core::ports::{Face, FaceDetector, FaceRestorer, PortResult};
use phr_core::steps::faces;
use phr_imaging::Rgb32;
use std::sync::Mutex;

/// Returns the given faces and records the size of the image it got.
struct Detector(Vec<Face>, Mutex<Option<(usize, usize)>>);
impl FaceDetector for Detector {
    fn detect(&self, img: &Rgb32, thr: f32) -> PortResult<Vec<Face>> {
        *self.1.lock().unwrap() = Some(img.dims());
        Ok(self.0.iter().filter(|f| f.score >= thr).cloned().collect())
    }
    fn fingerprint(&self) -> String {
        String::new()
    }
}
fn detector(faces: Vec<Face>) -> Detector {
    Detector(faces, Mutex::new(None))
}

struct Restorer<F>(F);
impl<F: Fn(&Rgb32) -> Rgb32 + Send + Sync> FaceRestorer for Restorer<F> {
    fn restore(&self, aligned: &Rgb32, _: f32) -> PortResult<Rgb32> {
        assert_eq!(aligned.dims(), (512, 512));
        Ok((self.0)(aligned))
    }
    fn fingerprint(&self) -> String {
        String::new()
    }
}

/// An upright or tilted face around `(cx, cy)` whose aligned crop covers `side` px of the image.
fn face(cx: f64, cy: f64, side: f64, tilt: f64, score: f32) -> Face {
    let (sin, cos) = tilt.sin_cos();
    let k = side / 512.0;
    let landmarks = faces::FFHQ_TEMPLATE_512.map(|[x, y]| {
        let (dx, dy) = ((x - 256.0) * k, (y - 256.0) * k);
        [
            (cx + cos * dx - sin * dy) as f32,
            (cy + sin * dx + cos * dy) as f32,
        ]
    });
    let size = (side * 0.6) as f32;
    Face {
        x: cx as f32 - size / 2.0,
        y: cy as f32 - size / 2.0,
        w: size,
        h: size,
        landmarks,
        score,
    }
}

fn picture(w: usize, h: usize) -> Rgb32 {
    Rgb32::from_fn(w, h, |x, y| {
        let (x, y) = (x as f32 / 40.0, y as f32 / 40.0);
        [
            0.5 + 0.2 * x.sin(),
            0.5 + 0.2 * y.cos(),
            0.5 + 0.2 * (x + y).sin(),
        ]
    })
}

fn green(_: &Rgb32) -> Rgb32 {
    Rgb32::filled(512, 512, [0.0, 1.0, 0.0])
}

#[test]
fn only_the_face_changes_and_by_the_blend_share() {
    let img = picture(800, 600);
    let p = FacesParams::default();
    let det = detector(vec![face(400.0, 300.0, 200.0, 0.0, 0.9)]);
    let (out, m) = faces::restore(&img, &p, &det, &Restorer(green)).unwrap();
    assert_eq!((m.detected, m.restored.len(), m.skipped.len()), (1, 1, 0));
    let (before, after) = (img.px(400, 300), out.px(400, 300));
    for c in 0..3 {
        let want = before[c] * 0.2 + [0.0, 1.0, 0.0][c] * 0.8;
        assert!((after[c] - want).abs() < 1e-3, "{after:?}");
    }
    for y in 0..600usize {
        for x in 0..800usize {
            if x.abs_diff(400) > 110 || y.abs_diff(300) > 110 {
                assert_eq!(img.px(x, y), out.px(x, y), "changed at {x},{y}");
            }
        }
    }
    // the patch fades out: no visible edge along a row through it
    let step = (280..520)
        .map(|x| (out.px(x + 1, 300)[1] - out.px(x, 300)[1]).abs())
        .fold(0f32, f32::max);
    assert!(step < 0.12, "edge of {step}");
}

#[test]
fn an_unchanged_face_lands_where_it_came_from() {
    let img = picture(700, 700);
    let p = FacesParams {
        blend: 1.0,
        ..Default::default()
    };
    // upright, tilted, and cut off by the image corner
    for f in [
        face(350.0, 350.0, 300.0, 0.0, 0.9),
        face(350.0, 350.0, 300.0, 0.5, 0.9),
        face(60.0, 640.0, 300.0, -0.3, 0.9),
    ] {
        let (out, m) =
            faces::restore(&img, &p, &detector(vec![f]), &Restorer(Rgb32::clone)).unwrap();
        assert_eq!(m.restored.len(), 1);
        let diff = img
            .as_slice()
            .iter()
            .zip(out.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(diff < 0.01, "moved: {diff}");
    }
}

#[test]
fn faces_are_found_on_a_reduced_copy() {
    let det = detector(vec![face(50.0, 40.0, 40.0, 0.0, 0.9)]);
    let found = faces::detect_faces(&picture(1000, 500), &det, 250, 0.5).unwrap();
    assert_eq!(*det.1.lock().unwrap(), Some((250, 125)));
    let (f, small) = (&found[0], &det.0[0]);
    assert_eq!(
        (f.x, f.y, f.w),
        (small.x * 4.0, small.y * 4.0, small.w * 4.0)
    );
    assert_eq!(f.landmarks[2][0], small.landmarks[2][0] * 4.0);
}

#[test]
fn a_rounded_reduced_size_does_not_move_faces() {
    // 1000 x 100 becomes 3 x 1: the height shrinks by 100, not by 333
    let mut f = face(1.5, 0.5, 1.0, 0.0, 0.9);
    (f.y, f.h) = (0.25, 0.5);
    f.landmarks[2] = [1.5, 0.5];
    let det = detector(vec![f]);
    let found = faces::detect_faces(&picture(1000, 100), &det, 3, 0.5).unwrap();
    assert_eq!(*det.1.lock().unwrap(), Some((3, 1)));
    assert_eq!((found[0].y, found[0].h), (25.0, 50.0));
    let [x, y] = found[0].landmarks[2];
    assert!(
        (x - 500.0).abs() < 0.01 && (y - 50.0).abs() < 0.01,
        "{x},{y}"
    );
}

#[test]
fn landmarks_in_one_spot_are_skipped() {
    let mut f = face(300.0, 300.0, 200.0, 0.0, 0.9);
    f.landmarks = faces::FFHQ_TEMPLATE_512.map(|l| l.map(|v| ((v - 256.0) * 1e-7 + 1.0) as f32));
    let img = picture(600, 600);
    let p = FacesParams::default();
    let (out, m) = faces::restore(&img, &p, &detector(vec![f]), &Restorer(green)).unwrap();
    assert!(out == img);
    assert_eq!(m.skipped[0].reason, Some("alignment failed"));
}

#[test]
fn skipped_faces_do_not_use_up_places() {
    let img = picture(1500, 600);
    let p = FacesParams {
        max_faces: 1,
        ..Default::default()
    };
    let det = detector(vec![
        face(100.0, 100.0, 40.0, 0.0, 0.99),   // too small
        face(700.0, 300.0, 1400.0, 0.0, 0.98), // large enough already
        face(400.0, 300.0, 200.0, 0.0, 0.9),
        face(1000.0, 300.0, 200.0, 0.0, 0.8), // one too many
    ]);
    let (_, m) = faces::restore(&img, &p, &det, &Restorer(green)).unwrap();
    assert_eq!(m.restored.len(), 1);
    assert_eq!(m.restored[0].bbox[0], 340);
    // every face is accounted for
    assert_eq!(m.detected, m.restored.len() + m.skipped.len());
    assert!(m.skipped.iter().all(|f| f.reason.is_some()));
}

#[test]
fn a_face_outside_the_image_is_skipped() {
    let img = picture(300, 300);
    let det = detector(vec![face(-900.0, 100.0, 200.0, 0.0, 0.9)]);
    let (out, m) = faces::restore(&img, &FacesParams::default(), &det, &Restorer(green)).unwrap();
    assert!(out == img);
    assert_eq!((m.restored.len(), m.skipped.len()), (0, 1));
}

#[test]
fn a_face_just_outside_the_image_does_not_use_up_a_place() {
    let p = FacesParams {
        max_faces: 1,
        ..Default::default()
    };
    // the crop ends 3 px left of the image, its blur margin reaches in
    let det = detector(vec![
        face(-103.0, 300.0, 200.0, 0.0, 0.9),
        face(400.0, 300.0, 200.0, 0.0, 0.8),
    ]);
    let (_, m) = faces::restore(&picture(800, 600), &p, &det, &Restorer(green)).unwrap();
    assert_eq!(m.skipped[0].reason, Some("outside the image"));
    assert_eq!(m.restored[0].bbox[0], 340);
}

#[test]
fn a_box_much_larger_than_the_landmarks_does_not_darken_the_surroundings() {
    let mut f = face(400.0, 300.0, 200.0, 0.0, 0.9);
    (f.x, f.y, f.w, f.h) = (100.0, 0.0, 600.0, 600.0);
    let white = Rgb32::filled(800, 600, [1.0; 3]);
    let p = FacesParams::default();
    let (out, m) = faces::restore(&white, &p, &detector(vec![f]), &Restorer(Rgb32::clone)).unwrap();
    assert_eq!(m.restored.len(), 1);
    let darkest = out.as_slice().iter().copied().fold(1f32, f32::min);
    assert!(darkest > 0.999, "{darkest}");
}

#[test]
fn a_broken_model_result_is_an_error() {
    let img = picture(600, 600);
    let p = FacesParams::default();
    let good = || detector(vec![face(300.0, 300.0, 200.0, 0.0, 0.9)]);
    let small = Restorer(|_: &Rgb32| Rgb32::new(256, 256));
    assert!(faces::restore(&img, &p, &good(), &small).is_err());
    let nan = Restorer(|_: &Rgb32| Rgb32::filled(512, 512, [f32::NAN; 3]));
    assert!(faces::restore(&img, &p, &good(), &nan).is_err());
    let mut f = face(300.0, 300.0, 200.0, 0.0, 0.9);
    f.landmarks[1][0] = f32::NAN;
    assert!(faces::detect_faces(&img, &detector(vec![f.clone()]), 2048, 0.5).is_err());
    f.landmarks[1][0] = 0.0;
    f.w = f32::INFINITY;
    assert!(faces::detect_faces(&img, &detector(vec![f.clone()]), 2048, 0.5).is_err());
    // too large only after scaling back
    f.w = f32::MAX;
    assert!(faces::detect_faces(&img, &detector(vec![f]), 100, 0.5).is_err());
    assert!(faces::detect_faces(&img, &detector(vec![]), 0, 0.5).is_err());
}

#[test]
fn an_empty_image_has_no_faces() {
    let det = detector(vec![]);
    let (out, m) = faces::restore(
        &Rgb32::new(0, 0),
        &FacesParams::default(),
        &det,
        &Restorer(green),
    )
    .unwrap();
    assert_eq!((out.dims(), m.detected), ((0, 0), 0));
    assert!(
        det.1.lock().unwrap().is_none(),
        "the model saw an empty image"
    );
}
