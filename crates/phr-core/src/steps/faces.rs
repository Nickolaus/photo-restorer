//! Optional face restoration, off by default because a model can change how a person looks: find
//! faces, align each to the 512x512 FFHQ layout, restore it, blend it back with a soft edge.
//!
//! Alignment points and method follow facexlib (MIT, github.com/xinntao/facexlib), which face
//! models such as CodeFormer are used with.

use crate::config::FacesParams;
use crate::metrics::round;
use crate::ports::{Face, FaceDetector, FaceRestorer, PortResult};
use phr_imaging::buffer::{Gray32, Rgb32, py_round};
use phr_imaging::filter::gaussian_blur;
use phr_imaging::geometry::estimate_similarity_lmeds;
use phr_imaging::resize::resize;
use phr_imaging::warp::{Border, Interp, invert_affine, warp_affine};
use serde::Serialize;

pub const VERSION: &str = "4";

/// Side of the aligned crop.
const SIZE: usize = 512;
/// Edge of the aligned crop that is not pasted back.
const MARGIN: usize = 24;

/// Where the five landmarks lie in the aligned crop.
pub const FFHQ_TEMPLATE_512: [[f64; 2]; 5] = [
    [192.98138, 239.94708],
    [318.90277, 240.1936],
    [256.63416, 314.01935],
    [201.26117, 371.41043],
    [313.08905, 371.15118],
];

/// Detect on a copy scaled to `max_edge` (long side); boxes/landmarks in full-image coordinates.
pub fn detect_faces(
    img: &Rgb32,
    det: &dyn FaceDetector,
    max_edge: usize,
    score: f32,
) -> PortResult<Vec<Face>> {
    let (w, h) = img.dims();
    if w == 0 || h == 0 {
        return Ok(Vec::new());
    }
    if max_edge == 0 {
        return Err("faces cannot be detected at size 0".into());
    }
    let s = (max_edge as f64 / w.max(h) as f64).min(1.0);
    let small;
    let src = if s < 1.0 {
        small = resize(
            img,
            py_round(w as f64 * s).max(1) as usize,
            py_round(h as f64 * s).max(1) as usize,
        );
        &small
    } else {
        img
    };
    let mut faces = det.detect(src, score)?;
    // per axis: the reduced size is rounded
    let kx = (w as f64 / src.width() as f64) as f32;
    let ky = (h as f64 / src.height() as f64) as f32;
    for f in &mut faces {
        f.x *= kx;
        f.y *= ky;
        f.w *= kx;
        f.h *= ky;
        for l in &mut f.landmarks {
            l[0] *= kx;
            l[1] *= ky;
        }
        let numbers = [f.x, f.y, f.w, f.h, f.score];
        if !numbers
            .iter()
            .chain(f.landmarks.as_flattened())
            .all(|v| v.is_finite())
        {
            return Err("the face detector returned numbers that are not finite".into());
        }
    }
    Ok(faces)
}

#[derive(Clone, Debug, Serialize)]
pub struct FaceBox {
    #[serde(rename = "box")]
    pub bbox: [i64; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FacesMetrics {
    pub detected: usize,
    pub restored: Vec<FaceBox>,
    pub skipped: Vec<FaceBox>,
}

/// Restore up to `max_faces` faces, the most certain ones first.
pub fn restore(
    img: &Rgb32,
    p: &FacesParams,
    det: &dyn FaceDetector,
    fr: &dyn FaceRestorer,
) -> PortResult<(Rgb32, FacesMetrics)> {
    let mut faces = detect_faces(img, det, p.detect_max_edge, p.score_threshold as f32)?;
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = img.clone();
    let (mut restored, mut skipped) = (vec![], vec![]);
    for f in &faces {
        let size = f.w.max(f.h) as f64;
        let bbox = [f.x, f.y, f.w, f.h].map(|v| py_round(v as f64));
        let reason = if size < p.min_face_px {
            Some("too small")
        } else if size > p.max_face_px {
            Some("large enough already")
        } else if restored.len() >= p.max_faces {
            Some("more than max_faces")
        } else {
            restore_one(img, &mut out, f, p, fr)?
        };
        match reason {
            Some(_) => skipped.push(FaceBox {
                bbox,
                score: None,
                reason,
            }),
            None => restored.push(FaceBox {
                bbox,
                score: Some(round(f.score as f64, 3)),
                reason: None,
            }),
        }
    }
    let detected = faces.len();
    Ok((
        out,
        FacesMetrics {
            detected,
            restored,
            skipped,
        },
    ))
}

/// Restore one face of `img` and blend it into `out`; returns the reason if it was skipped.
fn restore_one(
    img: &Rgb32,
    out: &mut Rgb32,
    f: &Face,
    p: &FacesParams,
    fr: &dyn FaceRestorer,
) -> PortResult<Option<&'static str>> {
    let (w, h) = img.dims();
    let src = f.landmarks.map(|l| l.map(f64::from));
    let aligned = estimate_similarity_lmeds(&src, &FFHQ_TEMPLATE_512)
        .and_then(|m| Some((m, invert_affine(&m)?)))
        // warping back inverts it once more
        .filter(|(_, back)| invert_affine(back).is_some());
    let Some((m, mut back)) = aligned else {
        return Ok(Some("alignment failed"));
    };
    // the part of the image that the crop covers (+ blur margin)
    let side = SIZE as f64;
    let corners = [[0.0, 0.0], [side, 0.0], [0.0, side], [side, side]]
        .map(|[x, y]: [f64; 2]| back.map(|r| r[0] * x + r[1] * y + r[2]));
    let size = f.w.max(f.h) as f64;
    let k = ((size * 0.08) as usize | 1).max(3);
    let pad = k as f64 + 2.0;
    let range = |axis: usize, len: usize| {
        let lo = corners.iter().map(|c| c[axis]).fold(f64::MAX, f64::min) - pad;
        let hi = corners.iter().map(|c| c[axis]).fold(f64::MIN, f64::max) + pad;
        (lo.max(0.0) as usize, (hi.ceil().max(0.0) as usize).min(len))
    };
    let ((x0, x1), (y0, y1)) = (range(0, w), range(1, h));
    if x1 <= x0 || y1 <= y0 {
        return Ok(Some("outside the image"));
    }

    // feathered mask: the crop without its edge, blurred in proportion to the face
    let inside = MARGIN..SIZE - MARGIN;
    let square = Gray32::from_fn(SIZE, SIZE, |x, y| {
        [f32::from(inside.contains(&x) && inside.contains(&y))]
    });
    back[0][2] -= x0 as f64;
    back[1][2] -= y0 as f64;
    let (bw, bh) = (x1 - x0, y1 - y0);
    let mask = warp_affine(&square, &back, bw, bh, Interp::Linear, Border::Zero, None);
    if mask.as_slice().iter().all(|&a| a == 0.0) {
        return Ok(Some("outside the image"));
    }
    let mask = gaussian_blur(&mask, k, 0.0);

    let crop = warp_affine(
        img,
        &m,
        SIZE,
        SIZE,
        Interp::Linear,
        Border::Reflect101,
        None,
    );
    let face = fr.restore(&crop, p.fidelity as f32)?;
    if face.dims() != (SIZE, SIZE) {
        return Err("the face model returned an image of the wrong size".into());
    }
    if !face.as_slice().iter().all(|v| v.is_finite()) {
        return Err("the face model returned values that are not finite".into());
    }
    // mirrored, not black, beyond the crop: a wide blur can reach there
    let patch = warp_affine(
        &face,
        &back,
        bw,
        bh,
        Interp::Lanczos4,
        Border::Reflect101,
        None,
    );
    let blend = p.blend as f32;
    for y in 0..bh {
        let row = &mut out.row_mut(y0 + y)[x0 * 3..x1 * 3];
        for ((o, n), &a) in row
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(patch.row(y).as_chunks::<3>().0)
            .zip(mask.row(y))
        {
            let a = a * blend;
            for c in 0..3 {
                o[c] = o[c] * (1.0 - a) + n[c].clamp(0.0, 1.0) * a;
            }
        }
    }
    Ok(None)
}
