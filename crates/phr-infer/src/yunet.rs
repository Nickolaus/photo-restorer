//! YuNet face detector (OpenCV Zoo, 2023mar, re-saved with a dynamic input size). Like OpenCV's
//! `FaceDetectorYN`: the whole image in one pass, zero padded to a multiple of 32, BGR 0..255
//! without normalization; strides 8/16/32, score = sqrt(cls * obj), NMS 0.3 (top 5000).

use crate::Result;
use crate::session::{Provider, SessionFactory, SessionSpec};
use crate::tensor::output;
use ort::session::Session;
use ort::value::Tensor;
use phr_core::ports::{Face, FaceDetector, PortResult};
use phr_imaging::buffer::Rgb32;
use std::path::Path;
use std::sync::Mutex;

const NMS: f32 = 0.3;
const TOP_K: usize = 5000;

pub struct Yunet {
    session: Mutex<Session>,
    pub provider: Provider,
    pub notes: Vec<String>,
    fingerprint: String,
}

impl Yunet {
    pub fn open(factory: &SessionFactory, model: &Path, sha256: &str) -> Result<Self> {
        // tiny model with a dynamic input size: CUDA is plenty (TensorRT would rebuild per size)
        let spec = SessionSpec {
            no_tensorrt: true,
            ..Default::default()
        };
        let (session, provider, notes) = factory.open(model, sha256, &spec)?;
        Ok(Self {
            session: Mutex::new(session),
            provider,
            notes,
            fingerprint: format!("yunet:{sha256}"),
        })
    }

    fn run(&self, img: &Rgb32, threshold: f32) -> Result<Vec<Face>> {
        let (planes, pw, ph) = bgr_planes(img);
        let input = Tensor::from_array(([1, 3, ph, pw], planes))?;
        let mut session = self.session.lock().expect("poisoned");
        let outputs = session.run(ort::inputs!["input" => input])?;
        let mut faces = Vec::new();
        for stride in [8, 16, 32] {
            let (cols, rows) = (pw / stride, ph / stride);
            let get = |kind: &str, numbers: usize| {
                output(
                    &outputs,
                    Some(&format!("{kind}_{stride}")),
                    cols * rows * numbers,
                )
            };
            let cells = Cells {
                stride,
                cols,
                class: get("cls", 1)?,
                object: get("obj", 1)?,
                boxes: get("bbox", 4)?,
                landmarks: get("kps", 10)?,
            };
            faces.extend(cells.faces(threshold));
        }
        Ok(faces)
    }
}

/// Planes in BGR order, 0..255 like `cv2.dnn.blobFromImage` of an 8-bit image, and their size.
fn bgr_planes(img: &Rgb32) -> (Vec<f32>, usize, usize) {
    let (w, h) = img.dims();
    let pad = |n: usize| n.max(1).next_multiple_of(32);
    let (pw, ph) = (pad(w), pad(h));
    let mut planes = vec![0f32; 3 * pw * ph];
    for (plane, c) in planes.chunks_exact_mut(pw * ph).zip([2, 1, 0]) {
        for y in 0..h {
            for (out, px) in plane[y * pw..]
                .iter_mut()
                .zip(img.row(y).as_chunks::<3>().0)
            {
                *out = (px[c].clamp(0.0, 1.0) * 255.0).round();
            }
        }
    }
    (planes, pw, ph)
}

/// Raw model output for one stride: a grid of cells, each with at most one face.
struct Cells {
    stride: usize,
    cols: usize,
    class: Vec<f32>,
    object: Vec<f32>,
    boxes: Vec<f32>,
    landmarks: Vec<f32>,
}

impl Cells {
    fn faces(&self, threshold: f32) -> Vec<Face> {
        let stride = self.stride as f32;
        let mut faces = Vec::new();
        for (i, (c, o)) in self.class.iter().zip(&self.object).enumerate() {
            let score = (c.clamp(0.0, 1.0) * o.clamp(0.0, 1.0)).sqrt();
            if score < threshold {
                continue;
            }
            let (row, col) = ((i / self.cols) as f32, (i % self.cols) as f32);
            let b = &self.boxes[i * 4..][..4];
            let k = &self.landmarks[i * 10..][..10];
            let (w, h) = (b[2].exp() * stride, b[3].exp() * stride);
            faces.push(Face {
                x: (col + b[0]) * stride - w / 2.0,
                y: (row + b[1]) * stride - h / 2.0,
                w,
                h,
                landmarks: std::array::from_fn(|n| {
                    [(k[2 * n] + col) * stride, (k[2 * n + 1] + row) * stride]
                }),
                score,
            });
        }
        faces
    }
}

fn iou(a: &Face, b: &Face) -> f32 {
    let ix = (a.x + a.w).min(b.x + b.w) - a.x.max(b.x);
    let iy = (a.y + a.h).min(b.y + b.h) - a.y.max(b.y);
    if ix <= 0.0 || iy <= 0.0 {
        return 0.0;
    }
    let inter = ix * iy;
    inter / (a.w * a.h + b.w * b.h - inter)
}

/// Greedy NMS like `cv::dnn::NMSBoxes`: best first, drop boxes overlapping a kept one.
fn nms(mut faces: Vec<Face>, max_iou: f32, top_k: usize) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    faces.truncate(top_k);
    let mut keep: Vec<Face> = Vec::new();
    for f in faces {
        if keep.iter().all(|k| iou(k, &f) <= max_iou) {
            keep.push(f);
        }
    }
    keep
}

impl FaceDetector for Yunet {
    /// Detect on the image as given (callers scale it to the detection size first).
    fn detect(&self, img: &Rgb32, score_threshold: f32) -> PortResult<Vec<Face>> {
        Ok(nms(self.run(img, score_threshold)?, NMS, TOP_K))
    }
    fn fingerprint(&self) -> String {
        self.fingerprint.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, score: f32) -> Face {
        Face {
            x,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            landmarks: [[0.0; 2]; 5],
            score,
        }
    }

    #[test]
    fn nms_keeps_best_of_overlapping() {
        let faces = vec![face(0.0, 0.8), face(1.0, 0.9), face(50.0, 0.7)];
        assert_eq!(nms(faces, 0.3, 10), [face(1.0, 0.9), face(50.0, 0.7)]);
    }

    #[test]
    fn input_is_padded_bgr() {
        let img = Rgb32::from_fn(33, 2, |x, _| [1.0, 0.5, x as f32 / 255.0]);
        let (p, pw, ph) = bgr_planes(&img);
        assert_eq!((pw, ph, p.len()), (64, 32, 3 * 64 * 32));
        let px = |x: usize, y: usize| [0, 1, 2].map(|c| p[c * 64 * 32 + y * 64 + x]);
        assert_eq!(px(32, 1), [32.0, 128.0, 255.0]);
        assert_eq!((px(33, 1), px(0, 2)), ([0.0; 3], [0.0; 3]));
        let size = |w, h| {
            let (_, pw, ph) = bgr_planes(&Rgb32::new(w, h));
            (pw, ph)
        };
        assert_eq!((size(640, 641), size(0, 0)), ((640, 672), (32, 32)));
    }

    #[test]
    fn a_cell_is_placed_on_the_grid() {
        let mut cells = Cells {
            stride: 16,
            cols: 3,
            class: vec![0.0; 6],
            object: vec![1.0; 6],
            boxes: vec![0.0; 24],
            landmarks: vec![0.0; 60],
        };
        cells.class[5] = 0.81;
        cells.boxes[20..24].copy_from_slice(&[0.5, 0.25, 2f32.ln(), 0.0]);
        cells.landmarks[58] = 0.5;
        let faces = cells.faces(0.5);
        assert_eq!(faces.len(), 1);
        let f = &faces[0];
        // third column, second row
        assert!((f.x - 24.0).abs() < 1e-4 && (f.w - 32.0).abs() < 1e-4);
        assert_eq!((f.y, f.h, f.score), (12.0, 16.0, 0.9));
        assert_eq!(
            (f.landmarks[0], f.landmarks[4]),
            ([32.0, 16.0], [40.0, 16.0])
        );
    }
}
