//! Image containers.

use rayon::prelude::*;

/// Interleaved row-major image with `C` channels of `T`.
#[derive(Clone, PartialEq)]
pub struct Image<T, const C: usize> {
    width: usize,
    height: usize,
    data: Vec<T>,
}

impl<T, const C: usize> std::fmt::Debug for Image<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Image<{}, {C}>({}x{})",
            std::any::type_name::<T>(),
            self.width,
            self.height
        )
    }
}

/// RGB, `f32` in `[0, 1]`.
pub type Rgb32 = Image<f32, 3>;
/// RGB, 8 bit.
pub type Rgb8 = Image<u8, 3>;
/// One channel, `f32`.
pub type Gray32 = Image<f32, 1>;
/// One channel, 8 bit.
pub type Gray8 = Image<u8, 1>;
/// Binary mask (`true` = set).
pub type Mask = Image<bool, 1>;

impl<T: Copy + Default + Send + Sync, const C: usize> Image<T, C> {
    /// New image filled with `T::default()`.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![T::default(); width * height * C],
        }
    }

    /// New image filled with one pixel value.
    pub fn filled(width: usize, height: usize, px: [T; C]) -> Self {
        let mut data = Vec::with_capacity(width * height * C);
        for _ in 0..width * height {
            data.extend_from_slice(&px);
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Wrap a buffer; `None` if its length does not match.
    pub fn from_vec(width: usize, height: usize, data: Vec<T>) -> Option<Self> {
        (data.len() == width * height * C).then_some(Self {
            width,
            height,
            data,
        })
    }

    /// Image whose pixels are computed by `f(x, y)` (rows in parallel).
    pub fn from_fn(width: usize, height: usize, f: impl Fn(usize, usize) -> [T; C] + Sync) -> Self {
        let mut img = Self::new(width, height);
        img.data
            .par_chunks_mut((width * C).max(1))
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..width {
                    row[x * C..x * C + C].copy_from_slice(&f(x, y));
                }
            });
        img
    }

    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn dims(&self) -> (usize, usize) {
        (self.width, self.height)
    }
    pub fn len_px(&self) -> usize {
        self.width * self.height
    }
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    #[inline]
    pub fn px(&self, x: usize, y: usize) -> [T; C] {
        let i = (y * self.width + x) * C;
        let mut p = [T::default(); C];
        p.copy_from_slice(&self.data[i..i + C]);
        p
    }

    #[inline]
    pub fn set_px(&mut self, x: usize, y: usize, p: [T; C]) {
        let i = (y * self.width + x) * C;
        self.data[i..i + C].copy_from_slice(&p);
    }

    pub fn row(&self, y: usize) -> &[T] {
        &self.data[y * self.width * C..(y + 1) * self.width * C]
    }

    pub fn row_mut(&mut self, y: usize) -> &mut [T] {
        let w = self.width * C;
        &mut self.data[y * w..(y + 1) * w]
    }

    /// Parallel iterator over mutable rows (with their index).
    pub fn par_rows_mut(&mut self) -> impl IndexedParallelIterator<Item = (usize, &mut [T])> {
        let w = (self.width * C).max(1);
        self.data.par_chunks_mut(w).enumerate()
    }

    /// Copy of the rectangle `[x0, x0+w) x [y0, y0+h)` (must lie inside the image).
    pub fn crop(&self, x0: usize, y0: usize, w: usize, h: usize) -> Self {
        assert!(
            x0 + w <= self.width && y0 + h <= self.height,
            "crop outside image"
        );
        let mut data = Vec::with_capacity(w * h * C);
        for y in y0..y0 + h {
            data.extend_from_slice(&self.row(y)[x0 * C..(x0 + w) * C]);
        }
        Self {
            width: w,
            height: h,
            data,
        }
    }

    /// Paste `src` with its top-left corner at `(x0, y0)` (must fit).
    pub fn paste(&mut self, src: &Self, x0: usize, y0: usize) {
        assert!(
            x0 + src.width <= self.width && y0 + src.height <= self.height,
            "paste outside image"
        );
        for y in 0..src.height {
            let w = src.width * C;
            self.row_mut(y0 + y)[x0 * C..x0 * C + w].copy_from_slice(src.row(y));
        }
    }

    /// Apply `f` to every pixel and produce a new image (possibly of another type/channel count).
    pub fn map<U: Copy + Default + Send + Sync, const D: usize>(
        &self,
        f: impl Fn([T; C]) -> [U; D] + Sync,
    ) -> Image<U, D> {
        let mut out = Image::<U, D>::new(self.width, self.height);
        out.data
            .par_chunks_mut(D * 4096)
            .zip(self.data.par_chunks(C * 4096))
            .for_each(|(o, i)| {
                for (op, ip) in o
                    .as_chunks_mut::<D>()
                    .0
                    .iter_mut()
                    .zip(i.as_chunks::<C>().0)
                {
                    *op = f(*ip);
                }
            });
        out
    }

    /// One channel as its own image.
    pub fn channel(&self, c: usize) -> Image<T, 1> {
        self.map(|p| [p[c]])
    }
}

impl<T: Copy + Default + Send + Sync> Image<T, 1> {
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> T {
        self.data[y * self.width + x]
    }
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, v: T) {
        self.data[y * self.width + x] = v;
    }
}

impl<const C: usize> Image<f32, C> {
    /// Clamp all samples to `[0, 1]` in place.
    pub fn clamp01(&mut self) {
        self.data
            .par_iter_mut()
            .for_each(|v| *v = v.clamp(0.0, 1.0));
    }

    /// Quantize to 8 bit like the Python pipeline: `(clip(v) * 255 + 0.5) as u8`.
    pub fn to_u8(&self) -> Image<u8, C> {
        self.map(|p| p.map(to_u8))
    }

    /// Quantize to 16 bit: `(clip(v) * 65535 + 0.5) as u16`.
    pub fn to_u16(&self) -> Image<u16, C> {
        self.map(|p| p.map(to_u16))
    }
}

impl<const C: usize> Image<u8, C> {
    pub fn to_f32(&self) -> Image<f32, C> {
        self.map(|p| p.map(|v| v as f32 / 255.0))
    }
}

impl<const C: usize> Image<u16, C> {
    pub fn to_f32(&self) -> Image<f32, C> {
        self.map(|p| p.map(|v| v as f32 / 65535.0))
    }
}

impl Mask {
    /// Number of set pixels.
    pub fn count(&self) -> usize {
        self.data.par_iter().filter(|&&b| b).count()
    }
    pub fn any(&self) -> bool {
        self.data.par_iter().any(|&b| b)
    }
    /// Share of set pixels.
    pub fn mean(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.count() as f64 / self.data.len() as f64
        }
    }
    pub fn or_assign(&mut self, other: &Mask) {
        self.data
            .par_iter_mut()
            .zip(other.data.par_iter())
            .for_each(|(a, &b)| *a |= b);
    }
    pub fn and_not(&self, other: &Mask) -> Mask {
        self.zip_with(other, |a, b| a && !b)
    }
    pub fn and(&self, other: &Mask) -> Mask {
        self.zip_with(other, |a, b| a && b)
    }
    pub fn zip_with(&self, other: &Mask, f: impl Fn(bool, bool) -> bool + Sync) -> Mask {
        assert_eq!(self.dims(), other.dims());
        let data = self
            .data
            .par_iter()
            .zip(other.data.par_iter())
            .map(|(&a, &b)| f(a, b))
            .collect();
        Mask {
            width: self.width,
            height: self.height,
            data,
        }
    }
    /// Bounding box `(x0, y0, x1, y1)` (exclusive end) of the set pixels.
    pub fn bbox(&self) -> Option<(usize, usize, usize, usize)> {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for y in 0..self.height {
            let row = self.row(y);
            if let Some(first) = row.iter().position(|&b| b) {
                let last = row.iter().rposition(|&b| b).unwrap_or(first);
                x0 = x0.min(first);
                x1 = x1.max(last + 1);
                y0 = y0.min(y);
                y1 = y + 1;
            }
        }
        (x0 != usize::MAX).then_some((x0, y0, x1, y1))
    }
}

#[inline]
pub fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
pub fn to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

/// OpenCV `BORDER_REFLECT_101` index (`gfedcb|abcdefgh|gfedcba`), valid for any offset.
#[inline]
pub fn reflect101(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let n = n as isize;
    let period = 2 * (n - 1);
    let mut j = i.rem_euclid(period);
    if j >= n {
        j = period - j;
    }
    j as usize
}

/// numpy `pad(mode="symmetric")` / OpenCV `BORDER_REFLECT` index (`fedcba|abcdefgh|hgfedcb`).
#[inline]
pub fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let period = 2 * n;
    let mut j = i.rem_euclid(period);
    if j >= n {
        j = period - 1 - j;
    }
    j as usize
}

/// Python's `round()` (ties to even), used wherever the Python pipeline rounded sizes.
#[inline]
pub fn py_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflections() {
        let r101: Vec<usize> = (-3..8).map(|i| reflect101(i, 5)).collect();
        assert_eq!(r101, vec![3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]);
        let r: Vec<usize> = (-3..8).map(|i| reflect(i, 5)).collect();
        assert_eq!(r, vec![2, 1, 0, 0, 1, 2, 3, 4, 4, 3, 2]);
        assert_eq!(reflect(-1, 1), 0);
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
    }

    #[test]
    fn crop_paste_roundtrip() {
        let img = Rgb32::from_fn(7, 5, |x, y| [x as f32, y as f32, 0.0]);
        let c = img.crop(2, 1, 3, 2);
        assert_eq!(c.px(0, 0), [2.0, 1.0, 0.0]);
        let mut z = Rgb32::new(7, 5);
        z.paste(&c, 2, 1);
        assert_eq!(z.px(4, 2), [4.0, 2.0, 0.0]);
    }
}
