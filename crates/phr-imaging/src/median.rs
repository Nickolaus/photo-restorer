//! Constant-time median filter (Perreault & Hébert 2007, with Huang's running median).
//!
//! Matches `cv2.medianBlur(u8, k)` bit for bit (replicated border), any odd `k` up to 255.
//! Parallel over stripes of rows; each stripe keeps one 256-bin histogram per column.

use crate::buffer::Gray8;
use rayon::prelude::*;

pub fn median_blur(src: &Gray8, k: usize) -> Gray8 {
    assert!(
        k % 2 == 1 && k <= 255,
        "median kernel must be odd and <= 255"
    );
    let (w, h) = src.dims();
    let data = median_ct(src.as_slice(), w, h, k);
    Gray8::from_vec(w, h, data).expect("size")
}

fn median_ct(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    let r = (k / 2) as isize;
    let half = ((k * k) / 2) as u32; // the median is the smallest m with count(<= m) > half
    let clamp = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let mut dst = vec![0u8; w * h];
    if w == 0 || h == 0 {
        return dst;
    }
    const STRIPE: usize = 32;
    dst.par_chunks_mut(w * STRIPE)
        .enumerate()
        .for_each(|(si, out)| {
            let y0 = si * STRIPE;
            let rows = out.len() / w;
            let mut col = vec![[0u16; 256]; w];
            for dy in -r..=r {
                let row = &src[clamp(y0 as isize + dy, h) * w..][..w];
                for (x, &v) in row.iter().enumerate() {
                    col[x][v as usize] += 1;
                }
            }
            for ry in 0..rows {
                let y = y0 + ry;
                if ry > 0 {
                    let sub = &src[clamp(y as isize - r - 1, h) * w..][..w];
                    let add = &src[clamp(y as isize + r, h) * w..][..w];
                    for x in 0..w {
                        col[x][sub[x] as usize] -= 1;
                        col[x][add[x] as usize] += 1;
                    }
                }
                let mut hist = [0u16; 256];
                for dx in -r..=r {
                    let c = &col[clamp(dx, w)];
                    for i in 0..256 {
                        hist[i] = hist[i].wrapping_add(c[i]);
                    }
                }
                let (mut m, mut lt) = (0usize, 0u32);
                while lt + hist[m] as u32 <= half {
                    lt += hist[m] as u32;
                    m += 1;
                }
                let orow = &mut out[ry * w..][..w];
                orow[0] = m as u8;
                for x in 1..w {
                    let a = &col[clamp(x as isize + r, w)];
                    let s = &col[clamp(x as isize - r - 1, w)];
                    for i in 0..256 {
                        hist[i] = hist[i].wrapping_add(a[i]).wrapping_sub(s[i]);
                    }
                    let mut dlt: i32 = 0;
                    for i in 0..m {
                        dlt += a[i] as i32 - s[i] as i32;
                    }
                    lt = (lt as i32 + dlt) as u32;
                    while lt > half {
                        m -= 1;
                        lt -= hist[m] as u32;
                    }
                    while lt + hist[m] as u32 <= half {
                        lt += hist[m] as u32;
                        m += 1;
                    }
                    orow[x] = m as u8;
                }
            }
        });
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn naive(src: &Gray8, k: usize) -> Gray8 {
        let (w, h) = src.dims();
        let r = (k / 2) as isize;
        Gray8::from_fn(w, h, |x, y| {
            let mut v = Vec::with_capacity(k * k);
            for dy in -r..=r {
                for dx in -r..=r {
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    v.push(src.get(xx, yy));
                }
            }
            v.sort_unstable();
            [v[v.len() / 2]]
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(40))]
        #[test]
        fn equals_naive(w in 1usize..40, h in 1usize..70, k in prop::sample::select(vec![1usize, 3, 5, 9, 21]), seed in any::<u64>()) {
            let mut s = seed | 1;
            let data: Vec<u8> = (0..w * h).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s % 256) as u8 }).collect();
            let img = Gray8::from_vec(w, h, data).unwrap();
            prop_assert_eq!(median_blur(&img, k), naive(&img, k));
        }
    }
}
