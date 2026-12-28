//! Minimal baseline TIFF writer for 16-bit RGB: Deflate + horizontal predictor, strips of 32
//! rows compressed in parallel (the `tiff` crate compresses serially: ~20x slower at 24 MP),
//! optional ICC profile (tag 34675), resolution tags. Little-endian classic TIFF (< 4 GiB).

use rayon::prelude::*;
use std::io::Write;

const ROWS_PER_STRIP: usize = 32;

pub struct TiffOptions<'a> {
    pub icc: Option<&'a [u8]>,
    /// zlib level 0..9
    pub level: u32,
    pub dpi: f64,
}

/// Encode interleaved RGB u16 samples (`w * h * 3`) into TIFF bytes.
pub fn encode_rgb16(rgb: &[u16], w: usize, h: usize, opt: &TiffOptions) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 || w > u32::MAX as usize || h > u32::MAX as usize {
        return Err(format!("invalid size {w}x{h}"));
    }
    if w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err(format!("{} samples do not fit {w}x{h}", rgb.len()));
    }
    let row = w * 3;
    let level = flate2::Compression::new(opt.level.min(9));
    let strips: Vec<Vec<u8>> = rgb
        .par_chunks(row * ROWS_PER_STRIP)
        .map(|chunk| {
            let mut buf = Vec::with_capacity(chunk.len() * 2);
            for r in chunk.chunks_exact(row) {
                for &v in &r[..3] {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                for i in 3..row {
                    buf.extend_from_slice(&r[i].wrapping_sub(r[i - 3]).to_le_bytes());
                }
            }
            let mut z = flate2::write::ZlibEncoder::new(Vec::with_capacity(buf.len() / 2), level);
            z.write_all(&buf).expect("in-memory write");
            z.finish().expect("in-memory write")
        })
        .collect();
    let total: usize = strips.iter().map(Vec::len).sum::<usize>()
        + opt.icc.map_or(0, <[u8]>::len)
        + 4096
        + strips.len() * 16;
    if total > u32::MAX as usize {
        return Err("image too large for classic TIFF".into());
    }
    let mut out: Vec<u8> = Vec::with_capacity(total);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    let pad = |o: &mut Vec<u8>| {
        if o.len() % 2 == 1 {
            o.push(0)
        }
    };
    let mut offs = Vec::with_capacity(strips.len());
    for s in &strips {
        pad(&mut out);
        offs.push(out.len() as u32);
        out.extend_from_slice(s);
    }
    let counts: Vec<u32> = strips.iter().map(|s| s.len() as u32).collect();
    let blob = |o: &mut Vec<u8>, b: &[u8]| {
        pad(o);
        let p = o.len() as u32;
        o.extend_from_slice(b);
        p
    };
    let bps = blob(&mut out, &[16u8, 0, 16, 0, 16, 0]);
    let n = strips.len() as u32;
    let so = if n == 1 {
        offs[0]
    } else {
        blob(
            &mut out,
            &offs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let sc = if n == 1 {
        counts[0]
    } else {
        blob(
            &mut out,
            &counts
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let dpi = (opt.dpi.max(1.0) * 10000.0).round() as u32;
    let mut rat = Vec::with_capacity(8);
    rat.extend_from_slice(&dpi.to_le_bytes());
    rat.extend_from_slice(&10000u32.to_le_bytes());
    let xres = blob(&mut out, &rat);
    let yres = blob(&mut out, &rat);
    let sw = blob(&mut out, b"photo-restorer\0");
    let icc = opt
        .icc
        .filter(|b| b.len() > 4)
        .map(|b| (blob(&mut out, b), b.len() as u32));
    // (tag, type, count, value-or-offset): ASCII=2 SHORT=3 LONG=4 RATIONAL=5 UNDEFINED=7; sorted by tag
    let mut e: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, w as u32),
        (257, 4, 1, h as u32),
        (258, 3, 3, bps),
        (259, 3, 1, 8),
        (262, 3, 1, 2),
        (273, 4, n, so),
        (277, 3, 1, 3),
        (278, 4, 1, ROWS_PER_STRIP as u32),
        (279, 4, n, sc),
        (282, 5, 1, xres),
        (283, 5, 1, yres),
        (284, 3, 1, 1),
        (296, 3, 1, 2),
        (305, 2, 15, sw),
        (317, 3, 1, 2),
    ];
    if let Some((p, len)) = icc {
        e.push((34675, 7, len, p));
    }
    pad(&mut out);
    let ifd = out.len() as u32;
    out[4..8].copy_from_slice(&ifd.to_le_bytes());
    out.extend_from_slice(&(e.len() as u16).to_le_bytes());
    for (tag, ty, cnt, v) in e {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        // inline SHORT values are left-justified, which little-endian u32 encoding gives
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    Ok(out)
}
