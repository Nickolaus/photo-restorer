//! Drawing on 8-bit RGB canvases: rectangles and labels (8x8 public-domain bitmap font, scaled).

use crate::buffer::Rgb8;
use font8x8::UnicodeFonts;

/// Fill `[x0, x1) x [y0, y1)` (clipped to the canvas).
pub fn fill_rect(img: &mut Rgb8, x0: isize, y0: isize, x1: isize, y1: isize, color: [u8; 3]) {
    let (w, h) = (img.width() as isize, img.height() as isize);
    for y in y0.max(0)..y1.min(h) {
        for x in x0.max(0)..x1.min(w) {
            img.set_px(x as usize, y as usize, color);
        }
    }
}

/// Rectangle outline with opposite corners `(x0, y0)` and `(x1, y1)` (inclusive) and line `thickness`.
pub fn stroke_rect(
    img: &mut Rgb8,
    x0: isize,
    y0: isize,
    x1: isize,
    y1: isize,
    thickness: isize,
    color: [u8; 3],
) {
    let (x0, x1) = (x0.min(x1), x0.max(x1));
    let (y0, y1) = (y0.min(y1), y0.max(y1));
    let t = thickness.max(1);
    let (a, b) = (t / 2, t - t / 2);
    fill_rect(img, x0 - a, y0 - a, x1 + b, y0 + b, color);
    fill_rect(img, x0 - a, y1 - a, x1 + b, y1 + b, color);
    fill_rect(img, x0 - a, y0 - a, x0 + b, y1 + b, color);
    fill_rect(img, x1 - a, y0 - a, x1 + b, y1 + b, color);
}

fn glyph(c: char) -> [u8; 8] {
    font8x8::BASIC_FONTS
        .get(c)
        .or_else(|| font8x8::LATIN_FONTS.get(c))
        .or_else(|| font8x8::BASIC_FONTS.get('?'))
        .unwrap_or([0; 8])
}

/// Size in pixels of `text` at integer `scale` (0 counts as 1, as in [`draw_text`]).
pub fn text_size(text: &str, scale: usize) -> (usize, usize) {
    let scale = scale.max(1);
    (text.chars().count() * 8 * scale, 8 * scale)
}

/// Draw `text` with its top-left corner at `(x, y)`.
pub fn draw_text(img: &mut Rgb8, x: isize, y: isize, text: &str, scale: usize, color: [u8; 3]) {
    let s = scale.max(1) as isize;
    for (k, c) in text.chars().enumerate() {
        let g = glyph(c);
        for (row, bits) in g.iter().enumerate() {
            for col in 0..8 {
                if bits >> col & 1 == 1 {
                    let px = x + (k as isize * 8 + col) * s;
                    let py = y + row as isize * s;
                    fill_rect(img, px, py, px + s, py + s, color);
                }
            }
        }
    }
}

/// White text on a black box in the top-left corner (the review-sheet label style).
pub fn label(img: &mut Rgb8, text: &str, scale: usize) {
    let (tw, th) = text_size(text, scale);
    fill_rect(
        img,
        0,
        0,
        (tw + 12).min(img.width()) as isize,
        (th + 12) as isize,
        [0, 0, 0],
    );
    draw_text(img, 6, 6, text, scale, [255, 255, 255]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corner_order_does_not_matter() {
        let draw = |x0, y0, x1, y1| {
            let mut img = Rgb8::new(12, 10);
            stroke_rect(&mut img, x0, y0, x1, y1, 1, [255; 3]);
            img
        };
        assert_eq!(draw(9, 7, 2, 1).as_slice(), draw(2, 1, 9, 7).as_slice());
    }

    #[test]
    fn scale_zero_counts_as_one() {
        assert_eq!(text_size("abc", 0), (24, 8));
        let draw = |scale| {
            let mut img = Rgb8::filled(60, 30, [9, 9, 9]);
            label(&mut img, "abc", scale);
            img
        };
        assert_eq!(draw(0).as_slice(), draw(1).as_slice());
    }

    #[test]
    fn text_is_drawn_and_clipped() {
        let mut img = Rgb8::new(40, 20);
        label(&mut img, "Ä1", 1);
        assert!(img.as_slice().contains(&255));
        draw_text(
            &mut img,
            35,
            15,
            "long text beyond the edge",
            2,
            [255, 0, 0],
        );
    }
}
