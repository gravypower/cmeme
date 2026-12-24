//! Face alignment, masks and paste-back.

use crate::img::{Img, Mask, to_u8};

pub type Points = [[f32; 2]; 5];
/// x1, y1, x2, y2
pub type Rect = [f32; 4];

/// 5-point landmark templates (left eye, right eye, nose, left mouth, right
/// mouth) normalised to a unit square.
pub const ARCFACE_112_V1: Points = [
    [0.35473214, 0.45658929], [0.64526786, 0.45658929], [0.50000000, 0.61154464],
    [0.37913393, 0.77687500], [0.62086607, 0.77687500],
];
pub const ARCFACE_112_V2: Points = [
    [0.34191607, 0.46157411], [0.65653393, 0.45983393], [0.50022500, 0.64050536],
    [0.37097589, 0.82469196], [0.63151696, 0.82325089],
];
pub const ARCFACE_128: Points = [
    [0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
    [0.38710391, 0.72160547], [0.61507734, 0.72034453],
];
pub const FFHQ_512: Points = [
    [0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
    [0.39308822, 0.72541100], [0.61150205, 0.72490465],
];

/// Where a face sits inside an ffhq_512-aligned crop (unit coordinates):
/// roughly hairline to chin, cheek to cheek.
pub const FFHQ_FACE_RECT: Rect = [0.22, 0.20, 0.78, 0.92];

/// 2×3 affine matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [[f64; 3]; 2]);

impl Affine {
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let [a, b] = self.0;
        (a[0] * x + a[1] * y + a[2], b[0] * x + b[1] * y + b[2])
    }

    pub fn invert(&self) -> Self {
        let [[a, b, tx], [c, d, ty]] = self.0;
        let det = a * d - b * c;
        // Degenerate landmarks: map everything to one point rather than to NaN.
        let k = if det == 0.0 { 0.0 } else { 1.0 / det };
        let (ia, ib, ic, id) = (d * k, -b * k, -c * k, a * k);
        Self([[ia, ib, -(ia * tx + ib * ty)], [ic, id, -(ic * tx + id * ty)]])
    }
}

pub fn scaled(template: &Points, size: usize) -> Points {
    template.map(|p| p.map(|v| v * size as f32))
}

/// Least-squares similarity transform (rotation, scale, shift) mapping src → dst.
pub fn estimate_similarity(src: &Points, dst: &Points) -> Affine {
    let mean = |pts: &Points, axis: usize| pts.iter().map(|p| f64::from(p[axis])).sum::<f64>() / 5.0;
    let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
    let (mut dot, mut cross, mut norm) = (0.0, 0.0, 0.0);
    for (s, d) in src.iter().zip(dst) {
        let (px, py) = (f64::from(s[0]) - sx, f64::from(s[1]) - sy);
        let (qx, qy) = (f64::from(d[0]) - dx, f64::from(d[1]) - dy);
        dot += px * qx + py * qy;
        cross += px * qy - py * qx;
        norm += px * px + py * py;
    }
    let norm = norm.max(f64::MIN_POSITIVE);
    let (a, b) = (dot / norm, cross / norm);
    Affine([[a, -b, dx - (a * sx - b * sy)], [b, a, dy - (b * sx + a * sy)]])
}

/// What a warp reads outside the source image.
#[derive(Clone, Copy)]
enum Border {
    Replicate,
    Zero,
}

/// Bilinear warp; `m` maps source → destination coordinates.
fn warp<const CH: usize>(
    (sw, sh): (usize, usize), at: impl Fn(usize) -> f32, m: &Affine, (dw, dh): (usize, usize), border: Border,
) -> Vec<f32> {
    let inv = m.invert();
    let (max_x, max_y) = (sw as i64 - 1, sh as i64 - 1);
    let mut out = Vec::with_capacity(dw * dh * CH);
    for y in 0..dh {
        for x in 0..dw {
            let (sx, sy) = inv.apply(x as f64, y as f64);
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = ((sx - x0) as f32, (sy - y0) as f32);
            // The float → int cast saturates, so far-away points stay in range.
            let (x0, y0) = ((x0 as i64).clamp(-2, max_x + 2), (y0 as i64).clamp(-2, max_y + 2));
            for c in 0..CH {
                let v = |x: i64, y: i64| {
                    let inside = (0..=max_x).contains(&x) && (0..=max_y).contains(&y);
                    if !inside && matches!(border, Border::Zero) {
                        return 0.0;
                    }
                    let (x, y) = (x.clamp(0, max_x) as usize, y.clamp(0, max_y) as usize);
                    at((y * sw + x) * CH + c)
                };
                let top = v(x0, y0) * (1.0 - fx) + v(x0 + 1, y0) * fx;
                let bottom = v(x0, y0 + 1) * (1.0 - fx) + v(x0 + 1, y0 + 1) * fx;
                out.push(top * (1.0 - fy) + bottom * fy);
            }
        }
    }
    out
}

pub fn warp_img(img: &Img, m: &Affine, w: usize, h: usize) -> Img {
    let data = warp::<3>((img.w, img.h), |i| f32::from(img.data[i]), m, (w, h), Border::Replicate);
    Img { w, h, data: data.into_iter().map(to_u8).collect() }
}

/// Align a face to `template` at `size`×`size`. Returns the crop and frame → crop matrix.
pub fn warp_face(img: &Img, kps: &Points, template: &Points, size: usize) -> (Img, Affine) {
    let m = estimate_similarity(kps, &scaled(template, size));
    (warp_img(img, &m, size, size), m)
}

/// Square mask with soft edges so the pasted crop fades into the frame.
pub fn box_mask(size: usize) -> Mask {
    let blur_px = (size as f64 * 0.5 * 0.3) as usize;
    let edge = (blur_px / 2).max(1);
    let inside = |v: usize| (edge..size.saturating_sub(edge)).contains(&v);
    let data = (0..size * size)
        .map(|i| f32::from(u8::from(inside(i % size) && inside(i / size))))
        .collect();
    let mask = Mask { w: size, h: size, data };
    if blur_px > 0 { mask.blur(blur_px as f64 * 0.25) } else { mask }
}

/// Soft ellipse inscribed in `rect` (unit coordinates) of a size×size crop.
pub fn ellipse_mask(size: usize, rect: Rect) -> Mask {
    const FEATHER: f64 = 0.06;
    let [x1, y1, x2, y2] = rect.map(|v| f64::from(v) * size as f64);
    let (cx, cy) = (((x1 + x2) / 2.0).floor(), ((y1 + y2) / 2.0).floor());
    let rx = ((x2 - x1) / 2.0 * (1.0 - FEATHER)).floor();
    let ry = ((y2 - y1) / 2.0 * (1.0 - FEATHER)).floor();
    let data = (0..size * size)
        .map(|i| {
            let (dx, dy) = (((i % size) as f64 - cx) / rx, ((i / size) as f64 - cy) / ry);
            if dx * dx + dy * dy <= 1.0 { 1.0 } else { 0.0 }
        })
        .collect();
    Mask { w: size, h: size, data }.blur(size as f64 * FEATHER)
}

/// Blend `crop` (in the space of matrix `m`) back into `frame` using `mask`.
/// Only the region of the frame the crop lands on is touched.
pub fn paste_back(frame: &mut Img, crop: &Img, mask: &Mask, m: &Affine) {
    let inv = m.invert();
    let (cw, ch) = (crop.w as f64, crop.h as f64);
    let corners = [(0.0, 0.0), (cw, 0.0), (cw, ch), (0.0, ch)].map(|(x, y)| inv.apply(x, y));
    let min = |f: fn(&(f64, f64)) -> f64| corners.iter().map(f).fold(f64::INFINITY, f64::min);
    let max = |f: fn(&(f64, f64)) -> f64| corners.iter().map(f).fold(f64::NEG_INFINITY, f64::max);
    let x1 = (min(|p| p.0).floor() - 1.0).max(0.0);
    let y1 = (min(|p| p.1).floor() - 1.0).max(0.0);
    let x2 = (max(|p| p.0).ceil() + 1.0).min(frame.w as f64);
    let y2 = (max(|p| p.1).ceil() + 1.0).min(frame.h as f64);
    if x2 <= x1 || y2 <= y1 {
        return;
    }
    // Shift the inverse transform so it renders straight into that region.
    let mut to_roi = inv;
    to_roi.0[0][2] -= x1;
    to_roi.0[1][2] -= y1;
    let (w, h) = ((x2 - x1) as usize, (y2 - y1) as usize);
    let (x1, y1) = (x1 as usize, y1 as usize);
    let warped = warp_img(crop, &to_roi, w, h);
    let alpha = warp::<1>((mask.w, mask.h), |i| mask.data[i], &to_roi, (w, h), Border::Zero);
    for y in 0..h {
        for x in 0..w {
            let a = alpha[y * w + x].clamp(0.0, 1.0);
            let (from, to) = ((y * w + x) * 3, ((y1 + y) * frame.w + x1 + x) * 3);
            for c in 0..3 {
                let old = f32::from(frame.data[to + c]);
                frame.data[to + c] = to_u8(a * f32::from(warped.data[from + c]) + (1.0 - a) * old);
            }
        }
    }
}

/// Scale + translate fitting rect `src` into `dst`, centred. The aspect ratio
/// may bend by up to 1.25× so a drawn box is mostly filled without squashing
/// the face beyond recognition.
pub fn rect_to_rect(src: Rect, dst: Rect) -> Affine {
    const MAX_STRETCH: f64 = 1.25;
    let (src, dst) = (src.map(f64::from), dst.map(f64::from));
    let mut sx = (dst[2] - dst[0]) / (src[2] - src[0]);
    let mut sy = (dst[3] - dst[1]) / (src[3] - src[1]);
    if sx > sy * MAX_STRETCH {
        sx = sy * MAX_STRETCH;
    } else if sy > sx * MAX_STRETCH {
        sy = sx * MAX_STRETCH;
    }
    let tx = (dst[0] + dst[2]) / 2.0 - sx * (src[0] + src[2]) / 2.0;
    let ty = (dst[1] + dst[3]) / 2.0 - sy * (src[1] + src[3]) / 2.0;
    Affine([[sx, 0.0, tx], [0.0, sy, ty]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_recovers_known_transform() {
        let src = scaled(&ARCFACE_128, 128);
        let (sin, cos) = 0.3f64.sin_cos();
        let want = Affine([[1.7 * cos, -1.7 * sin, 40.0], [1.7 * sin, 1.7 * cos, -12.0]]);
        let dst = src.map(|p| {
            let (x, y) = want.apply(p[0].into(), p[1].into());
            [x as f32, y as f32]
        });
        let got = estimate_similarity(&src, &dst);
        for (g, w) in got.0.iter().flatten().zip(want.0.iter().flatten()) {
            assert!((g - w).abs() < 1e-3, "{got:?}");
        }
    }

    #[test]
    fn paste_back_only_touches_the_face() {
        let mut frame = Img::filled(400, 300, [7, 80, 160]);
        let before = frame.clone();
        let kps = scaled(&ARCFACE_128, 90).map(|p| [p[0] + 150.0, p[1] + 100.0]);
        let (crop, m) = warp_face(&frame, &kps, &ARCFACE_128, 128);
        paste_back(&mut frame, &Img::filled(crop.w, crop.h, [255; 3]), &box_mask(128), &m);
        assert_eq!(frame.data[..40 * 400 * 3], before.data[..40 * 400 * 3]);
        assert!(frame.px(195, 145).iter().all(|&v| v > 250));
    }

    #[test]
    fn paste_back_outside_the_frame_is_a_noop() {
        let mut frame = Img::filled(50, 50, [0; 3]);
        let m = Affine([[1.0, 0.0, -500.0], [0.0, 1.0, -500.0]]);
        paste_back(&mut frame, &Img::filled(32, 32, [255; 3]), &box_mask(32), &m);
        assert_eq!(frame, Img::filled(50, 50, [0; 3]));
    }

    #[test]
    fn rect_to_rect_limits_stretch() {
        let m = rect_to_rect([0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 100.0, 20.0]).0;
        assert_eq!((m[1][1], m[0][0]), (2.0, 2.5));
        assert_eq!(m[0][2] + m[0][0] * 5.0, 50.0);
    }
}
