//! Image buffers and the few filters the pipeline needs, matching OpenCV's
//! pixel conventions (half-pixel centres when resizing, reflect-101 blurs).

use std::io::Cursor;

use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageFormat, ImageReader};

use crate::error::{Result, invalid};

pub const MAX_PIXELS: u64 = 36_000_000;

/// Interleaved 8-bit RGB.
#[derive(Clone, Debug, PartialEq)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// Single-channel float image, usually a 0–1 mask.
#[derive(Clone, Debug)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl Img {
    pub fn filled(w: usize, h: usize, rgb: [u8; 3]) -> Self {
        Self { w, h, data: rgb.repeat(w * h) }
    }

    pub fn px(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    /// Decode a JPEG, PNG or WebP. The size limit is applied to the header,
    /// before any pixels are decoded.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        const UNREADABLE: &str = "Could not decode image — make sure it is a valid JPEG, PNG or WebP.";
        let Ok(reader) = ImageReader::new(Cursor::new(bytes)).with_guessed_format() else {
            return invalid(UNREADABLE);
        };
        if !matches!(reader.format(), Some(ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::WebP)) {
            return invalid(UNREADABLE);
        }
        let Ok(mut decoder) = reader.into_decoder() else {
            return invalid(UNREADABLE);
        };
        let (w, h) = decoder.dimensions();
        if u64::from(w) * u64::from(h) > MAX_PIXELS {
            return invalid("Image is too large (max 36 megapixels).");
        }
        let orientation = decoder.orientation().ok();
        let Ok(mut image) = DynamicImage::from_decoder(decoder) else {
            return invalid(UNREADABLE);
        };
        if let Some(orientation) = orientation {
            image.apply_orientation(orientation);
        }
        let rgb = image.into_rgb8();
        Ok(Self { w: rgb.width() as usize, h: rgb.height() as usize, data: rgb.into_raw() })
    }

    pub fn encode_png(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive)
            .write_image(&self.data, self.w as u32, self.h as u32, ExtendedColorType::Rgb8)?;
        Ok(out)
    }

    pub fn resize(&self, w: usize, h: usize) -> Self {
        let data = resize::<3>(self.w, self.h, |i| f32::from(self.data[i]), w, h);
        Self { w, h, data: data.into_iter().map(to_u8).collect() }
    }

    /// OpenCV's fixed-point BT.601 luma.
    pub fn to_gray(&self) -> Vec<u8> {
        self.data
            .chunks_exact(3)
            .map(|p| {
                let (r, g, b) = (u32::from(p[0]), u32::from(p[1]), u32::from(p[2]));
                ((r * 9798 + g * 19235 + b * 3735 + (1 << 14)) >> 15) as u8
            })
            .collect()
    }
}

impl Mask {
    pub fn resize(&self, w: usize, h: usize) -> Self {
        Self { w, h, data: resize::<1>(self.w, self.h, |i| self.data[i], w, h) }
    }

    /// Gaussian blur with OpenCV's automatic kernel size for float images.
    pub fn blur(&self, sigma: f64) -> Self {
        let size = (sigma * 8.0 + 1.0).round_ties_even() as usize | 1;
        let radius = (size / 2) as i64;
        let mut kernel: Vec<f32> =
            (-radius..=radius).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp() as f32).collect();
        let total: f32 = kernel.iter().sum();
        kernel.iter_mut().for_each(|k| *k /= total);

        // Both passes add up whole weighted rows, which vectorises well.
        let add = |out: &mut [f32], row: &[f32], k: f32| out.iter_mut().zip(row).for_each(|(o, v)| *o += k * v);
        let mut rows = vec![0.0; self.data.len()];
        let mut padded = vec![0.0; self.w + size - 1];
        for (row, out) in self.data.chunks_exact(self.w).zip(rows.chunks_exact_mut(self.w)) {
            for (v, x) in padded.iter_mut().zip(-radius..) {
                *v = row[reflect(x, self.w)];
            }
            for (i, k) in kernel.iter().enumerate() {
                add(out, &padded[i..i + self.w], *k);
            }
        }
        let mut data = vec![0.0; rows.len()];
        for (y, out) in data.chunks_exact_mut(self.w).enumerate() {
            for (k, offset) in kernel.iter().zip(-radius..) {
                let from = reflect(y as i64 + offset, self.h) * self.w;
                add(out, &rows[from..from + self.w], *k);
            }
        }
        Self { w: self.w, h: self.h, data }
    }
}

/// Round half to even and saturate, like OpenCV and NumPy.
pub fn to_u8(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// Reflect-101 border index: `dcb|abcd|cba`.
pub fn reflect(i: i64, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let period = 2 * (len as i64 - 1);
    let i = i.rem_euclid(period);
    i.min(period - i) as usize
}

/// Bilinear resize. `at` reads a flat sample index of a `CH`-channel image.
pub fn resize<const CH: usize>(
    sw: usize, sh: usize, at: impl Fn(usize) -> f32, dw: usize, dh: usize,
) -> Vec<f32> {
    let axis = |src: usize, dst: usize| -> Vec<(usize, usize, f32)> {
        let scale = src as f64 / dst as f64;
        (0..dst)
            .map(|i| {
                let pos = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (src - 1) as f64);
                let lo = pos.floor() as usize;
                (lo, (lo + 1).min(src - 1), (pos - lo as f64) as f32)
            })
            .collect()
    };
    let (xs, ys) = (axis(sw, dw), axis(sh, dh));
    let mut out = Vec::with_capacity(dw * dh * CH);
    for &(y0, y1, fy) in &ys {
        for &(x0, x1, fx) in &xs {
            for c in 0..CH {
                let v = |x: usize, y: usize| at((y * sw + x) * CH + c);
                let top = v(x0, y0) + (v(x1, y0) - v(x0, y0)) * fx;
                let bottom = v(x0, y1) + (v(x1, y1) - v(x0, y1)) * fx;
                out.push(top + (bottom - top) * fy);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_mirrors_without_repeating_the_edge() {
        let got: Vec<_> = (-3..7).map(|i| reflect(i, 4)).collect();
        assert_eq!(got, [3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        assert_eq!(reflect(-9, 1), 0);
    }

    #[test]
    fn blur_and_resize_keep_flat_images_flat() {
        let mask = Mask { w: 9, h: 7, data: vec![0.5; 63] };
        assert!(mask.blur(3.0).data.iter().all(|v| (v - 0.5).abs() < 1e-6));
        assert_eq!(Img::filled(10, 6, [1, 2, 3]).resize(33, 4), Img::filled(33, 4, [1, 2, 3]));
    }

    #[test]
    fn decode_rejects_garbage_and_oversized_headers() {
        assert!(Img::decode(b"not an image").is_err());
        assert!(Img::decode(b"").is_err());
        // A valid 7000×7000 header with no usable pixel data behind it.
        let mut png = Img::filled(1, 1, [0; 3]).encode_png().unwrap();
        png[16..20].copy_from_slice(&7000u32.to_be_bytes());
        png[20..24].copy_from_slice(&7000u32.to_be_bytes());
        let crc = crc32fast::hash(&png[12..29]);
        png[29..33].copy_from_slice(&crc.to_be_bytes());
        assert!(Img::decode(&png).unwrap_err().to_string().contains("too large"));
    }

    #[test]
    fn png_round_trips() {
        let img = Img { w: 2, h: 1, data: vec![1, 2, 3, 250, 0, 9] };
        assert_eq!(Img::decode(&img.encode_png().unwrap()).unwrap(), img);
    }
}
