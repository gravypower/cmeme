//! Marks results as AI-edited: a visible badge plus machine-readable metadata.

use anyhow::Result;
use image::imageops::{self, FilterType};

use crate::img::{Img, to_u8};

/// White-on-black "AI-edited" lettering, used as a coverage mask.
const TEXT: &[u8] = include_bytes!("../assets/ai-edited.png");

/// IPTC's standard term for a photo partly altered by a generative model.
const XMP: &str = concat!(
    r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">"#,
    r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">"#,
    r#"<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/""#,
    r#" Iptc4xmpExt:DigitalSourceType="#,
    r#""http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"/>"#,
    "</rdf:RDF></x:xmpmeta>"
);

/// Draw the badge in the bottom-right corner, sized relative to the image.
pub fn add_badge(img: &mut Img) -> Result<()> {
    let text = image::load_from_memory(TEXT)?.into_luma8();
    let aspect = f64::from(text.width()) / f64::from(text.height());
    // Never wider than 80% of the image, however small it is.
    let height = (img.w.min(img.h) as f64 * 0.03).max(10.0).min(img.w as f64 * 0.8 / aspect);
    let (tw, th) = (((height * aspect) as usize).max(1), (height as usize).max(1));
    let text = imageops::resize(&text, tw as u32, th as u32, FilterType::Triangle);
    let pad = (th / 2).max(2);
    let x1 = img.w.saturating_sub(tw + 2 * pad);
    let y1 = img.h.saturating_sub(th + 2 * pad);
    for y in y1..img.h {
        for x in x1..img.w {
            let (tx, ty) = ((x - x1).wrapping_sub(pad), (y - y1).wrapping_sub(pad));
            let ink = if tx < tw && ty < th { f32::from(text.get_pixel(tx as u32, ty as u32)[0]) / 255.0 } else { 0.0 };
            let i = (y * img.w + x) * 3;
            for v in &mut img.data[i..i + 3] {
                *v = to_u8(f32::from(*v) * 0.35 * (1.0 - ink) + 255.0 * ink);
            }
        }
    }
    Ok(())
}

/// Insert the XMP packet as an iTXt chunk straight after the PNG header.
pub fn add_metadata(png: &[u8]) -> Vec<u8> {
    const HEADER_END: usize = 8 + 25; // signature + IHDR
    let mut body = b"iTXtXML:com.adobe.xmp\0\0\0\0\0".to_vec();
    body.extend_from_slice(XMP.as_bytes());
    let mut out = Vec::with_capacity(png.len() + body.len() + 8);
    out.extend_from_slice(&png[..HEADER_END]);
    out.extend_from_slice(&(body.len() as u32 - 4).to_be_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(&crc32fast::hash(&body).to_be_bytes());
    out.extend_from_slice(&png[HEADER_END..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn badge_is_visible_at_any_size() {
        for (w, h) in [(30, 20), (500, 300), (2000, 3000), (3, 2)] {
            let before = Img::filled(w, h, [128; 3]);
            let mut after = before.clone();
            add_badge(&mut after).unwrap();
            assert_ne!(before, after);
            if w >= 500 {
                assert!(after.data.iter().any(|&v| v > 200));
                assert_eq!(before.data[..w * h], after.data[..w * h]); // top third untouched
            }
            let png = add_metadata(&after.encode_png().unwrap());
            assert_eq!(Img::decode(&png).unwrap(), after);
            assert!(png.windows(36).any(|s| s == b"compositeWithTrainedAlgorithmicMedia"));
        }
    }
}
