//! LBP cascade detector: the part of OpenCV's `CascadeClassifier` that the
//! anime-face model needs (stump classifiers over 3×3-block LBP features).

use std::path::Path;

use anyhow::{Context, Result, ensure};
use roxmltree::{Document, Node};

use crate::img::to_u8;

const SCALE_FACTOR: f64 = 1.1;
const MIN_NEIGHBORS: usize = 5;
const MIN_SIZE: i32 = 24;
const GROUP_EPS: f64 = 0.2;

pub struct Cascade {
    width: usize,
    height: usize,
    stages: Vec<Stage>,
    /// x, y and size of the top-left block of each 3×3 feature.
    features: Vec<[usize; 4]>,
}

struct Stage {
    threshold: f32,
    stumps: Vec<Stump>,
}

struct Stump {
    feature: usize,
    /// Bit per LBP code: set → first leaf, clear → second.
    subset: [u32; 8],
    leaves: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

fn child<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Result<Node<'a, 'i>> {
    node.children().find(|c| c.has_tag_name(name)).with_context(|| format!("cascade: missing <{name}>"))
}

fn items<'a, 'i>(node: Node<'a, 'i>) -> impl Iterator<Item = Node<'a, 'i>> {
    node.children().filter(|c| c.has_tag_name("_"))
}

fn numbers<T: std::str::FromStr>(node: Node, name: &str) -> Result<Vec<T>> {
    child(node, name)?
        .text()
        .unwrap_or_default()
        .split_whitespace()
        .map(|t| t.parse().ok().with_context(|| format!("cascade: bad number in <{name}>")))
        .collect()
}

impl Cascade {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(xml: &str) -> Result<Self> {
        let doc = Document::parse(xml)?;
        let root = child(doc.root_element(), "cascade")?;
        let size = |name| -> Result<usize> { numbers(root, name)?.first().copied().context("cascade: no size") };
        let (width, height) = (size("width")?, size("height")?);

        let mut features = Vec::new();
        for node in items(child(root, "features")?) {
            let rect: [usize; 4] = numbers(node, "rect")?.try_into().ok().context("cascade: bad rect")?;
            let [x, y, w, h] = rect;
            ensure!(x + 3 * w <= width && y + 3 * h <= height, "cascade: feature outside window");
            features.push(rect);
        }

        let mut stages = Vec::new();
        for node in items(child(root, "stages")?) {
            let threshold = numbers::<f32>(node, "stageThreshold")?.first().copied().context("cascade: no threshold")?;
            let mut stumps = Vec::new();
            for weak in items(child(node, "weakClassifiers")?) {
                let nodes: Vec<i64> = numbers(weak, "internalNodes")?;
                let leaves = numbers::<f32>(weak, "leafValues")?.try_into().ok().context("cascade: not a stump")?;
                ensure!(nodes.len() == 11 && nodes[..2] == [0, -1], "cascade: not an LBP stump");
                let feature = usize::try_from(nodes[2])?;
                ensure!(feature < features.len(), "cascade: unknown feature");
                let subset = std::array::from_fn(|i| nodes[3 + i] as i32 as u32);
                stumps.push(Stump { feature, subset, leaves });
            }
            // OpenCV relaxes every stage slightly.
            stages.push(Stage { threshold: threshold - 1e-5, stumps });
        }
        Ok(Self { width, height, stages, features })
    }

    /// Find faces in a grayscale image, as `detectMultiScale(1.1, 5, minSize=24)`.
    pub fn detect(&self, gray: &[u8], w: usize, h: usize) -> Vec<Found> {
        let mut found = group(&self.windows(gray, w, h));
        for f in &mut found {
            // Rounding up to the original scale can overshoot the edge slightly.
            f.w = f.w.min(w as i32 - f.x);
            f.h = f.h.min(h as i32 - f.y);
        }
        found
    }

    /// Every window that passes all stages, before similar ones are merged.
    pub fn windows(&self, gray: &[u8], w: usize, h: usize) -> Vec<Found> {
        let mut hits = Vec::new();
        let mut factor = 1.0f64;
        loop {
            // OpenCV does the rest of the scale arithmetic in 32-bit floats.
            let scale = factor as f32;
            let win_w = (self.width as f64 * factor).round_ties_even() as i32;
            let win_h = (self.height as f64 * factor).round_ties_even() as i32;
            if win_w > w as i32 || win_h > h as i32 {
                break;
            }
            factor *= SCALE_FACTOR;
            if win_w < MIN_SIZE || win_h < MIN_SIZE {
                continue;
            }
            let sw = (w as f32 / scale).round_ties_even() as usize;
            let sh = (h as f32 / scale).round_ties_even() as usize;
            let scaled: Vec<u8> = if (sw, sh) == (w, h) {
                gray.to_vec()
            } else {
                shrink(gray, (w, h), (sw, sh))
            };
            let sums = integral(&scaled, sw, sh);
            let step = if scale >= 2.0 { 1 } else { 2 };
            for y in (0..(sh + 1).saturating_sub(self.height)).step_by(step) {
                let mut x = 0;
                while x < (sw + 1).saturating_sub(self.width) {
                    match self.evaluate(&sums, sw + 1, x, y) {
                        Ok(()) => hits.push(Found {
                            x: (x as f32 * scale).round_ties_even() as i32,
                            y: (y as f32 * scale).round_ties_even() as i32,
                            w: (self.width as f32 * scale).round_ties_even() as i32,
                            h: (self.height as f32 * scale).round_ties_even() as i32,
                        }),
                        // Hopeless windows also rule out their right-hand neighbour.
                        Err(0) => x += step,
                        Err(_) => {}
                    }
                    x += step;
                }
            }
        }
        hits
    }

    /// Ok when every stage passes, otherwise the index of the failed stage.
    fn evaluate(&self, sums: &[u32], stride: usize, x: usize, y: usize) -> Result<(), usize> {
        for (index, stage) in self.stages.iter().enumerate() {
            let mut total = 0.0f64;
            for stump in &stage.stumps {
                let code = lbp(sums, stride, x, y, self.features[stump.feature]);
                let set = stump.subset[code >> 5] & (1 << (code & 31)) != 0;
                total += f64::from(stump.leaves[usize::from(!set)]);
            }
            if total < f64::from(stage.threshold) {
                return Err(index);
            }
        }
        Ok(())
    }
}

/// OpenCV's `INTER_LINEAR_EXACT`: bilinear with weights in 1/256ths. Whether a
/// borderline window passes depends on single grey levels, so this follows its
/// integer arithmetic rather than using the float resize.
fn shrink(gray: &[u8], (sw, sh): (usize, usize), (dw, dh): (usize, usize)) -> Vec<u8> {
    let axis = |src: usize, dst: usize| -> Vec<(usize, usize, u32)> {
        let scale = src as f64 / dst as f64;
        (0..dst)
            .map(|i| {
                let pos = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (src - 1) as f64);
                let lo = pos.floor();
                let weight = ((pos - lo) * 256.0).round_ties_even() as u32;
                (lo as usize, (lo as usize + 1).min(src - 1), weight)
            })
            .collect()
    };
    let (xs, ys) = (axis(sw, dw), axis(sh, dh));
    let mut out = Vec::with_capacity(dw * dh);
    for &(y0, y1, fy) in &ys {
        for &(x0, x1, fx) in &xs {
            let row = |y: usize| {
                u32::from(gray[y * sw + x0]) * (256 - fx) + u32::from(gray[y * sw + x1]) * fx
            };
            out.push(((row(y0) * (256 - fy) + row(y1) * fy + (1 << 15)) >> 16) as u8);
        }
    }
    out
}

fn integral(gray: &[u8], w: usize, h: usize) -> Vec<u32> {
    let stride = w + 1;
    let mut sums = vec![0u32; stride * (h + 1)];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += u32::from(gray[y * w + x]);
            sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
        }
    }
    sums
}

fn lbp(sums: &[u32], stride: usize, x: usize, y: usize, [fx, fy, bw, bh]: [usize; 4]) -> usize {
    let block = |col: usize, row: usize| {
        let (x, y) = (x + fx + col * bw, y + fy + row * bh);
        let at = |x: usize, y: usize| sums[y * stride + x];
        (at(x + bw, y + bh) + at(x, y)) - (at(x + bw, y) + at(x, y + bh))
    };
    let centre = block(1, 1);
    // Clockwise from the top-left, most significant bit first.
    [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
        .into_iter()
        .fold(0, |code, (col, row)| code << 1 | usize::from(block(col, row) >= centre))
}

/// OpenCV's `groupRectangles`: merge similar hits, keep well-supported ones.
fn group(hits: &[Found]) -> Vec<Found> {
    let similar = |a: &Found, b: &Found| {
        let delta = GROUP_EPS * f64::from(a.w.min(b.w) + a.h.min(b.h)) * 0.5;
        let near = |p: i32, q: i32| f64::from((p - q).abs()) <= delta;
        near(a.x, b.x) && near(a.y, b.y) && near(a.x + a.w, b.x + b.w) && near(a.y + a.h, b.y + b.h)
    };
    // Flood-fill the similarity graph.
    let mut label = vec![usize::MAX; hits.len()];
    let mut clusters = 0;
    for start in 0..hits.len() {
        if label[start] != usize::MAX {
            continue;
        }
        label[start] = clusters;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            for j in 0..hits.len() {
                if label[j] == usize::MAX && similar(&hits[i], &hits[j]) {
                    label[j] = clusters;
                    stack.push(j);
                }
            }
        }
        clusters += 1;
    }

    let mut merged = vec![([0i64; 4], 0usize); clusters];
    for (hit, &c) in hits.iter().zip(&label) {
        for (sum, v) in merged[c].0.iter_mut().zip([hit.x, hit.y, hit.w, hit.h]) {
            *sum += i64::from(v);
        }
        merged[c].1 += 1;
    }
    let merged: Vec<(Found, usize)> = merged
        .into_iter()
        .map(|(sum, n)| {
            let [x, y, w, h] = sum.map(|v| (v as f32 * (1.0 / n as f32)).round_ties_even() as i32);
            (Found { x, y, w, h }, n)
        })
        .collect();

    // Drop weak clusters and small ones sitting inside a stronger one.
    merged
        .iter()
        .enumerate()
        .filter(|&(i, &(a, n))| {
            n > MIN_NEIGHBORS
                && !merged.iter().enumerate().any(|(j, &(b, m))| {
                    let dx = (f64::from(b.w) * GROUP_EPS).round_ties_even() as i32;
                    let dy = (f64::from(b.h) * GROUP_EPS).round_ties_even() as i32;
                    i != j
                        && m > MIN_NEIGHBORS
                        && a.x >= b.x - dx
                        && a.y >= b.y - dy
                        && a.x + a.w <= b.x + b.w + dx
                        && a.y + a.h <= b.y + b.h + dy
                        && m > n.max(3)
                })
        })
        .map(|(_, &(found, _))| found)
        .collect()
}

/// Histogram equalisation, as `cv2.equalizeHist`.
pub fn equalize(gray: &[u8]) -> Vec<u8> {
    let mut hist = [0usize; 256];
    gray.iter().for_each(|&v| hist[usize::from(v)] += 1);
    let Some(first) = hist.iter().position(|&n| n > 0) else { return Vec::new() };
    if hist[first] == gray.len() {
        return gray.to_vec();
    }
    let scale = 255.0 / (gray.len() - hist[first]) as f32;
    let mut lut = [0u8; 256];
    let mut sum = 0;
    for v in first + 1..256 {
        sum += hist[v];
        lut[v] = to_u8(sum as f32 * scale);
    }
    gray.iter().map(|&v| lut[usize::from(v)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouping_needs_support_and_averages() {
        let hit = |x, y| Found { x, y, w: 40, h: 40 };
        let mut hits: Vec<_> = (0..6).map(|i| hit(10 + i, 10)).collect();
        hits.extend([hit(200, 200); 5]);
        assert_eq!(group(&hits), [hit(12, 10)]);
        assert!(group(&[]).is_empty());
    }

    #[test]
    fn equalize_stretches_contrast() {
        assert_eq!(equalize(&[10, 20, 30]), [0, 128, 255]);
        assert_eq!(equalize(&[9, 9]), [9, 9]);
    }
}
