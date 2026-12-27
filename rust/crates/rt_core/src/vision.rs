//! General-purpose Vision primitives for images, video frames, and object detection (e.g. YOLO).
//! Keeps decoding in the thin Python frontend while running NMS, IoU, and Conv blocks in Rust.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class_id: usize,
}

impl BBox {
    pub fn area(&self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }

    /// Intersection-over-Union (IoU) between two bounding boxes.
    pub fn iou(&self, other: &Self) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);
        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// Class-aware Non-Maximum Suppression (NMS) for YOLO-style object detectors.
pub fn nms(mut boxes: Vec<BBox>, iou_threshold: f32, score_threshold: f32) -> Vec<BBox> {
    boxes.retain(|b| b.score >= score_threshold);
    boxes.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

    let mut kept: Vec<BBox> = Vec::new();
    for cand in boxes {
        let suppressed = kept
            .iter()
            .any(|k| k.class_id == cand.class_id && k.iou(&cand) > iou_threshold);
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

/// Computes flattened batch shape for video frame tensors `[B, T, C, H, W] -> [B*T, C, H, W]`.
pub fn flatten_video_shape(shape: [usize; 5]) -> [usize; 4] {
    let [b, t, c, h, w] = shape;
    [b * t, c, h, w]
}
