use super::HZ;
use crate::adapters::dm1::{native::VisionView, prompt::CameraPrompt};
use crate::dm1_wire::Robot;
use anyhow::{Context, Result, ensure};
use image::{ImageFormat, ImageReader};
use rayon::{ThreadPool, prelude::*};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::io::Cursor;

const PATCH_MERGE: usize = 32;
const MAX_PIXELS: usize = 2560 * 1440;
const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
const CURRENT_MIN: usize = 65_536;
const CURRENT_MAX: usize = 307_200;
const VIDEO_MIN: usize = 32_768;
const VIDEO_MAX: usize = 1_048_576;
const TOKENS_PER_FRAME: usize = 32;

pub(super) struct Camera {
    pub(super) size: (usize, usize),
    pub(super) rgb: Vec<u8>,
}

pub(super) type Frame = Vec<Option<Camera>>;

pub(super) fn size(frame: &Frame) -> usize {
    frame.iter().flatten().map(|camera| camera.rgb.len()).sum()
}

pub(super) fn decode(pool: &ThreadPool, uploads: &[Option<Vec<u8>>]) -> Result<Frame> {
    let mut readers = Vec::with_capacity(uploads.len());
    let mut bytes = 0;
    for data in uploads {
        let Some(data) = data else {
            readers.push(None);
            continue;
        };
        let mut reader = ImageReader::new(Cursor::new(data)).with_guessed_format()?;
        ensure!(
            matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
            "expected PNG or JPEG image"
        );
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_PIXELS as u32);
        limits.max_image_height = Some(MAX_PIXELS as u32);
        limits.max_alloc = Some((MAX_PIXELS * 8) as u64);
        reader.limits(limits.clone());
        let (w, h) = reader.into_dimensions()?;
        let (h, w) = (h as usize, w as usize);
        ensure!(
            h > 0 && w > 0 && h * w <= MAX_PIXELS,
            "invalid camera resolution"
        );
        bytes += h * w * 3;
        ensure!(
            bytes <= MAX_FRAME_BYTES,
            "combined raw images exceed 32 MiB"
        );
        readers.push(Some((data.as_slice(), limits, h, w)));
    }
    pool.install(|| {
        readers
            .into_par_iter()
            .map(|entry| {
                entry
                    .map(|(data, limits, h, w)| {
                        let mut reader =
                            ImageReader::new(Cursor::new(data)).with_guessed_format()?;
                        reader.limits(limits);
                        let rgb = reader.decode()?.into_rgb8().into_raw();
                        Ok(Camera { size: (h, w), rgb })
                    })
                    .transpose()
            })
            .collect()
    })
}

struct View<'a> {
    name: &'static str,
    label: String,
    current: &'a Camera,
    history: Vec<&'a Camera>,
    image_size: (usize, usize),
    video_size: (usize, usize),
    timestamps: Vec<f64>,
}

pub(super) struct Selected<'a>(Vec<View<'a>>);

impl<'a> Selected<'a> {
    pub(super) fn new(
        robot: Robot,
        current: &'a Frame,
        history: &[(u64, &'a Frame)],
    ) -> Result<Self> {
        ensure!(
            current.len() == robot.cameras().len(),
            "invalid camera layout"
        );
        let origin = history.first().map_or(0, |(step, _)| *step);
        let mut views = Vec::with_capacity(current.len());
        for (index, &name) in robot.cameras().iter().enumerate() {
            let current = current[index].as_ref().context("missing camera")?;
            let image_size = smart_resize(current.size, 1, CURRENT_MIN, CURRENT_MAX)?;
            let (steps, history): (Vec<_>, Vec<_>) = history
                .iter()
                .filter_map(|(step, frame)| {
                    frame[index].as_ref().map(|camera| (*step - origin, camera))
                })
                .unzip();
            let n = history.len();
            let video_size = if let Some(last) = history.last() {
                let temporal_frames = n.next_multiple_of(2);
                let budget = n * TOKENS_PER_FRAME * PATCH_MERGE.pow(2) * 2;
                smart_resize(last.size, temporal_frames, VIDEO_MIN, budget.min(VIDEO_MAX))?
            } else {
                (0, 0)
            };
            let timestamps = steps
                .chunks(2)
                .map(|pair| {
                    let a = pair[0] as f64 / HZ as f64;
                    let b = pair[pair.len() - 1] as f64 / HZ as f64;
                    (((a + b) / 2.) * 10_000.).round_ties_even() / 10_000.
                })
                .collect();
            let mut label = String::new();
            for word in name.split('_') {
                label.push(word.as_bytes()[0].to_ascii_uppercase() as char);
                label.push_str(&word[1..]);
                label.push(' ');
            }
            label.push_str("image: ");
            views.push(View {
                name,
                label,
                current,
                history,
                image_size,
                video_size,
                timestamps,
            });
        }
        Ok(Self(views))
    }

    pub(super) fn prompts(&self) -> Vec<CameraPrompt<'_>> {
        let grid = |(h, w)| (h / PATCH_MERGE, w / PATCH_MERGE);
        self.0
            .iter()
            .map(|v| CameraPrompt {
                label: &v.label,
                image_grid: grid(v.image_size),
                video_grid: grid(v.video_size),
                timestamps: &v.timestamps,
            })
            .collect()
    }

    pub(super) fn pack_history(&self) -> Vec<Vec<u8>> {
        self.0
            .iter()
            .map(|view| {
                view.history
                    .iter()
                    .flat_map(|camera| camera.rgb.iter().copied())
                    .collect()
            })
            .collect()
    }

    pub(super) fn views<'b>(&'b self, packed: &'b [Vec<u8>]) -> Vec<VisionView<'b>> {
        self.0
            .iter()
            .zip(packed)
            .map(|(v, history)| VisionView {
                current: &v.current.rgb,
                history,
                current_size: v.current.size,
                image_size: v.image_size,
                history_frames: v.history.len(),
                history_size: v.history.last().map_or((0, 0), |camera| camera.size),
                video_size: v.video_size,
            })
            .collect()
    }

    pub(super) fn counts(&self) -> Value {
        Value::Object(
            self.0
                .iter()
                .map(|v| (v.name.into(), json!(v.history.len())))
                .collect(),
        )
    }

    pub(super) fn history_hashes(&self) -> Value {
        Value::Object(
            self.0
                .iter()
                .map(|v| {
                    let hashes: Vec<_> = v.history.iter().map(|camera| digest(camera)).collect();
                    (v.name.into(), json!(hashes))
                })
                .collect(),
        )
    }

    pub(super) fn current_hashes(&self) -> Value {
        Value::Object(
            self.0
                .iter()
                .map(|v| (v.name.into(), json!(digest(v.current))))
                .collect::<Map<_, _>>(),
        )
    }
}

fn digest(camera: &Camera) -> String {
    hex::encode(Sha256::digest(&camera.rgb))
}

fn smart_resize(
    (h, w): (usize, usize),
    frames: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    ensure!(
        h.max(w) <= 200 * h.min(w),
        "camera aspect ratio exceeds 200:1"
    );
    let factor = PATCH_MERGE as f64;
    let (h_src, w_src) = (h as f64 / factor, w as f64 / factor);
    let mut h_out = (h_src.round_ties_even() as usize * PATCH_MERGE).max(PATCH_MERGE);
    let mut w_out = (w_src.round_ties_even() as usize * PATCH_MERGE).max(PATCH_MERGE);
    let pixels = frames * h_out * w_out;
    let source_pixels = (frames * h * w) as f64;
    if pixels > max_pixels {
        let beta = (source_pixels / max_pixels as f64).sqrt();
        h_out = ((h_src / beta).floor() as usize * PATCH_MERGE).max(PATCH_MERGE);
        w_out = ((w_src / beta).floor() as usize * PATCH_MERGE).max(PATCH_MERGE);
    } else if pixels < min_pixels {
        let beta = (min_pixels as f64 / source_pixels).sqrt();
        h_out = (h_src * beta).ceil() as usize * PATCH_MERGE;
        w_out = (w_src * beta).ceil() as usize * PATCH_MERGE;
    }
    Ok((h_out, w_out))
}
