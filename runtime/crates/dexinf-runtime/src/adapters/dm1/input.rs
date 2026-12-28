//! Decode time-major RGB triads in the camera order advertised by /v1/model.
use anyhow::{Context, Result, ensure};
use dexinf_core::{Capabilities, EncodedImage, InferenceRequest};
use image::{ColorType, DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use rayon::prelude::*;
use std::{collections::BTreeMap, io::Cursor};

const CAMERA_BYTES: usize = 480 * 640 * 3;
pub(super) const RGB_BYTES: usize = 3 * CAMERA_BYTES;
pub(super) const MAX_HISTORY: usize = 16;

enum Pixels<'a> {
    Encoded(&'a EncodedImage),
    File(&'a [u8]),
    Raw(&'a [u8]),
}

impl Pixels<'_> {
    fn decode(self, dest: &mut [u8]) -> Result<()> {
        let decoded;
        let (bytes, declared) = match self {
            Self::Raw(bytes) => {
                ensure!(bytes.len() == CAMERA_BYTES, "incorrect raw RGB8 frame size");
                dest.copy_from_slice(bytes);
                return Ok(());
            }
            Self::Encoded(image) => {
                decoded = base64::decode(&image.data).context("invalid image base64")?;
                (decoded.as_slice(), Some(image.encoding.as_str()))
            }
            Self::File(bytes) => (bytes, None),
        };
        // Dispatch from the two supported signatures once. The decoder checks
        // the full header before any pixel is written into the RGB buffer.
        let (format, name) = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            (ImageFormat::Png, "png")
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            (ImageFormat::Jpeg, "jpeg")
        } else {
            anyhow::bail!("expected PNG or JPEG");
        };
        ensure!(
            declared.is_none_or(|v| v == name),
            "unexpected image encoding"
        );
        let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(640);
        limits.max_image_height = Some(480);
        reader.limits(limits);
        let decoder = reader.into_decoder()?;
        ensure!(
            decoder.dimensions() == (640, 480),
            "all views must be 640 x 480"
        );
        if decoder.color_type() == ColorType::Rgb8 {
            decoder.read_image(dest)?;
        } else {
            let rgb = DynamicImage::from_decoder(decoder)?.into_rgb8();
            dest.copy_from_slice(rgb.as_raw());
        }
        Ok(())
    }
}

pub(super) struct Input<'a> {
    frames: Vec<Pixels<'a>>,
    pub(super) explicit_history: Option<usize>,
}
impl<'a> Input<'a> {
    pub(super) fn new(
        request: &'a InferenceRequest,
        caps: &Capabilities,
        binary: Option<&'a BTreeMap<String, Vec<u8>>>,
    ) -> Result<Self> {
        ensure!(
            request.schema_version == 1 && !request.instruction.trim().is_empty(),
            "invalid schema or instruction"
        );
        ensure!(
            request
                .expected_bundle_sha256
                .as_ref()
                .is_none_or(|v| v == &caps.bundle_sha256),
            "expected_bundle_sha256 differs from the loaded bundle"
        );
        ensure!(
            request.state.len() == caps.state_dim && request.state.iter().all(|x| x.is_finite()),
            "invalid state"
        );
        ensure!(
            caps.cameras.len() == 3,
            "expected three configured camera views"
        );
        ensure!(
            request
                .session_id
                .as_ref()
                .is_none_or(|s| !s.trim().is_empty()),
            "session_id must be a nonblank string"
        );
        let mut frames = Vec::with_capacity(3);
        let mut raw_history = None;
        if let Some(images) = binary {
            if let Some(rgb) = images.get("rgb") {
                raw_history = images.get("history_rgb");
                ensure!(
                    images.len() == 1 + usize::from(raw_history.is_some())
                        && rgb.len() == RGB_BYTES,
                    "raw rgb must contain exactly three 640 x 480 RGB8 views"
                );
                frames.extend(rgb.chunks_exact(CAMERA_BYTES).map(Pixels::Raw));
            } else {
                ensure!(
                    images.len() == caps.cameras.len(),
                    "incorrect number of image parts"
                );
                for name in &caps.cameras {
                    frames.push(Pixels::File(
                        images
                            .get(name)
                            .with_context(|| format!("missing camera {name}"))?,
                    ));
                }
            }
        } else {
            ensure!(
                request.images.len() == caps.cameras.len(),
                "incorrect number of images"
            );
            for name in &caps.cameras {
                frames.push(Pixels::Encoded(
                    request
                        .images
                        .get(name)
                        .with_context(|| format!("missing camera {name}"))?,
                ));
            }
        }
        let explicit_history = if let Some(past) = raw_history {
            ensure!(
                request.history_images.is_none(),
                "provide only one of history_rgb and history_images"
            );
            ensure!(
                past.len().is_multiple_of(RGB_BYTES) && past.len() <= MAX_HISTORY * RGB_BYTES,
                "history_rgb must contain complete RGB8 observations, up to {MAX_HISTORY}"
            );
            frames.extend(past.chunks_exact(CAMERA_BYTES).map(Pixels::Raw));
            Some(past.len() / RGB_BYTES)
        } else if let Some(past) = &request.history_images {
            let count = past
                .get(&caps.cameras[0])
                .context("missing history for first camera")?
                .len();
            ensure!(
                count <= MAX_HISTORY
                    && past.len() == caps.cameras.len()
                    && caps
                        .cameras
                        .iter()
                        .all(|key| past.get(key).is_some_and(|v| v.len() == count)),
                "each camera needs the same 0 to 16 history frames"
            );
            for i in 0..count {
                for key in &caps.cameras {
                    frames.push(Pixels::Encoded(&past[key][i]));
                }
            }
            Some(count)
        } else {
            None
        };
        Ok(Self {
            frames,
            explicit_history,
        })
    }

    pub(super) fn decode(
        self,
        pool: &rayon::ThreadPool,
        current: &mut [u8],
        history: &mut [u8],
    ) -> Result<()> {
        ensure!(
            current.len() == RGB_BYTES
                && history.len() == self.explicit_history.unwrap_or(0) * RGB_BYTES,
            "unexpected RGB buffer size"
        );
        pool.install(|| {
            current
                .par_chunks_exact_mut(CAMERA_BYTES)
                .chain(history.par_chunks_exact_mut(CAMERA_BYTES))
                .zip(self.frames.into_par_iter())
                .try_for_each(|(dest, frame)| frame.decode(dest))
        })
    }
}

#[cfg(test)]
mod tests;
