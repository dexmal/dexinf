//! Request-only camera validation; no native handle is touched on rejection.
use anyhow::{Context, ensure};
use dexinf_core::EncodedImage;
use dm05_fastinfer::preprocess::{IMAGE_ELEMENTS, preprocess_image_fp16_into_profiled};
use std::collections::BTreeMap;

pub fn decode_images(
    images: &BTreeMap<String, EncodedImage>,
    cameras: &[String],
    output: &mut [u16],
) -> anyhow::Result<()> {
    (|| {
        ensure!(
            images.len() == cameras.len(),
            "image camera set differs from model contract"
        );
        ensure!(
            output.len() == cameras.len() * IMAGE_ELEMENTS,
            "invalid image preprocessing buffer"
        );
        for (index, name) in cameras.iter().enumerate() {
            let encoded = images
                .get(name)
                .with_context(|| format!("missing camera {name}"))?;
            ensure!(
                matches!(encoded.encoding.as_str(), "png" | "jpeg"),
                "image encoding must be png or jpeg"
            );
            let bytes = base64::decode(&encoded.data).context("invalid base64 image")?;
            ensure!(
                (encoded.encoding == "png" && bytes.starts_with(b"\x89PNG\r\n\x1a\n"))
                    || (encoded.encoding == "jpeg" && bytes.starts_with(&[0xff, 0xd8])),
                "image encoding does not match its bytes"
            );
            preprocess_image_fp16_into_profiled(
                &bytes,
                &mut output[index * IMAGE_ELEMENTS..(index + 1) * IMAGE_ELEMENTS],
            )?;
        }
        Ok(())
    })()
    .map_err(dexinf_core::request_validation)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn malformed_base64_remains_a_recoverable_input_error_with_its_cause() {
        let images = BTreeMap::from([(
            "camera".into(),
            EncodedImage {
                encoding: "png".into(),
                data: "!!!!".into(),
            },
        )]);
        let error =
            decode_images(&images, &["camera".into()], &mut vec![0; IMAGE_ELEMENTS]).unwrap_err();
        assert!(error.is::<dexinf_core::RequestValidationError>());
        assert!(!error.is::<dexinf_core::NativeExecutionFailure>());
        assert!(error.chain().any(|cause| cause.is::<base64::DecodeError>()));
    }
}
