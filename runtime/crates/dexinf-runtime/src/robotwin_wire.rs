//! Dexbotic Benchmark's legacy multipart wire format.
//!
//! RoboTwin2 keeps its preprocessed transport fast path. LIBERO requests are
//! translated to the ordinary encoded request contract so the same external
//! client can drive DM05 and PI0.5 without an evaluator living in this repo.
use anyhow::{Context, ensure};
use dexinf_core::{ActionChunk, Capabilities, EncodedImage, InferenceRequest};
use dm05_fastinfer::preprocess::{IMAGE_ELEMENTS, preprocess_image_fp16_into_profiled};
use std::collections::BTreeMap;
use std::io::Cursor;
use std::time::Instant;

// Serialize f32 actions directly, as /v1/infer does. Converting them through
// serde_json::Value promotes to f64 and changes the wire decimal values.
#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum Response {
    Single {
        response: Vec<Vec<f32>>,
        model_latency_ms: f64,
        model_batch_size: usize,
        transport_batch_size: usize,
        bundle_sha256: String,
    },
    Batch {
        response: Vec<Vec<Vec<f32>>>,
        model_latency_ms: Vec<f64>,
        model_batch_size: usize,
        transport_batch_size: usize,
        bundle_sha256: String,
    },
}

pub fn respond(
    outputs: Vec<ActionChunk>,
    batched: bool,
    capabilities: &Capabilities,
) -> anyhow::Result<Vec<u8>> {
    let mut actions = Vec::with_capacity(outputs.len());
    let mut timings = Vec::with_capacity(outputs.len());
    for output in outputs {
        timings.push(
            *output
                .timings
                .get("model_ms")
                .context("missing model timing")?,
        );
        actions.push(output.actions);
    }
    let count = actions.len();
    ensure!(
        count > 0 && (batched || count == 1),
        "invalid multipart result count"
    );
    Ok(serde_json::to_vec(&if batched {
        Response::Batch {
            response: actions,
            model_latency_ms: timings,
            model_batch_size: 1,
            transport_batch_size: count,
            bundle_sha256: capabilities.bundle_sha256.clone(),
        }
    } else {
        Response::Single {
            response: actions.remove(0),
            model_latency_ms: timings[0],
            model_batch_size: 1,
            transport_batch_size: count,
            bundle_sha256: capabilities.bundle_sha256.clone(),
        }
    })?)
}

pub struct Field {
    pub name: String,
    pub is_file: bool,
    pub bytes: Vec<u8>,
}

/// All three images have been decoded and preprocessed before queue admission.
/// This keeps a malformed later transport item from advancing model RNG state.
#[derive(Debug)]
pub struct PreparedRequest {
    pub instruction: String,
    pub state: Vec<f32>,
    pub images_nchw_fp16: Vec<u16>,
    pub image_preprocess_ms: f64,
}

/// Translate one LIBERO request produced by dexbotic-benchmark into the public
/// encoded request contract. The external client supplies camera files in the
/// configured order rather than by model camera name.
pub fn libero_request(
    fields: Vec<Field>,
    capabilities: &Capabilities,
) -> anyhow::Result<InferenceRequest> {
    let cameras = ["agentview_image", "robot0_eye_in_hand_image"];
    ensure!(
        matches!(
            capabilities.model_id.as_str(),
            "dm05-libero" | "pi05-libero"
        ) && capabilities.cameras == cameras
            && capabilities.state_dim == 8
            && capabilities.action_dim == 7
            && capabilities.chunk_size == 10
            && capabilities.batch_size == 1,
        "LIBERO multipart requires a registered two-camera LIBERO model"
    );

    let mut scalars = BTreeMap::new();
    let mut uploads = Vec::new();
    for field in fields {
        if field.is_file {
            ensure!(
                field.name == "image" && uploads.len() < cameras.len(),
                "expected two ordered LIBERO image files"
            );
            let encoding = if field.bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                "png"
            } else if field.bytes.starts_with(&[0xff, 0xd8]) {
                "jpeg"
            } else {
                anyhow::bail!("image must contain PNG or JPEG bytes");
            };
            uploads.push(normalize_libero_image(
                encoding,
                field.bytes,
                capabilities.model_id == "pi05-libero",
            )?);
        } else {
            ensure!(
                matches!(
                    field.name.as_str(),
                    "text" | "states" | "temperature" | "episode_first_frame"
                ),
                "unknown LIBERO multipart field: {}",
                field.name
            );
            ensure!(
                scalars
                    .insert(field.name, String::from_utf8(field.bytes)?)
                    .is_none(),
                "duplicate LIBERO multipart field"
            );
        }
    }
    ensure!(
        uploads.len() == cameras.len(),
        "expected exactly two ordered LIBERO images"
    );
    let instruction = scalars.remove("text").context("text is required")?;
    ensure!(!instruction.trim().is_empty(), "text must not be empty");
    let state: Vec<f32> =
        serde_json::from_str(&scalars.remove("states").context("states is required")?)?;
    ensure!(
        state.len() == capabilities.state_dim && state.iter().all(|value| value.is_finite()),
        "states must contain eight finite values"
    );
    if let Some(value) = scalars.remove("temperature") {
        let temperature: f64 = value.parse()?;
        ensure!(temperature.is_finite(), "temperature must be finite");
    }
    if let Some(value) = scalars.remove("episode_first_frame") {
        ensure!(
            matches!(
                value.as_str(),
                "True" | "False" | "true" | "false" | "1" | "0"
            ),
            "episode_first_frame must be boolean"
        );
    }
    ensure!(scalars.is_empty(), "unconsumed LIBERO multipart fields");

    let images = cameras
        .into_iter()
        .zip(uploads)
        .map(|(name, (encoding, bytes))| {
            (
                name.to_owned(),
                EncodedImage {
                    encoding: encoding.to_owned(),
                    data: base64::encode(bytes),
                },
            )
        })
        .collect();
    Ok(InferenceRequest {
        schema_version: 1,
        instruction,
        images,
        state: state.into_iter().map(f64::from).collect(),
        request_id: None,
        session_id: None,
        obs_timestamp_s: None,
        control_step: None,
        history_images: None,
        enable_cot: None,
        seed: None,
        expected_bundle_sha256: None,
    })
}

/// dexbotic-benchmark renders LIBERO at 256x256. PI0.5's native request
/// contract deliberately accepts only 224x224 RGB images, so reproduce the
/// evaluator's bilinear resize-with-pad before forwarding the encoded request.
/// DM05 owns arbitrary-size image preprocessing and keeps the original bytes.
fn normalize_libero_image(
    encoding: &str,
    bytes: Vec<u8>,
    pi05: bool,
) -> anyhow::Result<(String, Vec<u8>)> {
    if !pi05 {
        return Ok((encoding.to_owned(), bytes));
    }
    let source = image::load_from_memory(&bytes)
        .context("uploaded LIBERO image cannot be decoded")?
        .into_rgb8();
    if source.width() == 224 && source.height() == 224 {
        return Ok((encoding.to_owned(), bytes));
    }
    let ratio = (source.width() as f64 / 224.0).max(source.height() as f64 / 224.0);
    let width = (source.width() as f64 / ratio) as u32;
    let height = (source.height() as f64 / ratio) as u32;
    let resized = image::imageops::resize(
        &source,
        width.max(1),
        height.max(1),
        image::imageops::FilterType::Triangle,
    );
    let mut padded = image::RgbImage::new(224, 224);
    image::imageops::replace(
        &mut padded,
        &resized,
        i64::from((224 - resized.width()) / 2),
        i64::from((224 - resized.height()) / 2),
    );
    let mut output = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(padded)
        .write_to(&mut output, image::ImageFormat::Png)
        .context("resized LIBERO image cannot be encoded")?;
    Ok(("png".to_owned(), output.into_inner()))
}

/// Gateway batching is transport-only. Each returned request uses the same
/// single-model execution queue as /v1/infer, with its own ordered response.
pub fn requests(
    fields: Vec<Field>,
    capabilities: &Capabilities,
) -> anyhow::Result<(bool, Vec<PreparedRequest>)> {
    let cameras = ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"];
    ensure!(
        capabilities.model_id == "dm05-robotwin2"
            && capabilities.cameras == cameras
            && capabilities.state_dim == 14
            && capabilities.action_dim == 14
            && capabilities.chunk_size == 50
            && capabilities.batch_size == 1,
        "RoboTwin multipart requires the registered three-camera DM05-RoboTwin2 model"
    );
    let sizes: Vec<_> = fields.iter().filter(|f| f.name == "batch_size").collect();
    ensure!(sizes.len() <= 1, "duplicate batch_size");
    let batched = !sizes.is_empty();
    let count = if let Some(field) = sizes.first() {
        ensure!(!field.is_file, "batch_size must be scalar");
        let count = std::str::from_utf8(&field.bytes)?.trim().parse::<usize>()?;
        ensure!((1..=4).contains(&count), "batch_size must be in 1..4");
        count
    } else {
        1
    };
    let mut groups: Vec<Vec<Field>> = if batched {
        Vec::new()
    } else {
        vec![Vec::new()]
    };
    for field in fields.into_iter().filter(|f| f.name != "batch_size") {
        if batched && field.name == "text" && !field.is_file {
            ensure!(groups.len() < count, "too many text-anchored batch items");
            groups.push(Vec::new());
        }
        groups
            .last_mut()
            .context("each batch item must begin with text")?
            .push(field);
    }
    ensure!(
        groups.len() == count,
        "batch_size differs from text-anchored items"
    );
    let mut result = Vec::with_capacity(count);
    for group in groups {
        let mut scalars = BTreeMap::new();
        let mut images = Vec::new();
        for field in group {
            if field.is_file {
                ensure!(
                    field.name == "image" && images.len() < 3,
                    "expected three current-view image files"
                );
                ensure!(
                    field.bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                        || field.bytes.starts_with(&[0xff, 0xd8]),
                    "image must contain PNG or JPEG bytes"
                );
                images.push(field.bytes);
            } else {
                ensure!(
                    matches!(
                        field.name.as_str(),
                        "text" | "states" | "robot_type" | "speed" | "control_mode" | "temperature"
                    ),
                    "unknown multipart field: {}",
                    field.name
                );
                ensure!(
                    scalars
                        .insert(field.name, String::from_utf8(field.bytes)?)
                        .is_none(),
                    "duplicate scalar multipart field"
                );
            }
        }
        ensure!(
            images.len() == 3,
            "expected exactly three current-view images"
        );
        let instruction = scalars.remove("text").context("text is required")?;
        ensure!(!instruction.trim().is_empty(), "text must not be empty");
        let state: Vec<f32> =
            serde_json::from_str(&scalars.remove("states").context("states is required")?)?;
        ensure!(
            state.len() == 14 && state.iter().all(|v| v.is_finite()),
            "states must contain fourteen finite values"
        );
        if let Some(value) = scalars.get("temperature") {
            let temperature: f64 = value.parse()?;
            ensure!(
                temperature.is_finite() && temperature == 1.0,
                "legacy temperature must equal 1.0"
            );
        }
        if let Some(value) = scalars.get("robot_type").filter(|v| !v.is_empty()) {
            ensure!(
                value == "Aloha RoboTwin2",
                "robot_type differs from the loaded model"
            );
        }
        if let Some(value) = scalars.get("speed").filter(|v| !v.is_empty()) {
            ensure!(value == "0.5", "this model uses fixed speed 0.5");
        }
        ensure!(
            scalars.get("control_mode").is_none_or(|v| v.is_empty()),
            "this model has no control_mode prompt override"
        );
        let image_start = Instant::now();
        let mut images_nchw_fp16 = vec![0_u16; cameras.len() * IMAGE_ELEMENTS];
        for (index, encoded) in images.iter().enumerate() {
            preprocess_image_fp16_into_profiled(
                encoded,
                &mut images_nchw_fp16[index * IMAGE_ELEMENTS..(index + 1) * IMAGE_ELEMENTS],
            )
            .context("uploaded image cannot be decoded")?;
        }
        result.push(PreparedRequest {
            instruction,
            state,
            images_nchw_fp16,
            image_preprocess_ms: image_start.elapsed().as_secs_f64() * 1000.0,
        });
    }
    Ok((batched, result))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_wire_decimals_match_typed_json_endpoint() {
        let actions = vec![vec![-0.0102494955_f32, 0.0, 1.0, f32::MIN_POSITIVE]];
        let typed = dexinf_core::ActionChunk {
            schema_version: 1,
            model_id: "dm05-robotwin2".into(),
            bundle_sha256: "a".repeat(64),
            execution_mode: None,
            shape: [1, 4],
            actions: actions.clone(),
            timings: BTreeMap::new(),
            request_id: None,
            cot: None,
            normalized: None,
            noise_sha256: None,
        };
        let single = Response::Single {
            response: actions.clone(),
            model_latency_ms: 1.0,
            model_batch_size: 1,
            transport_batch_size: 1,
            bundle_sha256: "a".repeat(64),
        };
        let batch = Response::Batch {
            response: vec![actions],
            model_latency_ms: vec![1.0],
            model_batch_size: 1,
            transport_batch_size: 1,
            bundle_sha256: "a".repeat(64),
        };
        // Parse actual serialized bytes: to_value alone would hide the issue.
        let parse = |bytes: Vec<u8>| serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
        let expected = parse(serde_json::to_vec(&typed).unwrap());
        let single = parse(serde_json::to_vec(&single).unwrap());
        let batch = parse(serde_json::to_vec(&batch).unwrap());
        assert_eq!(expected["actions"], single["response"]);
        assert_eq!(expected["actions"], batch["response"][0]);
    }

    fn capabilities() -> Capabilities {
        Capabilities {
            schema_version: 1,
            model_id: "dm05-robotwin2".into(),
            family: "dm05".into(),
            variant: "snapflow1".into(),
            cameras: ["head_camera_rgb", "left_camera_rgb", "right_camera_rgb"]
                .map(String::from)
                .to_vec(),
            state_dim: 14,
            action_dim: 14,
            chunk_size: 50,
            batch_size: 1,
            bundle_sha256: "a".repeat(64),
            candidate: true,
            text_geometry: None,
            execution_mode: None,
        }
    }
    fn libero_capabilities(family: &str) -> Capabilities {
        Capabilities {
            schema_version: 1,
            model_id: format!("{family}-libero"),
            family: family.into(),
            variant: "base".into(),
            cameras: cameras().map(String::from).to_vec(),
            state_dim: 8,
            action_dim: 7,
            chunk_size: 10,
            batch_size: 1,
            bundle_sha256: "b".repeat(64),
            candidate: true,
            text_geometry: None,
            execution_mode: None,
        }
    }
    fn cameras() -> [&'static str; 2] {
        ["agentview_image", "robot0_eye_in_hand_image"]
    }
    fn scalar(name: &str, text: &str) -> Field {
        Field {
            name: name.into(),
            is_file: false,
            bytes: text.as_bytes().to_vec(),
        }
    }
    fn item(text: &str) -> Vec<Field> {
        let mut fields = vec![
            scalar("text", text),
            scalar("states", &serde_json::to_string(&vec![0.25; 14]).unwrap()),
            scalar("temperature", "1.0"),
        ];
        fields.extend((0..3).map(|camera| Field {
            name: "image".into(),
            is_file: true,
            bytes: png(camera),
        }));
        fields
    }
    fn png(camera: u8) -> Vec<u8> {
        let image = image::RgbImage::from_pixel(2, 3, image::Rgb([camera, 10, 20]));
        let mut encoded = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut encoded, image::ImageFormat::Png)
            .unwrap();
        encoded.into_inner()
    }
    #[test]
    fn translates_external_libero_request_for_dm05_and_pi05() {
        for family in ["dm05", "pi05"] {
            let fields = vec![
                scalar("text", "pick up the bowl"),
                scalar("states", &serde_json::to_string(&vec![0.25; 8]).unwrap()),
                scalar("temperature", "0.8"),
                scalar("episode_first_frame", "True"),
                Field {
                    name: "image".into(),
                    is_file: true,
                    bytes: png(1),
                },
                Field {
                    name: "image".into(),
                    is_file: true,
                    bytes: png(2),
                },
            ];
            let request = libero_request(fields, &libero_capabilities(family)).unwrap();
            assert_eq!(request.instruction, "pick up the bowl");
            assert_eq!(request.state, vec![0.25; 8]);
            assert_eq!(
                request
                    .images
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                cameras()
            );
            for (index, camera) in cameras().iter().enumerate() {
                let encoded = &request.images[*camera];
                assert_eq!(encoded.encoding, "png");
                let bytes = base64::decode(&encoded.data).unwrap();
                if family == "dm05" {
                    assert_eq!(bytes, png(index as u8 + 1));
                } else {
                    let decoded = image::load_from_memory(&bytes).unwrap().into_rgb8();
                    assert_eq!(decoded.dimensions(), (224, 224));
                    assert_eq!(decoded.get_pixel(112, 112).0, [index as u8 + 1, 10, 20]);
                    assert_eq!(decoded.get_pixel(0, 0).0, [0, 0, 0]);
                }
            }
        }
    }
    #[test]
    fn rejects_incomplete_or_ambiguous_libero_requests() {
        let caps = libero_capabilities("dm05");
        let base = || {
            vec![
                scalar("text", "task"),
                scalar("states", &serde_json::to_string(&vec![0.0; 8]).unwrap()),
                Field {
                    name: "image".into(),
                    is_file: true,
                    bytes: png(1),
                },
                Field {
                    name: "image".into(),
                    is_file: true,
                    bytes: png(2),
                },
            ]
        };
        let mut missing = base();
        missing.pop();
        assert!(libero_request(missing, &caps).is_err());
        let mut unknown = base();
        unknown.push(scalar("batch_size", "2"));
        assert!(libero_request(unknown, &caps).is_err());
        let mut wrong_state = base();
        wrong_state[1] = scalar("states", "[0.0]");
        assert!(libero_request(wrong_state, &caps).is_err());
        let mut wrong_model = caps;
        wrong_model.model_id = "dm05-robotwin2".into();
        assert!(libero_request(base(), &wrong_model).is_err());
    }
    #[test]
    fn prepares_each_camera_once_in_order() {
        let mut fields = vec![scalar("batch_size", "2")];
        fields.extend(item("first task"));
        fields.extend(item("second task"));
        let (batched, requests) = requests(fields, &capabilities()).unwrap();
        assert!(batched);
        assert_eq!(
            requests
                .iter()
                .map(|r| r.instruction.as_str())
                .collect::<Vec<_>>(),
            ["first task", "second task"]
        );
        for request in requests {
            for i in 0..3 {
                let mut expected = vec![0_u16; IMAGE_ELEMENTS];
                preprocess_image_fp16_into_profiled(&png(i as u8), &mut expected).unwrap();
                assert_eq!(
                    &request.images_nchw_fp16[i * IMAGE_ELEMENTS..(i + 1) * IMAGE_ELEMENTS],
                    expected
                );
            }
            assert_eq!(request.state, vec![0.25; 14]);
            assert!(request.image_preprocess_ms.is_finite());
        }
        assert!(!super::requests(item("single"), &capabilities()).unwrap().0);
    }
    #[test]
    fn invalid_later_item_produces_no_requests() {
        let mut fields = vec![scalar("batch_size", "2")];
        fields.extend(item("first"));
        let mut second = item("second");
        second[1] = scalar("states", "[0.0]");
        fields.extend(second);
        assert!(requests(fields, &capabilities()).is_err());
    }
    #[test]
    fn corrupt_later_image_rejects_the_whole_batch() {
        let mut fields = vec![scalar("batch_size", "2")];
        fields.extend(item("first"));
        let mut second = item("second");
        second[4].bytes.truncate(16); // Valid PNG magic, incomplete image data.
        fields.extend(second);
        let error = requests(fields, &capabilities()).unwrap_err();
        assert!(error.to_string().contains("cannot be decoded"));
    }
    #[test]
    fn rejects_ambiguous_groups_and_prompt_overrides() {
        for bad in [
            scalar("batch_size", "5"),
            scalar("temperature", "NaN"),
            scalar("speed", "1.0"),
            scalar("robot_type", "other"),
            scalar("control_mode", "joint"),
            scalar("history_images", "x"),
        ] {
            let mut fields = item("task");
            fields.retain(|field| field.name != bad.name);
            fields.push(bad);
            assert!(requests(fields, &capabilities()).is_err());
        }
        let mut duplicate = item("task");
        duplicate.push(scalar("temperature", "1.0"));
        assert!(requests(duplicate, &capabilities()).is_err());
        let mut fields = vec![scalar("batch_size", "2"), scalar("states", "[]")];
        fields.extend(item("task"));
        assert!(requests(fields, &capabilities()).is_err());
        let mut wrong = capabilities();
        wrong.model_id = "dm05-libero".into();
        assert!(requests(item("task"), &wrong).is_err());
    }
}
