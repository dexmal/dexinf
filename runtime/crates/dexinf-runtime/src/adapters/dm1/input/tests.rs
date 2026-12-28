use super::*;
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

fn caps() -> Capabilities {
    Capabilities {
        schema_version: 1,
        model_id: "dm1-3view-120k".into(),
        family: "dm1".into(),
        variant: "".into(),
        // Alphabetic iteration in a BTreeMap differs from this layout.
        cameras: ["head", "left", "right"]
            .map(str::to_owned)
            .into_iter()
            .rev()
            .collect(),
        state_dim: 14,
        action_dim: 64,
        chunk_size: 50,
        batch_size: 1,
        bundle_sha256: "".into(),
        candidate: false,
        text_geometry: None,
        execution_mode: None,
    }
}

fn png(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(
            &color.repeat(width as usize * height as usize),
            width,
            height,
            ExtendedColorType::Rgb8,
        )
        .unwrap();
    bytes
}

fn encoded(bytes: &[u8]) -> EncodedImage {
    EncodedImage {
        encoding: "png".into(),
        data: base64::encode(bytes),
    }
}

fn request() -> InferenceRequest {
    serde_json::from_value(serde_json::json!({
        "schema_version":1, "instruction":"place", "images":{}, "state":vec![0.0; 14]
    }))
    .unwrap()
}

#[test]
fn transport_and_history_follow_configured_camera_and_time_order() {
    let caps = caps();
    let mut request = request();
    let mut binary = BTreeMap::new();
    let mut past = BTreeMap::new();
    for (i, key) in caps.cameras.iter().enumerate() {
        let current = png(640, 480, [i as u8, 100, 200]);
        request.images.insert(key.clone(), encoded(&current));
        binary.insert(key.clone(), current);
        past.insert(
            key.clone(),
            [10, 20]
                .map(|t| encoded(&png(640, 480, [t + i as u8, 100, 200])))
                .to_vec(),
        );
    }
    request.history_images = Some(past);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for files in [None, Some(&binary)] {
        let prepared = Input::new(&request, &caps, files).unwrap();
        assert_eq!(prepared.explicit_history, Some(2));
        let mut current = vec![0; RGB_BYTES];
        let mut history = vec![0; 2 * RGB_BYTES];
        prepared.decode(&pool, &mut current, &mut history).unwrap();
        for (i, frame) in current
            .chunks_exact(CAMERA_BYTES)
            .chain(history.chunks_exact(CAMERA_BYTES))
            .enumerate()
        {
            let expected = [((i / 3) * 10 + i % 3) as u8, 100, 200];
            assert!(frame.chunks_exact(3).all(|pixel| pixel == expected));
        }
    }
    request
        .history_images
        .as_mut()
        .unwrap()
        .values_mut()
        .next()
        .unwrap()
        .pop();
    assert!(Input::new(&request, &caps, Some(&binary)).is_err());
}

#[test]
fn rejects_wrong_geometry_mislabeled_image_and_split_slot() {
    let wrong = png(480, 640, [237, 9, 42]);
    let mut dst = vec![0; CAMERA_BYTES];
    assert!(Pixels::File(&wrong).decode(&mut dst).is_err());
    let mut mislabeled = encoded(&png(640, 480, [1, 2, 3]));
    mislabeled.encoding = "jpeg".into();
    assert!(Pixels::Encoded(&mislabeled).decode(&mut dst).is_err());
    let caps = caps();
    let req = request();
    let mut raw = vec![0; RGB_BYTES];
    for (i, frame) in raw.chunks_exact_mut(CAMERA_BYTES).enumerate() {
        frame.fill(i as u8 + 1);
    }
    let files = BTreeMap::from([("rgb".to_owned(), raw)]);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let mut out = vec![0; RGB_BYTES];
    let (current, misplaced) = out.split_at_mut(RGB_BYTES - 1);
    assert!(
        Input::new(&req, &caps, Some(&files))
            .unwrap()
            .decode(&pool, current, misplaced)
            .is_err()
    );
    Input::new(&req, &caps, Some(&files))
        .unwrap()
        .decode(&pool, &mut out, &mut [])
        .unwrap();
    assert_eq!(out, files["rgb"]);
}

#[test]
fn jpeg_current_and_grayscale_png_decode_to_hwc_rgb8() {
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90)
        .encode(
            &[180, 70, 15].repeat(640 * 480),
            640,
            480,
            ExtendedColorType::Rgb8,
        )
        .unwrap();
    let expected = image::load_from_memory(&jpeg)
        .unwrap()
        .into_rgb8()
        .into_raw();
    let mut out = vec![0; CAMERA_BYTES];
    Pixels::File(&jpeg).decode(&mut out).unwrap();
    assert_eq!(out, expected);

    let mono: Vec<u8> = (0..640 * 480).map(|i| (i % 251) as u8).collect();
    let mut gray = Vec::new();
    PngEncoder::new(&mut gray)
        .write_image(&mono, 640, 480, ExtendedColorType::L8)
        .unwrap();
    Pixels::Encoded(&encoded(&gray)).decode(&mut out).unwrap();
    assert!(
        out.chunks_exact(3)
            .zip(mono)
            .all(|(pixel, value)| pixel == [value; 3])
    );
}

#[test]
fn raw_rgb_history_fills_the_input_buffers_exactly() {
    let caps = caps();
    let mut req = request();
    let mut files = BTreeMap::from([
        ("rgb".into(), vec![0; RGB_BYTES]),
        ("history_rgb".into(), vec![0; 2 * RGB_BYTES]),
    ]);
    for (index, frame) in files
        .values_mut()
        .flat_map(|bytes| bytes.chunks_exact_mut(CAMERA_BYTES))
        .enumerate()
    {
        for (pixel, rgb) in frame.chunks_exact_mut(3).enumerate() {
            rgb.copy_from_slice(&[index as u8, (pixel % 251) as u8, 255]);
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let prepared = Input::new(&req, &caps, Some(&files)).unwrap();
    assert_eq!(prepared.explicit_history, Some(2));
    let mut current = vec![0; RGB_BYTES];
    let mut history = vec![0; 2 * RGB_BYTES];
    prepared.decode(&pool, &mut current, &mut history).unwrap();
    assert_eq!(current, files["rgb"]);
    assert_eq!(history, files["history_rgb"]);

    files.get_mut("history_rgb").unwrap().pop();
    assert!(Input::new(&req, &caps, Some(&files)).is_err());
    files.get_mut("history_rgb").unwrap().clear();
    assert_eq!(
        Input::new(&req, &caps, Some(&files))
            .unwrap()
            .explicit_history,
        Some(0)
    );
    req.history_images = Some(BTreeMap::new());
    assert!(Input::new(&req, &caps, Some(&files)).is_err());
    req.history_images = None;
    files.remove("history_rgb");
    assert_eq!(
        Input::new(&req, &caps, Some(&files))
            .unwrap()
            .explicit_history,
        None
    );
}
