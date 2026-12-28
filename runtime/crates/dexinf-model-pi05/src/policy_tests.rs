use super::*;
use image::{ExtendedColorType, ImageEncoder};

fn encoded(encoding: &str, bytes: &[u8]) -> EncodedImage {
    EncodedImage {
        encoding: encoding.into(),
        data: base64::encode(bytes),
    }
}

fn png(width: u32, height: u32, color: ExtendedColorType, pixels: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(pixels, width, height, color)
        .unwrap();
    bytes
}

fn rgb_png(pixel: [u8; 3]) -> Vec<u8> {
    png(224, 224, ExtendedColorType::Rgb8, &pixel.repeat(224 * 224))
}

fn rgb_jpeg(pixel: [u8; 3]) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
        .encode(&pixel.repeat(224 * 224), 224, 224, ExtendedColorType::Rgb8)
        .unwrap();
    bytes
}

fn grayscale_jpeg(value: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 95)
        .encode(&vec![value; 224 * 224], 224, 224, ExtendedColorType::L8)
        .unwrap();
    bytes
}

fn cameras(first: EncodedImage, second: EncodedImage) -> BTreeMap<String, EncodedImage> {
    BTreeMap::from([(CAMERAS[0].into(), first), (CAMERAS[1].into(), second)])
}

fn prepare_images_serial(
    encoded: &BTreeMap<String, EncodedImage>,
    image_lut: &[f32; 256],
) -> anyhow::Result<Vec<f32>> {
    let mut images = vec![image_lut[0]; Model::IMAGE_ELEMENTS];
    for (camera, name) in CAMERAS.iter().enumerate() {
        let rgb = decode_image(&encoded[*name])?;
        for (pixel, values) in rgb.chunks_exact(3).enumerate() {
            for channel in 0..3 {
                images[camera * 3 * 224 * 224 + channel * 224 * 224 + pixel] =
                    image_lut[values[channel] as usize];
            }
        }
    }
    Ok(images)
}

#[test]
fn rejects_encoding_mismatch_and_malformed_base64() {
    let png = rgb_png([1, 2, 3]);
    let jpeg = rgb_jpeg([4, 5, 6]);
    assert_eq!(
        decode_image(&encoded("jpeg", &png))
            .unwrap_err()
            .to_string(),
        "Image encoding does not match bytes"
    );
    assert_eq!(
        decode_image(&encoded("png", &jpeg))
            .unwrap_err()
            .to_string(),
        "Image encoding does not match bytes"
    );
    let malformed = EncodedImage {
        encoding: "png".into(),
        data: "not-valid-base64".into(),
    };
    assert!(
        decode_image(&malformed)
            .unwrap_err()
            .to_string()
            .starts_with("Invalid base64 image")
    );
}

#[test]
fn rejects_wrong_dimensions_and_non_rgb8_png() {
    let wrong_size = png(223, 224, ExtendedColorType::Rgb8, &vec![7; 223 * 224 * 3]);
    assert_eq!(
        decode_image(&encoded("png", &wrong_size))
            .unwrap_err()
            .to_string(),
        "PI0.5 images must be 224x224 RGB uint8"
    );
    let grayscale = png(224, 224, ExtendedColorType::L8, &vec![8; 224 * 224]);
    assert_eq!(
        decode_image(&encoded("png", &grayscale))
            .unwrap_err()
            .to_string(),
        "PI0.5 requires original PNG RGB8; no palette/alpha/grayscale conversion"
    );
    let rgb16 = png(
        224,
        224,
        ExtendedColorType::Rgb16,
        &vec![0; 224 * 224 * 3 * 2],
    );
    assert_eq!(
        decode_image(&encoded("png", &rgb16))
            .unwrap_err()
            .to_string(),
        "PI0.5 requires original PNG RGB8; no palette/alpha/grayscale conversion"
    );
}

#[test]
fn accepts_rgb8_jpeg_without_model_construction() {
    let decoded = decode_image(&encoded("jpeg", &rgb_jpeg([20, 40, 60]))).unwrap();
    assert_eq!(decoded.len(), 224 * 224 * 3);
    assert!(decoded.iter().all(|value| (18..=62).contains(value)));
}

#[test]
fn rejects_non_rgb_and_truncated_jpeg_and_truncated_png() {
    assert_eq!(
        decode_image(&encoded("jpeg", &grayscale_jpeg(17)))
            .unwrap_err()
            .to_string(),
        "PI0.5 requires original JPEG RGB; no grayscale/CMYK conversion"
    );
    let mut jpeg = rgb_jpeg([20, 40, 60]);
    jpeg.truncate(jpeg.len() / 2);
    assert!(decode_image(&encoded("jpeg", &jpeg)).is_err());
    let mut png = rgb_png([20, 40, 60]);
    png.truncate(png.len() / 2);
    assert!(decode_image(&encoded("png", &png)).is_err());
}

#[test]
fn parallel_matches_serial_complete_prepared_bytes_for_all_format_pairs() {
    let pool = build_image_pool().unwrap();
    let lut = std::array::from_fn(|value| (value as f32 / 127.5) - 1.0);
    let fixtures = [
        cameras(
            encoded("png", &rgb_png([1, 20, 200])),
            encoded("png", &rgb_png([201, 19, 2])),
        ),
        cameras(
            encoded("jpeg", &rgb_jpeg([11, 80, 180])),
            encoded("jpeg", &rgb_jpeg([181, 79, 12])),
        ),
        cameras(
            encoded("png", &rgb_png([21, 90, 160])),
            encoded("jpeg", &rgb_jpeg([161, 89, 22])),
        ),
        cameras(
            encoded("jpeg", &rgb_jpeg([31, 100, 140])),
            encoded("png", &rgb_png([141, 99, 32])),
        ),
    ];
    for fixture in fixtures {
        let serial = prepare_images_serial(&fixture, &lut).unwrap();
        let parallel = prepare_images(&pool, &fixture, &lut).unwrap();
        assert_eq!(parallel, serial);
        assert_eq!(parallel.len() * size_of::<f32>(), 1_806_336);
        assert!(
            parallel[2 * 3 * 224 * 224..]
                .iter()
                .all(|value| *value == lut[0])
        );
    }
}

#[test]
fn preserves_camera_and_channel_order_and_masked_third_slot() {
    let pool = build_image_pool().unwrap();
    assert_eq!(pool.current_num_threads(), 2);
    let values = cameras(
        encoded("png", &rgb_png([1, 2, 3])),
        encoded("png", &rgb_png([4, 5, 6])),
    );
    let lut = std::array::from_fn(|value| value as f32);
    let prepared = prepare_images(&pool, &values, &lut).unwrap();
    let plane = 224 * 224;
    let camera = 3 * plane;
    assert_eq!(prepared.len(), 3 * camera);
    assert_eq!(prepared[0], 1.0);
    assert_eq!(prepared[plane], 2.0);
    assert_eq!(prepared[2 * plane], 3.0);
    assert_eq!(prepared[camera], 4.0);
    assert_eq!(prepared[camera + plane], 5.0);
    assert_eq!(prepared[camera + 2 * plane], 6.0);
    assert!(prepared[2 * camera..].iter().all(|value| *value == 0.0));
}

#[test]
fn both_errors_follow_fixed_camera_precedence() {
    let pool = build_image_pool().unwrap();
    let valid = encoded("png", &rgb_png([1, 2, 3]));
    let first_bad = EncodedImage {
        encoding: "png".into(),
        data: "not-valid-base64".into(),
    };
    let second_bad = EncodedImage {
        encoding: "webp".into(),
        data: String::new(),
    };
    let lut = [0.0; 256];
    assert!(
        prepare_images(&pool, &cameras(first_bad.clone(), valid.clone()), &lut)
            .unwrap_err()
            .to_string()
            .starts_with("Invalid base64 image")
    );
    assert_eq!(
        prepare_images(&pool, &cameras(valid.clone(), second_bad.clone()), &lut)
            .unwrap_err()
            .to_string(),
        "Image encoding must be png or jpeg"
    );
    for _ in 0..64 {
        let error = prepare_images(&pool, &cameras(first_bad.clone(), second_bad.clone()), &lut)
            .unwrap_err()
            .to_string();
        assert!(error.starts_with("Invalid base64 image"), "{error}");
    }
    assert_eq!(
        prepare_images(&pool, &cameras(second_bad, first_bad), &lut)
            .unwrap_err()
            .to_string(),
        "Image encoding must be png or jpeg"
    );
}

#[test]
fn pool_repeats_recovers_and_recreates_cleanly() {
    let valid = cameras(
        encoded("png", &rgb_png([10, 20, 30])),
        encoded("jpeg", &rgb_jpeg([40, 50, 60])),
    );
    let invalid = cameras(
        EncodedImage {
            encoding: "png".into(),
            data: "bad".into(),
        },
        valid[CAMERAS[1]].clone(),
    );
    let changed = cameras(
        encoded("jpeg", &rgb_jpeg([70, 80, 90])),
        encoded("png", &rgb_png([100, 110, 120])),
    );
    let lut = std::array::from_fn(|value| value as f32);
    let expected = {
        let pool = build_image_pool().unwrap();
        let before = prepare_images(&pool, &valid, &lut).unwrap();
        assert!(prepare_images(&pool, &invalid, &lut).is_err());
        let after = prepare_images(&pool, &valid, &lut).unwrap();
        assert_eq!(after, before);
        after
    };
    let changed_expected = {
        let pool = build_image_pool().unwrap();
        prepare_images(&pool, &changed, &lut).unwrap()
    };
    assert_ne!(changed_expected, expected);
    for _ in 0..16 {
        let pool = build_image_pool().unwrap();
        assert_eq!(pool.current_num_threads(), 2);
        for index in 0..16 {
            let (input, output) = if index % 2 == 0 {
                (&valid, &expected)
            } else {
                (&changed, &changed_expected)
            };
            let actual = prepare_images(&pool, input, &lut).unwrap();
            assert_eq!(actual.as_slice(), output.as_slice());
        }
    }
}

#[test]
fn pool_starts_two_workers_and_reports_bounded_shutdown() {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    let started = Arc::new(AtomicUsize::new(0));
    let exited = Arc::new(AtomicUsize::new(0));
    let started_hook = Arc::clone(&started);
    let exited_hook = Arc::clone(&exited);
    let pool = image_pool_builder()
        .start_handler(move |_| {
            started_hook.fetch_add(1, Ordering::SeqCst);
        })
        .exit_handler(move |_| {
            exited_hook.fetch_add(1, Ordering::SeqCst);
        })
        .build()
        .unwrap();
    pool.broadcast(|_| {});
    assert_eq!(started.load(Ordering::SeqCst), 2);
    drop(pool);
    let deadline = Instant::now() + Duration::from_secs(2);
    while exited.load(Ordering::SeqCst) != 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(exited.load(Ordering::SeqCst), 2);
}
