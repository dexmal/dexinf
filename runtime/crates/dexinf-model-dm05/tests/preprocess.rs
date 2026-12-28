use approx::assert_abs_diff_eq;
use dm05_fastinfer::preprocess::{
    IMAGE_ELEMENTS, NormStats, bin_normalized_state, preprocess_image,
    preprocess_image_fp16_into_profiled, preprocess_image_into,
};
use half::f16;

#[test]
fn quantile_normalization_matches_python_contract() {
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/legacy_norm_stats.json"
    ));
    let stats = NormStats::load(path).expect("load norm stats");
    let state = [-0.39520767, 0.334803, 0.5, 2.5, 0.0, -0.1, 0.02, 42.0];
    let normalized = stats.normalize_state(&state).expect("normalize state");
    assert_abs_diff_eq!(normalized[0], -1.0, epsilon = 1e-6);
    assert_abs_diff_eq!(normalized[1], 1.0, epsilon = 1e-5);
    assert_eq!(normalized[7], 0.0);
}

#[test]
fn legacy_quantile_state_normalization_still_clips_out_of_range_values() {
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/legacy_norm_stats.json"
    ));
    let stats = NormStats::load(path).expect("load legacy q01/q99 norm stats");
    let state = [-99.0, 99.0, 0.5, 2.5, 0.0, -0.1, 0.02, 42.0];
    let normalized = stats.normalize_state(&state).expect("normalize state");
    assert_abs_diff_eq!(normalized[0], -1.0, epsilon = 1e-6);
    assert_abs_diff_eq!(normalized[1], 1.0, epsilon = 1e-5);
}

#[test]
fn state_bins_match_numpy_floor_definition() {
    assert_eq!(
        bin_normalized_state(&[-1.0, 0.0, 1.0], 256),
        vec![0, 127, 255]
    );
}

#[test]
fn action_denormalization_preserves_zero_width_dimensions() {
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/legacy_norm_stats.json"
    ));
    let stats = NormStats::load(path).expect("load norm stats");
    let output = stats
        .denormalize_action(&[0.0; 14], 7)
        .expect("denormalize actions");
    assert_eq!(output.len(), 14);
    assert_abs_diff_eq!(output[0], 0.0870005, epsilon = 1e-5);
    assert_abs_diff_eq!(output[7], 0.0870005, epsilon = 1e-5);
}

#[test]
fn t0_min_max_contract_maps_raw_state_8_to_shared_22_then_model_32_without_clipping() {
    let stats = NormStats::from_bytes(
        include_bytes!("fixtures/t0_norm_stats_22.json"),
        "T0 22-dimensional fixture",
    )
    .expect("parse T0 min/max fixture");
    let raw_state = [2.0, -2.0, 0.0, 0.5, -0.5, 1.0, -1.0, 999.0];
    let normalized = stats
        .normalize_state(&raw_state)
        .expect("normalize T0 state");
    assert_eq!(stats.state.minimum.len(), 22);
    assert_eq!(stats.action.minimum.len(), 22);
    assert_eq!(normalized.len(), 32);
    assert!(normalized[0] > 1.0, "T0 state normalization must not clip");
    assert!(normalized[1] < -1.0, "T0 state normalization must not clip");
    assert_eq!(&normalized[7..], &[0.0; 25]);
}

#[test]
fn t0_action_uses_only_first_seven_of_twenty_two_bounds_without_clipping() {
    let stats = NormStats::from_bytes(
        include_bytes!("fixtures/t0_norm_stats_22.json"),
        "T0 22-dimensional fixture",
    )
    .expect("parse T0 min/max fixture");
    let mut normalized = [0.0_f32; 14];
    normalized[0] = 2.0;
    normalized[7] = -2.0;
    let actions = stats
        .denormalize_action(&normalized, 7)
        .expect("denormalize first seven T0 controls");
    assert_eq!(actions.len(), 14);
    assert!(actions[0] > stats.action.maximum[0]);
    assert!(actions[7] < stats.action.minimum[0]);
}

#[test]
fn direct_image_output_matches_owned_preprocessing() {
    let encoded = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/image_0.png"
    ))
    .expect("read image golden");
    let owned = preprocess_image(&encoded).expect("preprocess owned image");
    let mut direct = vec![0.0_f32; IMAGE_ELEMENTS];
    preprocess_image_into(&encoded, &mut direct).expect("preprocess image into output");
    assert_eq!(direct, owned.values);
}

#[test]
fn fp16_image_output_matches_rounding_the_python_pixels() {
    let encoded = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/image_0.png"
    ))
    .expect("read image golden");
    let owned = preprocess_image(&encoded).expect("preprocess owned image");
    let mut fp16 = vec![0_u16; IMAGE_ELEMENTS];
    preprocess_image_fp16_into_profiled(&encoded, &mut fp16)
        .expect("preprocess FP16 image into output");
    let expected: Vec<_> = owned
        .values
        .iter()
        .map(|value| f16::from_f32(*value).to_bits())
        .collect();
    assert_eq!(fp16, expected);
}

#[test]
fn robotwin_quantiles_preserve_absolute_fourteen_dimensional_actions() {
    let bounds = serde_json::json!({"q01":vec![-2.0;14],"q99":vec![2.0;14],"mean":vec![0.0;14],"std":vec![1.0;14]});
    let stats = NormStats::from_bytes(
        &serde_json::to_vec(&serde_json::json!({"norm_stats":{"state":bounds,"action":bounds}}))
            .unwrap(),
        "RoboTwin fixture",
    )
    .unwrap();
    let state = stats.normalize_state(&[99.0; 14]).unwrap();
    assert_eq!(state.len(), 14);
    assert!(state.iter().all(|v| *v <= 1.0 && *v > 0.99));
    assert!(stats.normalize_state(&[0.0; 8]).is_err());
    let actions = stats.denormalize_action(&vec![0.0; 50 * 14], 14).unwrap();
    assert_eq!(actions.len(), 700);
    // Absolute qpos is the quantile midpoint, independent of observation state.
    assert!(actions.iter().all(|v| v.abs() < 1e-6));
}
