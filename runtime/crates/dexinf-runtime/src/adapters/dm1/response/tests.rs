use super::*;

const IDS: [u32; 5] = [10, THINK_CLOSE_ID, 20, 21, MESSAGE_END_ID];

#[test]
fn publishes_groundings_with_the_action_chunk() {
    let continuation = concat!(
        "杯子：<box view='1' xyxy=\"125,250,1000,1000\">green cup</box>。",
        "Left wrist point <point view=\"2\" xy='.5,.25'>",
        "</think>\n\n",
        "Pick it up at <point view='3' xy=\".00703125,1\">contact</point>.",
        "<|im_end|>",
    );
    let result = cot(true, &IDS, continuation, 112).unwrap();
    let full_text = format!("<think>\n{continuation}");
    assert_eq!(result["text"], full_text);
    assert_eq!(result["raw_text"], full_text);
    assert_eq!(result["answer"], result["plan"]);
    assert_eq!(result["stopped"], true);
    assert_eq!(result["structure_valid"], true);
    assert_eq!(result["reused_cached_cot"], false);
    assert_eq!(result["token_ids"], json!(IDS));
    assert_eq!(result["token_count"], 5);
    assert_eq!(result["cot_tokens"], 5);
    assert_eq!(result["prompt_tokens"], 112);
    assert_eq!(
        result["boxes"][0],
        json!({
            "view": 1,
            "camera": "front",
            "label": "green cup",
            "context": "杯子：green cup。Left wrist point",
            "xyxy_norm": [0.125, 0.25, 1.0, 1.0],
            "xyxy_px": [80, 120, 639, 479],
        })
    );
    assert_eq!(result["points"][0]["label"], "Left wrist point");
    assert_eq!(result["points"][0]["camera"], "left_wrist");
    assert_eq!(result["points"][0]["xy_px"], json!([320, 120]));
    assert_eq!(result["points"][1]["label"], "contact");
    assert_eq!(result["points"][1]["camera"], "right_wrist");
    assert_eq!(result["points"][1]["xy_px"], json!([4, 479]));
    assert_eq!(cot(true, &IDS, &full_text, 112).unwrap(), result);
}

#[test]
fn ignores_bad_tags_individually_and_preserves_unicode_context() {
    let before = "猫".repeat(70);
    let after = "狗".repeat(70);
    let text = format!(
        "{before}<point view='1' xy='0,1'>target</point>{after}\
        <box view='1' xyxy='5,6,2,10'>inverted</box>\
        <point view='4' xy='1,2'>unknown view</point>\
        <point view='2' xy='1e2,0'>bad number</point>\
        <point view='2' xy='1001,0'>out of bounds</point>\
        <point view='2' xy='1'>missing dynamics</point>\
        </think>\n\nMove to the target.<|im_end|>",
    );
    let output = cot(true, &IDS, &text, 1).unwrap();
    assert_eq!(output["boxes"], json!([]));
    assert_eq!(output["points"].as_array().unwrap().len(), 1);
    assert_eq!(
        output["points"][0]["context"],
        format!("{}target{}", "猫".repeat(64), "狗".repeat(64))
    );
}

#[test]
fn rejects_incomplete_tokens_and_envelopes() {
    let valid_text = "Think.</think>\n\nMove now.<|im_end|>";
    for ids in [
        &[][..],
        &[10, 20, 21, MESSAGE_END_ID][..],
        &[THINK_OPEN_ID, THINK_CLOSE_ID, 20, 21, MESSAGE_END_ID][..],
        &[THINK_CLOSE_ID, 20, MESSAGE_END_ID][..],
        &[THINK_CLOSE_ID, 20, 21][..],
        &[THINK_CLOSE_ID, 20, 21, MESSAGE_END_ID, 22][..],
    ] {
        assert!(
            cot(true, ids, valid_text, 10)
                .unwrap_err()
                .is::<IncompleteModelResponse>()
        );
    }
    for text in [
        "Think.<|im_end|>",
        "Think.</think>\n\nMove now.",
        "Think.</think> \n<|im_end|>",
        "Think.</think>Move now.<|im_end|>trailing text",
        "Think.</think><|im_start|>Move now.<|im_end|>",
        "Think.</think><think>Move now.<|im_end|>",
        "Think.</think>Move now.</think><|im_end|>",
    ] {
        assert!(
            cot(true, &IDS, text, 10)
                .unwrap_err()
                .is::<IncompleteModelResponse>()
        );
    }
}

#[test]
fn no_cot_has_the_legacy_empty_schema() {
    assert_eq!(
        cot(false, &[], "", 20).unwrap(),
        json!({
            "enabled": false,
            "text": "",
            "raw_text": "",
            "token_ids": [],
            "token_count": 0,
            "cot_tokens": 0,
            "thinking": "",
            "answer": "",
            "plan": "",
            "prompt_tokens": 20,
            "stopped": false,
            "structure_valid": false,
            "boxes": [],
            "points": [],
            "reused_cached_cot": false,
        })
    );
    assert!(cot(false, &[1], "generated", 20).is_err());
}

#[test]
fn actions_scale_pose_clip_grippers_and_keep_termination() {
    let bounds = Actions {
        min: vec![-2.0; ACTION_DIM],
        max: vec![4.0; ACTION_DIM],
    };
    let mut raw = vec![2.0; ACTION_ROWS * ACTION_DIM];
    raw[13] = -7.0;
    raw[27] = 7.0;
    raw[63] = 10.0;
    raw[ACTION_DIM + 7] = -1.0;
    raw[ACTION_DIM + 21] = 1.0;
    let actions = bounds.denormalize(&raw).unwrap();
    assert_eq!(actions.len(), 50);
    assert_eq!(actions[0].len(), 64);
    for dim in (7..13).chain(21..27) {
        assert_eq!(actions[0][dim], 7.0);
    }
    for dim in (0..7).chain(14..21).chain(28..63) {
        assert_eq!(actions[0][dim], 0.0);
    }
    assert_eq!(actions[0][13], -2.0);
    assert_eq!(actions[0][27], 4.0);
    assert_eq!(actions[0][63], 10.0);
    assert_eq!(actions[1][7], -2.0);
    assert_eq!(actions[1][21], 4.0);
    assert_eq!(actions[1][13], 2.0);

    assert!(bounds.denormalize(&raw[..raw.len() - 1]).is_err());
    raw[0] = f32::NAN;
    assert!(bounds.denormalize(&raw).is_err());
    raw[0] = 0.0;
    raw[7] = f32::MAX;
    assert!(bounds.denormalize(&raw).is_err());
}
