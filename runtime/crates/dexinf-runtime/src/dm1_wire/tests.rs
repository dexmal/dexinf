use super::{Control, Field, Mode, RequestBody, Robot, Route, SO101_NEXARM_CALIBRATION_SHA256};
use serde_json::json;

fn scalar(name: &str, value: &str) -> Field {
    Field {
        name: name.into(),
        filename: None,
        bytes: value.as_bytes().into(),
    }
}

fn image(name: &str, filename: &str, id: u8) -> Field {
    Field {
        name: name.into(),
        filename: Some(filename.into()),
        bytes: vec![id],
    }
}

fn observation(robot: Robot, space: Control) -> Vec<Field> {
    let mut fields = vec![
        scalar("text", " pick up the blue block "),
        scalar("state_space", space.as_str()),
        scalar("states", &json!(vec![0; robot.width(space)]).to_string()),
    ];
    if robot == Robot::So101Nexarm && space == Control::Joint {
        fields.extend([
            scalar(
                "joint_units",
                r#"{"left":"lerobot_degrees","right":"urdf_radians"}"#,
            ),
            scalar(
                "calibration_sha256",
                &json!({"left": SO101_NEXARM_CALIBRATION_SHA256}).to_string(),
            ),
        ]);
    }
    fields.extend(
        robot
            .cameras()
            .iter()
            .enumerate()
            .map(|(index, _)| image("image", &format!("image_{index}.jpg"), index as u8)),
    );
    fields
}

#[test]
fn validates_all_36_documented_inference_routes() {
    for mode in [Mode::Cot, Mode::NoCot] {
        for robot in Robot::ALL {
            for control in [Control::Joint, Control::Tcp] {
                let request = Route::parse(
                    mode.as_str(),
                    robot.as_str(),
                    Some(control.as_str()),
                    "process_frame",
                )
                .unwrap()
                .read(observation(robot, Control::Joint))
                .unwrap();
                assert_eq!(request.route.mode, mode);
                assert_eq!(request.route.robot, robot);
                assert_eq!(request.route.control, control);
                let RequestBody::Infer(observation) = request.operation else {
                    panic!()
                };
                assert_eq!(observation.instruction, "pick up the blue block");
                assert_eq!(observation.state.values.len(), robot.width(Control::Joint));
                assert_eq!(
                    observation.images,
                    (0..robot.cameras().len() as u8)
                        .map(|i| Some(vec![i]))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}

#[test]
fn supports_older_eef_dispatch_and_so101_joint_output() {
    for control in [None, Some("tcp"), Some("eef")] {
        let route = Route::parse("nocot", "nexarm", control, "process_frame").unwrap();
        let mut form = observation(Robot::Nexarm, Control::Eef);
        form.retain(|field| field.name != "state_space");
        form.push(scalar("control_mode", "eef"));
        let request = route.read(form).unwrap();
        assert_eq!(request.route.control, Control::Eef);
        let RequestBody::Infer(observation) = request.operation else {
            panic!()
        };
        assert_eq!(observation.state.space, Control::Eef);
    }

    let route = Route::parse("no_cot", "so101", Some("tcp"), "process_frame").unwrap();
    let mut form = observation(Robot::So101, Control::Joint);
    form.extend([
        scalar("control_mode", "eef"),
        scalar("output_mode", "joint"),
        scalar("robot_type", "dm05_so101"),
        scalar("joint_units", "lerobot_degrees"),
    ]);
    let request = route.read(form).unwrap();
    assert_eq!(request.route.control, Control::Joint);
    let RequestBody::Infer(observation) = request.operation else {
        panic!()
    };
    assert!(observation.so101_eef_joint);
}

#[test]
fn validates_history_operations_and_camera_sparsity() {
    let route = Route::parse("no_cot", "nexarm", None, "start_episode").unwrap();
    let request = route.read(vec![scalar("session_id", " abc ")]).unwrap();
    assert_eq!(request.session_id.as_deref(), Some("abc"));
    assert!(matches!(request.operation, RequestBody::Start));
    assert!(route.read(vec![]).is_err());
    let route = Route::parse("no_cot", "nexarm", None, "end_episode").unwrap();
    assert!(matches!(
        route
            .read(vec![scalar("session_id", "abc")])
            .unwrap()
            .operation,
        RequestBody::End
    ));

    for (robot, primary) in [("nexarm", 2), ("franka", 1), ("so101", 0)] {
        let route = Route::parse("no_cot", robot, None, "push_history_frame").unwrap();
        let request = route
            .read(vec![
                scalar("session_id", "abc"),
                scalar("logical_action_step", "30"),
                image("image", "history_main.jpg", 5),
            ])
            .unwrap();
        let RequestBody::Push(frame) = request.operation else {
            panic!()
        };
        assert_eq!(frame.step, 30);
        assert_eq!(frame.images[primary], Some(vec![5]));
        assert_eq!(frame.images.iter().flatten().count(), 1);
    }

    let push = Route::parse("no_cot", "aloha", Some("joint"), "push_history_frame").unwrap();
    let form = || {
        vec![
            scalar("session_id", "abc"),
            scalar("logical_action_step", "30"),
        ]
    };
    let mut one_camera = form();
    one_camera.push(image("image", "history_main.jpg", 0));
    assert!(push.read(one_camera).is_err());
    let mut all_cameras = form();
    all_cameras.extend([
        image("image_right", "sample.jpg", 3),
        image("image_overview", "sample.jpg", 1),
        image("image_left", "sample.jpg", 2),
    ]);
    let RequestBody::Push(frame) = push.read(all_cameras).unwrap().operation else {
        panic!()
    };
    assert_eq!(
        frame.images,
        vec![Some(vec![1]), Some(vec![2]), Some(vec![3])]
    );
}

#[test]
fn nexarm_uses_explicit_roles_before_filenames() {
    let route = Route::parse("no_cot", "nexarm", Some("tcp"), "process_frame").unwrap();
    let mut form = observation(Robot::Nexarm, Control::Joint);
    form.retain(|field| field.filename.is_none());
    form.extend([
        image("image", "front.png", 1),
        image("image", "left.png", 2),
        image("image", "right.png", 3),
        image("image", "wrist.png", 4),
    ]);
    let RequestBody::Infer(observation) = route.read(form).unwrap().operation else {
        panic!()
    };
    assert_eq!(
        observation.images,
        vec![Some(vec![2]), Some(vec![3]), Some(vec![1]), Some(vec![4])]
    );

    let mut form = self::observation(Robot::Nexarm, Control::Joint);
    form.push(scalar(
        "image_streams",
        r#"["right","wrist","left","front"]"#,
    ));
    let RequestBody::Infer(observation) = route.read(form).unwrap().operation else {
        panic!()
    };
    assert_eq!(
        observation.images,
        vec![Some(vec![2]), Some(vec![0]), Some(vec![3]), Some(vec![1])]
    );
}

#[test]
fn rejects_ambiguous_states_stale_schema_and_conflicting_mode() {
    let route = Route::parse("no_cot", "piperx", Some("tcp"), "process_frame").unwrap();
    let mut form = observation(Robot::Piperx, Control::Joint);
    form.retain(|field| field.name != "state_space");
    assert!(route.read(form).is_err());
    let mut form = observation(Robot::Piperx, Control::Joint);
    form.extend([scalar("cot", "off"), scalar("cot", "on")]);
    assert!(route.read(form).is_err());
    let mut form = observation(Robot::Piperx, Control::Joint);
    form.push(scalar("action_head", "joint"));
    assert!(route.read(form).is_err());
    let mut form = observation(Robot::Piperx, Control::Joint);
    form.push(scalar("session_id", "abc"));
    assert!(route.read(form).is_err());
}

#[test]
fn validates_so101_encoder_calibration() {
    let route = Route::parse("no_cot", "so101", Some("joint"), "process_frame").unwrap();
    let motors = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ];
    let row = json!({"range_min": 0, "range_max": 4095, "drive_mode": 1});
    let valid = motors
        .into_iter()
        .map(|motor| (motor.to_string(), row.clone()))
        .collect::<serde_json::Map<_, _>>();
    let form = |calibration: &serde_json::Map<String, serde_json::Value>| {
        let mut fields = observation(Robot::So101, Control::Joint);
        fields.extend([
            scalar("joint_units", "lerobot_normalized"),
            scalar("calibration", &json!(calibration).to_string()),
        ]);
        fields
    };
    assert!(route.read(form(&valid)).is_ok());
    for (min, max, drive_mode) in [(-1, 4095, 0), (100, 100, 0), (0, 4096, 0), (0, 4095, 2)] {
        let mut invalid = valid.clone();
        invalid.insert(
            "gripper".into(),
            json!({"range_min": min, "range_max": max, "drive_mode": drive_mode}),
        );
        assert!(route.read(form(&invalid)).is_err());
    }
}
