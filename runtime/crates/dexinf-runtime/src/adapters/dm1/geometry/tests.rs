use super::*;

const STEPS: [usize; 3] = [0, 14, 49];

fn reference() -> Value {
    serde_json::from_str(include_str!("python-reference.json")).unwrap()
}

fn parse_numbers(v: &Value) -> Vec<f64> {
    serde_json::from_value(v.clone()).unwrap()
}

fn state_from(values: &Value, space: Control, joint_units: JointUnits) -> State {
    State {
        values: parse_numbers(values),
        space,
        joint_units,
        franka_rpy: false,
        yam_joint_values: None,
    }
}

fn relative_actions(magnitude: f64) -> Vec<Vec<f32>> {
    (1..=CHUNK)
        .map(|step| {
            let ratio = magnitude * step as f64 / CHUNK as f64;
            let mut row = vec![0.0; ACTION_WIDTH];
            for (offset, values) in ACTION_OFFSETS.into_iter().zip([
                [0.003, -0.0033, 0.0051, 0.009, -0.003, 0.01, 0.08],
                [-0.008, 0.003, 0.0032, -0.012, -0.008, 0.0033, -0.075],
            ]) {
                for (output, relative) in row[offset..offset + 7].iter_mut().zip(values) {
                    *output = (relative * ratio) as f32;
                }
            }
            row
        })
        .collect()
}

fn numerical(actual: &Value, expected: &Value, tolerance: f64, label: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            assert!(
                (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= tolerance,
                "{label}: {a} != {b}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{label} length");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                numerical(x, y, tolerance, &format!("{label}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{label} key count");
            for (key, actual) in a {
                numerical(actual, &b[key], tolerance, &format!("{label}.{key}"));
            }
        }
        _ => assert_eq!(actual, expected, "{label}"),
    }
}

fn compare_rows(actual: &[Vec<f64>], expected: &Value, tolerance: f64, label: &str) {
    assert_eq!(actual.len(), CHUNK);
    for (fixture_index, step) in STEPS.into_iter().enumerate() {
        numerical(
            &json!(actual[step]),
            &expected[fixture_index],
            tolerance,
            &format!("{label} step {step}"),
        );
    }
}

fn joint_check(robot: Robot, data: &Value, units: JointUnits, calibration: Option<&Value>) {
    let angles = state_from(&data["joint"], Control::Joint, units);
    let controller = RobotObservation::new(robot, &angles, Control::Joint, calibration).unwrap();
    let label = format!("{} joint ({})", robot.as_str(), units.as_str());
    let tcp = controller.restore_tcp(&relative_actions(1.0)).unwrap();
    let plan = controller.plan_joint(&tcp).unwrap();
    assert_eq!(
        json!(plan.hold_steps),
        data["diagnostic"]["hold_steps"],
        "{label}"
    );
    assert_eq!(
        json!(plan.policy_steps),
        data["diagnostic"]["policy_steps"],
        "{label}"
    );
    let clocks = STEPS.map(|i| plan.policy_indices[i]);
    numerical(
        &json!(clocks),
        &data["diagnostic"]["policy_indices"],
        0.0,
        &label,
    );
    compare_rows(&plan.response, &data["joint_out"], 1e-6, &label);
    compare_rows(
        &plan.command_tcp,
        &data["diagnostic"]["command_tcp"],
        1e-7,
        &label,
    );
    numerical(
        &json!(plan.verified_errors),
        &data["diagnostic"]["verified_errors"],
        1e-7,
        &label,
    );
}

#[test]
fn all_nine_robots_match_python_geometry_fixture() {
    let fixtures = reference();
    for robot in Robot::ALL {
        let name = robot.as_str();
        let expected = &fixtures[name];
        numerical(&metadata(robot), &expected["metadata"], 1e-12, name);
        let expected = &expected["geometry"];
        let units = match robot {
            Robot::So101 => JointUnits::LerobotDegrees,
            Robot::So101Nexarm => JointUnits::Composite,
            _ => JointUnits::Radians,
        };
        for (key, space, control, expected_key) in [
            ("joint", Control::Joint, Control::Tcp, "tcp_out"),
            ("tcp", Control::Tcp, Control::Tcp, "tcp_out"),
            ("eef", Control::Eef, Control::Eef, "eef_out"),
        ] {
            let measured = state_from(&expected[key], space, units);
            let observation = RobotObservation::new(robot, &measured, control, None).unwrap();
            numerical(
                &json!(observation.tcp_anchor()),
                &expected["tcp"],
                1e-12,
                name,
            );
            let output = observation.restore(&relative_actions(1.0)).unwrap();
            compare_rows(
                &output,
                &expected[expected_key],
                1e-11,
                &format!("{name} {key}"),
            );
        }
        joint_check(robot, expected, units, None);
    }
}

#[test]
fn python_sdk_state_and_calibrations_match() {
    let fixtures = reference();
    for (robot, input, control) in [
        (Robot::Arx5, "dexeval_eef", Control::Tcp),
        (Robot::Yam, "dexeval_eef", Control::Eef),
        (Robot::Franka, "dexeval_rpy", Control::Eef),
    ] {
        let label = robot.as_str();
        let expected = &fixtures[label]["geometry"];
        let mut observed = state_from(&expected[input], Control::Eef, JointUnits::Radians);
        observed.franka_rpy = robot == Robot::Franka;
        if robot == Robot::Yam {
            observed.yam_joint_values = Some(parse_numbers(&expected["joint"]));
        }
        let observation = RobotObservation::new(robot, &observed, control, None).unwrap();
        numerical(
            &json!(observation.tcp_anchor()),
            &expected["tcp"],
            1e-12,
            label,
        );
        let poses = observation.restore(&relative_actions(1.0)).unwrap();
        compare_rows(
            &poses,
            &expected[if control == Control::Eef {
                "dexeval_eef_out"
            } else {
                "tcp_out"
            }],
            1e-11,
            label,
        );
        if robot == Robot::Yam {
            assert_eq!(observation.eef_frame(), ["i2rt_grasp_site"; 2]);
            observed.values[0] += 0.002;
            assert!(RobotObservation::new(robot, &observed, control, None).is_err());
        }
    }

    let so101 = &fixtures["so101"];
    let calibration = &so101["test_calibration"];
    for (key, units) in [
        ("normalized", JointUnits::LerobotNormalized),
        ("urdf", JointUnits::UrdfRadians),
    ] {
        let case = &so101[key];
        joint_check(Robot::So101, case, units, Some(calibration));
        let joints = state_from(&case["joint"], Control::Joint, units);
        let observation =
            RobotObservation::new(Robot::So101, &joints, Control::Tcp, Some(calibration)).unwrap();
        assert_eq!(
            observation.calibration_sha256(),
            &so101["test_calibration_sha256"]
        );
        let output = observation.restore(&relative_actions(1.0)).unwrap();
        compare_rows(&output, &case["tcp_out"], 1e-11, key);
    }
}

#[test]
fn rejects_invalid_dimension_and_pose_before_model_execution() {
    let fixtures = reference();
    let expected = &fixtures["piperx"]["geometry"];
    let mut measured = state_from(&expected["joint"], Control::Joint, JointUnits::Radians);
    measured.values[1] = f64::NAN;
    assert!(RobotObservation::new(Robot::Piperx, &measured, Control::Joint, None).is_err());
    measured = state_from(&expected["tcp"], Control::Tcp, JointUnits::Radians);
    assert!(RobotObservation::new(Robot::Piperx, &measured, Control::Joint, None).is_err());
    measured.values[0] = 30.0;
    assert!(RobotObservation::new(Robot::Piperx, &measured, Control::Tcp, None).is_err());
    measured.values = vec![0.0; 13];
    assert!(RobotObservation::new(Robot::Piperx, &measured, Control::Tcp, None).is_err());
}

#[test]
fn piperx_uses_reference_clock_when_a_target_requires_holding() {
    let fixtures = reference();
    let expected = &fixtures["piperx"]["geometry"];
    let state = state_from(&expected["joint"], Control::Joint, JointUnits::Radians);
    let observation = RobotObservation::new(Robot::Piperx, &state, Control::Joint, None).unwrap();
    let actions: Vec<Vec<f32>> = (1..=CHUNK)
        .map(|i| {
            let progress = i as f64 / CHUNK as f64;
            let mut row = vec![0.0; ACTION_WIDTH];
            for (start, delta) in ACTION_OFFSETS.into_iter().zip([
                [0.030, -0.033, 0.051, 0.09, -0.03, 0.1, 1.2],
                [-0.08, 0.03, 0.032, -0.12, -0.08, 0.033, -0.75],
            ]) {
                for (slot, v) in row[start..start + 7].iter_mut().zip(delta) {
                    *slot = (progress * v) as f32 * 10.0;
                }
            }
            row
        })
        .collect();
    let hold = observation
        .plan_joint(&observation.restore_tcp(&actions).unwrap())
        .unwrap();
    assert_eq!(hold.hold_steps, 20);
    assert_eq!(hold.policy_steps, 11.78125);
    assert!(
        hold.response
            .iter()
            .skip(30)
            .all(|row| *row == hold.response[49])
    );
    numerical(
        &json!(hold.response[49]),
        &json!([
            -0.7341666464785571,
            1.267427486256353,
            -2.049792547501522,
            0.3686295518841731,
            -0.6045519948774496,
            0.3804498844857502,
            0.07,
            1.7030104822907073,
            0.858943299927291,
            -0.9889977000118677,
            -1.553343,
            1.0343767417105734,
            -2.17041416127354,
            0.0,
        ]),
        1e-7,
        "held PiperX target",
    );
}
