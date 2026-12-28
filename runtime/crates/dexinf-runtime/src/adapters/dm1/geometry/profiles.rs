//! Robot joint limits, kinematic transforms, and tool frames for DM1-Flash.
//! Distances use metres, angles use radians, and quaternions use (w, x, y, z).
use super::{Pose, Rotation, Vec3};
use crate::dm1_wire::Robot;

#[derive(Clone, Copy)]
pub(super) struct Joint {
    pub(super) origin: Pose,
    pub(super) axis: Vec3,
    pub(super) bounds: [f64; 2],
}

impl Joint {
    const fn new(pos: [f64; 3], rotation: [f64; 4], axis: [f64; 3], bounds: [f64; 2]) -> Self {
        Self {
            origin: Pose::from_quaternion(pos, rotation),
            axis: Vec3::new(axis),
            bounds,
        }
    }
}

pub(super) struct ArmModel {
    pub(super) name: &'static str,
    pub(super) joints: &'static [Joint],
    pub(super) end_from_joint: Pose,
    pub(super) flange_from_contact: Pose,
    pub(super) native_link: &'static str,
    pub(super) base_link: &'static str,
    pub(super) frame_key: &'static str,
    pub(super) tool_rotation: [[i8; 3]; 3],
    pub(super) calibration_kind: Option<&'static str>,
    pub(super) axis_convention: Option<&'static str>,
    pub(super) tcp_gripper_max: f64,
    pub(super) tcp_gripper_unit: &'static str,
    pub(super) joint_step_rad: f64,
    pub(super) position_tolerance_m: f64,
    pub(super) rotation_tolerance_rad: f64,
}

pub(super) fn robot_arms(robot: Robot) -> &'static [&'static ArmModel] {
    match robot {
        Robot::Dosw1 => &[&DOSW1, &DOSW1],
        Robot::Aloha => &[&ALOHA, &ALOHA],
        Robot::Yam => &[&YAM, &YAM],
        Robot::Nexarm => &[&NEXARM],
        Robot::Franka => &[&FRANKA],
        Robot::So101Nexarm => &[&SO101, &NEXARM],
        Robot::So101 => &[&SO101],
        Robot::Arx5 => &[&ARX5, &ARX5],
        Robot::Piperx => &[&PIPERX, &PIPERX],
    }
}

const DOSW1: ArmModel = ArmModel {
    name: "dosw1",
    joints: &[
        Joint::new(
            [0.0, 0.0, 0.1127],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-3.1416, 2.0944],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [
                -0.13586653143107544,
                -0.1358711302557462,
                0.6939313632833967,
                -0.6939298124821854,
            ],
            [0.0, 0.0, 1.0],
            [-2.9671, 0.17453],
        ),
        Joint::new(
            [0.27009, 0.0, 0.0],
            [0.55806023303518, 0.0, 0.0, 0.829800443663849],
            [0.0, 0.0, 1.0],
            [-0.087266, 3.1416],
        ),
        Joint::new(
            [0.0, 0.29015, 0.0],
            [
                -0.49999816339744835,
                0.4999999999966268,
                0.4999999999966268,
                0.5000018366025517,
            ],
            [0.0, 0.0, 1.0],
            [-3.0107, 3.0107],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [0.7071054825112363, 0.7071080798594735, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.7628, 1.7628],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [-0.7071054825112363, 0.7071080798594735, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-3.0107, 3.0107],
        ),
    ],
    end_from_joint: Pose::from_quaternion(
        [0.0, 0.0, 0.2466],
        [
            0.49999816339744835,
            0.4999999999966268,
            -0.4999999999966268,
            0.5000018366025517,
        ],
    ),
    flange_from_contact: Pose::from_quaternion([0.0049, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    native_link: "end_link",
    base_link: "base_link",
    frame_key: "dosw1_play_g2",
    tool_rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    calibration_kind: Some("nominal_mesh_geometry"),
    axis_convention: None,
    tcp_gripper_max: 0.07,
    tcp_gripper_unit: "metres",
    joint_step_rad: 0.08,
    position_tolerance_m: 0.003,
    rotation_tolerance_rad: 0.05,
};

const ALOHA: ArmModel = ArmModel {
    name: "aloha",
    joints: &[
        Joint::new(
            [0.0, 0.0, 0.123],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.618, 2.168],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [
                -0.04800843665857239,
                0.04801344301314855,
                0.7054761009125181,
                0.7054738622662738,
            ],
            [0.0, 0.0, 1.0],
            [0.0, 3.14],
        ),
        Joint::new(
            [0.28503, 0.0, 0.0],
            [-0.6239962203797329, 0.0, 0.0, 0.7814273587172438],
            [0.0, 0.0, 1.0],
            [-2.967, 0.0],
        ),
        Joint::new(
            [-0.021984, -0.25075, 0.0],
            [0.7071054825112363, 0.7071080798594735, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.745, 1.745],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [-0.7071054825112363, 0.7071080798594735, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.22, 1.22],
        ),
        Joint::new(
            [8.8259e-05, -0.091, 0.0],
            [0.7071054825112363, 0.7071080798594735, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.0944, 2.0944],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion(
        [0.0, 0.0, 0.1358],
        [-0.7071067811865475, 0.0, 0.7071067811865475, 0.0],
    ),
    native_link: "link6",
    base_link: "base_link",
    frame_key: "piper_virtual",
    tool_rotation: [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    calibration_kind: None,
    axis_convention: None,
    tcp_gripper_max: 0.1,
    tcp_gripper_unit: "metres",
    joint_step_rad: 0.08,
    position_tolerance_m: 0.003,
    rotation_tolerance_rad: 0.05,
};

const YAM: ArmModel = ArmModel {
    name: "yam",
    joints: &[
        Joint::new(
            [-3.55271e-18, -1.05495e-18, 0.0631],
            [0.7071054825112363, 0.0, 0.0, 0.7071080798594735],
            [0.0, 0.0, 1.0],
            [-2.61799, 3.13],
        ),
        Joint::new(
            [2.5e-05, -0.02, 0.0409],
            [
                0.49999816339744835,
                0.4999999999966268,
                0.5000018366025517,
                0.4999999999966268,
            ],
            [0.0, 0.0, 1.0],
            [0.0, 3.65],
        ),
        Joint::new(
            [0.264, 0.0, 6.77626e-21],
            [
                -1.3267948966775328e-06,
                0.9999999999991198,
                3.944221267297394e-31,
                -6.31090052332282e-30,
            ],
            [0.0, 0.0, 1.0],
            [0.0, 3.13],
        ),
        Joint::new(
            [-0.245, -0.0600003, -1.9984e-15],
            [1.0, -2.827355e-31, -5.7535e-14, 1.308588130075e-43],
            [0.0, 0.0, 1.0],
            [-1.5708, 1.5708],
        ),
        Joint::new(
            [-0.0739968, -0.0395003, 2.44738e-05],
            [
                0.49999816339744835,
                -0.4999999999966268,
                0.4999999999966268,
                0.5000018366025517,
            ],
            [0.0, 0.0, 1.0],
            [-1.5708, 1.5708],
        ),
        Joint::new(
            [-4.0742e-16, 0.0353, 0.0395],
            [
                -0.7071054825112363,
                0.7071080798594735,
                1.5217610767635065e-15,
                -1.7916145162751454e-15,
            ],
            [0.0, 0.0, 1.0],
            [-2.0944, 2.0944],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion(
        [-3.8898e-05, -9.681e-05, 0.14707299999999998],
        [-0.5, 0.5, 0.5, 0.5],
    ),
    native_link: "link_6",
    base_link: "base_link",
    frame_key: "yam_collection_linear4310",
    tool_rotation: [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    calibration_kind: Some("nominal_linear4310_mesh_transfer"),
    axis_convention: None,
    tcp_gripper_max: 1.0,
    tcp_gripper_unit: "fraction",
    joint_step_rad: 0.06,
    position_tolerance_m: 0.003,
    rotation_tolerance_rad: 0.05,
};

const NEXARM: ArmModel = ArmModel {
    name: "nexarm",
    joints: &[
        Joint::new(
            [0.00042383, 0.0, 0.071003],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [-2.0943951024, 2.0933724484],
        ),
        Joint::new(
            [-0.00041844, 0.03728, 0.039446],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-3.1400586728, 3.1415926536],
        ),
        Joint::new(
            [0.0348, -0.01893, 0.22535],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-4.4442722382, 1.8378317024],
        ),
        Joint::new(
            [0.027316, 0.0, -0.14239],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.8998350192, 4.3830492838],
        ),
        Joint::new(
            [0.049832, -0.018351, -0.00031098],
            [1.0, 0.0, 0.0, 0.0],
            [0.9999816706801926, 0.0, -0.006054610115502604],
            [-2.0933724484, 2.0943951024],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.035032, 0.0, -0.00022027], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion(
        [0.04595012, 0.0, -0.00029905],
        [1.0, 0.0, 0.0, 0.0],
    ),
    native_link: "gripper_link",
    base_link: "base_link",
    frame_key: "nexarm_gripper_contact",
    tool_rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    calibration_kind: Some("nominal_mesh_geometry"),
    axis_convention: None,
    tcp_gripper_max: 1.0,
    tcp_gripper_unit: "fraction",
    joint_step_rad: 0.15,
    position_tolerance_m: 0.005,
    rotation_tolerance_rad: 0.35,
};

const FRANKA: ArmModel = ArmModel {
    name: "franka",
    joints: &[
        Joint::new(
            [0.0, 0.0, 0.333],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.8973, 2.8973],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [0.7071067811865477, -0.7071067811865475, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.7628, 1.7628],
        ),
        Joint::new(
            [0.0, -0.316, 0.0],
            [0.7071067811865477, 0.7071067811865475, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.8973, 2.8973],
        ),
        Joint::new(
            [0.0825, 0.0, 0.0],
            [0.7071067811865477, 0.7071067811865475, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-3.0718, -0.0698],
        ),
        Joint::new(
            [-0.0825, 0.384, 0.0],
            [0.7071067811865477, -0.7071067811865475, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.8973, 2.8973],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [0.7071067811865477, 0.7071067811865475, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-0.0175, 3.7525],
        ),
        Joint::new(
            [0.088, 0.0, 0.0],
            [0.7071067811865477, 0.7071067811865475, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.8973, 2.8973],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.0, 0.0, 0.107], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion(
        [0.0, 0.0, 0.185],
        [-0.7071067811865475, 0.0, 0.7071067811865475, 0.0],
    ),
    native_link: "panda_link8",
    base_link: "panda_link0",
    frame_key: "franka_robotiq_droid_axes",
    tool_rotation: [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    calibration_kind: Some("estimated_mounting_geometry"),
    axis_convention: None,
    tcp_gripper_max: 1.0,
    tcp_gripper_unit: "fraction",
    joint_step_rad: 0.08,
    position_tolerance_m: 0.003,
    rotation_tolerance_rad: 0.05,
};

const PIPERX: ArmModel = ArmModel {
    name: "piperx",
    joints: &[
        Joint::new(
            [0.0, 0.0, 0.123],
            [2.6794896585028633e-08, 0.0, 0.0, 0.9999999999999997],
            [0.0, 0.0, 1.0],
            [-2.6179938, 2.6179938],
        ),
        Joint::new(
            [0.0, 0.0, 0.0],
            [
                0.7054776906589412,
                0.7054777121328968,
                -0.04797093868020739,
                0.04797097777198833,
            ],
            [0.0, 0.0, 1.0],
            [0.0, 3.1415926],
        ),
        Joint::new(
            [0.28503, 0.0, 0.0],
            [0.15117460508505787, 0.0, 0.0, 0.9885070757346033],
            [0.0, 0.0, 1.0],
            [-2.9670597, 0.0],
        ),
        Joint::new(
            [0.27364, 0.0, 0.0],
            [0.9991873758073309, 0.0, 0.0, 0.040306178524634466],
            [0.0, 0.0, 1.0],
            [-1.553343, 1.553343],
        ),
        Joint::new(
            [0.07466, 0.0, 0.0],
            [
                0.5000000133974483,
                -0.4999999999999998,
                0.4999999999999998,
                0.49999998660255174,
            ],
            [0.0, 0.0, 1.0],
            [-1.553343, 1.553343],
        ),
        Joint::new(
            [0.0, -0.035, 0.0],
            [0.7071067906599741, 0.707106771713121, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-2.8797932657906435, 2.8797932657906435],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion(
        [0.0, 0.0, 0.14223999999999998],
        [0.5, 0.5, -0.5, 0.5],
    ),
    native_link: "link6",
    base_link: "base_link",
    frame_key: "piper_x_virtual",
    tool_rotation: [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
    calibration_kind: Some("estimated_mounting_geometry"),
    axis_convention: None,
    tcp_gripper_max: 0.07,
    tcp_gripper_unit: "metres",
    joint_step_rad: 0.08,
    position_tolerance_m: 0.003,
    rotation_tolerance_rad: 0.05,
};

const ARX5: ArmModel = ArmModel {
    name: "arx5",
    joints: &[
        Joint::new(
            [0.0, 0.0, 0.0603],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-3.14, 2.618],
        ),
        Joint::new(
            [0.02, 0.0, 0.0402],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 3.14],
        ),
        Joint::new(
            [-0.264, 0.0, 0.0],
            [3.6732051033465744e-06, 0.9999999999932538, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 3.14],
        ),
        Joint::new(
            [0.245, 0.0, -0.056],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.57079632679, 1.55],
        ),
        Joint::new(
            [0.06575, -0.001, -0.0825],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.57, 1.57],
        ),
        Joint::new(
            [0.02845, 0.0, 0.0825],
            [3.6732051033465744e-06, 0.9999999999932538, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.57, 1.57],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion([0.14657, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    native_link: "link6",
    base_link: "base_link",
    frame_key: "robodojo_arx_x5_virtual",
    tool_rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    calibration_kind: None,
    axis_convention: None,
    tcp_gripper_max: 0.088,
    tcp_gripper_unit: "metres",
    joint_step_rad: 0.08,
    position_tolerance_m: 0.003,
    rotation_tolerance_rad: 0.05,
};

const SO101: ArmModel = ArmModel {
    name: "so101",
    joints: &[
        Joint::new(
            [0.0388353, -8.97657e-09, 0.0624],
            [
                -1.760363785199545e-12,
                -1.326794896676365e-06,
                0.9999999999982396,
                1.326794896676365e-06,
            ],
            [0.0, 0.0, 1.0],
            [-1.91986, 1.91986],
        ),
        Joint::new(
            [-0.0303992, -0.0182778, -0.0542],
            [
                -0.49999816339744835,
                0.4999999999966268,
                0.4999999999966268,
                0.5000018366025517,
            ],
            [0.0, 0.0, 1.0],
            [-1.74533, 1.74533],
        ),
        Joint::new(
            [-0.11257, -0.028, 1.73763e-16],
            [
                0.7071054825112363,
                -4.376672558070816e-16,
                1.8055643788175648e-16,
                0.7071080798594735,
            ],
            [0.0, 0.0, 1.0],
            [-1.69, 1.69],
        ),
        Joint::new(
            [-0.1349, 0.0052, 3.62355e-17],
            [
                -0.7071054825112363,
                -1.7295535595292473e-15,
                1.1162412341786658e-15,
                0.7071080798594735,
            ],
            [0.0, 0.0, 1.0],
            [-1.65806, 1.65806],
        ),
        Joint::new(
            [5.55112e-17, -0.0611, 0.0181],
            [
                0.01721007249293119,
                -0.017208133464804664,
                0.7068986593349474,
                0.7068960170901372,
            ],
            [0.0, 0.0, 1.0],
            [-2.74385, 2.84121],
        ),
    ],
    end_from_joint: Pose::from_quaternion([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    flange_from_contact: Pose::from_quaternion(
        [-0.0079, -0.000218121, -0.0981274],
        [-0.5, 0.5, -0.5, -0.5],
    ),
    native_link: "gripper_link",
    base_link: "base_link",
    frame_key: "so_follower_gripper_frame",
    tool_rotation: [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
    calibration_kind: Some("nominal_manufacturer_gripper_frame"),
    axis_convention: Some("approach_fixed_jaw_up_v2"),
    tcp_gripper_max: 1.0,
    tcp_gripper_unit: "fraction",
    joint_step_rad: 0.06,
    position_tolerance_m: 0.005,
    rotation_tolerance_rad: 0.35,
};

pub(super) const ARX5_SITE_FROM_CONTACT: Pose =
    Pose::from_quaternion([0.0015700000000000158, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);

// i2rt v1.4.9 linear_4310 SDK site. This chain is used only to verify
// concurrent SDK EEF/joint readings before anchoring in the training frame.
pub(super) fn yam_site(joints: [f64; 7]) -> Pose {
    const HALF_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const ORIGINS: [(Pose, Vec3); 6] = [
        (
            Pose::from_quaternion([0.0, 0.0, 0.068], [0.0, HALF_SQRT2, 0.0, -HALF_SQRT2]),
            Vec3::new([-1.0, 0.0, 0.0]),
        ),
        (
            Pose::from_quaternion([-0.0455, -0.0339, -0.02], [0.0, 0.0, 0.0, 1.0]),
            Vec3::Y,
        ),
        (
            Pose::from_quaternion([0.0, -0.0688, 0.264], [0.0, 0.0, 0.0, 1.0]),
            Vec3::Y,
        ),
        (
            Pose::from_quaternion([-0.0600003, -0.0688, -0.244999], [1.0, 0.0, 0.0, 0.0]),
            Vec3::Y,
        ),
        (
            Pose::from_quaternion([-0.0405003, 0.0338995, -0.0739989], [1.0, 0.0, 0.0, 0.0]),
            Vec3::X,
        ),
        (
            Pose::from_quaternion(
                [0.0404996, 0.0, -0.0356],
                [0.0, HALF_SQRT2, HALF_SQRT2, 0.0],
            ),
            Vec3::Z,
        ),
    ];
    const GRASP_SITE: Pose =
        Pose::from_quaternion([0.000038898, 0.00009681, 0.146773], [1.0, 0.0, 0.0, 0.0]);
    let mut pose = Pose::IDENTITY;
    for ((origin, axis), angle) in ORIGINS.into_iter().zip(joints) {
        pose = pose.compose(origin);
        pose.rotation = pose.rotation.compose(Rotation::axis_angle(axis, angle));
    }
    pose.compose(GRASP_SITE)
}
