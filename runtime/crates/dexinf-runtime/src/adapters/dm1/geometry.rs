//! Native kinematics and relative TCP action restoration for DM1-Flash.
use crate::dm1_wire::{Control, JointUnits, Robot, State};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod profiles;
use profiles::{ArmModel, robot_arms};

const CHUNK: usize = 50;
const ACTION_WIDTH: usize = 64;
const ACTION_OFFSETS: [usize; 2] = [7, 21];
const SO101_MOTORS: [&str; 6] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
];
const COMPOSITE_SO101_SPANS: [f64; 5] = [2554.0, 2391.0, 2213.0, 2199.0, 4095.0];
const LEVELS: [f64; 6] = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125];

#[derive(Clone, Copy)]
struct Vec3([f64; 3]);

impl Vec3 {
    const ZERO: Self = Self([0.0; 3]);
    const X: Self = Self([1.0, 0.0, 0.0]);
    const Y: Self = Self([0.0, 1.0, 0.0]);
    const Z: Self = Self([0.0, 0.0, 1.0]);

    fn add(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }

    fn sub(self, b: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] - b.0[i]))
    }

    fn scale(self, factor: f64) -> Self {
        Self(self.0.map(|x| x * factor))
    }

    fn dot(self, b: Self) -> f64 {
        self.0.iter().zip(b.0).map(|(x, y)| x * y).sum()
    }

    fn cross(self, b: Self) -> Self {
        let [x, y, z] = self.0;
        let [u, v, w] = b.0;
        Self([y * w - z * v, z * u - x * w, x * v - y * u])
    }

    fn magnitude(self) -> f64 {
        let [x, y, z] = self.0;
        x.hypot(y.hypot(z))
    }
}

#[derive(Clone, Copy)]
struct Rotation {
    w: f64,
    v: Vec3,
}

impl Rotation {
    const IDENTITY: Self = Self {
        w: 1.0,
        v: Vec3::ZERO,
    };

    fn axis_angle(axis: Vec3, angle: f64) -> Self {
        let (sin, cos) = (0.5 * angle).sin_cos();
        Self {
            w: cos,
            v: axis.scale(sin),
        }
    }

    fn from_vector(v: Vec3) -> Self {
        let angle = v.magnitude();
        if angle < 1e-8 {
            return Self {
                w: 1.0 - angle * angle / 8.0,
                v: v.scale(0.5 - angle * angle / 48.0),
            };
        }
        Self::axis_angle(v.scale(angle.recip()), angle)
    }

    fn from_rpy([roll, pitch, yaw]: [f64; 3]) -> Self {
        Self::axis_angle(Vec3::Z, yaw)
            .compose(Self::axis_angle(Vec3::Y, pitch))
            .compose(Self::axis_angle(Vec3::X, roll))
    }

    fn compose(self, b: Self) -> Self {
        Self {
            w: self.w * b.w - self.v.dot(b.v),
            v: b.v
                .scale(self.w)
                .add(self.v.scale(b.w))
                .add(self.v.cross(b.v)),
        }
    }

    fn inverse(self) -> Self {
        Self {
            w: self.w,
            v: self.v.scale(-1.0),
        }
    }

    fn apply(self, v: Vec3) -> Vec3 {
        let twice_cross = self.v.cross(v).scale(2.0);
        v.add(twice_cross.scale(self.w))
            .add(self.v.cross(twice_cross))
    }

    fn vector(self) -> Vec3 {
        // Choose the principal rotation, including a stable sign at exactly pi.
        let sign = if self.w < 0.0
            || (self.w == 0.0
                && self
                    .v
                    .0
                    .into_iter()
                    .find(|v| *v != 0.0)
                    .is_some_and(|v| v < 0.0))
        {
            -1.0
        } else {
            1.0
        };
        let length = self.v.magnitude();
        if length < 1e-8 {
            return self.v.scale(2.0 * sign);
        }
        self.v
            .scale(sign * 2.0 * length.atan2(self.w.abs()) / length)
    }
}

#[derive(Clone, Copy)]
struct Pose {
    position: Vec3,
    rotation: Rotation,
}

impl Pose {
    const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Rotation::IDENTITY,
    };

    fn from_values([x, y, z, rx, ry, rz]: [f64; 6]) -> Self {
        Self {
            position: Vec3([x, y, z]),
            rotation: Rotation::from_vector(Vec3([rx, ry, rz])),
        }
    }

    fn compose(self, b: Self) -> Self {
        Self {
            position: self.position.add(self.rotation.apply(b.position)),
            rotation: self.rotation.compose(b.rotation),
        }
    }

    fn inverse(self) -> Self {
        let rotation = self.rotation.inverse();
        Self {
            position: rotation.apply(self.position.scale(-1.0)),
            rotation,
        }
    }
}

impl Vec3 {
    const fn new(value: [f64; 3]) -> Self {
        Self(value)
    }
}

impl Rotation {
    fn nearest_rpy(self, previous: [f64; 3]) -> [f64; 3] {
        use std::f64::consts::{PI, TAU};

        let [r00, r10, r20] = self.apply(Vec3::X).0;
        let [r01, r11, r21] = self.apply(Vec3::Y).0;
        let [_, _, r22] = self.apply(Vec3::Z).0;
        let horizontal = r00.hypot(r10);
        let pitch = (-r20).atan2(horizontal);
        let principal = if horizontal < 1e-7 {
            [r01.atan2(r11) * pitch.signum(), pitch, 0.0]
        } else {
            [r21.atan2(r22), pitch, r10.atan2(r00)]
        };
        let lift = |branch: [f64; 3]| {
            std::array::from_fn(|i| {
                branch[i] + TAU * ((previous[i] - branch[i]) / TAU).round_ties_even()
            })
        };
        let score = |angles: [f64; 3]| {
            angles
                .into_iter()
                .zip(previous)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
        };
        let a = lift(principal);
        let b = lift([principal[0] + PI, PI - principal[1], principal[2] + PI]);
        let mut result = if score(a) <= score(b) { a } else { b };
        if pitch.cos().abs() < 1e-10 {
            let sign = pitch.signum();
            let prior = previous[0] - sign * previous[2];
            let invariant = principal[0] + TAU * ((prior - principal[0]) / TAU).round_ties_even();
            let adjust = (invariant - prior) * 0.5;
            let c = [previous[0] + adjust, a[1], previous[2] - sign * adjust];
            if score(c) < score(result) {
                result = c;
            }
        }
        result
    }
}

impl Pose {
    const fn from_quaternion(position: [f64; 3], [w, x, y, z]: [f64; 4]) -> Self {
        Self {
            position: Vec3::new(position),
            rotation: Rotation {
                w,
                v: Vec3::new([x, y, z]),
            },
        }
    }
}

#[derive(Clone, Copy)]
struct Target {
    pose: Pose,
    opening: f64,
}

impl Target {
    fn values(self, opening_range: f64) -> [f64; 7] {
        let [x, y, z] = self.pose.position.0;
        let [rx, ry, rz] = self.pose.rotation.vector().0;
        [x, y, z, rx, ry, rz, self.opening * opening_range]
    }

    fn interpolate(self, next: Self, fraction: f64) -> Self {
        let relative = self
            .pose
            .rotation
            .inverse()
            .compose(next.pose.rotation)
            .vector();
        Self {
            pose: Pose {
                position: self
                    .pose
                    .position
                    .add(next.pose.position.sub(self.pose.position).scale(fraction)),
                rotation: self
                    .pose
                    .rotation
                    .compose(Rotation::from_vector(relative.scale(fraction))),
            },
            opening: self.opening + (next.opening - self.opening) * fraction,
        }
    }
}

#[derive(Clone, Copy)]
struct JointAngles {
    q: [f64; 7],
    opening: f64,
}

struct Arm {
    model: &'static ArmModel,
    units: JointUnits,
    scales: [f64; 7],
    joint_gripper_max: f64,
    limits: [[f64; 2]; 7],
}

impl Arm {
    fn new(
        model: &'static ArmModel,
        units: JointUnits,
        calibration: Option<&Value>,
        composite: bool,
    ) -> Result<Self> {
        let n = model.joints.len();
        let mut arm = Self {
            model,
            units,
            scales: [1.0; 7],
            joint_gripper_max: model.tcp_gripper_max,
            limits: std::array::from_fn(|i| {
                model.joints.get(i).map_or([0.0; 2], |joint| joint.bounds)
            }),
        };
        if model.name != "so101" {
            return Ok(arm);
        }
        let spans = if composite {
            Some(COMPOSITE_SO101_SPANS.map(encoder_scale))
        } else {
            calibration.map(calibration_scales).transpose()?
        };
        if let Some(scales) = spans {
            for (limit, scale) in arm.limits[..n].iter_mut().zip(scales) {
                let radius = 100.0 * scale.abs();
                *limit = [limit[0].max(-radius), limit[1].min(radius)];
            }
        }
        match units {
            JointUnits::LerobotNormalized => {
                arm.scales[..n].copy_from_slice(
                    &spans.context("normalized SO101 state requires calibration")?,
                );
                arm.joint_gripper_max = 100.0;
            }
            JointUnits::LerobotDegrees => {
                arm.scales[..n].fill(std::f64::consts::PI / 180.0);
                arm.joint_gripper_max = 100.0;
            }
            JointUnits::UrdfRadians | JointUnits::Radians => {}
            JointUnits::Composite => unreachable!("resolve units for each arm"),
        }
        Ok(arm)
    }

    fn decode_joints(&self, observed: &[f64]) -> Result<JointAngles> {
        let n = self.model.joints.len();
        let q = std::array::from_fn(|i| {
            if i < n {
                observed[i] * self.scales[i]
            } else {
                0.0
            }
        });
        let opening = observed[n] / self.joint_gripper_max;
        ensure!(
            q.iter().all(|v| v.is_finite()) && opening.is_finite(),
            "invalid joint observation"
        );
        Ok(JointAngles { q, opening })
    }

    fn encode_joints(&self, command: JointAngles, left_composite: bool, output: &mut Vec<f64>) {
        let n = self.model.joints.len();
        output.extend(command.q[..n].iter().zip(self.scales).map(|(&v, scale)| {
            let value = v / scale;
            if self.units == JointUnits::LerobotNormalized {
                value.clamp(-100.0, 100.0)
            } else {
                value
            }
        }));
        let opening = if left_composite {
            command.opening.min(0.5)
        } else {
            command.opening
        };
        output.push(opening * self.joint_gripper_max);
    }

    fn contact_from_joints(
        &self,
        joints: [f64; 7],
        mut jacobian: Option<&mut [(Vec3, Vec3); 7]>,
    ) -> Pose {
        let mut pose = Pose::IDENTITY;
        for (index, (joint, angle)) in self.model.joints.iter().zip(joints).enumerate() {
            pose = pose.compose(joint.origin);
            if let Some(axes) = jacobian.as_deref_mut() {
                axes[index] = (pose.position, pose.rotation.apply(joint.axis));
            }
            pose.rotation = pose
                .rotation
                .compose(Rotation::axis_angle(joint.axis, angle));
        }
        pose.compose(self.model.end_from_joint)
            .compose(self.model.flange_from_contact)
    }
}

fn encoder_scale(span: f64) -> f64 {
    span * std::f64::consts::TAU / 4095.0 / 200.0
}

fn calibration_scales(calibration: &Value) -> Result<[f64; 5]> {
    let mut scales = [0.0; 5];
    for (i, motor) in SO101_MOTORS.into_iter().enumerate() {
        let row = &calibration[motor];
        let (Some(min), Some(max), Some(drive)) = (
            row["range_min"].as_i64(),
            row["range_max"].as_i64(),
            row["drive_mode"].as_i64(),
        ) else {
            anyhow::bail!("incomplete SO101 calibration for {motor}");
        };
        ensure!(
            0 <= min && min < max && max <= 4095 && matches!(drive, 0 | 1),
            "invalid SO101 calibration for {motor}"
        );
        if i < scales.len() {
            let direction = if drive == 0 { 1.0 } else { -1.0 };
            scales[i] = encoder_scale((max - min) as f64) * direction;
        }
    }
    Ok(scales)
}

fn calibration_digest(value: &Value) -> String {
    fn sorted_json(value: &Value) -> String {
        match value {
            Value::Object(map) => {
                let mut keys = map.keys().collect::<Vec<_>>();
                keys.sort();
                let fields = keys
                    .into_iter()
                    .map(|key| format!("{}: {}", json!(key), sorted_json(&map[key])))
                    .collect::<Vec<_>>();
                format!("{{{}}}", fields.join(", "))
            }
            Value::Array(items) => format!(
                "[{}]",
                items.iter().map(sorted_json).collect::<Vec<_>>().join(", ")
            ),
            value => value.to_string(),
        }
    }
    let text = sorted_json(value);
    // Match Python's ensure_ascii in the reference calibration digest.
    let mut ascii = String::with_capacity(text.len());
    for code in text.encode_utf16() {
        if code >= 0x7f {
            use std::fmt::Write;
            let _ = write!(ascii, "\\u{code:04x}");
        } else {
            ascii.push(char::from_u32(u32::from(code)).unwrap());
        }
    }
    hex::encode(Sha256::digest(ascii))
}

enum EefOutput {
    Native,
    FrankaRpy([f64; 3]),
    YamSite([Pose; 2]),
}

pub(super) struct RobotObservation {
    robot: Robot,
    arms: Vec<Arm>,
    anchors: Vec<Target>,
    joints: Option<Vec<JointAngles>>,
    control: Control,
    eef: EefOutput,
    calibration_sha256: Value,
}

impl RobotObservation {
    pub(super) fn new(
        robot: Robot,
        state: &State,
        control: Control,
        calibration: Option<&Value>,
    ) -> Result<Self> {
        ensure!(
            state.values.len() == robot.width(state.space)
                && state.values.iter().all(|v| v.is_finite()),
            "invalid measured state"
        );
        ensure!(
            control != Control::Joint || state.space == Control::Joint,
            "joint output requires measured joints"
        );
        ensure!(
            control != Control::Eef || state.space == Control::Eef,
            "eef output requires measured flange poses"
        );
        let mut arms = Vec::new();
        for (index, &model) in robot_arms(robot).iter().enumerate() {
            let composite = robot == Robot::So101Nexarm && index == 0;
            let units = if composite || (robot == Robot::So101 && state.space != Control::Joint) {
                JointUnits::LerobotDegrees
            } else if robot == Robot::So101 {
                state.joint_units
            } else {
                JointUnits::Radians
            };
            arms.push(Arm::new(model, units, calibration, composite)?);
        }

        let mut anchors = Vec::with_capacity(arms.len());
        let mut joints = None;
        let mut eef = EefOutput::Native;
        if state.space == Control::Joint {
            let mut values = state.values.as_slice();
            let mut decoded = Vec::with_capacity(arms.len());
            for arm in &arms {
                let (observed, rest) = values.split_at(arm.model.joints.len() + 1);
                let q = arm.decode_joints(observed)?;
                anchors.push(Target {
                    pose: arm.contact_from_joints(q.q, None),
                    opening: q.opening,
                });
                decoded.push(q);
                values = rest;
            }
            joints = Some(decoded);
        } else {
            for (arm, observed) in arms.iter().zip(state.values.chunks_exact(7)) {
                let target = read_pose(observed, state.franka_rpy, arm.model.tcp_gripper_max)?;
                let contact = match (robot, state.space, control) {
                    (Robot::Arx5, Control::Eef, Control::Tcp) => profiles::ARX5_SITE_FROM_CONTACT,
                    (_, Control::Eef, _) => arm.model.flange_from_contact,
                    _ => Pose::IDENTITY,
                };
                anchors.push(Target {
                    pose: target.pose.compose(contact),
                    opening: target.opening,
                });
            }
            if state.franka_rpy {
                eef = EefOutput::FrankaRpy(state.values[3..6].try_into()?);
            }
            if let Some(measured_joints) = &state.yam_joint_values {
                ensure!(
                    robot == Robot::Yam && measured_joints.len() == 14,
                    "invalid YAM joint feedback"
                );
                let mut sites = [Pose::IDENTITY; 2];
                for (i, (arm, observed)) in
                    arms.iter().zip(state.values.chunks_exact(7)).enumerate()
                {
                    let raw = &measured_joints[i * 7..i * 7 + 7];
                    let q = arm.decode_joints(raw)?;
                    let target = read_pose(observed, false, 1.0)?;
                    let site = profiles::yam_site(q.q);
                    ensure!(
                        site.position.sub(target.pose.position).magnitude() <= 0.001
                            && (target.opening - q.opening).abs() <= 1e-4
                            && site
                                .rotation
                                .inverse()
                                .compose(target.pose.rotation)
                                .vector()
                                .magnitude()
                                < 0.001,
                        "YAM grasp_site and joint feedback disagree"
                    );
                    sites[i] = target.pose;
                    anchors[i] = Target {
                        pose: arm.contact_from_joints(q.q, None),
                        opening: q.opening,
                    };
                }
                eef = EefOutput::YamSite(sites);
            }
        }
        let calibration_sha256 = if robot == Robot::So101Nexarm {
            json!({"left":crate::dm1_wire::SO101_NEXARM_CALIBRATION_SHA256})
        } else {
            calibration.map_or(Value::Null, |value| json!(calibration_digest(value)))
        };
        Ok(Self {
            robot,
            arms,
            anchors,
            joints,
            control,
            eef,
            calibration_sha256,
        })
    }

    pub(super) fn calibration_sha256(&self) -> &Value {
        &self.calibration_sha256
    }

    pub(super) fn eef_frame(&self) -> Vec<&'static str> {
        if matches!(self.eef, EefOutput::YamSite(_)) {
            vec!["i2rt_grasp_site"; self.arms.len()]
        } else {
            self.arms.iter().map(|arm| arm.model.native_link).collect()
        }
    }

    pub(super) fn tcp_anchor(&self) -> Vec<f64> {
        self.anchors
            .iter()
            .zip(&self.arms)
            .flat_map(|(target, arm)| {
                Target {
                    opening: target.opening.clamp(0.0, 1.0),
                    ..*target
                }
                .values(arm.model.tcp_gripper_max)
            })
            .collect()
    }

    pub(super) fn restore_tcp(&self, actions: &[Vec<f32>]) -> Result<Vec<Vec<f64>>> {
        self.output(actions, false)
    }

    pub(super) fn restore(&self, actions: &[Vec<f32>]) -> Result<Vec<Vec<f64>>> {
        self.output(actions, self.control == Control::Eef)
    }

    fn output(&self, actions: &[Vec<f32>], eef: bool) -> Result<Vec<Vec<f64>>> {
        ensure!(actions.len() == CHUNK, "expected 50 DM1 action steps");
        let mut rpy = match self.eef {
            EefOutput::FrankaRpy(previous) if eef => Some(previous),
            _ => None,
        };
        actions
            .iter()
            .map(|row| {
                ensure!(
                    row.len() == ACTION_WIDTH && row.iter().all(|v| v.is_finite()),
                    "expected 64 finite DM1 action values"
                );
                let mut output = Vec::with_capacity(self.arms.len() * 7);
                for (i, ((arm, anchor), start)) in self
                    .arms
                    .iter()
                    .zip(&self.anchors)
                    .zip(ACTION_OFFSETS)
                    .enumerate()
                {
                    let delta: [f32; 6] = row[start..start + 6].try_into()?;
                    let mut target = Target {
                        pose: anchor.pose.compose(Pose::from_values(delta.map(f64::from))),
                        opening: (anchor.opening + f64::from(row[start + 6])).clamp(0.0, 1.0),
                    };
                    if eef {
                        target.pose = match self.eef {
                            EefOutput::YamSite(sites) => Pose {
                                position: target
                                    .pose
                                    .position
                                    .add(sites[i].position.sub(anchor.pose.position)),
                                rotation: target
                                    .pose
                                    .rotation
                                    .compose(anchor.pose.rotation.inverse())
                                    .compose(sites[i].rotation),
                            },
                            _ => target.pose.compose(arm.model.flange_from_contact.inverse()),
                        };
                    }
                    let mut values = target.values(arm.model.tcp_gripper_max);
                    if let Some(previous) = &mut rpy {
                        *previous = target.pose.rotation.nearest_rpy(*previous);
                        ensure!(
                            Rotation::from_rpy(*previous)
                                .compose(target.pose.rotation.inverse())
                                .vector()
                                .magnitude()
                                <= 5e-7,
                            "invalid equivalent EEF rotation"
                        );
                        values[3..6].copy_from_slice(previous);
                    }
                    output.extend(values);
                }
                Ok(output)
            })
            .collect()
    }
}

fn read_pose(observed: &[f64], rpy: bool, gripper_range: f64) -> Result<Target> {
    let [x, y, z, a, b, c, grip]: [f64; 7] = observed.try_into()?;
    ensure!(
        [x, y, z].iter().all(|v| v.abs() <= 4.0),
        "invalid position units"
    );
    let vector = Vec3([a, b, c]);
    let opening = grip / gripper_range;
    ensure!(
        vector.magnitude().is_finite() && opening.is_finite(),
        "invalid pose feedback"
    );
    let rotation = if rpy {
        Rotation::from_rpy(vector.0)
    } else {
        Rotation::from_vector(vector)
    };
    Ok(Target {
        pose: Pose {
            position: Vec3([x, y, z]),
            rotation,
        },
        opening,
    })
}

impl RobotObservation {
    pub(super) fn plan_joint(&self, tcp: &[Vec<f64>]) -> Result<JointPlan> {
        let mut seed = self
            .joints
            .clone()
            .context("joint output requires measured joint input")?;
        ensure!(tcp.len() == CHUNK, "expected 50 TCP targets");
        let mut waypoints = Vec::with_capacity(CHUNK + 1);
        waypoints.push(self.anchors.clone());
        for row in tcp {
            ensure!(
                row.len() == self.arms.len() * 7 && row.iter().all(|v| v.is_finite()),
                "invalid TCP targets"
            );
            let targets = row
                .chunks_exact(7)
                .zip(&self.arms)
                .map(|(values, arm)| {
                    let pose = Pose::from_values(values[..6].try_into()?);
                    Ok(Target {
                        pose,
                        opening: values[6] / arm.model.tcp_gripper_max,
                    })
                })
                .collect::<Result<_>>()?;
            waypoints.push(targets);
        }

        let mut at = 0.0;
        let mut response = Vec::with_capacity(CHUNK);
        let mut command_tcp = Vec::with_capacity(CHUNK);
        let mut policy_indices = Vec::with_capacity(CHUNK);
        let mut verified_errors = vec![TrackingError::default(); self.arms.len()];
        for _ in 0..CHUNK {
            let next = LEVELS.into_iter().find_map(|advance| {
                let time = at + advance;
                let lower = time as usize;
                let fraction = time - lower as f64;
                let targets = &waypoints[lower];
                let commands = self
                    .arms
                    .iter()
                    .zip(&seed)
                    .zip(targets)
                    .enumerate()
                    .map(|(i, ((arm, &previous), &target))| {
                        let target = if fraction == 0.0 {
                            target
                        } else {
                            target.interpolate(waypoints[lower + 1][i], fraction)
                        };
                        let command = solve_arm(arm, previous, target)?;
                        let actual = arm.contact_from_joints(command.q, None);
                        let position_m = actual.position.sub(target.pose.position).magnitude();
                        let rotation_rad = actual
                            .rotation
                            .inverse()
                            .compose(target.pose.rotation)
                            .vector()
                            .magnitude();
                        // Verify every accepted solution independently before using it as
                        // the next seed. Both arms must share the same policy clock.
                        if position_m > arm.model.position_tolerance_m + 1e-8
                            || rotation_rad > arm.model.rotation_tolerance_rad + 1e-8
                            || command
                                .q
                                .into_iter()
                                .zip(previous.q)
                                .any(|(a, b)| (a - b).abs() > arm.model.joint_step_rad + 1e-8)
                        {
                            return None;
                        }
                        Some((
                            command,
                            actual,
                            TrackingError {
                                position_m,
                                rotation_rad,
                            },
                        ))
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some((time, commands))
            });
            let Some((time, commands)) = next else { break };
            at = time;
            let mut step = Vec::with_capacity(self.robot.width(Control::Joint));
            let mut actuals = Vec::with_capacity(self.arms.len() * 7);
            for (i, (arm, (command, actual, errors))) in self.arms.iter().zip(commands).enumerate()
            {
                seed[i] = command;
                let left_composite = self.robot == Robot::So101Nexarm && i == 0;
                arm.encode_joints(command, left_composite, &mut step);
                let opening = if left_composite {
                    command.opening.min(0.5)
                } else {
                    command.opening
                };
                actuals.extend(
                    Target {
                        pose: actual,
                        opening,
                    }
                    .values(arm.model.tcp_gripper_max),
                );
                verified_errors[i].position_m =
                    verified_errors[i].position_m.max(errors.position_m);
                verified_errors[i].rotation_rad =
                    verified_errors[i].rotation_rad.max(errors.rotation_rad);
            }
            policy_indices.push(at);
            response.push(step);
            command_tcp.push(actuals);
        }

        let hold_steps = CHUNK - response.len();
        if hold_steps == CHUNK {
            verified_errors.clear();
        }
        if hold_steps != 0 {
            let last = response.last().cloned().unwrap_or_else(|| {
                let mut output = Vec::new();
                for (i, (arm, &command)) in self.arms.iter().zip(&seed).enumerate() {
                    arm.encode_joints(
                        command,
                        self.robot == Robot::So101Nexarm && i == 0,
                        &mut output,
                    );
                }
                output
            });
            let last_pose = command_tcp.last().cloned().unwrap_or_else(|| {
                self.arms
                    .iter()
                    .zip(&seed)
                    .enumerate()
                    .flat_map(|(i, (arm, command))| {
                        let opening = if self.robot == Robot::So101Nexarm && i == 0 {
                            command.opening.min(0.5)
                        } else {
                            command.opening
                        };
                        Target {
                            pose: arm.contact_from_joints(command.q, None),
                            opening,
                        }
                        .values(arm.model.tcp_gripper_max)
                    })
                    .collect()
            });
            policy_indices.resize(CHUNK, at);
            response.resize(CHUNK, last);
            command_tcp.resize(CHUNK, last_pose);
        }
        Ok(JointPlan {
            response,
            hold_steps,
            policy_steps: at,
            policy_indices,
            verified_errors,
            command_tcp,
        })
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub(super) struct TrackingError {
    pub(super) position_m: f64,
    pub(super) rotation_rad: f64,
}

pub(super) struct JointPlan {
    pub(super) response: Vec<Vec<f64>>,
    pub(super) hold_steps: usize,
    pub(super) policy_steps: f64,
    pub(super) policy_indices: Vec<f64>,
    pub(super) verified_errors: Vec<TrackingError>,
    pub(super) command_tcp: Vec<Vec<f64>>,
}

/// Bounded damped least-squares IK in the arm base. Include a small penalty for
/// moving away from the measured/previous command in the normal equations.
fn solve_arm(arm: &Arm, previous: JointAngles, target: Target) -> Option<JointAngles> {
    let n = arm.model.joints.len();
    let bounds: [[f64; 2]; 7] = std::array::from_fn(|i| {
        [
            arm.limits[i][0].max(previous.q[i] - arm.model.joint_step_rad),
            arm.limits[i][1].min(previous.q[i] + arm.model.joint_step_rad),
        ]
    });
    if bounds[..n].iter().any(|[lo, hi]| lo > hi) {
        return None;
    }
    let start = std::array::from_fn(|i| previous.q[i].clamp(bounds[i][0], bounds[i][1]));
    let mut q = start;
    let mut best_q = q;
    let mut best_cost = f64::INFINITY;
    let mut damping = 0.0_f64;
    let position_weight = arm.model.position_tolerance_m.powi(-2);
    let angle_weight = arm.model.rotation_tolerance_rad.powi(-2);

    for _ in 0..30 {
        let mut axes = [(Vec3::ZERO, Vec3::ZERO); 7];
        let current = arm.contact_from_joints(q, Some(&mut axes));
        let p = target.pose.position.sub(current.position);
        let rotation = target.pose.rotation.compose(current.rotation.inverse());
        if rotation.w.abs() < 0.005_f64.sqrt() {
            return None;
        }
        let r = rotation.vector();
        let displacement: [f64; 7] = std::array::from_fn(|i| start[i] - q[i]);
        let cost = position_weight * p.dot(p)
            + angle_weight * r.dot(r)
            + displacement[..n].iter().map(|d| d * d).sum::<f64>();
        if !cost.is_finite() {
            return None;
        }
        if cost > best_cost {
            damping = (damping * 10.0).max(0.1);
            q = best_q;
            continue;
        }
        best_q = q;
        if cost < 1e-15
            || (best_cost.is_finite()
                && best_cost > cost
                && best_cost - cost < 1e-10 * (1.0 + cost))
        {
            break;
        }
        best_cost = cost;

        let linear = axes.map(|(origin, axis)| axis.cross(current.position.sub(origin)));
        let mut equation: [[f64; 8]; 7] = std::array::from_fn(|i| {
            let mut row = [0.0; 8];
            let direction = axes[i].1;
            for j in 0..n {
                row[j] = position_weight * linear[i].dot(linear[j])
                    + angle_weight * direction.dot(axes[j].1);
            }
            row[i] += 1.0 + damping;
            row[n] = position_weight * linear[i].dot(p)
                + angle_weight * direction.dot(r)
                + displacement[i];
            row
        });
        let delta = solve_normal_equations(&mut equation[..n], n)?;
        if delta[..n].iter().all(|v| v.abs() < 1e-9) {
            break;
        }
        for i in 0..n {
            q[i] = (q[i] + delta[i]).clamp(bounds[i][0], bounds[i][1]);
        }
    }

    let actual = arm.contact_from_joints(best_q, None);
    if actual.position.sub(target.pose.position).magnitude() > arm.model.position_tolerance_m
        || target
            .pose
            .rotation
            .compose(actual.rotation.inverse())
            .vector()
            .magnitude()
            > arm.model.rotation_tolerance_rad
    {
        return None;
    }
    let opening = target
        .opening
        .clamp(previous.opening - 0.05, previous.opening + 0.05)
        .min(1.0);
    Some(JointAngles { q: best_q, opening })
}

fn solve_normal_equations(equation: &mut [[f64; 8]], n: usize) -> Option<[f64; 7]> {
    for i in 0..n {
        let row = equation[i];
        if row[i] < 1e-14 || !row[i].is_finite() {
            return None;
        }
        for lower in &mut equation[i + 1..] {
            let factor = lower[i] / row[i];
            for j in i + 1..=n {
                lower[j] -= factor * row[j];
            }
        }
    }
    let mut result = [0.0; 7];
    for (i, row) in equation.iter().enumerate().rev() {
        let known: f64 = row[i + 1..n]
            .iter()
            .zip(&result[i + 1..n])
            .map(|(a, b)| a * b)
            .sum();
        result[i] = (row[n] - known) / row[i];
    }
    result.iter().all(|v| v.is_finite()).then_some(result)
}

pub(super) fn metadata(robot: Robot) -> Value {
    let models = robot_arms(robot);
    let arms = models.iter().enumerate().map(|(i, model)| {
        let composite = robot == Robot::So101Nexarm && i == 0;
        let units = if model.name == "so101" { JointUnits::LerobotDegrees } else { JointUnits::Radians };
        let arm = Arm::new(model, units, None, composite).expect("validated embedded geometry");
        let joint_limits = arm.limits[..model.joints.len()].iter().zip(arm.scales).map(|(bounds, scale)| bounds.map(|value| value / scale)).collect::<Vec<_>>();
        let mut tool = json!({
            "translation_native_from_canonical": model.flange_from_contact.position.0,
            "rotation_native_from_canonical": model.tool_rotation,
        });
        if let Some(kind) = model.calibration_kind {
            tool["calibration_kind"] = json!(kind);
        }
        if let Some(axes) = model.axis_convention {
            tool["axis_convention"] = json!(axes);
        }
        json!({
            "tcp_gripper_unit": model.tcp_gripper_unit,
            "tcp_gripper_max": model.tcp_gripper_max,
            "tcp_target_gripper_max": model.tcp_gripper_max,
            "model": model.name,
            "base": model.base_link,
            "native": model.native_link,
            "tool": tool,
            "frame_key": model.frame_key,
            "joint_unit": units.as_str(),
            "joint_limits": joint_limits,
            "gripper_max": arm.joint_gripper_max,
            "gripper_command_max": arm.joint_gripper_max,
            "gripper_unit": if model.name == "so101" { "percent" } else { model.tcp_gripper_unit },
            "step_rad": model.joint_step_rad,
            "position_tolerance_m": model.position_tolerance_m,
            "rotation_tolerance_rad": model.rotation_tolerance_rad,
        })
    }).collect::<Vec<_>>();
    json!({
        "robot": robot.as_str(),
        "images": robot.cameras(),
        "model_keys": robot.cameras(),
        "source": robot.source(),
        "composite": robot == Robot::So101Nexarm,
        "order": if models.len() == 2 { &["left", "right"][..] } else { &["single"][..] },
        "arms": arms,
        "tcp_rotation": "rotvec_rad",
        "tcp_position": "metres",
        "reference": "each_arm_base",
        "joint_shape": [CHUNK, robot.width(Control::Joint)],
        "tcp_shape": [CHUNK, robot.width(Control::Tcp)],
        "calibration_sha256": if robot == Robot::So101Nexarm { json!({"left":crate::dm1_wire::SO101_NEXARM_CALIBRATION_SHA256}) } else { Value::Null },
        "clock_hz": 30,
    })
}

#[cfg(test)]
mod tests;
