//! DM1-Flash multipart protocol for CoT mode, robot, and joint or TCP control.
use crate::strict_json;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

pub(crate) const MODEL_ID: &str = "dm1-3view-midtrain-ecot10-6000";

pub(crate) fn is_flash(capabilities: &dexinf_core::Capabilities) -> bool {
    capabilities.family == "dm1" && capabilities.model_id == MODEL_ID
}

pub const MAX_BODY_BYTES: usize = 34 * 1024 * 1024;
pub const MAX_FIELDS: usize = 32;
pub const MAX_FORM_FIELD_BYTES: usize = 512 * 1024;
pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const INLINE_MAX_HISTORY_FRAMES: usize = 32;
pub(crate) const INLINE_MAX_FIELDS: usize = MAX_FIELDS + INLINE_MAX_HISTORY_FRAMES * 4;
const INLINE_HISTORY_INTERVAL_STEPS: u64 = 15;
pub const CONTACT_FRAME: &str = "canonical_contact_in_each_arm_base";
pub const SO101_NEXARM_CALIBRATION_SHA256: &str =
    "106a649b7b619468bd83195fb19d880659188f3b72bb26f1682a021258156708";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    Cot,
    NoCot,
}

impl Mode {
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "cot" => Ok(Self::Cot),
            "no_cot" | "nocot" => Ok(Self::NoCot),
            _ => bail!("unknown DM1-Flash mode"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cot => "cot",
            Self::NoCot => "no_cot",
        }
    }

    pub fn enabled(self) -> bool {
        self == Self::Cot
    }

    pub fn check(self, value: &str) -> Result<()> {
        ensure!(
            boolean(value)? == self.enabled(),
            "requested CoT mode conflicts with the URL"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Robot {
    Dosw1,
    Aloha,
    Yam,
    Nexarm,
    Franka,
    So101Nexarm,
    So101,
    Arx5,
    Piperx,
}

const THREE_CAMERAS: &[&str] = &["head", "left_wrist", "right_wrist"];

impl Robot {
    pub const ALL: [Self; 9] = [
        Self::Dosw1,
        Self::Aloha,
        Self::Yam,
        Self::Nexarm,
        Self::Franka,
        Self::So101Nexarm,
        Self::So101,
        Self::Arx5,
        Self::Piperx,
    ];

    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|robot| robot.as_str() == name)
            .context("unknown DM1-Flash robot")
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dosw1 => "dosw1",
            Self::Aloha => "aloha",
            Self::Yam => "yam",
            Self::Nexarm => "nexarm",
            Self::Franka => "franka",
            Self::So101Nexarm => "so101_nexarm",
            Self::So101 => "so101",
            Self::Arx5 => "arx5",
            Self::Piperx => "piperx",
        }
    }

    pub fn source(self) -> &'static str {
        match self {
            Self::Dosw1 => "dm05_dosw1_normal",
            Self::Aloha => "dm05_aloha_normal",
            Self::Yam => "molmoact2_bimanual_yam_real",
            Self::Nexarm => "nexarm_real_1125",
            Self::Franka => "roboarena_self_collection_v2",
            Self::So101Nexarm => "dm05_armnet_bimanual_so101_human",
            Self::So101 => "dm05_so101_self_collection",
            Self::Arx5 => "simulation_robodojo_real_arx_x5",
            Self::Piperx => "simulation_robodojo_real_piper_x",
        }
    }

    pub fn cameras(self) -> &'static [&'static str] {
        match self {
            Self::Nexarm => &["left", "right", "top", "wrist"],
            Self::Franka => &["camera1", "camera2", "wrist"],
            Self::So101 => &["top", "wrist"],
            _ => THREE_CAMERAS,
        }
    }

    pub fn width(self, space: Control) -> usize {
        match (self, space) {
            (Self::Nexarm | Self::So101, Control::Joint) => 6,
            (Self::Franka, Control::Joint) => 8,
            (Self::So101Nexarm, Control::Joint) => 12,
            (Self::Nexarm | Self::So101 | Self::Franka, _) => 7,
            _ => 14,
        }
    }

    pub(crate) fn legacy_name(name: &str) -> String {
        let name = name.trim().to_ascii_lowercase();
        match name.as_str() {
            "dm05_dosw1" | "dos_w1" | "dos w1" => "dosw1".into(),
            "dm05_aloha" => "aloha".into(),
            "dm05_so101" => "so101".into(),
            _ => name,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    Joint,
    Tcp,
    Eef,
}

impl Control {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "joint" => Ok(Self::Joint),
            "tcp" => Ok(Self::Tcp),
            "eef" => Ok(Self::Eef),
            _ => bail!("expected joint, tcp, or eef"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Joint => "joint",
            Self::Tcp => "tcp",
            Self::Eef => "eef",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    Start,
    End,
    Push,
    Infer,
}

impl Operation {
    pub fn parse(operation: &str) -> Result<Self> {
        match operation {
            "start_episode" => Ok(Self::Start),
            "end_episode" => Ok(Self::End),
            "push_history_frame" => Ok(Self::Push),
            "process_frame" => Ok(Self::Infer),
            _ => bail!("unknown DM1-Flash operation"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start_episode",
            Self::End => "end_episode",
            Self::Push => "push_history_frame",
            Self::Infer => "process_frame",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    pub mode: Mode,
    pub robot: Robot,
    pub control: Control,
    pub operation: Operation,
    short: bool,
    nexarm_front_first: bool,
}

impl Route {
    pub fn parse(mode: &str, robot: &str, control: Option<&str>, operation: &str) -> Result<Self> {
        Ok(Self {
            mode: Mode::parse(mode)?,
            robot: Robot::parse(robot)?,
            control: control
                .map(Control::parse)
                .transpose()?
                .unwrap_or(Control::Joint),
            operation: Operation::parse(operation)?,
            short: control.is_none(),
            nexarm_front_first: false,
        })
    }

    pub(crate) fn with_nexarm_front_first(mut self) -> Self {
        self.nexarm_front_first = true;
        self
    }

    pub fn read(self, fields: Vec<Field>) -> Result<Request> {
        let (form, uploads) = Form::split(fields)?;
        self.read_parts(form, uploads)
    }

    pub(crate) fn read_inline(self, fields: Vec<Field>) -> Result<Request> {
        let (history, current): (Vec<_>, Vec<_>) = fields
            .into_iter()
            .partition(|field| field.name == "history_image");
        let (form, uploads) = Form::split(current)?;
        ensure!(
            form.get("session_id").is_none(),
            "Inline history is request-local"
        );
        let cameras = self.robot.cameras().len();
        ensure!(
            history.len().is_multiple_of(cameras)
                && history.len() / cameras <= INLINE_MAX_HISTORY_FRAMES,
            "expected up to 32 complete history camera groups"
        );
        ensure!(
            history.iter().all(|field| {
                field.filename.is_some()
                    && !field.bytes.is_empty()
                    && field.bytes.len() <= MAX_IMAGE_BYTES
            }),
            "expected nonempty history images of at most 8 MiB"
        );
        let count = history.len() / cameras;
        let supplied_step = form.number("current_action_step")?;
        let supplied_history: Option<Vec<u64>> = form
            .json("history_steps")?
            .map(serde_json::from_value)
            .transpose()
            .context("expected unsigned integer history_steps")?;
        let (step, steps) = match supplied_history {
            Some(steps) => {
                ensure!(
                    steps.len() == count && steps.windows(2).all(|pair| pair[0] < pair[1]),
                    "history_steps must be strictly increasing and match the camera groups"
                );
                let step = match (supplied_step, steps.last()) {
                    (Some(step), _) => step,
                    (None, Some(&last)) => last
                        .checked_add(INLINE_HISTORY_INTERVAL_STEPS)
                        .context("history_steps overflow current_action_step")?,
                    (None, None) => 0,
                };
                (step, steps)
            }
            None => {
                let span = count as u64 * INLINE_HISTORY_INTERVAL_STEPS;
                let step = supplied_step.unwrap_or(span);
                let first = step
                    .checked_sub(span)
                    .context("current_action_step is too early for the 2 FPS history")?;
                let steps = (0..count as u64)
                    .map(|offset| first + offset * INLINE_HISTORY_INTERVAL_STEPS)
                    .collect();
                (step, steps)
            }
        };
        ensure!(
            steps.last().is_none_or(|&last| last < step),
            "history_steps must precede current_action_step"
        );
        let mut request = self.read_parts(form, uploads)?;
        let RequestBody::Infer(obs) = &mut request.operation else {
            unreachable!("Short route only accepts inference");
        };
        ensure!(
            count == 0 || (obs.memory_enabled && !obs.reset_memory),
            "history_image requires memory enabled without a reset"
        );
        let mut files = history.into_iter();
        obs.step = step;
        obs.inline_history = steps
            .into_iter()
            .map(|step| HistoryFrame {
                step,
                images: files
                    .by_ref()
                    .take(cameras)
                    .map(|file| Some(file.bytes))
                    .collect(),
                reset_memory: false,
            })
            .collect();
        Ok(request)
    }

    fn read_parts(mut self, form: Form, uploads: Vec<Field>) -> Result<Request> {
        for field in ["cot", "enable_cot"] {
            for value in form.all(field) {
                self.mode.check(value)?;
            }
        }
        let session_id = form
            .get("session_id")
            .map(str::trim)
            .filter(|id| !id.is_empty());
        ensure!(
            session_id.is_none_or(|id| id.chars().count() <= 256),
            "session_id too long"
        );
        ensure!(
            self.operation == Operation::Infer || session_id.is_some(),
            "session_id required"
        );
        ensure!(
            form.get("tcp_state_mode").unwrap_or("no_state") == "no_state",
            "expected no_state"
        );
        let control_mode = form.get("control_mode");
        if (self.short || self.control == Control::Tcp) && control_mode == Some("eef") {
            self.control = Control::Eef;
        }

        let operation = match self.operation {
            Operation::Start => RequestBody::Start,
            Operation::End => RequestBody::End,
            Operation::Push | Operation::Infer => {
                let robot = form.get("robot_type");
                ensure!(
                    robot.is_none_or(|name| Robot::legacy_name(name) == self.robot.as_str()),
                    "robot_type mismatch"
                );
                ensure!(
                    ["eef_contract", "eef_frame_contract"]
                        .into_iter()
                        .all(|key| {
                            form.get(key)
                                .is_none_or(|value| !value.to_ascii_lowercase().starts_with("apex"))
                        }),
                    "unsupported robot contract"
                );
                let so101_eef_joint = self.robot == Robot::So101
                    && self.control == Control::Eef
                    && self.operation == Operation::Infer
                    && control_mode == Some("eef")
                    && form.get("output_mode") == Some("joint")
                    && robot == Some("dm05_so101")
                    && form.get("joint_units") == Some("lerobot_degrees")
                    && form.get("state_space").unwrap_or("joint") == "joint";
                if so101_eef_joint {
                    ensure!(
                        form.number("control_frequency")?.unwrap_or(30) == 30,
                        "SO101 requires 30 Hz"
                    );
                    self.control = Control::Joint;
                }
                ensure!(
                    form.get("output_mode")
                        .is_none_or(|mode| mode == self.control.as_str())
                        && (self.operation == Operation::Push
                            || so101_eef_joint
                            || control_mode.is_none_or(|mode| {
                                mode == self.control.as_str()
                                    || (self.control == Control::Eef && mode == "tcp")
                            })),
                    "control_mode must match output path"
                );
                const FIXED_FORM_FIELDS: &[&str] = &[
                    "frame_key",
                    "root_frame_spec",
                    "tool_frame",
                    "source_name",
                    "head_name",
                    "prefill_actions",
                    "action_head",
                    "eef_frame",
                    "state_valid",
                    "action_prefill_len",
                    "norm_group",
                ];
                ensure!(
                    FIXED_FORM_FIELDS.iter().all(|key| form.get(key).is_none()),
                    "model, reference frame and sampler options are fixed"
                );
                ensure!(
                    form.number("diffusion_steps")?.unwrap_or(10) == 10,
                    "expected 10 diffusion steps"
                );
                let memory_enabled =
                    form.flags(&["memory_enabled", "enable_memory_history"], true)?;
                let reset_memory =
                    form.flag("reset_memory")? || form.flag("episode_first_frame")?;
                let images = images(self, &form, uploads)?;
                if self.operation == Operation::Push {
                    ensure!(memory_enabled, "cannot push with memory disabled");
                    let step = form
                        .number("logical_action_step")?
                        .context("logical_action_step required")?;
                    if let Some(index) = form.get("logical_chunk_idx") {
                        index
                            .trim()
                            .parse::<i64>()
                            .context("invalid logical_chunk_idx")?;
                    }
                    RequestBody::Push(HistoryFrame {
                        step,
                        images,
                        reset_memory,
                    })
                } else {
                    let step = match form.number("current_action_step")? {
                        Some(step) => step,
                        None if session_id.is_none() || self.control == Control::Eef => 0,
                        None => bail!("current_action_step required"),
                    };
                    let (state, so101_calibration) = read_state(self, &form)?;
                    let include_joint_commands = form.flag("include_joint_commands")?;
                    ensure!(
                        !include_joint_commands
                            || (self.control == Control::Tcp
                                && form.get("state_space") == Some("joint")),
                        "TCP joint commands require measured joint feedback"
                    );
                    let instruction = form.get("text").map(str::trim).context("text required")?;
                    ensure!(
                        !instruction.is_empty() && instruction.chars().count() <= 4096,
                        "provide task text of at most 4096 characters"
                    );
                    let allow_history_tolerance = self.control == Control::Eef
                        || form.get("named_states").is_some()
                        || matches!(
                            self.robot,
                            Robot::Dosw1
                                | Robot::So101
                                | Robot::So101Nexarm
                                | Robot::Arx5
                                | Robot::Piperx
                        )
                        || (self.robot == Robot::Aloha && form.get("batch_size").is_some());
                    RequestBody::Infer(Observation {
                        seed: form.number("seed")?,
                        step,
                        instruction: instruction.into(),
                        images,
                        inline_history: Vec::new(),
                        state,
                        so101_calibration,
                        memory_enabled,
                        reset_memory,
                        include_joint_commands,
                        include_ik_diagnostics: form.flag("include_ik_diagnostics")?,
                        include_history_diagnostics: form.flag("include_history_diagnostics")?,
                        history_tolerance_steps: if allow_history_tolerance { 5 } else { 0 },
                        so101_eef_joint,
                    })
                }
            }
        };
        Ok(Request {
            route: self,
            session_id: session_id.map(str::to_owned),
            operation,
        })
    }
}

pub struct Field {
    pub name: String,
    pub filename: Option<String>,
    pub bytes: Vec<u8>,
}

#[derive(Debug)]
pub struct Request {
    pub route: Route,
    pub session_id: Option<String>,
    pub operation: RequestBody,
}

#[derive(Debug)]
pub enum RequestBody {
    Start,
    End,
    Push(HistoryFrame),
    Infer(Observation),
}

#[derive(Debug)]
pub struct HistoryFrame {
    pub step: u64,
    /// Indexed by `Robot::cameras()`. Missing cameras were absent on the wire.
    pub images: Vec<Option<Vec<u8>>>,
    pub reset_memory: bool,
}

#[derive(Debug)]
pub struct Observation {
    pub seed: Option<u64>,
    pub step: u64,
    pub instruction: String,
    /// Indexed by `Robot::cameras()`. Inference always requires every view.
    pub images: Vec<Option<Vec<u8>>>,
    pub(crate) inline_history: Vec<HistoryFrame>,
    pub state: State,
    pub so101_calibration: Option<Value>,
    pub memory_enabled: bool,
    pub reset_memory: bool,
    pub include_joint_commands: bool,
    pub include_ik_diagnostics: bool,
    pub include_history_diagnostics: bool,
    pub history_tolerance_steps: u64,
    pub so101_eef_joint: bool,
}

#[derive(Debug)]
pub struct State {
    pub space: Control,
    pub values: Vec<f64>,
    pub joint_units: JointUnits,
    pub franka_rpy: bool,
    /// YAM's EEF client also provides simultaneous joint readings to compare FK.
    pub yam_joint_values: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointUnits {
    Radians,
    LerobotDegrees,
    LerobotNormalized,
    UrdfRadians,
    Composite,
}

impl JointUnits {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Radians => "radians",
            Self::LerobotDegrees => "lerobot_degrees",
            Self::LerobotNormalized => "lerobot_normalized",
            Self::UrdfRadians => "urdf_radians",
            Self::Composite => "mixed",
        }
    }
}

#[derive(Default)]
struct Form {
    values: BTreeMap<String, Vec<String>>,
}

impl Form {
    fn split(fields: Vec<Field>) -> Result<(Self, Vec<Field>)> {
        ensure!(fields.len() <= MAX_FIELDS, "too many DM1-Flash fields");
        let mut form = Self::default();
        let mut uploads = Vec::new();
        for field in fields {
            if field.filename.is_some() {
                ensure!(
                    !field.bytes.is_empty() && field.bytes.len() <= MAX_IMAGE_BYTES,
                    "expected nonempty image of at most 8 MiB"
                );
                uploads.push(field);
            } else {
                ensure!(
                    field.bytes.len() <= MAX_FORM_FIELD_BYTES,
                    "DM1-Flash form field exceeds 512 KiB"
                );
                let (key, value) = (field.name, String::from_utf8(field.bytes)?);
                let can_repeat = matches!(
                    key.as_str(),
                    "cot"
                        | "enable_cot"
                        | "memory_enabled"
                        | "enable_memory_history"
                        | "rotation_format"
                        | "eef_rotation_format"
                        | "eef_state_rotation_format"
                        | "eef_action_rotation_format"
                );
                let values = form.values.entry(key).or_default();
                ensure!(
                    can_repeat || values.is_empty(),
                    "duplicate DM1-Flash form field"
                );
                values.push(value);
            }
        }
        Ok((form, uploads))
    }

    fn all(&self, name: &str) -> &[String] {
        self.values.get(name).map(Vec::as_slice).unwrap_or_default()
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.all(name).first().map(String::as_str)
    }

    fn number(&self, name: &str) -> Result<Option<u64>> {
        self.get(name)
            .map(|n| n.trim().parse().with_context(|| format!("invalid {name}")))
            .transpose()
    }

    fn json(&self, name: &str) -> Result<Option<Value>> {
        self.get(name)
            .map(|value| {
                strict_json::from_slice(value.as_bytes()).with_context(|| format!("invalid {name}"))
            })
            .transpose()
    }

    fn flag(&self, name: &str) -> Result<bool> {
        self.get(name)
            .map(boolean)
            .transpose()
            .map(Option::unwrap_or_default)
    }

    fn flags(&self, names: &[&str], default: bool) -> Result<bool> {
        let mut result = default;
        for name in names {
            for value in self.all(name) {
                result &= boolean(value)?;
            }
        }
        Ok(result)
    }
}

fn boolean(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "yes" | "true" | "on" => Ok(true),
        "0" | "no" | "false" | "off" => Ok(false),
        _ => bail!("expected on/off, true/false, yes/no, or 1/0"),
    }
}

fn read_state(route: Route, form: &Form) -> Result<(State, Option<Value>)> {
    let explicit = form.get("state_space");
    let legacy = route.control == Control::Eef;
    let space = explicit
        .map(Control::parse)
        .transpose()?
        .unwrap_or(if legacy { Control::Eef } else { Control::Joint });
    if legacy {
        ensure!(
            space == Control::Eef,
            "EEF output requires native EEF poses"
        );
        ensure!(
            form.get("tcp_frame").is_none(),
            "native EEF poses do not use tcp_frame"
        );
    }
    if route.control == Control::Joint {
        ensure!(
            space == Control::Joint,
            "joint output requires measured joint input"
        );
    }
    if route.control == Control::Tcp
        && route.robot.width(Control::Joint) == route.robot.width(Control::Tcp)
    {
        ensure!(
            explicit.is_some(),
            "ambiguous state width; supply state_space"
        );
    }
    ensure!(
        form.get("tcp_frame")
            .is_none_or(|frame| frame == CONTACT_FRAME),
        "TCP frame must be {CONTACT_FRAME}"
    );
    let agent_pose = legacy && explicit.is_none() && form.get("named_states").is_some();
    let franka_rpy = route.robot == Robot::Franka && agent_pose;
    for field in [
        "rotation_format",
        "eef_rotation_format",
        "eef_state_rotation_format",
        "eef_action_rotation_format",
    ] {
        ensure!(
            form.all(field).iter().all(|value| if franka_rpy {
                value == "rpy"
            } else {
                matches!(value.as_str(), "rotvec" | "rotation_vector")
            }),
            "incorrect EEF rotation convention"
        );
    }
    let (joint_units, calibration) = calibration(route.robot, space, form)?;
    let values = state_values(
        form.json("states")?.context("states required")?,
        route.robot.width(space),
    )?;
    let mut yam_joint_values = None;
    if agent_pose && matches!(route.robot, Robot::Yam | Robot::Franka) {
        let named = form.json("named_states")?.unwrap();
        let eef = state_values(
            named
                .get("eef_states")
                .cloned()
                .context("eef_states required")?,
            values.len(),
        )?;
        ensure!(
            eef.iter().zip(&values).all(|(a, b)| (a - b).abs() <= 1e-6),
            "states must match named_states.eef_states"
        );
        if route.robot == Robot::Yam {
            yam_joint_values = Some(state_values(
                named
                    .get("joint_states")
                    .cloned()
                    .context("YAM named_states.joint_states required")?,
                route.robot.width(Control::Joint),
            )?);
        }
    }
    Ok((
        State {
            space,
            values,
            joint_units,
            franka_rpy,
            yam_joint_values,
        },
        calibration,
    ))
}

fn state_values(mut value: Value, width: usize) -> Result<Vec<f64>> {
    if let Some(outer) = value.as_array_mut()
        && outer.len() == 1
        && outer[0].is_array()
    {
        value = outer.pop().unwrap();
    }
    let values: Vec<f64> = serde_json::from_value(value).context("expected numeric states")?;
    ensure!(
        values.len() == width && values.iter().all(|value| value.is_finite()),
        "expected {width} finite state values"
    );
    Ok(values)
}

fn calibration(robot: Robot, space: Control, form: &Form) -> Result<(JointUnits, Option<Value>)> {
    let units = form.get("joint_units");
    match (robot, space) {
        (Robot::So101, Control::Joint) => {
            ensure!(
                units.is_some()
                    || form
                        .get("robot_type")
                        .is_none_or(|value| !value.eq_ignore_ascii_case("dm05_so101")),
                "specify joint_units for the LeRobot client"
            );
            let units = match units.unwrap_or("lerobot_degrees") {
                "lerobot_degrees" => JointUnits::LerobotDegrees,
                "lerobot_normalized" => JointUnits::LerobotNormalized,
                "urdf_radians" => JointUnits::UrdfRadians,
                _ => bail!("unsupported SO101 joint_units"),
            };
            let calibration = form
                .json("calibration")?
                .filter(|calibration| !calibration.is_null());
            if let Some(value) = &calibration {
                for motor in [
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow_flex",
                    "wrist_flex",
                    "wrist_roll",
                    "gripper",
                ] {
                    let row = &value[motor];
                    let (Some(min), Some(max), Some(drive_mode)) = (
                        row["range_min"].as_i64(),
                        row["range_max"].as_i64(),
                        row["drive_mode"].as_i64(),
                    ) else {
                        bail!("incomplete SO101 calibration for {motor}");
                    };
                    ensure!(
                        0 <= min && min < max && max <= 4095 && matches!(drive_mode, 0 | 1),
                        "invalid SO101 encoder calibration for {motor}"
                    );
                }
            }
            ensure!(
                units != JointUnits::LerobotNormalized || calibration.is_some(),
                "normalized SO101 state requires calibration"
            );
            Ok((units, calibration))
        }
        (Robot::So101, _) => {
            ensure!(
                units.is_none() && form.get("calibration").is_none(),
                "do not mix joint units with poses"
            );
            Ok((JointUnits::Radians, None))
        }
        (Robot::So101Nexarm, Control::Joint) => {
            ensure!(
                form.json("joint_units")?
                    == Some(
                        serde_json::json!({"left": "lerobot_degrees", "right": "urdf_radians"})
                    )
                    && form.json("calibration_sha256")?
                        == Some(serde_json::json!({"left": SO101_NEXARM_CALIBRATION_SHA256})),
                "confirm SO101 left calibration hash and joint units"
            );
            Ok((JointUnits::Composite, None))
        }
        (Robot::So101Nexarm, _) => {
            ensure!(
                form.json("joint_units")?
                    .is_none_or(|value| value.is_null()),
                "do not mix joint units with poses"
            );
            Ok((JointUnits::Radians, None))
        }
        _ => {
            ensure!(
                units.is_none_or(|value| matches!(value, "rad" | "radians")),
                "joint angles in radians only"
            );
            Ok((JointUnits::Radians, None))
        }
    }
}

fn labels(form: &Form, name: &str) -> Result<Option<Vec<String>>> {
    form.json(name)?
        .map(|value| {
            serde_json::from_value(value).with_context(|| format!("expected a list of {name}"))
        })
        .transpose()
}

fn images(route: Route, form: &Form, mut uploads: Vec<Field>) -> Result<Vec<Option<Vec<u8>>>> {
    let pushing = route.operation == Operation::Push;
    let robot = route.robot;
    let cameras = robot.cameras();
    let positional = uploads.iter().all(|field| field.name == "image");
    let keys = labels(form, "image_keys")?;

    if !positional {
        let expected: &[&str] = match robot {
            Robot::Nexarm => &["image_left", "image_right", "image_overview", "image_wrist"],
            Robot::Franka if pushing => &["image_left", "image_right", "image_wrist"],
            Robot::So101 => &["image_overview", "image_wrist"],
            _ if cameras == THREE_CAMERAS => &["image_overview", "image_left", "image_right"],
            _ => bail!("send a synchronized set of cameras"),
        };
        if robot == Robot::So101 {
            ensure!(
                keys.as_deref().is_none_or(|labels| labels == cameras),
                "expected top, wrist for named images"
            );
        }
        let order = uploads.iter().map(|field| field.name.clone()).collect();
        return order_images(uploads, order, expected);
    }

    if pushing && uploads.len() == 1 {
        let primary = match robot {
            Robot::Aloha => bail!("ALOHA history requires all three synchronized cameras"),
            Robot::Franka => {
                ensure!(
                    uploads[0].filename.as_deref() == Some("history_main.jpg") && keys.is_none(),
                    "expected the Franka history main image or all three cameras"
                );
                1
            }
            Robot::Nexarm => 2,
            Robot::So101 => {
                ensure!(
                    !form.flag("history_multi_view")?,
                    "SO101 multi-view history requires image_overview and image_wrist"
                );
                0
            }
            _ => 0,
        };
        if robot != Robot::Nexarm {
            ensure!(
                keys.as_deref()
                    .is_none_or(|labels| labels == [cameras[primary]]),
                "expected the main view first"
            );
        }
        let mut images = vec![None; cameras.len()];
        images[primary] = Some(uploads.pop().unwrap().bytes);
        return Ok(images);
    }

    ensure!(uploads.len() == cameras.len(), "incorrect camera count");
    if robot == Robot::So101 && pushing {
        bail!("SO101 multi-view history requires image_overview and image_wrist");
    }
    if robot == Robot::Nexarm {
        let streams = labels(form, "image_streams")?;
        ensure!(
            keys.is_none() || streams.is_none(),
            "send only one ordered list of NexArm image roles"
        );
        let mut role_order = keys.or(streams).unwrap_or_else(|| {
            let mut filenames: Vec<String> = uploads
                .iter()
                .map(|field| {
                    field
                        .filename
                        .as_deref()
                        .unwrap_or_default()
                        .rsplit('/')
                        .next()
                        .unwrap_or_default()
                        .split('.')
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase()
                })
                .collect();
            if !filenames
                .iter()
                .any(|name| cameras.contains(&name.as_str()) || name == "front")
            {
                // Numbered uploads use left-first order unless the URL selects front-first.
                let fallback = if route.nexarm_front_first {
                    &["top", "left", "right", "wrist"]
                } else {
                    cameras
                };
                filenames = fallback.iter().map(|role| (*role).into()).collect();
            }
            filenames
        });
        for role in &mut role_order {
            if role == "front" {
                *role = "top".into();
            }
        }
        return order_images(uploads, role_order, cameras);
    }
    if let Some(keys) = keys {
        if keys != cameras {
            ensure!(
                robot != Robot::So101 && (pushing || route.control == Control::Eef),
                "incorrect image order; check metadata"
            );
            return order_images(uploads, keys, cameras);
        }
    }
    Ok(uploads.into_iter().map(|image| Some(image.bytes)).collect())
}

fn order_images(
    uploads: Vec<Field>,
    order: Vec<String>,
    expected: &[&str],
) -> Result<Vec<Option<Vec<u8>>>> {
    ensure!(
        uploads.len() == expected.len() && order.len() == expected.len(),
        "incorrect camera count"
    );
    let mut images = BTreeMap::new();
    for (role, upload) in order.into_iter().zip(uploads) {
        ensure!(
            images.insert(role, upload.bytes).is_none(),
            "duplicate camera role"
        );
    }
    expected
        .iter()
        .map(|key| {
            images
                .remove(*key)
                .map(Some)
                .with_context(|| format!("missing camera {key}"))
        })
        .collect()
}

#[cfg(test)]
mod tests;
