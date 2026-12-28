mod vision;

use super::{
    geometry::RobotObservation,
    history::MAX_SESSIONS,
    input::MAX_HISTORY,
    native::{Output, Policy},
    prompt::Processor,
    response::{self, Actions},
};
use crate::{
    dm1_wire::{CONTACT_FRAME, Control, Mode, Observation, Request, RequestBody, Robot, Route},
    factory::IncompleteModelResponse,
};
use anyhow::{Context, Result, ensure};
use dexinf_core::request_validation;
use rayon::ThreadPool;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    time::{Duration, Instant},
};
use vision::{Camera, Frame, Selected};

const HZ: u64 = 30;
const MAX_HISTORY_AGE: u64 = HZ * MAX_HISTORY as u64 + 5;
const MAX_EPISODE_BYTES: usize = 2 * 1024 * 1024 * 1024;
const MAX_HISTORY_BYTES: usize = 8 * 1024 * 1024 * 1024;
const SESSION_TTL: Duration = Duration::from_secs(600);
const ACTION_DIM: usize = 64;

fn select_slots<T>(current_step: u64, tolerance: u64, frames: &BTreeMap<u64, T>) -> Vec<(u64, &T)> {
    (1..=MAX_HISTORY as u64)
        .rev()
        .filter_map(|slot| {
            let target = current_step.checked_sub(slot * HZ)?;
            frames
                .range(target.saturating_sub(tolerance)..=target)
                .next_back()
                .map(|(&step, frame)| (step, frame))
        })
        .collect()
}

fn decode_inline(pool: &ThreadPool, obs: &Observation) -> Result<BTreeMap<u64, Frame>> {
    let inputs: BTreeMap<_, _> = obs
        .inline_history
        .iter()
        .map(|frame| (frame.step, &frame.images))
        .collect();
    let selected: BTreeSet<_> = select_slots(obs.step, obs.history_tolerance_steps, &inputs)
        .into_iter()
        .map(|(step, _)| step)
        .collect();
    let mut sizes = vec![None; obs.images.len()];
    let mut history = BTreeMap::new();
    for (step, uploads) in inputs {
        let frame = vision::decode(pool, uploads)?;
        for (size, camera) in sizes.iter_mut().zip(frame.iter().flatten()) {
            ensure!(
                *size.get_or_insert(camera.size) == camera.size,
                "history dimensions must match within each camera"
            );
        }
        if selected.contains(&step) {
            history.insert(step, frame);
        }
    }
    Ok(history)
}

#[derive(PartialEq, Eq)]
struct Key {
    mode: Mode,
    robot: Robot,
    id: String,
}

struct Episode {
    key: Key,
    frames: BTreeMap<u64, Frame>,
    bytes: usize,
    touched: Instant,
    last: Option<(u64, String)>,
}

impl Episode {
    fn new(key: Key) -> Self {
        Self {
            key,
            frames: BTreeMap::new(),
            bytes: 0,
            touched: Instant::now(),
            last: None,
        }
    }
}

#[derive(Default)]
pub(super) struct History(VecDeque<Episode>);

impl History {
    fn remove(&mut self, key: &Key) -> Option<Episode> {
        self.0
            .iter()
            .position(|episode| &episode.key == key)
            .and_then(|index| self.0.remove(index))
    }

    fn trim(&mut self) {
        let mut bytes = self.0.iter().map(|e| e.bytes).sum::<usize>();
        while self.0.front().is_some_and(|episode| {
            episode.touched.elapsed() >= SESSION_TTL
                || self.0.len() > MAX_SESSIONS
                || bytes > MAX_HISTORY_BYTES
        }) {
            bytes -= self.0.pop_front().unwrap().bytes;
        }
    }

    fn push(&mut self, key: Key, step: u64, frame: Frame, reset: bool) -> Result<usize> {
        let prior = (!reset)
            .then(|| self.0.iter().find(|episode| episode.key == key))
            .flatten();
        let earliest = prior
            .and_then(|episode| episode.frames.last_key_value())
            .map_or(step, |(&last, _)| last.max(step))
            .saturating_sub(MAX_HISTORY_AGE);
        let mut bytes = if step >= earliest {
            vision::size(&frame)
        } else {
            0
        };
        if let Some(episode) = prior {
            for (index, camera) in frame.iter().enumerate() {
                if let Some(camera) = camera
                    && let Some(old) = episode.frames.values().find_map(|row| row[index].as_ref())
                {
                    ensure!(
                        camera.size == old.size,
                        "reset the session before changing history resolution"
                    );
                }
            }
            bytes += episode
                .frames
                .range(earliest..)
                .filter(|&(&existing, _)| existing != step)
                .map(|(_, row)| vision::size(row))
                .sum::<usize>();
        }
        ensure!(bytes <= MAX_EPISODE_BYTES, "history capacity exceeded");

        let mut episode = self
            .remove(&key)
            .filter(|_| !reset)
            .unwrap_or_else(|| Episode::new(key));
        episode.frames = episode.frames.split_off(&earliest);
        if step >= earliest {
            episode.frames.insert(step, frame);
        }
        let count = episode.frames.len();
        episode.bytes = bytes;
        episode.touched = Instant::now();
        self.0.push_back(episode);
        self.trim();
        Ok(count)
    }

    fn select<'a>(&'a self, key: Option<&Key>, obs: &Observation) -> (bool, Vec<(u64, &'a Frame)>) {
        let mut clear = !obs.memory_enabled || obs.reset_memory;
        let mut frames = Vec::new();
        if let Some(episode) = key.and_then(|key| self.0.iter().find(|episode| &episode.key == key))
        {
            clear |= episode
                .last
                .as_ref()
                .is_some_and(|(step, task)| obs.step < *step || obs.instruction != *task);
            if !clear {
                frames = select_slots(obs.step, obs.history_tolerance_steps, &episode.frames);
            }
        }
        (clear, frames)
    }

    fn finish(&mut self, key: Key, obs: &Observation, clear: bool) {
        let mut episode = self
            .remove(&key)
            .filter(|_| !clear)
            .unwrap_or_else(|| Episode::new(key));
        episode.last = obs
            .memory_enabled
            .then(|| (obs.step, obs.instruction.clone()));
        episode.touched = Instant::now();
        self.0.push_back(episode);
        self.trim();
    }

    pub(super) fn run(
        &mut self,
        request: Request,
        policy: &mut Policy,
        processor: &Processor,
        normalizer: &Actions,
        pool: &ThreadPool,
        replica: usize,
    ) -> Result<Value> {
        self.trim();
        let Request {
            route,
            session_id,
            operation,
        } = request;
        let robot = route.robot;
        let key = session_id.map(|id| Key {
            mode: route.mode,
            robot,
            id,
        });
        match operation {
            RequestBody::Start | RequestBody::End => {
                let key = key
                    .context("session_id required")
                    .map_err(request_validation)?;
                self.remove(&key);
                let id = key.id.clone();
                if matches!(operation, RequestBody::Start) {
                    self.0.push_back(Episode::new(key));
                    self.trim();
                }
                Ok(json!({
                    "ok": true, "session_id": id, "worker": replica,
                    "memory_history_enabled": true,
                    "history_push_requires_synchronized_three_images": robot == Robot::Aloha || !policy.supports_fleet(),
                }))
            }
            RequestBody::Push(frame) => {
                let key = key
                    .context("session_id required")
                    .map_err(request_validation)?;
                let id = key.id.clone();
                let decoded = vision::decode(pool, &frame.images).map_err(request_validation)?;
                let roles: Vec<_> = robot
                    .cameras()
                    .iter()
                    .zip(&decoded)
                    .filter_map(|(name, camera)| camera.as_ref().map(|_| name))
                    .collect();
                let count = self
                    .push(key, frame.step, decoded, frame.reset_memory)
                    .map_err(request_validation)?;
                Ok(json!({
                    "ok": true, "session_id": id, "worker": replica,
                    "buffer_size": count, "history_camera_roles": roles,
                }))
            }
            RequestBody::Infer(obs) => {
                let start = Instant::now();
                let (clear, history) = self.select(key.as_ref(), &obs);
                let inline = decode_inline(pool, &obs).map_err(request_validation)?;
                let history = if obs.inline_history.is_empty() {
                    history
                } else {
                    inline.iter().map(|(&step, frame)| (step, frame)).collect()
                };
                let current = vision::decode(pool, &obs.images).map_err(request_validation)?;
                let selected =
                    Selected::new(robot, &current, &history).map_err(request_validation)?;
                let geometry = RobotObservation::new(
                    robot,
                    &obs.state,
                    route.control,
                    obs.so101_calibration.as_ref(),
                )
                .map_err(request_validation)?;
                let (output, prompt_tokens, patches, model_ms, before_predict) = predict(
                    policy, processor, route, &obs, &current, &history, &selected,
                )?;
                let actions = normalizer
                    .denormalize_masked(&output.actions, robot.width(Control::Tcp) == 14)?;
                let mut body = response(
                    route,
                    &obs,
                    &output,
                    processor,
                    &geometry,
                    &actions,
                    prompt_tokens,
                )?;
                let steps: Vec<_> = history.iter().map(|(step, _)| step).collect();
                body["worker"] = json!(replica);
                body["step"] = json!(obs.step);
                body["history_steps"] = json!(steps);
                body["history_frames_per_view"] = selected.counts();
                if obs.include_history_diagnostics {
                    body["history_ages_s"] = json!(
                        steps
                            .iter()
                            .map(|&step| (obs.step - step) as f64 / HZ as f64)
                            .collect::<Vec<_>>()
                    );
                    body["history_pixel_sha256"] = selected.history_hashes();
                    if robot == Robot::Nexarm {
                        body["current_pixel_sha256"] = selected.current_hashes();
                    }
                }
                body["timings"]["generated_tokens"] = json!(output.ids().len());
                body["timings"]["prompt_tokens"] = json!(prompt_tokens);
                body["timings"]["memory_video_patches"] = json!(patches);
                body["timings"]["total_ms"] = json!(model_ms);
                body["timings"]["prep_ms"] =
                    json!(before_predict.duration_since(start).as_secs_f64() * 1000.);
                body["timings"]["worker_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
                if let Some(key) = key {
                    self.finish(key, &obs, clear);
                }
                Ok(body)
            }
        }
    }
}

fn predict(
    policy: &mut Policy,
    processor: &Processor,
    route: Route,
    obs: &Observation,
    current: &Frame,
    frames: &[(u64, &Frame)],
    selected: &Selected<'_>,
) -> Result<(Output, usize, usize, f64, Instant)> {
    let cot = route.mode.enabled();
    let cameras = selected.prompts();
    let prompt = processor
        .encode_views(&obs.instruction, &cameras, cot)
        .map_err(request_validation)?;
    let seed = obs.seed.unwrap_or_else(rand::random);
    let before = Instant::now();
    let output = if policy.supports_fleet() {
        let mut mask = ((1u64 << 7) - 1) << 7 | 1u64 << (ACTION_DIM - 1);
        if route.robot.width(Control::Tcp) == 14 {
            mask |= ((1u64 << 7) - 1) << 21;
        }
        let packed = selected.pack_history();
        policy.predict_fleet(
            &[],
            &[],
            &selected.views(&packed),
            &prompt,
            seed,
            &[],
            cot,
            mask,
        )?
    } else {
        let is_v1_camera =
            |camera: &Option<Camera>| camera.as_ref().is_some_and(|im| im.size == (480, 640));
        let res = (|| {
            ensure!(
                current.iter().all(is_v1_camera)
                    && frames.iter().all(|(_, row)| row.iter().all(is_v1_camera)),
                "rebuild the DM1-Flash runtime for variable resolution or partial history"
            );
            Ok(())
        })();
        res.map_err(request_validation)?;
        let rgb: Vec<_> = rgb_bytes(current).copied().collect();
        let past: Vec<_> = frames
            .iter()
            .flat_map(|(_, row)| rgb_bytes(row))
            .copied()
            .collect();
        policy.predict(&rgb, &past, &prompt, seed, &[])?
    };
    Ok((
        output,
        prompt.ids.len(),
        prompt.vid_idx.len() * 4,
        before.elapsed().as_secs_f64() * 1000.,
        before,
    ))
}

fn rgb_bytes(row: &Frame) -> impl Iterator<Item = &u8> {
    row.iter().flatten().flat_map(|image| &image.rgb)
}

fn response(
    route: Route,
    obs: &Observation,
    raw: &Output,
    processor: &Processor,
    geometry: &RobotObservation,
    actions: &[Vec<f32>],
    prompt_tokens: usize,
) -> Result<Value> {
    let cot = route.mode.enabled();
    let robot = route.robot;
    let output = route.control;
    let state_space = obs.state.space;
    let tcp = geometry.restore_tcp(actions)?;
    let mut body = json!({
        "mode": route.mode.as_str(), "robot": robot.as_str(), "output": output.as_str(),
        "tcp_frame": CONTACT_FRAME, "enable_cot": cot, "cot_generated_tokens": raw.ids().len(),
        "checkpoint_step": 6000, "timings": {},
    });
    if cot {
        let text = processor.decode(raw.ids())?;
        let parsed = response::cot(true, raw.ids(), &text, prompt_tokens)?;
        ensure!(
            parsed["thinking"]
                .as_str()
                .is_some_and(|text| !text.is_empty()),
            IncompleteModelResponse
        );
        body["cot_text"] = parsed["thinking"].clone();
        body["cot"] = parsed["thinking"].clone();
        body["thinking"] = parsed["thinking"].clone();
        body["answer"] = parsed["answer"].clone();
        body["thinking_truncated"] = json!(false);
        body["answer_truncated"] = json!(false);
    }
    if output != Control::Joint {
        let rotation = if obs.state.franka_rpy {
            "rpy"
        } else {
            "rotation_vector"
        };
        body["eef_rotation_format"] = json!(rotation);
        body["eef_action_rotation_format"] = json!(rotation);
        body["state_space"] = json!(state_space.as_str());
        if state_space != Control::Joint {
            body["eef_state_rotation_format"] = json!(rotation);
        }
        if robot == Robot::Arx5 && output == Control::Tcp && state_space == Control::Eef {
            body["eef_state_frame"] = json!(["eef_link", "eef_link"]);
        }
    }
    if robot == Robot::So101 {
        body["image_keys"] = json!(robot.cameras());
        body["state_space"] = json!(state_space.as_str());
        body["tcp_gripper_unit"] = json!("fraction");
        if state_space == Control::Joint {
            body["joint_units"] = json!(obs.state.joint_units.as_str());
            body["calibration_sha256"] = geometry.calibration_sha256().clone();
        }
    }
    if output == Control::Joint || obs.include_joint_commands {
        let start = Instant::now();
        let plan = geometry.plan_joint(&tcp)?;
        body["timings"]["ik_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        body["ik_hold_steps"] = json!(plan.hold_steps);
        body["policy_steps"] = json!(plan.policy_steps);
        if output == Control::Joint {
            body["response"] = json!(plan.response);
            body["tcp_targets"] = json!(tcp);
        } else {
            body["response"] = json!(tcp);
            body["joint_commands"] = json!(plan.response);
        }
        if obs.so101_eef_joint {
            body["output_mode"] = json!("joint");
            body["server_side_ik"] = json!(true);
            body["control_frequency"] = json!(30);
        }
        if obs.include_ik_diagnostics {
            body["ik"] = json!({
                "hold_steps": plan.hold_steps, "policy_steps": plan.policy_steps,
                "policy_indices": plan.policy_indices, "verified_errors": plan.verified_errors,
                "command_tcp": plan.command_tcp,
            });
        }
    } else if output == Control::Eef {
        body["response"] = json!(geometry.restore(actions)?);
        body["eef_frame"] = json!(geometry.eef_frame());
        body["reference"] = json!("each_arm_base");
        if obs.include_ik_diagnostics {
            body["tcp_targets"] = json!(tcp);
        }
    } else {
        body["response"] = json!(tcp);
    }
    if obs.include_ik_diagnostics {
        body["tcp_anchor"] = json!(geometry.tcp_anchor());
        let delta: Vec<_> = actions
            .iter()
            .map(|row| {
                let mut result = row[7..14].to_vec();
                if robot.width(Control::Tcp) == 14 {
                    result.extend_from_slice(&row[21..28]);
                }
                result
            })
            .collect();
        body["tcp_delta"] = json!(delta);
    }
    Ok(body)
}
