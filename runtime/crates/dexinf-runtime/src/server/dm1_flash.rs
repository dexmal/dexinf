//! HTTP handlers for the DM1-Flash multi-robot inference API.
use super::{ApiError, Operation, ServiceState, WorkReply, error, receive_worker};
use crate::dm1_wire::{self, Control, Field, Mode, Robot, Route};
use axum::{
    Form, Json, Router,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Path, Query, Request, State},
    http::{StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{sync::Arc, time::Instant};

const OPERATIONS: [&str; 5] = [
    "health",
    "start_episode",
    "push_history_frame",
    "process_frame",
    "end_episode",
];

pub(super) fn routes(router: Router<Arc<ServiceState>>) -> Router<Arc<ServiceState>> {
    let router = router
        .route("/health", get(health))
        .route("/ready", get(health))
        .route("/{robot}/metadata", get(metadata))
        .route("/{mode}/{robot}/metadata", get(metadata));
    let infer = post(super::dm1_infer::infer);
    let router = router
        .route("/v1/infer", infer.clone())
        .route("/process_frame", infer);
    router
        .route("/{mode}/health", get(mode_health))
        .route("/{mode}/{robot}/health", get(scoped_health))
        .route("/{mode}/{robot}/{control}/health", get(scoped_health))
        .route(
            "/{mode}/{robot}/{control}/{order}/health",
            get(scoped_health),
        )
        .route("/{mode}/{robot}/{operation}", post(handle))
        .route("/{mode}/{robot}/{control}/{operation}", post(handle))
        .route(
            "/{mode}/{robot}/{control}/{order}/{operation}",
            post(handle),
        )
}

#[derive(Deserialize)]
struct Scope {
    mode: String,
    robot: String,
    control: Option<String>,
    order: Option<String>,
}

impl Scope {
    fn route(&self, operation: &str) -> anyhow::Result<Route> {
        let route = Route::parse(&self.mode, &self.robot, self.control.as_deref(), operation)?;
        match self.order.as_deref() {
            None => Ok(route),
            Some("left_first") if route.robot == Robot::Nexarm => Ok(route),
            Some("front_first") if route.robot == Robot::Nexarm => {
                Ok(route.with_nexarm_front_first())
            }
            _ => anyhow::bail!("unknown camera order"),
        }
    }

    fn prefix(&self) -> String {
        [&self.control, &self.order].into_iter().flatten().fold(
            format!("/{}/{}", self.mode, self.robot),
            |mut path, segment| {
                path.push('/');
                path.push_str(segment);
                path
            },
        )
    }
}

#[derive(Deserialize)]
struct RequestPath {
    mode: String,
    robot: String,
    control: Option<String>,
    order: Option<String>,
    operation: String,
}

async fn handle(
    State(state): State<Arc<ServiceState>>,
    Path(path): Path<RequestPath>,
    request: Request,
) -> Result<Response, ApiError> {
    let started = Instant::now();
    let scope = Scope {
        mode: path.mode,
        robot: path.robot,
        control: path.control,
        order: path.order,
    };
    let route = scope
        .route(&path.operation)
        .map_err(|err| error(StatusCode::NOT_FOUND, &err.to_string()))?;
    require_profile(&state, route.mode, route.robot)?;
    let Query(query) = Query::<Vec<(String, String)>>::try_from_uri(request.uri())
        .map_err(|err| error(StatusCode::BAD_REQUEST, &err.body_text()))?;
    for (name, value) in query {
        if matches!(name.as_str(), "cot" | "enable_cot") {
            route
                .mode
                .check(&value)
                .map_err(|err| error(StatusCode::BAD_REQUEST, &err.to_string()))?;
        }
    }
    let _body_permit = state
        .body_permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "too many DM1-Flash requests",
            )
        })?;
    let fields = state.read_body(read_form(request, &state, false)).await??;
    let input = route
        .read(fields)
        .map_err(|err| error(StatusCode::BAD_REQUEST, &err.to_string()))?;
    if requires_all_history_views(&state, route.robot)
        && let dm1_wire::RequestBody::Push(frame) = &input.operation
        && frame.images.iter().any(Option::is_none)
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "this runtime requires synchronized images from every camera for each history frame",
        ));
    }
    let output = dispatch(&state, input, started).await?;
    Ok(response(&state, output))
}

pub(super) async fn dispatch(
    state: &ServiceState,
    input: dm1_wire::Request,
    started: Instant,
) -> Result<Value, ApiError> {
    let route = input.route;
    let event = input.session_id.as_ref().map(|id| {
        // Match the original dispatcher: control changes do not move history,
        // and the same ID in a different mode or robot is an independent episode.
        let key = format!("{}:{}:{id}", route.mode.as_str(), route.robot.as_str());
        match route.operation {
            dm1_wire::Operation::End => super::RouteEvent::Reset(Some(key)),
            _ => super::RouteEvent::Observation(key),
        }
    });
    let reply = state.submit_routed(Operation::Dm1Flash(input), event)?;
    let WorkReply::Dm1Flash(mut output) = receive_worker(reply).await? else {
        unreachable!("unscoped reply to a DM1-Flash request");
    };
    if let Some(timings) = output.get_mut("timings").and_then(Value::as_object_mut) {
        timings.insert(
            "server_ms".into(),
            json!(started.elapsed().as_secs_f64() * 1000.),
        );
    }
    Ok(output)
}

pub(super) async fn read_form(
    mut request: Request,
    state: &ServiceState,
    short_endpoint: bool,
) -> Result<Vec<Field>, ApiError> {
    let mime = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim);
    match mime {
        Some("multipart/form-data") => {
            let (max_body, max_fields) = if short_endpoint {
                (state.max_body_bytes, dm1_wire::INLINE_MAX_FIELDS)
            } else {
                (
                    state.max_body_bytes.min(dm1_wire::MAX_BODY_BYTES),
                    dm1_wire::MAX_FIELDS,
                )
            };
            DefaultBodyLimit::max(max_body).apply(&mut request);
            let multipart = Multipart::from_request(request, state)
                .await
                .map_err(|err| error(err.status(), "invalid multipart body"))?;
            read_multipart(multipart, max_fields).await
        }
        Some("application/x-www-form-urlencoded") if !short_endpoint => {
            DefaultBodyLimit::max(state.max_body_bytes.min(dm1_wire::MAX_FORM_FIELD_BYTES))
                .apply(&mut request);
            let Form(fields) = Form::<Vec<(String, String)>>::from_request(request, state)
                .await
                .map_err(|err| error(err.status(), "invalid URL-encoded body"))?;
            check_field_count(fields.len(), dm1_wire::MAX_FIELDS)?;
            Ok(fields
                .into_iter()
                .map(|(name, value)| Field {
                    name,
                    filename: None,
                    bytes: value.into_bytes(),
                })
                .collect())
        }
        _ if short_endpoint => Err(error(
            StatusCode::BAD_REQUEST,
            "expected multipart/form-data",
        )),
        _ => Err(error(
            StatusCode::BAD_REQUEST,
            "expected multipart/form-data or application/x-www-form-urlencoded",
        )),
    }
}

fn check_field_count(count: usize, max_fields: usize) -> Result<(), ApiError> {
    if count > max_fields {
        return Err(error(StatusCode::PAYLOAD_TOO_LARGE, "too many form fields"));
    }
    Ok(())
}

async fn read_multipart(
    mut multipart: Multipart,
    max_fields: usize,
) -> Result<Vec<Field>, ApiError> {
    let mut fields = Vec::new();
    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|err| error(err.status(), "invalid multipart body"))?
    {
        check_field_count(fields.len() + 1, max_fields)?;
        let name = field
            .name()
            .ok_or_else(|| error(StatusCode::BAD_REQUEST, "multipart field has no name"))?
            .to_owned();
        let filename = field.file_name().map(str::to_owned);
        let limit = if filename.is_some() {
            dm1_wire::MAX_IMAGE_BYTES
        } else {
            dm1_wire::MAX_FORM_FIELD_BYTES
        };
        let mut bytes = Vec::new();
        while let Some(chunk) = field
            .chunk()
            .await
            .map_err(|err| error(err.status(), "invalid multipart field"))?
        {
            if chunk.len() > limit - bytes.len() {
                return Err(error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "multipart field too large",
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        fields.push(Field {
            name,
            filename,
            bytes,
        });
    }
    Ok(fields)
}

fn profile_available(state: &ServiceState, name: &str, value: &str) -> bool {
    state.metadata[name]
        .as_array()
        .is_some_and(|items| items.iter().any(|item| item.as_str() == Some(value)))
}

pub(super) fn require_profile(
    state: &ServiceState,
    mode: Mode,
    robot: Robot,
) -> Result<(), ApiError> {
    if !profile_available(state, "flash_modes", mode.as_str())
        || !profile_available(state, "flash_robots", robot.as_str())
    {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "DM1-Flash robot or CoT mode unavailable in the loaded policy",
        ));
    }
    Ok(())
}

fn requires_all_history_views(state: &ServiceState, robot: Robot) -> bool {
    robot == Robot::Aloha || state.metadata["flash_variable_vision"].as_bool() == Some(false)
}

fn health_info(state: &ServiceState) -> (StatusCode, Value) {
    let ready = state.is_ready();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        json!({
            "status": if ready { "ready" } else { "failed" },
            "ready": ready,
            "fully_ready": ready,
            "model_id": state.capabilities.model_id,
            "bundle_sha256": state.capabilities.bundle_sha256,
            "candidate": state.capabilities.candidate,
            "modes": state.metadata["flash_modes"],
            "robots": state.metadata["flash_robots"],
            "action_hz": 30,
            "history_hz": 1,
            "history_fps": 1,
            "history_slots": 16,
            "history_push_interval_steps": 5,
            "history_step_tolerance": 5,
            "tensor_parallel_size": state.metadata["tp_size"],
            "history_source": "push_history_frame",
            "auto_history": false,
            "history_multi_view": true,
            "memory_history_enabled": true,
            "diffusion_steps": 10,
            "tcp_state_mode": "no_state",
            "default_tcp_state_mode": "no_state",
            "tcp_state_modes": ["no_state"],
            "tcp_state_dropout": false,
            "observed_state_used_for_action_restoration": true,
            "tcp_frame": dm1_wire::CONTACT_FRAME,
        }),
    )
}

async fn health(State(state): State<Arc<ServiceState>>) -> (StatusCode, Json<Value>) {
    let (status, info) = health_info(&state);
    (status, Json(info))
}

async fn mode_health(
    State(state): State<Arc<ServiceState>>,
    Path(mode): Path<String>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let mode = parse_mode(&mode)?;
    if !profile_available(&state, "flash_modes", mode.as_str()) {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "DM1-Flash CoT mode unavailable in the loaded policy",
        ));
    }
    let (status, mut info) = health_info(&state);
    info["enable_cot"] = json!(mode.enabled());
    Ok((status, Json(info)))
}

fn parse_mode(mode: &str) -> Result<Mode, ApiError> {
    Mode::parse(mode).map_err(|err| error(StatusCode::NOT_FOUND, &err.to_string()))
}

async fn scoped_health(
    State(state): State<Arc<ServiceState>>,
    Path(scope): Path<Scope>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let route = scope
        .route("process_frame")
        .map_err(|err| error(StatusCode::NOT_FOUND, &err.to_string()))?;
    require_profile(&state, route.mode, route.robot)?;
    let robot = route.robot;
    let control = route.control;
    let (status, mut info) = health_info(&state);
    let rotation = if robot == Robot::Franka {
        "rpy"
    } else {
        "rotation_vector"
    };
    let dexeval_control =
        if control == Control::Tcp && !matches!(robot, Robot::Piperx | Robot::Arx5) {
            Control::Eef
        } else {
            control
        };
    let cameras = robot.cameras();
    let prefix = scope.prefix();
    let history_fields = match robot {
        Robot::So101 => json!({"image_overview": "top", "image_wrist": "wrist"}),
        Robot::Nexarm => json!({
            "image_left": "left", "image_right": "right", "image_overview": "top",
            "image_wrist": "wrist",
        }),
        Robot::Franka => json!({
            "image_left": "camera1", "image_right": "camera2", "image_wrist": "wrist",
        }),
        _ => json!({
            "image_overview": "head", "image_left": "left_wrist", "image_right": "right_wrist",
        }),
    };
    let extra = json!({
        "enable_cot": route.mode.enabled(),
        "dexeval_text_fields": if route.mode.enabled() { &["thinking", "answer"][..] } else { &[] },
        "default_robot_type": robot.as_str(),
        "default_control_mode": control.as_str(),
        "response_shape": [state.capabilities.chunk_size, robot.width(control)],
        "image_keys": cameras,
        "num_images": cameras.len(),
        "history_camera_roles": cameras,
        "history_single_view": !requires_all_history_views(&state, robot),
        "history_push_requires_synchronized_three_images": requires_all_history_views(&state, robot),
        "history_multipart_fields": history_fields,
        "endpoints": OPERATIONS.map(|operation| format!("{prefix}/{operation}")),
        "dexeval_control_mode": dexeval_control.as_str(),
        "dexeval_eef_state_rotation": rotation,
        "dexeval_eef_action_rotation": rotation,
        "eef_rotation_format": rotation,
        "eef_state_rotation_format": rotation,
        "eef_action_rotation_format": rotation,
        "rotation_unit": "radians",
        "tcp_rotation": "rotvec_rad",
    });
    info.as_object_mut().expect("owned health object").extend(
        extra
            .as_object()
            .expect("owned route health object")
            .clone(),
    );
    match robot {
        Robot::Yam if control != Control::Joint => {
            info["include_joint_states_in_eef"] = json!(true);
        }
        Robot::Franka => info["history_main_jpg_role"] = json!("camera2"),
        Robot::Nexarm => {
            let front_first = scope.order.as_deref() == Some("front_first");
            let streams = if front_first {
                ["front", "left", "right", "wrist"]
            } else {
                ["left", "right", "front", "wrist"]
            };
            info["unlabeled_image_streams"] = json!(streams);
            info["history_main_jpg_role"] = json!("top");
        }
        Robot::Piperx | Robot::Arx5 => {
            info["joint_order"] = json!(["left", "right"]);
            info["eef_frame"] = json!(["link6", "link6"]);
            info["gripper_unit"] = json!("meters");
            info["gripper_max_m"] = json!(if robot == Robot::Arx5 { 0.088 } else { 0.07 });
            info["joint_commands_from_tcp"] = json!(true);
            if robot == Robot::Arx5 && control == Control::Tcp {
                info["state_space"] = json!("eef");
                info["eef_frame"] = json!(["eef_link", "eef_link"]);
                info["tcp_state_dim"] = json!(robot.width(Control::Eef));
                info["joint_commands_from_tcp"] = json!(false);
            }
        }
        Robot::So101 => {
            info["joint_units"] = json!(["lerobot_degrees", "lerobot_normalized", "urdf_radians"]);
            info["default_joint_units"] = json!("lerobot_degrees");
            info["gripper_unit"] = json!(if control == Control::Joint {
                "percent"
            } else {
                "fraction"
            });
            info["tcp_gripper_unit"] = json!("fraction");
        }
        _ => {}
    }
    Ok((status, Json(info)))
}

#[derive(Deserialize)]
struct MetadataPath {
    mode: Option<String>,
    robot: String,
}

async fn metadata(
    State(state): State<Arc<ServiceState>>,
    Path(path): Path<MetadataPath>,
) -> Result<Json<Value>, ApiError> {
    let robot =
        Robot::parse(&path.robot).map_err(|err| error(StatusCode::NOT_FOUND, &err.to_string()))?;
    if let Some(mode) = path.mode {
        require_profile(&state, parse_mode(&mode)?, robot)?;
    }
    if !state.is_ready() || !profile_available(&state, "flash_robots", robot.as_str()) {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "DM1-Flash robot unavailable",
        ));
    }
    let info = crate::factory::dm1_flash_metadata(robot).unwrap_or_else(|| {
        json!({
            "robot": robot.as_str(),
            "images": robot.cameras(),
            "source": robot.source(),
            "joint_shape": [state.capabilities.chunk_size, robot.width(Control::Joint)],
            "tcp_shape": [state.capabilities.chunk_size, robot.width(Control::Tcp)],
            "clock_hz": 30,
        })
    });
    Ok(Json(info))
}

fn response(state: &ServiceState, output: Value) -> Response {
    if output.get("response").is_none() {
        return Json(output).into_response();
    }
    let timings = &output["timings"];
    let steps = output["history_steps"].as_array();
    let frames_by_view = output["history_frames_per_view"].as_object();
    let legacy_eef = output["output"].as_str() == Some("eef");
    let camera_keys = output["robot"]
        .as_str()
        .and_then(|name| Robot::parse(name).ok())
        .map(|robot| robot.cameras().join(","));
    let cot = response_header(&output["enable_cot"]);
    let headers = [
        ("x-dm05-worker", response_header(&output["worker"])),
        ("x-dm05-action-head", Some("main_tcp".to_owned())),
        ("x-dm05-tcp-state-mode", Some("no_state".to_owned())),
        ("x-dm05-tcp-state-dropout", Some("false".to_owned())),
        (
            "x-dm05-memory-frames",
            steps.map(|steps| steps.len().to_string()),
        ),
        (
            "x-dm05-memory-views",
            frames_by_view.map(|views| {
                views
                    .values()
                    .filter(|v| v.as_u64().is_some_and(|n| n > 0))
                    .count()
                    .to_string()
            }),
        ),
        (
            "x-dm05-memory-video-patches",
            response_header(&timings["memory_video_patches"]),
        ),
        (
            "x-dm05-input-tokens",
            response_header(&timings["prompt_tokens"]),
        ),
        ("x-dm05-cot", cot.clone()),
        ("x-dm05-cot-complete", cot),
        ("x-dm05-output-mode", response_header(&output["output"])),
        (
            "x-dm05-tp-size",
            response_header(&state.metadata["tp_size"]),
        ),
        (
            "x-dm05-checkpoint-step",
            response_header(&output["checkpoint_step"]),
        ),
        (
            "x-dm05-cot-tokens",
            response_header(&output["cot_generated_tokens"]),
        ),
        ("x-dm05-model-ms", response_header(&timings["total_ms"])),
        (
            "x-dm05-memory-steps",
            steps.map(|_| output["history_steps"].to_string()),
        ),
        (
            "x-dm05-memory-frames-per-view",
            if legacy_eef {
                frames_by_view.map(|_| output["history_frames_per_view"].to_string())
            } else {
                steps.map(|steps| steps.len().to_string())
            },
        ),
        ("x-dm05-model-image-keys", camera_keys),
        (
            "x-dm05-ik-hold-steps",
            Some(output["ik_hold_steps"].as_u64().unwrap_or(0).to_string()),
        ),
    ];
    let mut response = Json(output).into_response();
    for (name, value) in headers {
        if let Some(value) = value.and_then(|value| value.parse().ok()) {
            response.headers_mut().insert(name, value);
        }
    }
    response
}

fn response_header(value: &Value) -> Option<String> {
    match value {
        Value::Bool(_) | Value::Number(_) => Some(value.to_string()),
        Value::String(value) => Some(value.clone()),
        _ => None,
    }
}

#[cfg(test)]
#[path = "dm1_flash_tests.rs"]
mod tests;
