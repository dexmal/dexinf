//! Short DM1-Flash endpoints and compatibility with query-scoped clients.
use super::{ApiError, Operation, ServiceState, WorkReply, dm1_flash, error, receive_worker};
use crate::{dm1_wire::Route, factory};
use anyhow::{Context, ensure};
use axum::{
    Json,
    extract::{Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use dexinf_core::ModelSession;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::time::timeout_at;

const REQUEST_ID: &str = "x-request-id";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scope {
    mode: Option<String>,
    robot: String,
    control: String,
}

impl Scope {
    fn route(self) -> anyhow::Result<Route> {
        let robot = match self.robot.as_str() {
            "dos_w1" => "dosw1",
            robot => robot,
        };
        let mode = self.mode.as_deref().unwrap_or("no_cot");
        Route::parse(mode, robot, Some(&self.control), "process_frame")
    }
}

pub(super) async fn infer(State(state): State<Arc<ServiceState>>, request: Request) -> Response {
    let id = request.headers().get(REQUEST_ID).cloned();
    let body_protocol = request.uri().query().is_none_or(str::is_empty);
    let mut result = if body_protocol {
        standalone_body(&state, request).await
    } else {
        query_infer(&state, request).await
    };
    if body_protocol && let Ok(Json(output)) = &mut result {
        output["model_id"] = json!(state.capabilities.model_id);
        output["bundle_sha256"] = json!(state.capabilities.bundle_sha256);
    }
    let mut response = result.into_response();
    if let Some(id) = id {
        response.headers_mut().insert(REQUEST_ID, id);
    }
    response
}

// Use the same session affinity and history as the long paths in standalone mode.
async fn standalone_body(state: &ServiceState, request: Request) -> Result<Json<Value>, ApiError> {
    if !state.is_ready() || state.workers.is_empty() {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker is not ready",
        ));
    }
    let _permit = state
        .body_permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "too many DM1-Flash requests"))?;
    let input = state
        .read_body(super::dm1_body::read(request, state, None))
        .await??;
    let start = Instant::now();
    let output = dm1_flash::dispatch(state, input, start).await?;
    Ok(Json(body_response(output, start)))
}

fn body_response(mut output: Value, start: Instant) -> Value {
    output["actions"] = output["response"].clone();
    output["metadata"] = json!({"latency_ms":start.elapsed().as_secs_f64()*1000.});
    output["input_tokens"] = output["timings"]["prompt_tokens"].clone();
    output["output_tokens"] = output["timings"]["generated_tokens"].clone();
    output["model_latency_ms"] = output["timings"]["total_ms"].clone();
    output
}

async fn query_infer(state: &ServiceState, request: Request) -> Result<Json<Value>, ApiError> {
    if !state.is_ready() || state.workers.is_empty() {
        return Err(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker is not ready",
        ));
    }
    let worker = &state.workers[state.available_worker()];
    let permit = worker
        .reserve()
        .map_err(|_| error(StatusCode::TOO_MANY_REQUESTS, "model request queue is full"))?;
    let deadline = Instant::now() + Duration::from_secs(45);
    let operation = async {
        let Query(scope) = Query::<Scope>::try_from_uri(request.uri()).map_err(|_| {
            error(
                StatusCode::BAD_REQUEST,
                "expected mode, robot and control query fields",
            )
        })?;
        let route = scope.route().map_err(bad_request)?;
        let input = super::dm1_body::read(request, state, Some(route)).await?;
        if Instant::now() >= deadline {
            return Err(request_timeout());
        }
        let reply = worker.submit(Operation::Dm1Query(input, deadline), permit, None)?;
        let output = receive_worker(reply).await?;
        if Instant::now() >= deadline {
            return Err(request_timeout());
        }
        match output {
            WorkReply::Dm1Flash(body) => Ok(Json(body)),
            _ => unreachable!("unexpected query reply"),
        }
    };
    timeout_at(deadline.into(), operation)
        .await
        .map_err(|_| request_timeout())?
}

fn bad_request(err: anyhow::Error) -> ApiError {
    error(StatusCode::BAD_REQUEST, &err.to_string())
}

fn request_timeout() -> ApiError {
    error(
        StatusCode::GATEWAY_TIMEOUT,
        "inference request deadline exceeded",
    )
}

pub(super) fn query_response(
    session: &mut factory::Session,
    request: crate::dm1_wire::Request,
) -> anyhow::Result<Value> {
    let start = Instant::now();
    let route = request.route;
    let shape = [
        session.capabilities().chunk_size,
        route.robot.width(route.control),
    ];
    let mut output = session.dm1_flash(request)?;
    validate_actions(&output, shape).map_err(dexinf_core::native_execution)?;
    let timings = &output["timings"];
    let input_tokens = timings["prompt_tokens"]
        .as_u64()
        .context("missing input token count")?;
    let output_tokens = timings["generated_tokens"]
        .as_u64()
        .context("missing output token count")?;
    let actions = output["response"].take();
    let response = json!({
        "actions": actions,
        "metadata": {"latency_ms": start.elapsed().as_secs_f64() * 1000.},
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    });
    Ok(response)
}
fn validate_actions(output: &Value, [rows, columns]: [usize; 2]) -> anyhow::Result<()> {
    ensure!(
        output["response"].as_array().is_some_and(|actions| {
            actions.len() == rows
                && actions.iter().all(|row| {
                    row.as_array().is_some_and(|values| {
                        values.len() == columns
                            && values
                                .iter()
                                .all(|value| value.as_f64().is_some_and(f64::is_finite))
                    })
                })
        }),
        "invalid native action shape or value"
    );
    Ok(())
}

#[cfg(test)]
#[path = "dm1_infer_tests.rs"]
mod tests;
