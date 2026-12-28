//! Normalize JSON and multipart into the existing DM1 observation parser.
use super::{ApiError, ServiceState, dm1_flash, error};
use crate::{
    dm1_wire::{self, Control, Field, Mode, Robot, Route},
    strict_json,
};
use anyhow::{Context, Result, ensure};
use axum::{
    body::Bytes,
    extract::{FromRequest, Request},
    http::{StatusCode, header::CONTENT_TYPE},
};
use serde_json::Value;

#[derive(Clone, Copy)]
pub(super) struct Defaults {
    mode: Mode,
    robot: Robot,
    output: Control,
    state_space: Option<Control>,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            mode: Mode::NoCot,
            robot: Robot::Piperx,
            output: Control::Tcp,
            state_space: None,
        }
    }
}

impl Defaults {
    pub(super) fn from_env() -> Result<Self> {
        fn read<T>(key: &str, parse: fn(&str) -> Result<T>) -> Result<Option<T>> {
            std::env::var_os(key)
                .map(|v| parse(v.to_str().context("expected UTF-8")?))
                .transpose()
                .with_context(|| format!("invalid {key}"))
        }
        let defaults = Self::default();
        Ok(Self {
            mode: read("DEXINF_DM1_DEFAULT_MODE", Mode::parse)?.unwrap_or(defaults.mode),
            robot: read("DEXINF_DM1_DEFAULT_ROBOT_TYPE", robot)?.unwrap_or(defaults.robot),
            output: read("DEXINF_DM1_DEFAULT_OUTPUT", Control::parse)?.unwrap_or(defaults.output),
            state_space: read("DEXINF_DM1_DEFAULT_STATE_SPACE", Control::parse)?,
        })
    }
}

fn robot(name: &str) -> Result<Robot> {
    Robot::parse(&Robot::legacy_name(name))
}

fn text_field(name: &str, value: &str) -> Field {
    Field {
        name: name.into(),
        filename: None,
        bytes: value.as_bytes().to_vec(),
    }
}

fn image(name: &str, value: &Value) -> Result<Field> {
    let data = value.as_str().context("expected base64 image string")?;
    let encoded = if data.starts_with("data:") {
        let (mime, data) = data.split_once(',').context("invalid image data URL")?;
        ensure!(
            mime.starts_with("data:image/") && mime.ends_with(";base64"),
            "expected base64 image data URL"
        );
        data
    } else {
        data
    };
    ensure!(
        encoded.len() <= dm1_wire::MAX_IMAGE_BYTES.div_ceil(3) * 4,
        "image exceeds 8 MiB"
    );
    Ok(Field {
        name: name.into(),
        filename: Some("frame".into()),
        bytes: base64::decode(encoded).context("invalid base64 image")?,
    })
}

fn json_fields(bytes: &[u8]) -> Result<Vec<Field>> {
    let Value::Object(mut body) = strict_json::from_slice(bytes)? else {
        anyhow::bail!("expected JSON object");
    };
    if let Some(obs) = body.remove("observation") {
        let Value::Object(obs) = obs else {
            anyhow::bail!("expected observation object")
        };
        for (key, value) in obs {
            ensure!(
                body.insert(key, value).is_none(),
                "duplicate observation field"
            );
        }
    }
    if let Some(sampling) = body.remove("sampling").filter(|v| !v.is_null()) {
        let options = sampling.as_object().context("expected sampling object")?;
        for (key, value) in options.iter().filter(|(_, v)| !v.is_null()) {
            let field = match key.as_str() {
                "num_steps" => "diffusion_steps",
                "seed" => "seed",
                _ => anyhow::bail!("unsupported sampling option"),
            };
            ensure!(
                body.insert(field.to_owned(), value.clone()).is_none(),
                "duplicate sampling field"
            );
        }
    }
    let mut fields = Vec::new();
    for (name, value) in body {
        match name.as_str() {
            "images" | "history_images" => {
                let part = if name == "images" {
                    "image"
                } else {
                    "history_image"
                };
                match value {
                    Value::Array(items) => {
                        ensure!(
                            items.len() <= dm1_wire::INLINE_MAX_FIELDS,
                            "too many images"
                        );
                        for item in items {
                            fields.push(image(part, &item)?);
                        }
                    }
                    Value::Object(slots) if name == "images" => {
                        ensure!(slots.len() <= 4, "too many camera slots");
                        for slot in 1..=slots.len() {
                            fields.push(image(
                                part,
                                slots
                                    .get(&slot.to_string())
                                    .context("images must use consecutive slots starting at 1")?,
                            )?);
                        }
                    }
                    Value::Null if name == "history_images" => (),
                    _ => anyhow::bail!("expected image array or numbered camera slots"),
                }
            }
            _ => {
                let key = match name.as_str() {
                    "prompt" => "text",
                    "state" => "states",
                    _ => &name,
                };
                if value.is_null() && matches!(key, "robot_type" | "control_mode" | "speed") {
                    continue;
                }
                if matches!(
                    key,
                    "text"
                        | "mode"
                        | "robot_type"
                        | "output"
                        | "state_space"
                        | "control_mode"
                        | "session_id"
                ) {
                    ensure!(value.is_string(), "{key} must be a string");
                }
                let text = match value {
                    Value::String(s) => s,
                    v => v.to_string(),
                };
                fields.push(text_field(key, &text));
            }
        }
        ensure!(
            fields.len() <= dm1_wire::INLINE_MAX_FIELDS,
            "too many fields"
        );
    }
    Ok(fields)
}

fn select<T: Copy + Eq>(
    fields: &[Field],
    names: &[&str],
    parse: fn(&str) -> Result<T>,
    query: Option<T>,
    default: T,
) -> Result<T> {
    let mut selected = query;
    for f in fields.iter().filter(|f| names.contains(&f.name.as_str())) {
        ensure!(f.filename.is_none(), "expected a text routing field");
        let value = parse(std::str::from_utf8(&f.bytes)?)?;
        ensure!(
            selected.is_none_or(|prior| prior == value),
            "conflicting {}",
            names[0]
        );
        selected = Some(value);
    }
    Ok(selected.unwrap_or(default))
}

fn resolve(fields: &mut Vec<Field>, defaults: Defaults, query: Option<Route>) -> Result<Route> {
    for field in fields.iter_mut().filter(|f| f.filename.is_some()) {
        match field.name.as_str() {
            "images" => field.name = "image".into(),
            "history_images" => field.name = "history_image".into(),
            _ => (),
        }
    }
    let mode = select(
        fields,
        &["mode"],
        Mode::parse,
        query.map(|r| r.mode),
        defaults.mode,
    )?;
    let product = select(
        fields,
        &["robot_type"],
        robot,
        query.map(|r| r.robot),
        defaults.robot,
    )?;
    let keys: &[&str] = if query.is_some() {
        &["output"]
    } else {
        &["output", "control_mode"]
    };
    let output = select(
        fields,
        keys,
        Control::parse,
        query.map(|r| r.control),
        defaults.output,
    )?;
    if query.is_none() && !fields.iter().any(|f| f.name == "state_space") {
        let space = defaults.state_space.unwrap_or(if output == Control::Eef {
            Control::Eef
        } else {
            Control::Joint
        });
        fields.push(text_field("state_space", space.as_str()));
    }
    Route::parse(
        mode.as_str(),
        product.as_str(),
        Some(output.as_str()),
        "process_frame",
    )
}

pub(super) async fn read(
    request: Request,
    state: &ServiceState,
    query: Option<Route>,
) -> Result<dm1_wire::Request, ApiError> {
    let bad = |err: anyhow::Error| error(StatusCode::BAD_REQUEST, &err.to_string());
    let json = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json")
        });
    let mut fields = if json {
        let mut request = request;
        axum::extract::DefaultBodyLimit::max(state.max_body_bytes).apply(&mut request);
        let bytes = Bytes::from_request(request, state)
            .await
            .map_err(|e| error(e.status(), "invalid JSON body"))?;
        json_fields(&bytes).map_err(bad)?
    } else {
        dm1_flash::read_form(request, state, true).await?
    };
    let route = resolve(&mut fields, state.dm1_defaults, query).map_err(bad)?;
    dm1_flash::require_profile(state, route.mode, route.robot)?;
    if query.is_none() && fields.iter().any(|f| f.name == "session_id") {
        if fields
            .iter()
            .any(|f| matches!(f.name.as_str(), "history_image" | "history_steps"))
        {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "session_id cannot be combined with inline history",
            ));
        }
        route.read(fields).map_err(bad)
    } else {
        route.read_inline(fields).map_err(bad)
    }
}
