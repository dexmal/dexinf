use anyhow::{Context, Result, ensure};
use regex::Regex;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs::File, io::BufReader, path::Path, sync::LazyLock};

use crate::factory::IncompleteModelResponse;

const THINK_CLOSE: &str = "</think>";
const THINK_OPEN_ID: u32 = 248068;
const THINK_CLOSE_ID: u32 = 248069;
const MESSAGE_END: &str = "<|im_end|>";
const MESSAGE_END_ID: u32 = 248046;
const CONTEXT_CHARS: usize = 64;
const ACTION_ROWS: usize = 50;
const ACTION_DIM: usize = 64;

static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<(box|point)\b([^<>]*)>").unwrap());
static ATTRIBUTE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"\b(view|xyxy|xy)\s*=\s*(?:"([^"]*)"|'([^']*)')"#).unwrap());
static LABEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\A([^<>]*)</(box|point)\s*>").unwrap());
static DECIMAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\A(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\z").unwrap());
static MARKUP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"</?(?:box|point|think)\b[^<>]*>|<\|im_end\|>").unwrap());

pub(super) fn cot(enabled: bool, ids: &[u32], text: &str, prompt_tokens: usize) -> Result<Value> {
    let (text, thinking, plan) = if enabled {
        let Some(think_end) = ids.iter().position(|&id| id == THINK_CLOSE_ID) else {
            return Err(IncompleteModelResponse.into());
        };
        if ids.iter().position(|&id| id == MESSAGE_END_ID) != ids.len().checked_sub(1)
            || ids.len() - think_end < 4
            || ids.contains(&THINK_OPEN_ID)
        {
            return Err(IncompleteModelResponse.into());
        }

        // Token decoding may return the continuation after the prompt's opening marker.
        let text = if text.trim_start().starts_with("<think>") {
            std::borrow::Cow::Borrowed(text)
        } else {
            std::borrow::Cow::Owned(format!("<think>\n{text}"))
        };
        let trimmed = text.trim();
        let body = trimmed.strip_prefix("<think>").unwrap();
        let Some(body) = body
            .strip_suffix(MESSAGE_END)
            .filter(|body| !body.contains(MESSAGE_END))
        else {
            return Err(IncompleteModelResponse.into());
        };
        let Some((thinking, plan)) = body.split_once(THINK_CLOSE) else {
            return Err(IncompleteModelResponse.into());
        };
        let plan = plan.trim();
        if plan.is_empty()
            || body.contains("<think>")
            || plan.contains(THINK_CLOSE)
            || body.contains("<|im_start|>")
        {
            return Err(IncompleteModelResponse.into());
        }
        let thinking = thinking.trim().to_owned();
        let plan = plan.to_owned();
        (text, thinking, plan)
    } else {
        ensure!(
            ids.is_empty(),
            "unexpected DM1 generation with CoT disabled"
        );
        (std::borrow::Cow::Borrowed(""), String::new(), String::new())
    };

    let (mut boxes, mut points) = (Vec::new(), Vec::new());
    for segment in [&thinking, &plan] {
        for tag in TAG.captures_iter(segment) {
            if let Some((is_box, item)) = grounding(segment, &tag) {
                if is_box {
                    boxes.push(item);
                } else {
                    points.push(item);
                }
            }
        }
    }

    Ok(json!({
        "enabled": enabled,
        "text": text,
        "raw_text": text,
        "token_ids": ids,
        "token_count": ids.len(),
        "cot_tokens": ids.len(),
        "prompt_tokens": prompt_tokens,
        "thinking": thinking,
        "answer": plan,
        "plan": plan,
        "stopped": enabled,
        "structure_valid": enabled,
        "reused_cached_cot": false,
        "boxes": boxes,
        "points": points,
    }))
}

fn grounding(text: &str, tag: &regex::Captures<'_>) -> Option<(bool, Value)> {
    let kind = &tag[1];
    let is_box = kind == "box";
    let coordinate_key = if is_box { "xyxy" } else { "xy" };
    let mut view = "";
    let mut coordinates = "";
    for attr in ATTRIBUTE.captures_iter(tag.get(2)?.as_str()) {
        let value = attr.get(2).or_else(|| attr.get(3))?.as_str();
        match &attr[1] {
            "view" => view = value,
            key if key == coordinate_key => coordinates = value,
            _ => {}
        }
    }
    let (view, camera) = match view {
        "1" => (1, "front"),
        "2" => (2, "left_wrist"),
        "3" => (3, "right_wrist"),
        _ => return None,
    };
    let mut normalized = Vec::with_capacity(coordinate_key.len());
    for coordinate in coordinates.split(',') {
        let coordinate = coordinate.trim();
        if !DECIMAL.is_match(coordinate) || normalized.len() == coordinate_key.len() {
            return None;
        }
        normalized.push(coordinate.parse::<f64>().ok()?);
    }
    if normalized.len() != coordinate_key.len() {
        return None;
    }
    let max = normalized.iter().copied().fold(0.0, f64::max);
    if max > 1000.0 {
        return None;
    }
    if max > 1.0 {
        for coordinate in &mut normalized {
            *coordinate /= 1000.0;
        }
    }
    if is_box && (normalized[0] >= normalized[2] || normalized[1] >= normalized[3]) {
        return None;
    }
    let pixels: Vec<_> = normalized
        .iter()
        .zip([640, 480, 640, 480])
        .map(|(coordinate, size)| {
            ((coordinate * f64::from(size)).round_ties_even() as u32).min(size - 1)
        })
        .collect();

    let matched = tag.get(0)?;
    let close = LABEL
        .captures(&text[matched.end()..])
        .filter(|capture| &capture[2] == kind);
    let end = close
        .as_ref()
        .and_then(|capture| capture.get(0))
        .map_or(matched.end(), |full| matched.end() + full.end());
    let before = &text[..matched.start()];
    let before = before
        .char_indices()
        .rev()
        .nth(CONTEXT_CHARS - 1)
        .map_or(before, |(index, _)| &before[index..]);
    let after = &text[end..];
    let after = after
        .char_indices()
        .nth(CONTEXT_CHARS)
        .map_or(after, |(index, _)| &after[..index]);
    let mut label = close
        .as_ref()
        .and_then(|capture| capture.get(1))
        .map_or("", |capture| capture.as_str().trim());
    if label.is_empty() {
        const PUNCTUATION: [char; 9] = ['\n', ',', ';', '.', '!', '?', '，', '。', '；'];
        const LABEL_SPACE: [char; 3] = [' ', ':', '：'];
        label = before
            .rsplit(|c| c == '>' || PUNCTUATION.contains(&c))
            .next()
            .unwrap()
            .trim_matches(LABEL_SPACE);
        if label.is_empty() {
            label = after
                .split(|c| c == '<' || PUNCTUATION.contains(&c))
                .next()
                .unwrap()
                .trim_matches(LABEL_SPACE);
        }
    }

    // Strip the portion of a neighboring tag bisected by either context boundary.
    let before = before
        .split_once('>')
        .filter(|(prefix, _)| !prefix.contains('<'))
        .map_or(before, |(_, rest)| rest);
    let after = after
        .rsplit_once('<')
        .filter(|(_, suffix)| !suffix.contains('>'))
        .map_or(after, |(rest, _)| rest);
    let context = format!("{before}{}{after}", &text[matched.start()..end]);
    let context = MARKUP.replace_all(&context, "");
    let mut item = json!({
        "view": view,
        "camera": camera,
        "label": label,
        "context": context.trim(),
    });
    if is_box {
        item["xyxy_norm"] = json!(normalized);
        item["xyxy_px"] = json!(pixels);
    } else {
        item["xy_norm"] = json!(normalized);
        item["xy_px"] = json!(pixels);
    }
    Some((is_box, item))
}

#[derive(Deserialize)]
struct NormFile {
    norm_stats: NormStats,
}

#[derive(Deserialize)]
struct NormStats {
    action: Actions,
}

#[derive(Deserialize)]
pub(super) struct Actions {
    min: Vec<f32>,
    max: Vec<f32>,
}

impl Actions {
    pub(super) fn load(norm_file: &Path) -> Result<Self> {
        let read = || -> Result<Self> {
            let file: NormFile = serde_json::from_reader(BufReader::new(File::open(norm_file)?))?;
            let actions = file.norm_stats.action;
            ensure!(
                actions.min.len() == ACTION_DIM && actions.max.len() == ACTION_DIM,
                "expected 64 action bounds"
            );
            ensure!(
                actions
                    .min
                    .iter()
                    .zip(&actions.max)
                    .all(|(min, max)| min.is_finite() && max.is_finite() && min <= max),
                "invalid action bounds"
            );
            Ok(actions)
        };
        read().with_context(|| format!("load DM1 normalization from {}", norm_file.display()))
    }

    pub(super) fn denormalize(&self, raw: &[f32]) -> Result<Vec<Vec<f32>>> {
        self.denormalize_masked(raw, true)
    }

    pub(super) fn denormalize_masked(&self, raw: &[f32], dual_arm: bool) -> Result<Vec<Vec<f32>>> {
        ensure!(
            raw.len() == ACTION_ROWS * ACTION_DIM && raw.iter().all(|value| value.is_finite()),
            "expected finite [50,64] float32 DM1 actions"
        );
        let mut actions = Vec::with_capacity(ACTION_ROWS);
        for row in raw.chunks_exact(ACTION_DIM) {
            let mut physical = vec![0.0; ACTION_DIM];
            // Each active arm contributes a TCP pose and its gripper.
            let secondary = (21..28).take(if dual_arm { 7 } else { 0 });
            for dim in (7..14).chain(secondary) {
                let (min, max) = (self.min[dim], self.max[dim]);
                physical[dim] = if matches!(dim, 13 | 27) {
                    row[dim].clamp(min, max)
                } else {
                    (row[dim] + 1.0) * 0.5 * (max - min) + min
                };
            }
            physical[63] = row[63];
            ensure!(
                physical.iter().all(|value| value.is_finite()),
                "invalid denormalized DM1 actions"
            );
            actions.push(physical);
        }
        Ok(actions)
    }
}

#[cfg(test)]
mod tests;
