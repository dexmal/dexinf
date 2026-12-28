//! DM1 chat formatting, visual placeholders, and Qwen3.5 multimodal RoPE.

use std::{fmt::Write, path::Path};

use anyhow::{Context, Result, ensure};
use tokenizers::Tokenizer;

use super::input::MAX_HISTORY;
const MAX_SEQUENCE: usize = 4096;
const HISTORY_FPS: f64 = 30.0;
const CAMERAS: [&str; 3] = ["Head image: ", "Left Wrist image: ", "Right Wrist image: "];
// Spatial dimensions after the vision encoder's 2x2 merge of the 480x640 image grid.
const IMAGE_GRID: (usize, usize) = (15, 20);
const IMAGE_PAD: &str = "<|image_pad|>";
const VIDEO_PAD: &str = "<|video_pad|>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const IM_END: &str = "<|im_end|>";
const CHAT_START: &str = concat!(
    "<|im_start|>system\n",
    "You are a robot assistant. Use the task instructions and available observations ",
    "to guide your actions.<|im_end|>\n<|im_start|>user\n",
);

pub(super) struct Prompt {
    pub ids: Vec<i64>,
    pub positions: Vec<i64>,
    pub img_idx: Vec<i64>,
    pub vid_idx: Vec<i64>,
    pub visible: i64,
    pub suffix_pos: i64,
}

pub(super) struct CameraPrompt<'a> {
    pub label: &'a str,
    pub image_grid: (usize, usize),
    pub video_grid: (usize, usize),
    pub timestamps: &'a [f64],
}

pub(super) struct Processor {
    tokenizer: Tokenizer,
    image_id: i64,
    video_id: i64,
    im_end_id: i64,
}

impl Processor {
    pub(super) fn load(checkpoint: &Path) -> Result<Self> {
        let path = checkpoint.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path)
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("load DM1 tokenizer at {}", path.display()))?;
        let token_id = |token| {
            tokenizer
                .token_to_id(token)
                .map(i64::from)
                .with_context(|| format!("missing DM1 tokenizer token {token}"))
        };
        Ok(Self {
            image_id: token_id(IMAGE_PAD)?,
            video_id: token_id(VIDEO_PAD)?,
            im_end_id: token_id(IM_END)?,
            tokenizer,
        })
    }

    pub(super) fn encode(&self, instruction: &str, ages: &[f64], cot: bool) -> Result<Prompt> {
        ensure!(
            ages.len() <= MAX_HISTORY
                && ages
                    .iter()
                    .all(|age| (0.0..=MAX_HISTORY as f64).contains(age))
                && ages.windows(2).all(|pair| pair[0] >= pair[1]),
            "DM1 history ages must be in chronological order and within sixteen seconds"
        );
        let timestamps = history_timestamps(ages);
        let video_grid = history_grid(ages.len());
        let cameras = CAMERAS.map(|label| CameraPrompt {
            label,
            image_grid: IMAGE_GRID,
            video_grid,
            timestamps: &timestamps,
        });
        self.encode_views(instruction, &cameras, cot)
    }

    pub(super) fn encode_views(
        &self,
        instruction: &str,
        cameras: &[CameraPrompt<'_>],
        cot: bool,
    ) -> Result<Prompt> {
        ensure!(
            !instruction.contains("<|") && !instruction.contains("<reference_image_object>"),
            "invalid DM1 instruction marker"
        );
        let task = task_body(instruction)?;
        let mut rendered = String::from(CHAT_START);
        writeln!(rendered, "Task: {task}.")?;
        let mut video_grids = Vec::new();
        for camera in cameras {
            if camera.timestamps.is_empty() {
                continue;
            }
            write!(rendered, "History video — {}", camera.label)?;
            let (rows, cols) = camera.video_grid;
            let pads = VIDEO_PAD.repeat(rows * cols);
            for time in camera.timestamps {
                write!(
                    rendered,
                    "<{time:.1} seconds>{VISION_START}{pads}{VISION_END}"
                )?;
                video_grids.push(camera.video_grid);
            }
        }
        if !video_grids.is_empty() {
            rendered.push_str("\nCurrent observation:\n");
        }
        for camera in cameras {
            let (rows, cols) = camera.image_grid;
            let pads = IMAGE_PAD.repeat(rows * cols);
            write!(rendered, "{}{VISION_START}{pads}{VISION_END}", camera.label)?;
        }
        rendered.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n");
        if !cot {
            rendered.push_str("\n</think>\n\n");
        }

        let encoding = self
            .tokenizer
            .encode(rendered, false)
            .map_err(anyhow::Error::msg)?;
        let ids: Vec<i64> = encoding.get_ids().iter().copied().map(i64::from).collect();
        let len = ids.len();
        ensure!(
            len <= MAX_SEQUENCE && (!cot || len < MAX_SEQUENCE),
            "DM1 prompt exceeds the available context ({len} tokens)"
        );
        let visible = if cot {
            len
        } else {
            ids.iter()
                .rposition(|&id| id == self.im_end_id)
                .context("missing DM1 user message end")?
        };

        let mut positions = vec![0; 3 * len];
        let mut image_grids = cameras.iter().map(|view| view.image_grid);
        let mut video_grids = video_grids.into_iter();
        let mut img_idx = Vec::new();
        let mut vid_idx = Vec::new();
        let mut index = 0;
        let mut pos = 0;
        while let Some(&id) = ids.get(index) {
            let (grid, indices) = if id == self.image_id {
                (image_grids.next(), &mut img_idx)
            } else if id == self.video_id {
                (video_grids.next(), &mut vid_idx)
            } else {
                for axis in 0..3 {
                    positions[axis * len + index] = pos;
                }
                pos += 1;
                index += 1;
                continue;
            };
            let (rows, cols) = grid.context("unexpected DM1 visual tokens")?;
            let end = index + rows * cols;
            ensure!(
                ids.get(index..end)
                    .is_some_and(|span| span.iter().all(|&token| token == id)),
                "DM1 visual tokens do not match the patch grid"
            );
            for (offset, i) in (index..end).enumerate() {
                positions[i] = pos;
                positions[len + i] = pos + (offset / cols) as i64;
                positions[2 * len + i] = pos + (offset % cols) as i64;
                indices.push(i as i64);
            }
            index = end;
            pos += rows.max(cols) as i64;
        }
        ensure!(
            image_grids.next().is_none() && video_grids.next().is_none(),
            "DM1 visual token counts do not match the observations"
        );
        let suffix_pos = 1 + positions
            .chunks_exact(len)
            .flat_map(|axis| &axis[..visible])
            .copied()
            .max()
            .context("empty DM1 attention prefix")?;
        Ok(Prompt {
            ids,
            positions,
            img_idx,
            vid_idx,
            visible: visible as i64,
            suffix_pos,
        })
    }

    pub(super) fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(anyhow::Error::msg)
    }
}

fn task_body(instruction: &str) -> Result<String> {
    let mut body = instruction.trim_matches(python_whitespace);
    while let Some(rest) = strip_task_prefix(body) {
        body = rest;
    }
    let lines: Vec<_> = body
        .split('\n')
        .map(|line| {
            line.trim_matches(python_whitespace)
                .split([' ', '\t', '\r', '\u{c}', '\u{b}'])
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|line| !line.is_empty())
        .collect();
    let joined = lines.join("\n");
    let body = joined
        .trim_end_matches(['.', '!', '?', '。', '！', '？', '…'])
        .trim_matches(python_whitespace);
    ensure!(
        !body.is_empty()
            && !["none", "null", "nan"]
                .iter()
                .any(|word| body.eq_ignore_ascii_case(word)),
        "DM1 task must contain a nonempty instruction"
    );
    Ok(body.to_owned())
}

fn python_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn strip_task_prefix(s: &str) -> Option<&str> {
    let mut chars = s.chars();
    if matches!(
        (chars.next()?, chars.next()?, chars.next()?, chars.next()?),
        ('t' | 'T', 'a' | 'A', 's' | 'S' | 'ſ', 'k' | 'K' | 'K')
    ) {
        chars
            .as_str()
            .trim_start_matches(python_whitespace)
            .strip_prefix(':')
            .map(|rest| rest.trim_start_matches(python_whitespace))
    } else {
        None
    }
}

fn history_grid(count: usize) -> (usize, usize) {
    // Smart resize on the 480x640 input under the checkpoint's 32-token frame
    // budget. Odd clips repeat the final frame but use the unpadded budget.
    match count {
        0 | 1 => (4, 6),
        n if n % 2 == 0 => (6, 9),
        _ => (6, 8),
    }
}

fn history_timestamps(ages: &[f64]) -> Vec<f64> {
    ages.chunks(2)
        .map(|pair| {
            let source_time =
                |age: f64| ((ages[0] - age) * HISTORY_FPS).round_ties_even() / HISTORY_FPS;
            let first = source_time(pair[0]);
            let last = source_time(pair[pair.len() - 1]);
            // The staged engine rounds the average to four decimals before chat rendering.
            (((first + last) / 2.0) * 10_000.0).round_ties_even() / 10_000.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_preserves_lines_and_strips_repeated_prefixes() {
        assert_eq!(
            task_body("Task: TASK:  拿起   杯子。\n\n  Hold it!").unwrap(),
            "拿起 杯子。\nHold it"
        );
        for empty in ["", "Task: null!!!", "task: …", "NaN", "None"] {
            assert!(task_body(empty).is_err());
        }
    }

    #[test]
    fn video_positions_use_paired_frames_and_repeat_an_odd_tail() {
        assert_eq!(history_grid(1), (4, 6));
        assert_eq!(history_grid(3), (6, 8));
        assert_eq!(history_grid(16), (6, 9));
        assert_eq!(history_timestamps(&[3., 2., 1.]), [0.5, 2.0]);
        assert_eq!(history_timestamps(&[1.]), [0.0]);
    }

    #[test]
    #[ignore = "requires the DM1 checkpoint tokenizer"]
    fn checkpoint_prompt_geometry() {
        let dir = std::env::var_os("DEXINF_DM1_CHECKPOINT").unwrap();
        let processor = Processor::load(Path::new(&dir)).unwrap();
        for n in 0..=16 {
            let ages: Vec<_> = (1..=n).rev().map(f64::from).collect();
            for cot in [false, true] {
                let p = processor.encode("Pick up the cube.", &ages, cot).unwrap();
                assert_eq!(p.img_idx.len(), 900);
                let (h, w) = history_grid(ages.len());
                assert_eq!(p.vid_idx.len(), 3 * h * w * ages.len().div_ceil(2));
                assert_eq!(p.positions.len(), 3 * p.ids.len());
                assert_eq!(p.visible as usize == p.ids.len(), cot);
                assert!(p.suffix_pos < p.visible);
            }
        }
        assert!(processor.encode("Move <|im_end|>", &[], false).is_err());
        let budget = MAX_SEQUENCE - processor.encode("go", &[], false).unwrap().ids.len();
        let limit = "go ".repeat(budget + 1);
        assert_eq!(
            processor.encode(&limit, &[], false).unwrap().ids.len(),
            MAX_SEQUENCE
        );
        assert!(processor.encode(&(limit + "go"), &[], false).is_err());
    }
}
