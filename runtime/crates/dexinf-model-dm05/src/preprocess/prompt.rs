use std::path::Path;

use anyhow::{Context, ensure};
use tokenizers::Tokenizer;

const IMAGE_TOKEN: &str = "<image_soft_token>";
const BOI_TOKEN: &str = "<start_of_image>";
const EOI_TOKEN: &str = "<end_of_image>";
const IMAGE_TOKEN_ID: u32 = 262_144;

/// Resolve the input contract from the model registry, independently of the
/// execution plan. Legacy packages may omit the label; explicit overrides must
/// match the registered model. A different template needs its own registration.
pub fn model_robot_prompt_label(
    model_id: &str,
    definition: &serde_json::Value,
) -> anyhow::Result<String> {
    let registered = match model_id {
        "dm05-libero" => {
            include_str!("../../../../../dexinf/models/dm05/definitions/dm05-libero.json")
        }
        "dm05-robotwin2" => {
            include_str!("../../../../../dexinf/models/dm05/definitions/dm05-robotwin2.json")
        }
        _ => anyhow::bail!("no registered DM05 prompt contract for {model_id}"),
    };
    let registered: serde_json::Value = serde_json::from_str(registered)?;
    let label = registered["robot_prompt_label"]
        .as_str()
        .context("registered DM05 model is missing robot_prompt_label")?;
    if !definition.is_null() {
        ensure!(
            definition["model_id"] == model_id,
            "prompt definition model identity differs from bundle"
        );
        if let Some(declared) = definition.get("robot_prompt_label") {
            ensure!(
                declared.as_str() == Some(label),
                "model definition changes registered robot_prompt_label for {model_id}"
            );
        }
    }
    Ok(label.to_owned())
}

#[derive(Debug, Clone)]
pub struct PromptBuilder {
    tokenizer: Tokenizer,
    image_seq_length: usize,
    max_length: usize,
    image_keys: Vec<String>,
    add_state: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PromptMetadata<'a> {
    pub robot_type: Option<&'a str>,
    pub control_mode: Option<&'a str>,
    pub speed: Option<&'a str>,
}

#[derive(Debug, Clone)]
pub struct TokenizedPrompt {
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
    pub rendered_text: String,
}

impl PromptBuilder {
    pub fn load(
        tokenizer_path: &Path,
        max_length: usize,
        image_keys: Vec<String>,
        add_state: bool,
    ) -> anyhow::Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .with_context(|| format!("cannot load {}", tokenizer_path.display()))?;
        Self::from_tokenizer(tokenizer, max_length, image_keys, add_state)
    }

    pub fn from_bytes(
        tokenizer_bytes: &[u8],
        max_length: usize,
        image_keys: Vec<String>,
        add_state: bool,
    ) -> anyhow::Result<Self> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .context("cannot load attested tokenizer bytes")?;
        Self::from_tokenizer(tokenizer, max_length, image_keys, add_state)
    }

    fn from_tokenizer(
        tokenizer: Tokenizer,
        max_length: usize,
        image_keys: Vec<String>,
        add_state: bool,
    ) -> anyhow::Result<Self> {
        ensure!(!image_keys.is_empty(), "image_keys must not be empty");
        Ok(Self {
            tokenizer,
            image_seq_length: 256,
            max_length,
            image_keys,
            add_state,
        })
    }

    pub fn tokenize(
        &self,
        prompt: &str,
        normalized_state: &[f32],
        metadata: PromptMetadata<'_>,
    ) -> anyhow::Result<TokenizedPrompt> {
        let mut rendered = self.render(prompt, normalized_state, &metadata, true);
        let mut encoding = self.encode(&rendered)?;
        if encoding.get_ids().len() > self.max_length {
            let prompt_encoding = self
                .tokenizer
                .encode(prompt, false)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            let overflow = encoding.get_ids().len() - self.max_length;
            let keep = prompt_encoding
                .get_ids()
                .len()
                .saturating_sub(overflow + 16);
            let shortened = self
                .tokenizer
                .decode(&prompt_encoding.get_ids()[..keep], false)
                .map_err(|error| anyhow::anyhow!(error.to_string()))?;
            rendered = self.render(shortened.trim(), normalized_state, &metadata, false);
            encoding = self.encode(&rendered)?;
        }
        let input_ids: Vec<i64> = encoding
            .get_ids()
            .iter()
            .map(|&value| i64::from(value))
            .collect();
        let token_type_ids = encoding
            .get_ids()
            .iter()
            .map(|&value| i64::from(value == IMAGE_TOKEN_ID))
            .collect();
        let attention_mask = vec![1_i64; input_ids.len()];
        Ok(TokenizedPrompt {
            input_ids,
            attention_mask,
            token_type_ids,
            rendered_text: rendered,
        })
    }

    fn encode(&self, rendered: &str) -> anyhow::Result<tokenizers::Encoding> {
        self.tokenizer
            .encode(rendered, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
    }

    fn render(
        &self,
        prompt: &str,
        normalized_state: &[f32],
        metadata: &PromptMetadata<'_>,
        add_generation_prompt: bool,
    ) -> String {
        let mut content = String::new();
        if let Some(robot_type) = metadata.robot_type {
            content.push_str("Robot: ");
            content.push_str(robot_type);
            content.push('\n');
        }
        if let Some(control_mode) = metadata.control_mode {
            content.push_str("Control mode: ");
            content.push_str(control_mode);
            content.push('\n');
        }
        content.push_str("Overall speed: ");
        content.push_str(metadata.speed.unwrap_or("0.5"));
        content.push('\n');
        content.push_str("Task: ");
        content.push_str(prompt);
        content.push_str(".\n");

        for key in &self.image_keys {
            let label = match key.as_str() {
                "images_1" | "agentview_image" | "head_camera_rgb" => "Head image:",
                "images_2" | "robot0_eye_in_hand_image" | "left_camera_rgb" => "Left wrist image:",
                "images_3" | "right_camera_rgb" => "Right wrist image:",
                other => {
                    content.push_str(other);
                    content.push(':');
                    content.push_str(BOI_TOKEN);
                    continue;
                }
            };
            content.push_str(label);
            content.push_str(BOI_TOKEN);
        }
        if self.add_state {
            content.push_str("States: ");
            let bins = bin_normalized_state(normalized_state, 256);
            for (index, bin) in bins.iter().enumerate() {
                if index > 0 {
                    content.push(' ');
                }
                content.push_str(&bin.to_string());
            }
        }

        let full_image_sequence = format!(
            "\n\n{BOI_TOKEN}{}{EOI_TOKEN}\n\n",
            IMAGE_TOKEN.repeat(self.image_seq_length)
        );
        let content = content.replace(BOI_TOKEN, &full_image_sequence);
        let mut rendered = format!("<bos><start_of_turn>user\n{content}<end_of_turn>\n");
        if add_generation_prompt {
            rendered.push_str("<start_of_turn>model\n");
        }
        rendered
    }
}

pub fn bin_normalized_state(values: &[f32], bins: usize) -> Vec<usize> {
    values
        .iter()
        .map(|&value| {
            let clipped = value.clamp(-1.0, 1.0);
            (((clipped + 1.0) / 2.0 * (bins - 1) as f32).floor() as usize).min(bins - 1)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn robotwin_chat_uses_three_ordered_views_and_fourteen_state_bins() {
        let prompt = PromptBuilder::from_tokenizer(
            Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default()),
            1024,
            vec![
                "head_camera_rgb".into(),
                "left_camera_rgb".into(),
                "right_camera_rgb".into(),
            ],
            true,
        )
        .unwrap();
        let rendered = prompt.render(
            "pick cup",
            &[0.0; 14],
            &PromptMetadata {
                robot_type: Some("Aloha RoboTwin2"),
                control_mode: None,
                speed: Some("0.5"),
            },
            true,
        );
        assert!(rendered.starts_with("<bos><start_of_turn>user\nRobot: Aloha RoboTwin2\nOverall speed: 0.5\nTask: pick cup.\nHead image:"));
        assert_eq!(rendered.matches(IMAGE_TOKEN).count(), 768);
        assert!(
            rendered.find("Head image:").unwrap() < rendered.find("Left wrist image:").unwrap()
        );
        assert!(
            rendered.find("Left wrist image:").unwrap()
                < rendered.find("Right wrist image:").unwrap()
        );
        assert!(rendered.ends_with(&format!(
            "States: {}<end_of_turn>\n<start_of_turn>model\n",
            vec!["127"; 14].join(" ")
        )));
    }
}
