//! CPU-only PI0.5 artifact and sampling contracts.
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplingMode {
    LegacyEulerT10,
    RawEulerN1,
    RawEulerSteps(u32),
    Snapflow1,
}
impl SamplingMode {
    pub fn diffusion_steps(self) -> usize {
        match self {
            Self::LegacyEulerT10 => 10,
            Self::RawEulerN1 | Self::Snapflow1 => 1,
            Self::RawEulerSteps(steps) => steps as usize,
        }
    }
}

/// All paths and bytes must first pass the shared execution-bundle verifier.
pub struct Assets {
    pub vision: PathBuf,
    pub weights: PathBuf,
    pub weights_sha256: String,
    pub tokenizer: PathBuf,
    pub norm_stats: Vec<u8>,
    pub bundle_sha256: String,
    pub candidate: bool,
    pub trt: Option<TrtAssets>,
    pub thor_scales: Option<[[f32; 2]; 17]>,
    pub text_geometry: Option<TextGeometry>,
    // None preserves the historical bundle ABI and exact T10 create path.
    pub sampling: Option<SamplingMode>,
}

#[derive(Clone, Debug)]
pub struct TextGeometry {
    pub input_text_slots: usize,
    pub physical_text_slots: usize,
    pub max_valid_text_tokens: usize,
    pub prefix_tokens: usize,
    pub oversize_behavior: String,
}

pub struct VisionTrtAssets {
    pub helper: PathBuf,
    pub engine: PathBuf,
    pub prefix_tokens: usize,
}

pub struct PrefixTrtAssets {
    pub helper: PathBuf,
    pub engine_dir: PathBuf,
    pub layer_mask: u32,
    pub prefix_tokens: usize,
}

pub struct TrtAssets {
    pub provider: PathBuf,
    pub vision: Option<VisionTrtAssets>,
    pub prefix: Option<PrefixTrtAssets>,
}
