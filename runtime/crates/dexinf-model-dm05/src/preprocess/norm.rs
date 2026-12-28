use std::{collections::BTreeMap, fs, path::Path};

use anyhow::{Context, bail, ensure};
use serde::Deserialize;

const EPSILON: f32 = 1.0e-6;
const T0_RAW_STATE_DIM: usize = 8;
const T0_CONTROL_DIM: usize = 7;
const T0_SHARED_DIM: usize = 22;
const T0_MODEL_DIM: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormBoundsSchema {
    T0MinMax,
    LegacyQuantile01And99,
}

#[derive(Debug, Clone)]
pub struct NormVectorStats {
    pub minimum: Vec<f32>,
    pub maximum: Vec<f32>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub schema: NormBoundsSchema,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NormStatsFile {
    pub norm_stats: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct T0MinMaxWire {
    min: Vec<f32>,
    max: Vec<f32>,
    mean: Vec<f32>,
    std: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyQuantileWire {
    q01: Vec<f32>,
    q99: Vec<f32>,
    mean: Vec<f32>,
    std: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct NormStats {
    pub state: NormVectorStats,
    pub action: NormVectorStats,
}

impl NormStats {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let data = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::from_bytes(&data, &path.display().to_string())
    }

    pub fn from_bytes(data: &[u8], source_name: &str) -> anyhow::Result<Self> {
        let mut parsed: NormStatsFile = serde_json::from_slice(data)
            .with_context(|| format!("invalid norm stats in {source_name}"))?;
        let state = parsed
            .norm_stats
            .remove("state")
            .context("missing state norm stats")?;
        let action = parsed
            .norm_stats
            .remove("action")
            .context("missing action norm stats")?;
        let state = NormVectorStats::from_value(state, "state")?;
        let action = NormVectorStats::from_value(action, "action")?;
        ensure!(
            state.schema == action.schema,
            "state/action normalization schemas differ"
        );
        if state.schema == NormBoundsSchema::T0MinMax {
            ensure!(
                state.minimum.len() == T0_SHARED_DIM,
                "T0 state min/max must have {T0_SHARED_DIM} dimensions, got {}",
                state.minimum.len()
            );
            ensure!(
                action.minimum.len() == T0_SHARED_DIM,
                "T0 action min/max must have {T0_SHARED_DIM} dimensions, got {}",
                action.minimum.len()
            );
        }
        Ok(Self { state, action })
    }

    pub fn schema(&self) -> NormBoundsSchema {
        self.state.schema
    }

    pub fn normalize_state(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        match self.schema() {
            NormBoundsSchema::T0MinMax => {
                ensure!(
                    input.len() == T0_RAW_STATE_DIM,
                    "T0 raw state dimension mismatch: expected {T0_RAW_STATE_DIM}, got {}",
                    input.len()
                );
                let mut shared_state = [0.0_f32; T0_SHARED_DIM];
                shared_state[..T0_CONTROL_DIM].copy_from_slice(&input[..T0_CONTROL_DIM]);
                let normalized = self.state.normalize_no_clip(&shared_state)?;
                let mut model_state = vec![0.0_f32; T0_MODEL_DIM];
                model_state[..T0_SHARED_DIM].copy_from_slice(&normalized);
                Ok(model_state)
            }
            NormBoundsSchema::LegacyQuantile01And99 => self.state.normalize_legacy_clipped(input),
        }
    }

    pub fn denormalize_action(
        &self,
        input: &[f32],
        output_width: usize,
    ) -> anyhow::Result<Vec<f32>> {
        self.action.denormalize_chunks_no_clip(input, output_width)
    }
}

impl NormVectorStats {
    fn from_value(value: serde_json::Value, name: &str) -> anyhow::Result<Self> {
        let object = value
            .as_object()
            .with_context(|| format!("{name} norm stats must be an object"))?;
        let has_min_max = object.contains_key("min") || object.contains_key("max");
        let has_quantiles = object.contains_key("q01") || object.contains_key("q99");
        ensure!(
            !(has_min_max && has_quantiles),
            "{name} norm stats mix min/max and q01/q99 schemas"
        );
        let stats = if has_min_max {
            let wire: T0MinMaxWire = serde_json::from_value(value)
                .with_context(|| format!("invalid T0 min/max {name} norm stats"))?;
            Self {
                minimum: wire.min,
                maximum: wire.max,
                mean: wire.mean,
                std: wire.std,
                schema: NormBoundsSchema::T0MinMax,
            }
        } else if has_quantiles {
            let wire: LegacyQuantileWire = serde_json::from_value(value)
                .with_context(|| format!("invalid legacy q01/q99 {name} norm stats"))?;
            Self {
                minimum: wire.q01,
                maximum: wire.q99,
                mean: wire.mean,
                std: wire.std,
                schema: NormBoundsSchema::LegacyQuantile01And99,
            }
        } else {
            bail!("{name} norm stats contain neither min/max nor q01/q99 bounds");
        };
        stats.validate(name)?;
        Ok(stats)
    }

    fn validate(&self, name: &str) -> anyhow::Result<()> {
        let len = self.minimum.len();
        ensure!(len > 0, "{name} stats must not be empty");
        ensure!(
            self.maximum.len() == len,
            "{name} minimum/maximum dimensions differ"
        );
        ensure!(self.mean.len() == len, "{name} mean dimension differs");
        ensure!(self.std.len() == len, "{name} std dimension differs");
        for index in 0..len {
            let values = [
                self.minimum[index],
                self.maximum[index],
                self.mean[index],
                self.std[index],
            ];
            ensure!(
                values.into_iter().all(f32::is_finite),
                "{name} stats dimension {index} contains a non-finite value"
            );
            ensure!(
                self.maximum[index] >= self.minimum[index],
                "{name} maximum is below minimum at dimension {index}"
            );
            ensure!(
                self.std[index] >= 0.0,
                "{name} std is negative at dimension {index}"
            );
        }
        Ok(())
    }

    fn normalize_no_clip(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        ensure!(
            input.len() == self.minimum.len(),
            "state dimension mismatch: expected {}, got {}",
            self.minimum.len(),
            input.len()
        );
        Ok(input
            .iter()
            .zip(self.minimum.iter().zip(&self.maximum))
            .map(|(&value, (&lo, &hi))| {
                if lo == 0.0 && hi == 0.0 {
                    0.0
                } else {
                    (value - lo) / (hi - lo + EPSILON) * 2.0 - 1.0
                }
            })
            .collect())
    }

    fn normalize_legacy_clipped(&self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        ensure!(
            input.len() == self.minimum.len(),
            "state dimension mismatch: expected {}, got {}",
            self.minimum.len(),
            input.len()
        );
        Ok(input
            .iter()
            .zip(self.minimum.iter().zip(&self.maximum))
            .map(|(&value, (&lo, &hi))| {
                if lo == 0.0 && hi == 0.0 {
                    0.0
                } else {
                    (value.clamp(lo, hi) - lo) / (hi - lo + EPSILON) * 2.0 - 1.0
                }
            })
            .collect())
    }

    fn denormalize_chunks_no_clip(&self, input: &[f32], width: usize) -> anyhow::Result<Vec<f32>> {
        ensure!(width > 0, "action output width must be positive");
        ensure!(
            width <= self.minimum.len(),
            "action output width {width} exceeds normalization width {}",
            self.minimum.len()
        );
        ensure!(
            input.len().is_multiple_of(width),
            "action tensor length {} is not divisible by output width {width}",
            input.len()
        );
        Ok(input
            .chunks_exact(width)
            .flat_map(|chunk| {
                chunk
                    .iter()
                    .zip(self.minimum[..width].iter().zip(&self.maximum[..width]))
                    .map(|(&value, (&lo, &hi))| {
                        if lo == 0.0 && hi == 0.0 {
                            0.0
                        } else {
                            (value + 1.0) / 2.0 * (hi - lo + EPSILON) + lo
                        }
                    })
            })
            .collect())
    }
}
