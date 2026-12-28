use super::{
    contract, flash,
    history::{History, MAX_SESSIONS},
    input::{Input, RGB_BYTES},
    native::Policy,
    prompt::Processor,
    response::{self, Actions},
};
use crate::{
    adapters::LoadedModel,
    bundle::Bundle,
    device::DeviceSelector,
    dm1_wire::{self, Mode, Robot},
    factory::RuntimeSession,
    robotwin_wire::Field,
};
use anyhow::{Context, Result, bail, ensure};
use dexinf_core::{ActionChunk, Capabilities, InferenceRequest, ModelSession, request_validation};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, time::Instant};

pub(super) fn load(bundle: Bundle, device: DeviceSelector, index: usize) -> Result<LoadedModel> {
    let start = Instant::now();
    eprintln!("DM1 replica {index}: validating runtime and processor");
    let (cfg, target, profile) = contract::read(&bundle)?;
    let first = contract::first_gpu(
        std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(),
        device,
        &cfg,
        index,
    )?;
    let caps = Capabilities {
        schema_version: 1,
        model_id: bundle.string("/model_id")?.into(),
        family: "dm1".into(),
        variant: bundle.string("/variant")?.into(),
        cameras: serde_json::from_value(bundle.manifest["contract"]["cameras"].clone())?,
        state_dim: 14,
        chunk_size: 50,
        action_dim: 64,
        batch_size: 1,
        bundle_sha256: bundle.sha256.clone(),
        candidate: bundle.candidate,
        text_geometry: None,
        execution_mode: Some(cfg.infer_preset.clone()),
    };
    let mut metadata = contract::describe(&bundle, device, &cfg, &profile);
    metadata["hardware"] = super::hardware::for_session(&bundle, first, cfg.tp_size)?;
    let processor = Processor::load(&bundle.root)?;
    let actions = Actions::load(&bundle.file("norm_stats.json")?)?;
    let cot = bundle.manifest["contract"]["enable_cot"] == true;
    eprintln!(
        "DM1 replica {index}: loading TP{} at {:.2}s",
        cfg.tp_size,
        start.elapsed().as_secs_f64()
    );
    let is_flash = dm1_wire::is_flash(&caps);
    let mut policy = Policy::load(&bundle, &cfg, first, &target.name, is_flash)?;
    if is_flash {
        let (robots, modes) = if policy.supports_fleet() {
            (
                Robot::ALL
                    .into_iter()
                    .map(Robot::as_str)
                    .collect::<Vec<_>>(),
                vec!["cot", "no_cot"],
            )
        } else {
            (vec!["piperx"], vec![if cot { "cot" } else { "no_cot" }])
        };
        metadata["flash_robots"] = json!(robots);
        metadata["flash_modes"] = json!(modes);
        metadata["flash_variable_vision"] = json!(policy.supports_fleet());
        if let Some(fields) = metadata.as_object_mut() {
            fields.remove("multipart_encodings");
            fields.remove("multipart_diagnostics");
        }
    }
    let current = vec![0u8; RGB_BYTES];
    // Capture on scratch buffers. Warmup never populates a client episode.
    let prompt = processor.encode("Pick up the cup.", &[], cot)?;
    eprintln!(
        "DM1 replica {index}: starting warmup at {:.2}s",
        start.elapsed().as_secs_f64()
    );
    policy
        .predict(&current, &[], &prompt, 42, &[])
        .context("DM1 warmup failed")?;
    eprintln!(
        "DM1 replica {index}: warmup complete at {:.2}s",
        start.elapsed().as_secs_f64()
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .thread_name(move |i| format!("dm1-rgb-{index}-{i}"))
        .build()?;
    Ok(LoadedModel {
        session: Box::new(Session {
            policy,
            processor,
            actions,
            current,
            history: History::default(),
            flash_history: flash::History::default(),
            past: Vec::new(),
            caps,
            count: cfg.num_replicas,
            index,
            cot,
            pool,
        }),
        metadata,
    })
}

struct Session {
    policy: Policy,
    processor: Processor,
    actions: Actions,
    current: Vec<u8>,
    past: Vec<u8>,
    history: History,
    flash_history: flash::History,
    caps: Capabilities,
    count: usize,
    index: usize,
    cot: bool,
    pool: rayon::ThreadPool,
}

fn validate_mode(requested: Option<bool>, cot: bool) -> Result<()> {
    ensure!(
        requested.is_none_or(|mode| mode == cot),
        "enable_cot differs from the DM1 bundle preset"
    );
    Ok(())
}

impl Session {
    fn run(
        &mut self,
        req: InferenceRequest,
        files: Option<&BTreeMap<String, Vec<u8>>>,
        diagnostics: bool,
    ) -> Result<ActionChunk> {
        let start = Instant::now();
        validate_mode(req.enable_cot, self.cot).map_err(request_validation)?;
        let input = Input::new(&req, &self.caps, files).map_err(request_validation)?;
        let explicit = input.explicit_history;
        self.past
            .resize(explicit.unwrap_or_default() * RGB_BYTES, 0);
        input
            .decode(&self.pool, &mut self.current, &mut self.past)
            .map_err(request_validation)?;
        let (now, ages) = self
            .history
            .read(&req, explicit, &mut self.past)
            .map_err(request_validation)?;
        let prompt = self
            .processor
            .encode(&req.instruction, &ages, self.cot)
            .map_err(request_validation)?;
        let before = Instant::now();
        let raw = self
            .policy
            .predict(
                &self.current,
                &self.past,
                &prompt,
                req.seed.unwrap_or_else(rand::random),
                self.history.draft(&req),
            )
            .inspect_err(|_| self.history.clear_draft(req.session_id.as_deref()))?;
        let model_ms = before.elapsed().as_secs_f64() * 1000.;
        let ids = raw.ids();
        let text = self.processor.decode(ids)?;
        let cot = response::cot(self.cot, ids, &text, prompt.ids.len()).inspect_err(|_| {
            self.history.clear_draft(req.session_id.as_deref());
        })?;
        let actions = self.actions.denormalize(&raw.actions)?;
        let normalized =
            diagnostics.then(|| raw.actions.chunks_exact(64).map(<[f32]>::to_vec).collect());
        let noise_sha256 = req.seed.map(|_| {
            let mut digest = Sha256::new();
            for value in &raw.noise {
                digest.update(value.to_le_bytes());
            }
            hex::encode(digest.finalize())
        });
        self.history.commit(&req, now, &self.current, ids.to_vec());
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let timings = BTreeMap::from([
            ("history_slots".into(), ages.len() as f64),
            ("model_ms".into(), model_ms),
            ("total".into(), elapsed),
            ("server_ms".into(), elapsed),
            ("replica_id".into(), self.index as f64),
        ]);
        Ok(ActionChunk {
            schema_version: 1,
            model_id: self.caps.model_id.clone(),
            bundle_sha256: self.caps.bundle_sha256.clone(),
            execution_mode: self.caps.execution_mode.clone(),
            request_id: req.request_id,
            actions,
            shape: [self.caps.chunk_size, self.caps.action_dim],
            timings,
            cot: Some(cot),
            noise_sha256,
            normalized,
        })
    }
}

impl ModelSession for Session {
    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }
    fn infer(&mut self, req: InferenceRequest) -> Result<ActionChunk> {
        self.run(req, None, false)
    }
}

impl RuntimeSession for Session {
    fn session_capacity(&self) -> usize {
        MAX_SESSIONS
    }
    fn replica_count(&self) -> usize {
        self.count
    }
    fn max_http_body_bytes(&self) -> usize {
        96 * 1024 * 1024
    }
    fn infer_multipart(
        &mut self,
        fields: Vec<Field>,
        session_id: Option<String>,
    ) -> Result<ActionChunk> {
        let (req, files, diagnostics) =
            from_parts(fields, session_id).map_err(request_validation)?;
        self.run(req, Some(&files), diagnostics)
    }
    fn reset_session(&mut self, id: Option<&str>) -> Result<()> {
        self.history.reset(id);
        Ok(())
    }
    fn dm1_flash(&mut self, request: dm1_wire::Request) -> Result<Value> {
        let validate = || -> Result<()> {
            ensure!(dm1_wire::is_flash(&self.caps), "DM1-Flash is not enabled");
            let expected = if self.cot { Mode::Cot } else { Mode::NoCot };
            ensure!(
                self.policy.supports_fleet()
                    || (request.route.robot == Robot::Piperx && request.route.mode == expected),
                "this runtime bundle provides PiperX in its configured CoT mode"
            );
            Ok(())
        };
        validate().map_err(request_validation)?;
        self.flash_history.run(
            request,
            &mut self.policy,
            &self.processor,
            &self.actions,
            &self.pool,
            self.index,
        )
    }
    fn set_diagnostic_noise(&mut self, _: &[u8], _: bool) -> Result<String> {
        bail!("use seed for deterministic DM1 inference")
    }
}

fn from_parts(
    fields: Vec<Field>,
    session_id: Option<String>,
) -> Result<(InferenceRequest, BTreeMap<String, Vec<u8>>, bool)> {
    let mut meta = Map::new();
    let mut files = BTreeMap::new();
    for f in fields {
        if f.is_file {
            ensure!(
                files.insert(f.name, f.bytes).is_none(),
                "duplicate image part"
            );
        } else {
            let val = match f.name.as_str() {
                "instruction" | "session_id" | "request_id" | "expected_bundle_sha256" => {
                    Value::String(String::from_utf8(f.bytes)?)
                }
                "schema_version" | "state" | "obs_timestamp_s" | "control_step" | "enable_cot"
                | "seed" | "history_images" | "diagnostics" => {
                    crate::strict_json::from_slice(&f.bytes)?
                }
                _ => bail!("unknown multipart field {}", f.name),
            };
            ensure!(meta.insert(f.name, val).is_none(), "duplicate text part");
        }
    }
    let diagnostics = meta
        .remove("diagnostics")
        .map(|value| value.as_bool().context("diagnostics must be boolean"))
        .transpose()?
        .unwrap_or(false);
    meta.entry("schema_version").or_insert(json!(1));
    meta.insert("images".into(), json!({}));
    let req: InferenceRequest =
        serde_json::from_value(Value::Object(meta)).context("invalid multipart observation")?;
    ensure!(
        req.session_id == session_id,
        "session_id differs from routed episode"
    );
    Ok((req, files, diagnostics))
}

#[cfg(test)]
mod tests {
    #[test]
    fn requests_use_the_captured_mode() {
        for cot in [false, true] {
            assert!(super::validate_mode(None, cot).is_ok());
            assert!(super::validate_mode(Some(cot), cot).is_ok());
            assert!(super::validate_mode(Some(!cot), cot).is_err());
        }
    }
}
