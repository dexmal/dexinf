//! One model adapter and execution location per owning session.
use crate::{adapters, bundle::Bundle, device::DeviceSelector, transport::MultipartAdapter};
use dexinf_core::{ActionChunk, Capabilities, InferenceRequest, ModelSession};

/// Runtime extensions consumed by the CLI and registered transports. The native
/// model remains thread-owned; this trait intentionally has no Send/Sync bound.
pub trait RuntimeSession: ModelSession {
    /// Number of independently loaded, thread-owned model instances for HTTP.
    fn replica_count(&self) -> usize {
        1
    }
    /// Number of named histories retained in least-recently-used order per replica.
    fn session_capacity(&self) -> usize {
        0
    }
    fn max_http_body_bytes(&self) -> usize {
        20 * 1024 * 1024
    }
    fn reset_session(&mut self, _: Option<&str>) -> anyhow::Result<()> {
        Err(dexinf_core::RequestValidationError(
            "Session reset is not supported by this adapter".into(),
        )
        .into())
    }
    fn infer_multipart(
        &mut self,
        _: Vec<crate::robotwin_wire::Field>,
        _: Option<String>,
    ) -> anyhow::Result<ActionChunk> {
        Err(dexinf_core::RequestValidationError(
            "Raw multipart input is not supported by this adapter".into(),
        )
        .into())
    }
    fn infer_preprocessed(
        &mut self,
        _: crate::robotwin_wire::PreparedRequest,
    ) -> anyhow::Result<ActionChunk> {
        Err(dexinf_core::RequestValidationError(
            "Prepared multipart input is not supported by this adapter".into(),
        )
        .into())
    }
    fn dm1_flash(&mut self, _: crate::dm1_wire::Request) -> anyhow::Result<serde_json::Value> {
        Err(dexinf_core::RequestValidationError("DM1-Flash is not enabled".into()).into())
    }
    fn set_diagnostic_noise(&mut self, bytes: &[u8], fp32: bool) -> anyhow::Result<String>;
}

/// A completed DM1 call returned an incomplete CoT response.
#[derive(Debug)]
pub(crate) struct IncompleteModelResponse;
impl std::fmt::Display for IncompleteModelResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("incomplete model response")
    }
}
impl std::error::Error for IncompleteModelResponse {}

pub fn dm1_flash_metadata(robot: crate::dm1_wire::Robot) -> Option<serde_json::Value> {
    #[cfg(feature = "dm1")]
    {
        Some(adapters::dm1::flash_metadata(robot))
    }
    #[cfg(not(feature = "dm1"))]
    {
        let _ = robot;
        None
    }
}

pub struct Session {
    inner: Box<dyn RuntimeSession>,
    metadata: serde_json::Value,
    multipart: Option<MultipartAdapter>,
    device: DeviceSelector,
    retired: bool,
}

pub fn load_session(bundle: Bundle, device: i32) -> anyhow::Result<Session> {
    load_session_on(bundle, DeviceSelector::cuda(device)?)
}
pub fn load_session_on(bundle: Bundle, device: DeviceSelector) -> anyhow::Result<Session> {
    let adapter = adapters::find(bundle.string("/family")?)?;
    load_registered(adapter, bundle, device)
}
pub fn load_registered(
    adapter: &adapters::Adapter,
    bundle: Bundle,
    device: DeviceSelector,
) -> anyhow::Result<Session> {
    load_replica(adapter, bundle, device, 0)
}
pub(crate) fn load_replica(
    adapter: &adapters::Adapter,
    bundle: Bundle,
    device: DeviceSelector,
    replica_index: usize,
) -> anyhow::Result<Session> {
    anyhow::ensure!(
        bundle.string("/family")? == adapter.family,
        "bundle family differs from selected adapter"
    );
    let load = adapter.load.ok_or_else(|| {
        anyhow::anyhow!(
            "Model family {} is not compiled in this binary",
            adapter.family
        )
    })?;
    let bundle_sha256 = bundle.sha256.clone();
    let model_id = bundle.string("/model_id")?.to_owned();
    let loaded = load(bundle, device, replica_index)?;
    anyhow::ensure!(
        loaded.session.capabilities().family == adapter.family,
        "loaded session family differs from its adapter"
    );
    anyhow::ensure!(
        loaded.session.capabilities().bundle_sha256 == bundle_sha256
            && loaded.session.capabilities().model_id == model_id,
        "loaded session identity differs from its bundle"
    );
    // Metadata must never overwrite the owned identity/capability contract.
    let caps = serde_json::to_value(loaded.session.capabilities())?;
    let metadata = loaded
        .metadata
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("adapter metadata must be an object"))?;
    anyhow::ensure!(
        metadata.keys().all(|key| caps.get(key).is_none()),
        "adapter metadata overwrites a capability field"
    );
    Ok(Session {
        inner: loaded.session,
        metadata: loaded.metadata,
        multipart: adapter.multipart,
        device,
        retired: false,
    })
}
impl Session {
    pub fn session_capacity(&self) -> usize {
        self.inner.session_capacity()
    }
    pub fn max_http_body_bytes(&self) -> usize {
        self.inner.max_http_body_bytes()
    }
    pub fn replica_count(&self) -> usize {
        self.inner.replica_count()
    }
    pub fn reset_session(&mut self, session_id: Option<&str>) -> anyhow::Result<()> {
        self.require_active()?;
        let result = self.inner.reset_session(session_id);
        self.classify_result(result, false)
    }
    pub fn infer_multipart(
        &mut self,
        fields: Vec<crate::robotwin_wire::Field>,
        session_id: Option<String>,
    ) -> anyhow::Result<ActionChunk> {
        self.require_active()?;
        let result = self.inner.infer_multipart(fields, session_id);
        self.checked_result(result)
    }
    pub fn metadata(&self) -> &serde_json::Value {
        &self.metadata
    }
    pub fn multipart(&self) -> Option<MultipartAdapter> {
        self.multipart
    }
    pub fn device(&self) -> DeviceSelector {
        self.device
    }
    pub fn infer_preprocessed(
        &mut self,
        request: crate::robotwin_wire::PreparedRequest,
    ) -> anyhow::Result<ActionChunk> {
        self.require_active()?;
        let result = self.inner.infer_preprocessed(request);
        self.checked_result(result)
    }
    pub fn dm1_flash(
        &mut self,
        request: crate::dm1_wire::Request,
    ) -> anyhow::Result<serde_json::Value> {
        self.require_active()?;
        let result = self.inner.dm1_flash(request);
        self.classify_result(result, true)
    }
    pub fn set_diagnostic_noise(&mut self, bytes: &[u8], fp32: bool) -> anyhow::Result<String> {
        self.require_active()?;
        self.inner.set_diagnostic_noise(bytes, fp32)
    }
    fn require_active(&self) -> anyhow::Result<()> {
        if self.retired {
            return Err(dexinf_core::NativeExecutionFailure(
                "model session has been retired".into(),
            )
            .into());
        }
        Ok(())
    }
    fn checked_result(
        &mut self,
        result: anyhow::Result<ActionChunk>,
    ) -> anyhow::Result<ActionChunk> {
        let result = result.and_then(|output| {
            validate_output(self.capabilities(), &output).map_err(dexinf_core::native_execution)?;
            Ok(output)
        });
        self.classify_result(result, true)
    }
    fn classify_result<T>(
        &mut self,
        result: anyhow::Result<T>,
        allow_incomplete_response: bool,
    ) -> anyhow::Result<T> {
        let result = result.map_err(|error| {
            if error.is::<dexinf_core::RequestValidationError>()
                || (allow_incomplete_response && error.is::<IncompleteModelResponse>())
            {
                error
            } else {
                dexinf_core::native_execution(error)
            }
        });
        if result.as_ref().is_err_and(is_fatal) {
            self.retired = true;
        }
        result
    }
}
impl ModelSession for Session {
    fn capabilities(&self) -> &Capabilities {
        self.inner.capabilities()
    }
    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk> {
        self.require_active()?;
        if self.session_capacity() == 0 && request.has_session_options() {
            return Err(dexinf_core::RequestValidationError(
                "Session, history, CoT and seed options are unsupported by this model".into(),
            )
            .into());
        }
        let result = self.inner.infer(request);
        self.checked_result(result)
    }
}
pub fn is_fatal(error: &anyhow::Error) -> bool {
    error.is::<dexinf_core::NativeExecutionFailure>()
}
fn validate_output(caps: &Capabilities, output: &ActionChunk) -> anyhow::Result<()> {
    anyhow::ensure!(
        output.schema_version == 1
            && output.model_id == caps.model_id
            && output.bundle_sha256 == caps.bundle_sha256,
        "native result identity differs from loaded session"
    );
    anyhow::ensure!(
        output.shape == [caps.chunk_size, caps.action_dim]
            && output.actions.len() == caps.chunk_size
            && output
                .actions
                .iter()
                .all(|row| row.len() == caps.action_dim && row.iter().all(|v| v.is_finite())),
        "native result action shape or values differ from its contract"
    );
    anyhow::ensure!(
        output.cot.as_ref().is_none_or(serde_json::Value::is_object),
        "native result CoT must be a JSON object"
    );
    anyhow::ensure!(
        output
            .timings
            .values()
            .all(|value| value.is_finite() && *value >= 0.0),
        "native result contains invalid timing values"
    );
    Ok(())
}

#[cfg(test)]
#[path = "factory_tests.rs"]
pub(crate) mod tests;
