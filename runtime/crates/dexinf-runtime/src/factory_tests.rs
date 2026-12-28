use super::*;
use crate::{
    adapters::{Adapter, LoadedModel},
    bundle::Bundle,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    thread::ThreadId,
};
pub(crate) type Events = Arc<Mutex<Vec<(&'static str, ThreadId)>>>;

pub(crate) fn request(instruction: &str) -> InferenceRequest {
    InferenceRequest {
        schema_version: 1,
        instruction: instruction.into(),
        images: BTreeMap::new(),
        state: vec![],
        request_id: Some(instruction.into()),
        session_id: None,
        obs_timestamp_s: None,
        control_step: None,
        history_images: None,
        enable_cot: None,
        seed: None,
        expected_bundle_sha256: None,
    }
}
pub(crate) fn bundle() -> Bundle {
    Bundle {
        root: "/not-used-by-test-adapter".into(),
        manifest: serde_json::json!({"family":"test-third-family","model_id":"fake"}),
        sha256: "test-bundle".into(),
        files: BTreeMap::new(),
        candidate: true,
    }
}
struct Fake {
    capabilities: Capabilities,
    calls: usize,
    events: Events,
}
impl Fake {
    fn new(events: Events) -> Self {
        events
            .lock()
            .unwrap()
            .push(("create", std::thread::current().id()));
        Self {
            capabilities: Capabilities {
                execution_mode: None,
                schema_version: 1,
                model_id: "fake".into(),
                family: "test-third-family".into(),
                variant: "base".into(),
                cameras: vec![],
                state_dim: 0,
                action_dim: 1,
                chunk_size: 1,
                batch_size: 1,
                bundle_sha256: "test-bundle".into(),
                candidate: true,
                text_geometry: None,
            },
            calls: 0,
            events,
        }
    }
}
impl Drop for Fake {
    fn drop(&mut self) {
        self.events
            .lock()
            .unwrap()
            .push(("drop", std::thread::current().id()));
    }
}
impl ModelSession for Fake {
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    fn infer(&mut self, request: InferenceRequest) -> anyhow::Result<ActionChunk> {
        self.calls += 1;
        self.events
            .lock()
            .unwrap()
            .push(("infer", std::thread::current().id()));
        if request.instruction == "bad-image" {
            let images = BTreeMap::from([(
                "camera".into(),
                dexinf_core::EncodedImage {
                    encoding: "png".into(),
                    data: "!!!!".into(),
                },
            )]);
            crate::adapters::dm05::prepare::decode_images(
                &images,
                &["camera".into()],
                &mut vec![0; dm05_fastinfer::preprocess::IMAGE_ELEMENTS],
            )?;
        }
        if request.instruction == "fatal" {
            return Err(
                dexinf_core::native_execution(anyhow::Error::new(std::io::Error::other(
                    "device failed",
                )))
                .context("adapter execution"),
            );
        }
        if request.instruction == "incomplete-response" {
            return Err(IncompleteModelResponse.into());
        }
        if request.instruction == "unclassified" {
            anyhow::bail!("unclassified adapter failure");
        }
        Ok(ActionChunk {
            execution_mode: None,
            schema_version: 1,
            model_id: "fake".into(),
            bundle_sha256: "test-bundle".into(),
            actions: vec![vec![if request.instruction == "invalid-output" {
                f32::NAN
            } else {
                self.calls as f32
            }]],
            shape: [1, 1],
            timings: BTreeMap::from([("model_ms".into(), 1.)]),
            request_id: request.request_id,
            cot: None,
            normalized: None,
            noise_sha256: None,
        })
    }
}
impl RuntimeSession for Fake {
    fn session_capacity(&self) -> usize {
        2
    }
    fn set_diagnostic_noise(&mut self, _: &[u8], _: bool) -> anyhow::Result<String> {
        Ok("diagnostic".into())
    }
}
pub(crate) fn session(events: Events) -> Session {
    Session {
        inner: Box::new(Fake::new(events)),
        metadata: serde_json::json!({}),
        multipart: None,
        device: DeviceSelector::cuda(3).unwrap(),
        retired: false,
    }
}
fn loader(_: Bundle, device: DeviceSelector, _: usize) -> anyhow::Result<LoadedModel> {
    Ok(LoadedModel {
        session: Box::new(Fake::new(Arc::default())),
        metadata: serde_json::json!({"device_index":device.cuda_ordinal()}),
    })
}
fn metadata(
    _: &Bundle,
    device: DeviceSelector,
    _: Option<u64>,
) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::json!({"device_index":device.cuda_ordinal()}))
}
fn parity(_: &Bundle, _: &serde_json::Value) -> anyhow::Result<()> {
    Ok(())
}
fn registration() -> Adapter {
    Adapter {
        family: "test-third-family",
        metadata,
        parity,
        load: Some(loader),
        multipart: None,
    }
}
#[test]
fn another_adapter_registers_without_changing_the_factory_or_server() {
    assert!(crate::adapters::find("unknown").is_err());
    let adapters = [registration()];
    let adapter = crate::adapters::find_in(&adapters, "test-third-family").unwrap();
    let mut session = load_registered(adapter, bundle(), "cuda:7".parse().unwrap()).unwrap();
    assert_eq!(session.device().cuda_ordinal(), 7);
    assert_eq!(session.metadata()["device_index"], 7);
    assert_eq!(
        session.infer(request("ok")).unwrap().actions,
        vec![vec![1.]]
    );
    let duplicate = [registration(), registration()];
    assert!(crate::adapters::find_in(&duplicate, "test-third-family").is_err());
}
#[test]
fn disabled_family_and_family_mismatch_fail_before_loading() {
    let mut adapter = registration();
    adapter.load = None;
    assert!(
        load_registered(&adapter, bundle(), DeviceSelector::cuda(0).unwrap())
            .err()
            .unwrap()
            .to_string()
            .contains("not compiled")
    );
    adapter.load = Some(loader);
    let mut wrong = bundle();
    wrong.manifest["family"] = "unknown".into();
    assert!(load_registered(&adapter, wrong, DeviceSelector::cuda(0).unwrap()).is_err());
}
#[test]
fn request_rejection_preserves_causes_and_later_owned_results() {
    let mut session = session(Arc::default());
    let first = session.infer(request("first")).unwrap();
    let error = session.infer(request("bad-image")).unwrap_err();
    assert!(error.is::<dexinf_core::RequestValidationError>());
    assert!(error.chain().any(|cause| cause.is::<base64::DecodeError>()));
    assert!(!is_fatal(&error));
    let third = session.infer(request("third")).unwrap();
    assert_eq!(first.actions, vec![vec![1.]]);
    assert_eq!(third.actions, vec![vec![3.]]);
    assert_eq!(first.request_id.as_deref(), Some("first"));
}
#[test]
fn execution_and_invalid_output_retire_even_direct_session_users() {
    for trigger in ["fatal", "invalid-output", "unclassified"] {
        let events = Events::default();
        let mut session = session(events.clone());
        let error = session.infer(request(trigger)).unwrap_err();
        assert!(is_fatal(&error), "{trigger}: {error:#}");
        if trigger == "fatal" {
            assert!(error.chain().any(|cause| cause.is::<std::io::Error>()));
        }
        assert!(is_fatal(&session.infer(request("cannot-run")).unwrap_err()));
        assert_eq!(
            events
                .lock()
                .unwrap()
                .iter()
                .filter(|(event, _)| *event == "infer")
                .count(),
            1
        );
    }
}
