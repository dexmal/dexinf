//! DM05 artifact semantics and runtime/transport integration.
pub mod contract;
pub mod prepare;
#[cfg(feature = "native-runtime")]
pub mod session;
use crate::{
    bundle::Bundle,
    device::DeviceSelector,
    transport::{MultipartAdapter, MultipartWork, WorkRequest},
};
use dexinf_core::Capabilities;

pub const ADAPTER: super::Adapter = super::Adapter {
    family: "dm05",
    metadata,
    parity: super::ordinary_parity,
    #[cfg(feature = "native-runtime")]
    load: Some(load),
    #[cfg(not(feature = "native-runtime"))]
    load: None,
    multipart: Some(MultipartAdapter {
        prepare: prepare_multipart,
        respond: crate::robotwin_wire::respond,
    }),
};
fn metadata(_: &Bundle, _: DeviceSelector, _: Option<u64>) -> anyhow::Result<serde_json::Value> {
    Ok(serde_json::json!({}))
}
#[cfg(feature = "native-runtime")]
fn load(bundle: Bundle, device: DeviceSelector, _: usize) -> anyhow::Result<super::LoadedModel> {
    Ok(super::LoadedModel {
        session: Box::new(session::Dm05Session::load(bundle, device.cuda_ordinal())?),
        metadata: serde_json::json!({}),
    })
}
#[cfg(feature = "native-runtime")]
impl crate::factory::RuntimeSession for session::Dm05Session {
    fn infer_preprocessed(
        &mut self,
        request: crate::robotwin_wire::PreparedRequest,
    ) -> anyhow::Result<dexinf_core::ActionChunk> {
        self.infer_preprocessed(
            request.instruction,
            request.state,
            request.images_nchw_fp16,
            request.image_preprocess_ms,
        )
    }
    fn set_diagnostic_noise(&mut self, bytes: &[u8], fp32: bool) -> anyhow::Result<String> {
        anyhow::ensure!(!fp32, "DM05 diagnostic noise must use --noise-bf16");
        self.set_diagnostic_noise(bytes)
    }
}
fn prepare_multipart(
    fields: Vec<crate::robotwin_wire::Field>,
    caps: &Capabilities,
) -> anyhow::Result<MultipartWork> {
    if caps.model_id == "dm05-robotwin2" {
        let (batched, requests) = crate::robotwin_wire::requests(fields, caps)?;
        Ok(MultipartWork {
            batched,
            requests: requests.into_iter().map(WorkRequest::Prepared).collect(),
        })
    } else {
        Ok(MultipartWork {
            batched: false,
            requests: vec![WorkRequest::Encoded(crate::robotwin_wire::libero_request(
                fields, caps,
            )?)],
        })
    }
}

#[cfg(test)]
mod transport_tests {
    use super::*;
    use dexinf_core::ModelSession;
    #[test]
    fn multipart_keeps_f32_wire_values_and_single_batch_shapes() {
        let mut session = crate::factory::tests::session(Default::default());
        let mut result = session.infer(crate::factory::tests::request("ok")).unwrap();
        result.actions[0][0] = 0.1;
        let respond = ADAPTER.multipart.unwrap().respond;
        let single = respond(vec![result.clone()], false, session.capabilities()).unwrap();
        let text = std::str::from_utf8(&single).unwrap();
        assert!(text.contains("\"response\":[[0.1]]"), "{text}");
        let single: serde_json::Value = serde_json::from_slice(&single).unwrap();
        assert_eq!(single["model_batch_size"], 1);
        assert_eq!(single["transport_batch_size"], 1);
        let batch: serde_json::Value = serde_json::from_slice(
            &respond(vec![result.clone(), result], true, session.capabilities()).unwrap(),
        )
        .unwrap();
        assert_eq!(batch["response"].as_array().unwrap().len(), 2);
        assert_eq!(batch["model_latency_ms"].as_array().unwrap().len(), 2);
        assert_eq!(batch["transport_batch_size"], 2);
    }
}
