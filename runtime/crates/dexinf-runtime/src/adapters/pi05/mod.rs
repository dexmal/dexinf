//! PI0.5 artifact semantics and native loading.
pub mod contract;
#[cfg(feature = "pi05-runtime")]
mod libraries;
mod metadata;
mod thor;
use crate::transport::{MultipartAdapter, MultipartWork, WorkRequest};
#[cfg(feature = "pi05-runtime")]
use crate::{bundle::Bundle, device::DeviceSelector};
use dexinf_core::Capabilities;

pub const ADAPTER: super::Adapter = super::Adapter {
    family: "pi05",
    metadata: metadata::metadata,
    parity: super::ordinary_parity,
    #[cfg(feature = "pi05-runtime")]
    load: Some(load),
    #[cfg(not(feature = "pi05-runtime"))]
    load: None,
    multipart: Some(MultipartAdapter {
        prepare: prepare_multipart,
        respond: crate::robotwin_wire::respond,
    }),
};
fn prepare_multipart(
    fields: Vec<crate::robotwin_wire::Field>,
    caps: &Capabilities,
) -> anyhow::Result<MultipartWork> {
    Ok(MultipartWork {
        batched: false,
        requests: vec![WorkRequest::Encoded(crate::robotwin_wire::libero_request(
            fields, caps,
        )?)],
    })
}
#[cfg(feature = "pi05-runtime")]
fn load(bundle: Bundle, device: DeviceSelector, _: usize) -> anyhow::Result<super::LoadedModel> {
    let assets = contract::validate(&bundle)?;
    let seed = dexinf_model_pi05::noise::configured_seed().map_err(anyhow::Error::msg)?;
    let metadata = metadata::metadata(&bundle, device, seed)?;
    let mut policy = dexinf_model_pi05::policy::Policy::load(assets, device.cuda_ordinal())?;
    policy.warmup()?;
    // Warmup resolves lazy numerical dependencies. Verify actual mappings before readiness.
    libraries::verify(&bundle)?;
    Ok(super::LoadedModel {
        session: Box::new(policy),
        metadata,
    })
}
#[cfg(feature = "pi05-runtime")]
impl crate::factory::RuntimeSession for dexinf_model_pi05::policy::Policy {
    fn set_diagnostic_noise(&mut self, bytes: &[u8], fp32: bool) -> anyhow::Result<String> {
        anyhow::ensure!(fp32, "PI0.5 diagnostic noise must use --noise-fp32");
        self.set_diagnostic_noise(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_external_libero_client_transport() {
        assert!(ADAPTER.multipart.is_some());
    }
}
