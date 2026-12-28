//! Compatibility entry point for metadata owned by model adapters.
use crate::{bundle::Bundle, device::DeviceSelector};
pub fn service_metadata(
    bundle: &Bundle,
    device: i32,
    noise_seed: Option<u64>,
) -> anyhow::Result<serde_json::Value> {
    let adapter = crate::adapters::find(bundle.string("/family")?)?;
    (adapter.metadata)(bundle, DeviceSelector::cuda(device)?, noise_seed)
}
