//! The only family registration table. Contracts remain available for CPU audits;
//! native construction is registered only by the corresponding Cargo feature.
pub mod dm05;
pub mod dm1;
pub mod pi05;
use crate::{
    bundle::Bundle, device::DeviceSelector, factory::RuntimeSession, transport::MultipartAdapter,
};
use serde_json::Value;

pub struct LoadedModel {
    pub session: Box<dyn RuntimeSession>,
    pub metadata: Value,
}
pub type Loader = fn(Bundle, DeviceSelector, usize) -> anyhow::Result<LoadedModel>;
pub struct Adapter {
    pub family: &'static str,
    pub metadata: fn(&Bundle, DeviceSelector, Option<u64>) -> anyhow::Result<Value>,
    pub parity: fn(&Bundle, &Value) -> anyhow::Result<()>,
    pub load: Option<Loader>,
    pub multipart: Option<MultipartAdapter>,
}
pub static ADAPTERS: &[Adapter] = &[dm05::ADAPTER, pi05::ADAPTER, dm1::ADAPTER];

pub fn find(family: &str) -> anyhow::Result<&'static Adapter> {
    find_in(ADAPTERS, family)
}
pub fn find_in<'a>(adapters: &'a [Adapter], family: &str) -> anyhow::Result<&'a Adapter> {
    let mut matches = adapters.iter().filter(|entry| entry.family == family);
    let adapter = matches
        .next()
        .ok_or_else(|| anyhow::anyhow!("Model family {family} is not registered"))?;
    anyhow::ensure!(
        matches.next().is_none(),
        "Duplicate model family registration: {family}"
    );
    Ok(adapter)
}
fn ordinary_parity(_: &Bundle, _: &Value) -> anyhow::Result<()> {
    Ok(())
}

pub(crate) fn verify_parity(bundle: &Bundle, record: &Value) -> anyhow::Result<()> {
    // Unknown families remain readable for generic historical artifact audits.
    // They cannot execute: factory lookup is strict, including candidate loads.
    if let Some(adapter) = ADAPTERS
        .iter()
        .find(|entry| Some(entry.family) == bundle.manifest["family"].as_str())
    {
        (adapter.parity)(bundle, record)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "target_contract_tests.rs"]
mod target_contract_tests;
