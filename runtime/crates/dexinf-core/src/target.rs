//! Physical target facts shared with Python. Catalog membership is not model support.
use anyhow::{Context, ensure};
use serde::Deserialize;
use std::sync::OnceLock;

const CATALOG: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../dexinf/targets.json"
));

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub name: String,
    pub compute_capability: [u32; 2],
    /// Exact code target; architecture-specific suffixes must be retained.
    pub cuda_arch: String,
    pub runtime_name_fragment: String,
    pub gpu_name: Option<String>,
    pub gpu_multiprocessors: Option<u32>,
    /// Optional catalog facts only; never infer a bundle's compiled host ABI.
    pub host_os: Option<String>,
    pub host_arch: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    schema_version: u32,
    targets: Vec<Target>,
}

pub fn lookup(name: &str) -> anyhow::Result<&'static Target> {
    static PARSED: OnceLock<Result<Catalog, String>> = OnceLock::new();
    let catalog = PARSED
        .get_or_init(|| serde_json::from_str(CATALOG).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("invalid built-in target catalog: {error}"))?;
    ensure!(
        catalog.schema_version == 1,
        "unsupported built-in target catalog"
    );
    let mut matches = catalog.targets.iter().filter(|target| target.name == name);
    let target = matches
        .next()
        .with_context(|| format!("unknown deployment target: {name}"))?;
    ensure!(
        matches.next().is_none(),
        "duplicate target catalog entry: {name}"
    );
    Ok(target)
}

impl Target {
    pub fn compute_capability_string(&self) -> String {
        format!(
            "{}.{}",
            self.compute_capability[0], self.compute_capability[1]
        )
    }
    pub fn require_compute_capability(&self, value: &str) -> anyhow::Result<()> {
        ensure!(
            value == self.compute_capability_string(),
            "target product and compute capability differ: {} / {value}",
            self.name
        );
        Ok(())
    }
    /// Validate declared physical facts, without treating them as evidence of
    /// a compiled artifact or deciding whether a model supports this target.
    /// Execution manifests use a flat string; legacy metadata uses an array.
    /// Adapters decide whether the flat field is required for their wire format.
    pub fn require_declared_compute_capabilities(
        &self,
        target: &serde_json::Value,
    ) -> anyhow::Result<()> {
        let target = target.as_object().context("target must be an object")?;
        if let Some(value) = target.get("compute_capability") {
            self.require_compute_capability(
                value
                    .as_str()
                    .context("invalid target compute capability")?,
            )?;
        }
        for field in ["expected_metadata", "actual_metadata"] {
            if let Some(metadata) = target.get(field) {
                let metadata = metadata
                    .as_object()
                    .with_context(|| format!("target {field} must be an object"))?;
                if let Some(value) = metadata.get("compute_capability") {
                    ensure!(
                        *value == serde_json::json!(self.compute_capability),
                        "target product and {field} compute capability differ: {}",
                        self.name
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_binds_product_to_cc_without_inferring_model_support() {
        let target = lookup("nvidia/rtx4090d").unwrap();
        assert_eq!(target.cuda_arch, "sm_89");
        assert!(target.require_compute_capability("8.9").is_ok());
        assert!(target.require_compute_capability("9.0").is_err());
        assert!(lookup("nvidia/unknown").is_err());
        assert!(lookup("nvidia/rtx4090").is_ok());
        let pro6000 = lookup("nvidia/pro6000").unwrap();
        assert_eq!(pro6000.cuda_arch, "sm_120");
        assert!(pro6000.require_compute_capability("12.0").is_ok());
        assert!(pro6000.require_compute_capability("8.9").is_err());
    }
    #[test]
    fn code_target_suffix_is_retained() {
        let target: Target = serde_json::from_str(r#"{"name":"test-only","compute_capability":[11,0],"cuda_arch":"sm_110a","runtime_name_fragment":"test"}"#).unwrap();
        assert_eq!(target.cuda_arch, "sm_110a");
        assert_eq!(target.compute_capability_string(), "11.0");
        assert!(target.host_os.is_none());
        assert!(target.host_arch.is_none());
    }
    #[test]
    fn optional_host_facts_are_read_without_inventing_compiled_abi() {
        let mut value = serde_json::json!({
            "name": "test-only", "compute_capability": [11, 0],
            "cuda_arch": "sm_110a", "runtime_name_fragment": "test",
            "host_os": "linux", "host_arch": "aarch64"
        });
        let target: Target = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(target.host_os.as_deref(), Some("linux"));
        assert_eq!(target.host_arch.as_deref(), Some("aarch64"));
        assert_eq!(target.cuda_arch, "sm_110a");
        value["host_arch"] = serde_json::Value::Null;
        assert!(
            serde_json::from_value::<Target>(value.clone())
                .unwrap()
                .host_arch
                .is_none()
        );
        value["host_arch"] = serde_json::json!(["aarch64"]);
        assert!(serde_json::from_value::<Target>(value).is_err());
    }
}
