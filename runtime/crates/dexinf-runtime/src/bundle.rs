//! Standalone Rust verification of the shared execution-bundle contract.
use anyhow::{Context, ensure};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Read,
    os::unix::fs::OpenOptionsExt,
    path::{Component, Path, PathBuf},
};

#[derive(Debug, Clone, Deserialize)]
pub struct FileRecord {
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Bundle {
    pub root: PathBuf,
    pub manifest: Value,
    pub sha256: String,
    pub files: BTreeMap<String, FileRecord>,
    pub candidate: bool,
}

pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut file = open_regular(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn open_regular(path: &Path) -> anyhow::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("cannot open regular bundle file {}", path.display()))?;
    ensure!(
        file.metadata()?.is_file(),
        "not a regular bundle file: {}",
        path.display()
    );
    Ok(file)
}

pub(crate) fn valid_sha(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl Bundle {
    pub fn open(root: &Path, candidate: bool) -> anyhow::Result<Self> {
        let root = fs::canonicalize(root).context("bundle directory is unavailable")?;
        ensure!(root.is_dir(), "bundle must be a directory");
        let mut raw = Vec::new();
        open_regular(&root.join("manifest.json"))?.read_to_end(&mut raw)?;
        let manifest = crate::strict_json::from_slice(&raw).context("invalid bundle manifest")?;
        ensure!(
            matches!(manifest["schema_version"].as_u64(), Some(1 | 2))
                && manifest["kind"] == "execution_bundle",
            "unsupported bundle schema/kind"
        );
        for key in ["model_id", "family", "variant", "plan"] {
            ensure!(
                manifest[key].as_str().is_some_and(|v| !v.is_empty()),
                "bundle {key} must be a nonempty string"
            );
        }
        let files: BTreeMap<String, FileRecord> = serde_json::from_value(manifest["files"].clone())
            .context("invalid bundle files index")?;
        ensure!(!files.is_empty(), "execution bundle has no files");
        let bundle = Self {
            root,
            sha256: hex::encode(Sha256::digest(&raw)),
            manifest,
            files,
            candidate,
        };
        for (name, record) in &bundle.files {
            ensure!(
                name != "manifest.json" && !name.starts_with("validation/"),
                "manifest/validation records cannot be bundled recursively"
            );
            ensure!(valid_sha(&record.sha256), "invalid SHA256 for {name}");
            bundle.verify_file(name)?;
        }
        if bundle.manifest["schema_version"] == 2 {
            ensure!(
                bundle.manifest["runtime"].get("server").is_none()
                    && bundle.manifest["runtime"].get("infer").is_none(),
                "version 2 bundles require one runtime executable"
            );
            let name = bundle.string("/runtime/executable")?;
            ensure!(name == "runtime/bin/dexinf", "expected runtime/bin/dexinf");
            bundle.file(name)?;
            ensure!(
                bundle
                    .files
                    .keys()
                    .filter(|path| path.starts_with("runtime/bin/"))
                    .count()
                    == 1,
                "version 2 bundles must contain only the dexinf binary"
            );
        } else {
            // Version 1 remains readable for historical artifact audits.
            for role in ["server", "infer"] {
                bundle.file(bundle.string(&format!("/runtime/{role}"))?)?;
            }
        }
        if !candidate {
            bundle.verify_parity()?;
        }
        Ok(bundle)
    }

    pub fn string(&self, pointer: &str) -> anyhow::Result<&str> {
        self.manifest
            .pointer(pointer)
            .and_then(Value::as_str)
            .with_context(|| format!("bundle missing string {pointer}"))
    }

    /// Resolve only a bundle-relative normal path, rejecting symlink components.
    pub fn resolve(&self, name: &str) -> anyhow::Result<PathBuf> {
        let path = Path::new(name);
        ensure!(
            !name.is_empty()
                && !name.contains('\\')
                && path.components().all(|p| matches!(p, Component::Normal(_))),
            "unsafe bundle path: {name}"
        );
        let mut resolved = self.root.clone();
        for part in path.components() {
            resolved.push(part);
            ensure!(
                !fs::symlink_metadata(&resolved)?.file_type().is_symlink(),
                "bundle symlink is not allowed: {name}"
            );
        }
        Ok(resolved)
    }

    pub fn file(&self, name: &str) -> anyhow::Result<PathBuf> {
        ensure!(
            self.files.contains_key(name),
            "file is not covered by bundle manifest: {name}"
        );
        self.resolve(name)
    }

    pub fn verify_file(&self, name: &str) -> anyhow::Result<()> {
        let path = self.file(name)?;
        let expected = &self.files[name];
        let mut file = open_regular(&path)?;
        ensure!(
            file.metadata()?.len() == expected.size_bytes,
            "bundle size mismatch: {name}"
        );
        let mut hasher = Sha256::new();
        let mut buf = vec![0; 1024 * 1024];
        let mut total = 0_u64;
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            hasher.update(&buf[..n]);
        }
        ensure!(
            total == expected.size_bytes && hex::encode(hasher.finalize()) == expected.sha256,
            "bundle SHA256 mismatch: {name}"
        );
        Ok(())
    }

    pub fn read_file(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        open_regular(&self.file(name)?)?.read_to_end(&mut bytes)?;
        let expected = &self.files[name];
        ensure!(
            bytes.len() as u64 == expected.size_bytes
                && hex::encode(Sha256::digest(&bytes)) == expected.sha256,
            "bundle file changed before use: {name}"
        );
        Ok(bytes)
    }

    fn verify_parity(&self) -> anyhow::Result<()> {
        self.verify_mode_parity("fixed_input")
    }

    pub(crate) fn verify_mode_parity(&self, mode: &str) -> anyhow::Result<()> {
        self.verified_parity_record(mode).map(drop)
    }
    pub(crate) fn verified_parity_record(&self, mode: &str) -> anyhow::Result<Value> {
        let mut bytes = Vec::new();
        let status_path = self.resolve("validation/status.json")
            .context("validation/status.json required; use --candidate only for explicit candidate execution")?;
        open_regular(&status_path)?.read_to_end(&mut bytes)?;
        let status = crate::strict_json::from_slice(&bytes)?;
        ensure!(
            status["bundle_sha256"] == self.sha256,
            "validation status belongs to a different bundle"
        );
        ensure!(
            status[mode]["status"] == "passed",
            "fixed-input parity has not passed; explicit --candidate required"
        );
        let record = status[mode]["record"]
            .as_str()
            .context("missing parity record path")?;
        ensure!(
            record.starts_with("validation/"),
            "parity record must be in validation/"
        );
        let mut raw = Vec::new();
        open_regular(&self.resolve(record)?)?.read_to_end(&mut raw)?;
        ensure!(
            Some(hex::encode(Sha256::digest(&raw))).as_deref()
                == status[mode]["record_sha256"].as_str(),
            "parity record SHA256 mismatch"
        );
        let parity = crate::strict_json::from_slice(&raw)?;
        ensure!(
            parity["schema_version"] == 1
                && parity["kind"] == "fixed_input_parity"
                && parity["bundle_sha256"] == self.sha256
                && parity["status"] == "passed",
            "parity record does not attest this passed bundle"
        );
        let source_hash = self.string("/source/model_sha256")?;
        ensure!(
            valid_sha(source_hash) && parity["source"]["model_sha256"] == source_hash,
            "parity source model identity differs from bundle"
        );
        let coverage = &parity["coverage"];
        if mode == "thorFP8" {
            ensure!(
                parity["execution_mode"] == "thorFP8",
                "parity record does not cover thorFP8"
            );
        }
        ensure!(
            coverage["cases"].as_u64().is_some_and(|count| count > 0),
            "parity coverage must contain positive cases"
        );
        ensure!(
            coverage["stages"]
                .as_array()
                .is_some_and(|stages| stages.iter().all(Value::is_string)
                    && stages.iter().any(|stage| stage == "normalized_actions")),
            "parity coverage must include normalized_actions"
        );
        for field in ["request_sha256", "noise_sha256"] {
            ensure!(
                coverage[field].as_str().is_some_and(valid_sha),
                "parity coverage must bind {field}"
            );
        }
        crate::adapters::verify_parity(self, &parity)?;
        Ok(parity)
    }

    pub fn verify_executable(&self) -> anyhow::Result<()> {
        ensure!(
            self.manifest["schema_version"] == 2,
            "legacy bundle: rebuild and validate a single-binary execution bundle before running dexinf"
        );
        let name = self.string("/runtime/executable")?;
        let actual = sha256_file(&std::env::current_exe()?)?;
        ensure!(
            actual == self.files[name].sha256,
            "running executable differs from bundle runtime/executable; run the bundled dexinf"
        );
        Ok(())
    }

    /// Compatibility facade; DM05 semantics live in its adapter.
    pub fn dm05_config(&self) -> anyhow::Result<dm05_fastinfer::FastInferConfig> {
        crate::adapters::dm05::contract::config(self)
    }
}
