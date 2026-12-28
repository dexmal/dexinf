//! Verify the numerical libraries actually mapped by the native process.
use crate::bundle::{Bundle, FileRecord, sha256_file};
use anyhow::{Context, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Deserialize)]
struct Libraries {
    schema_version: u32,
    libraries: BTreeMap<String, FileRecord>,
    #[serde(default)]
    optional_libraries: BTreeMap<String, FileRecord>,
}

fn numerical(name: &str) -> bool {
    [
        "libpi05-",
        "libtorch",
        "libc10",
        "libjpeg",
        "libcublas",
        "libcudart",
        "libcudnn",
        "libcudss",
        "libcufft",
        "libcurand",
        "libcusolver",
        "libcusparse",
        "libnvrtc",
        "libnvJitLink",
        "libnccl",
        "libnvinfer",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

pub fn verify(bundle: &Bundle) -> anyhow::Result<()> {
    let key = bundle.string("/runtime/pi05/native_library_manifest")?;
    let record: Libraries =
        serde_json::from_value(crate::strict_json::from_slice(&bundle.read_file(key)?)?)?;
    ensure!(
        record.schema_version == 1,
        "Unsupported PI0.5 library manifest"
    );
    for name in [
        "libpi05-model-libtorch.so",
        "libpi05-tokenizer.so",
        "libpi05-jpeg.so",
        "libtorch.so",
        "libtorch_cpu.so",
        "libtorch_cuda.so",
        "libc10.so",
        "libc10_cuda.so",
    ] {
        ensure!(
            record.libraries.contains_key(name),
            "Missing required PI0.5 dependency: {name}"
        );
    }
    let mut mapped: BTreeMap<String, BTreeSet<PathBuf>> = BTreeMap::new();
    for line in std::fs::read_to_string("/proc/self/maps")?.lines() {
        // /proc escapes spaces in mapped pathnames as octal; reject unsupported
        // names instead of silently validating a different file.
        let Some((_, path)) = line.split_once('/') else {
            continue;
        };
        let path = PathBuf::from(format!("/{path}"));
        let name = path
            .file_name()
            .and_then(|v| v.to_str())
            .context("Invalid mapped library path")?;
        ensure!(
            !name.starts_with("libpython"),
            "Native PI0.5 process unexpectedly loaded Python"
        );
        if numerical(name) {
            ensure!(
                record.libraries.contains_key(name) || record.optional_libraries.contains_key(name),
                "Unrecorded PI0.5 numerical dependency: {name}"
            );
            mapped.entry(name.to_owned()).or_default().insert(path);
        }
    }
    ensure!(
        record
            .optional_libraries
            .keys()
            .all(|name| !record.libraries.contains_key(name)),
        "Duplicate mandatory/optional numerical dependency"
    );
    let expected_libraries = record
        .libraries
        .into_iter()
        .map(|(name, value)| (name, value, true))
        .chain(
            record
                .optional_libraries
                .into_iter()
                .map(|(name, value)| (name, value, false)),
        );
    for (name, expected, required) in expected_libraries {
        ensure!(
            numerical(&name),
            "Unexpected dependency manifest entry: {name}"
        );
        ensure!(
            required || name.starts_with("libcudnn_") || name.starts_with("libnvrtc"),
            "Only version-pinned lazy numerical plugins may be optional"
        );
        if !required && !mapped.contains_key(&name) {
            continue;
        }
        let paths = mapped
            .get(&name)
            .with_context(|| format!("PI0.5 dependency is not mapped: {name}"))?;
        ensure!(
            paths.len() == 1,
            "Multiple mapped copies of PI0.5 dependency: {name}"
        );
        let path = paths.first().unwrap();
        ensure!(
            std::fs::metadata(path)?.len() == expected.size_bytes
                && sha256_file(path)? == expected.sha256,
            "Loaded PI0.5 dependency differs from execution bundle: {name}"
        );
        if name.starts_with("libpi05-") || name.starts_with("libnvinfer") {
            let relative = format!("runtime/lib/{name}");
            ensure!(
                bundle.files.get(&relative).is_some_and(
                    |v| v.sha256 == expected.sha256 && v.size_bytes == expected.size_bytes
                ),
                "PI0.5 numerical library is not bound to bundled bytes: {name}"
            );
            ensure!(
                std::fs::canonicalize(path)? == bundle.file(&relative)?,
                "PI0.5 numerical library was loaded outside this execution bundle: {name}"
            );
        }
    }
    Ok(())
}
