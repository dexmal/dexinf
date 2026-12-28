fn main() {
    if std::env::var_os("CARGO_FEATURE_PI05_RUNTIME").is_some() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
        for key in [
            "PI05_LIBTORCH_MODEL_DIR",
            "PI05_SENTENCEPIECE_NATIVE_DIR",
            "PI05_JPEG_NATIVE_DIR",
        ] {
            println!("cargo:rerun-if-env-changed={key}");
            let root = std::path::PathBuf::from(
                std::env::var_os(key).unwrap_or_else(|| panic!("Missing {key}")),
            )
            .canonicalize()
            .expect("PI0.5 native library root");
            // Native library dependencies are not transitive RPATHs in Cargo.
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
        }
    }
}
