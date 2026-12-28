fn main() {
    println!("cargo:rerun-if-env-changed=PI05_JPEG_NATIVE_DIR");
    if std::env::var_os("CARGO_FEATURE_POLICY_RUNTIME").is_some() {
        let root = std::path::PathBuf::from(
            std::env::var_os("PI05_JPEG_NATIVE_DIR").expect("Set PI05_JPEG_NATIVE_DIR"),
        )
        .canonicalize()
        .expect("JPEG library directory");
        assert!(root.join("libpi05-jpeg.so").is_file());
        println!("cargo:rustc-link-search=native={}", root.display());
        println!("cargo:rustc-link-lib=dylib=pi05-jpeg");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
    }
    println!("cargo:rerun-if-env-changed=PI05_SENTENCEPIECE_NATIVE_DIR");
    if std::env::var_os("CARGO_FEATURE_TOKENIZER_RUNTIME").is_some() {
        let root = std::path::PathBuf::from(
            std::env::var_os("PI05_SENTENCEPIECE_NATIVE_DIR")
                .expect("Build the PI0.5 tokenizer and set PI05_SENTENCEPIECE_NATIVE_DIR"),
        )
        .canonicalize()
        .expect("tokenizer library directory");
        assert!(root.join("libpi05-tokenizer.so").is_file());
        println!("cargo:rustc-link-search=native={}", root.display());
        println!("cargo:rustc-link-lib=dylib=pi05-tokenizer");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
    }
    println!("cargo:rerun-if-env-changed=PI05_LIBTORCH_MODEL_DIR");
    if std::env::var_os("CARGO_FEATURE_MODEL_RUNTIME").is_some() {
        let root = std::path::PathBuf::from(
            std::env::var_os("PI05_LIBTORCH_MODEL_DIR")
                .expect("Build the PI0.5 model library and set PI05_LIBTORCH_MODEL_DIR"),
        )
        .canonicalize()
        .expect("model library directory");
        assert!(root.join("libpi05-model-libtorch.so").is_file());
        println!("cargo:rustc-link-search=native={}", root.display());
        println!("cargo:rustc-link-lib=dylib=pi05-model-libtorch");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
    }
    println!("cargo:rerun-if-env-changed=PI05_LIBTORCH_NATIVE_DIR");
    if std::env::var_os("CARGO_FEATURE_LIBTORCH_RUNTIME").is_some() {
        let root = std::env::var_os("PI05_LIBTORCH_NATIVE_DIR")
            .expect("Build the PI0.5 LibTorch vision library and set PI05_LIBTORCH_NATIVE_DIR");
        let root = std::path::PathBuf::from(root)
            .canonicalize()
            .expect("native library directory");
        assert!(root.join("libpi05-vision-libtorch.so").is_file());
        println!("cargo:rustc-link-search=native={}", root.display());
        println!("cargo:rustc-link-lib=dylib=pi05-vision-libtorch");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", root.display());
    }
}
