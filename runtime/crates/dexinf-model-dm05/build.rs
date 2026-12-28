use std::{env, fs, path::PathBuf};

fn main() {
    let source = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../../native");
    println!("cargo:rerun-if-changed={}", source.display());
    println!(
        "cargo:rerun-if-changed={}",
        source.join("../kernels").display()
    );
    for variable in [
        "DEXINF_NATIVE_PREBUILT_DIR",
        "TENSORRT_ROOT",
        "TENSORRT_LIBRARY_DIR",
        "CUDA_ROOT",
        "DEXINF_CUDA_ARCH",
        "DEXINF_ENABLE_THOR_FP8",
        "DEXINF_DM05_AOT_ROOT",
        "DEXINF_THOR_AOT_ROOT",
        "DEXINF_ROBOTWIN_AOT_ROOT",
        "DEXINF_ROBOTWIN_SNAPFLOW_AOT_ROOT",
        "FLASHRT_ROOT",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    if env::var_os("CARGO_FEATURE_NATIVE_RUNTIME").is_none() {
        return;
    }

    let tensorrt_root = env::var("TENSORRT_ROOT")
        .map(PathBuf::from)
        .expect("native-runtime requires TENSORRT_ROOT; see docs/native-runtime.md");
    let tensorrt_lib = env::var("TENSORRT_LIBRARY_DIR")
        .map(PathBuf::from)
        .expect("native-runtime requires TENSORRT_LIBRARY_DIR; see docs/native-runtime.md");
    let cuda_root =
        PathBuf::from(env::var_os("CUDA_ROOT").expect("native-runtime requires CUDA_ROOT"));
    let native_lib = if let Ok(prebuilt) = env::var("DEXINF_NATIVE_PREBUILT_DIR") {
        PathBuf::from(prebuilt)
    } else {
        let mut builder = cmake::Config::new(&source);
        for (variable, option) in [
            ("DEXINF_CUDA_ARCH", "DM05_CUDA_ARCH"),
            ("DEXINF_ENABLE_THOR_FP8", "DM05_ENABLE_THOR_FP8"),
            ("DEXINF_DM05_AOT_ROOT", "DM05_AOT_ROOT"),
            ("DEXINF_THOR_AOT_ROOT", "DM05_THOR_AOT_ROOT"),
            ("DEXINF_ROBOTWIN_AOT_ROOT", "DM05_ROBOTWIN_AOT_ROOT"),
            (
                "DEXINF_ROBOTWIN_SNAPFLOW_AOT_ROOT",
                "DM05_ROBOTWIN_SNAPFLOW_AOT_ROOT",
            ),
            ("FLASHRT_ROOT", "FLASHRT_ROOT"),
        ] {
            if let Ok(value) = env::var(variable) {
                builder.define(option, value);
            }
        }
        builder
            .define("CMAKE_BUILD_TYPE", "Release")
            .define("CUDAToolkit_ROOT", &cuda_root)
            .define("DM05_BUILD_TESTS", "OFF")
            .define("DM05_ENABLE_CUDA_RUNTIME", "ON")
            .define("DM05_ENABLE_CUBLASLT", "ON")
            .define("DM05_ENABLE_TENSORRT", "ON")
            .define("DM05_ENABLE_FASTINFER_RUNTIME", "ON")
            .define("TENSORRT_ROOT", &tensorrt_root)
            .define("TENSORRT_LIBRARY_DIR", &tensorrt_lib)
            .build()
            .join("lib")
    };
    println!("cargo:rustc-link-search=native={}", native_lib.display());
    for library in [
        "dm05_runtime",
        "dm05_aot_bundle",
        "dm05_device_weights",
        "dm05_cublaslt",
        "dm05_tensorrt",
        "dm05_weight_pack",
    ] {
        println!("cargo:rustc-link-lib=static={library}");
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set"));
    let trt_link = out_dir.join("tensorrt-link");
    fs::create_dir_all(&trt_link).expect("create TensorRT link directory");
    let source = tensorrt_lib.join("libnvinfer.so.10");
    let target = trt_link.join("libnvinfer.so");
    if fs::symlink_metadata(&target).is_ok() {
        fs::remove_file(&target).expect("replace TensorRT linker symlink");
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(&source, &target).expect("link libnvinfer.so");
    println!("cargo:rustc-link-search=native={}", trt_link.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda_root.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=dylib=nvinfer");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", tensorrt_lib.display());
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        cuda_root.join("lib64").display()
    );
}
