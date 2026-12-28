//! Prepared-input PI0.5 inference, with no Python execution.
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    fs::File,
    io::Write,
    marker::PhantomData,
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::NonNull,
    rc::Rc,
};

#[repr(C)]
struct Bf16Weight {
    name: *const c_char,
    data: *const u16,
    elements: usize,
    shape: *const i64,
    rank: usize,
}
#[repr(C)]
struct Weight {
    name: *const c_char,
    data: *const c_void,
    elements: usize,
    shape: *const i64,
    rank: usize,
    dtype: u32,
}
#[repr(C)]
struct NativeSamplingConfig {
    abi_version: u32,
    struct_size: u32,
    mode: u32,
    diffusion_steps: u32,
    target_time: f32,
    velocity_clip: f32,
}
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn pi05_model_create(
        artifact: *const c_char,
        device: c_int,
        weights: *const Bf16Weight,
        count: usize,
        out: *mut *mut c_void,
    ) -> c_int;
    fn pi05_model_create_configured(
        artifact: *const c_char,
        device: c_int,
        weights: *const Weight,
        count: usize,
        sampling: *const NativeSamplingConfig,
        out: *mut *mut c_void,
    ) -> c_int;
    fn pi05_model_forward(
        handle: *mut c_void,
        images: *const f32,
        image_elements: usize,
        tokens: *const i32,
        mask: *const u8,
        token_count: usize,
        noise: *const f32,
        noise_elements: usize,
        output: *mut f32,
        output_elements: usize,
    ) -> c_int;
    fn pi05_model_destroy(handle: *mut c_void) -> c_int;
    fn pi05_model_last_error() -> *const c_char;
    fn pi05_model_image_lut(handle: *mut c_void, output: *mut f32, elements: usize) -> c_int;
    fn pi05_model_sample_noise(handle: *mut c_void, output: *mut f32, elements: usize) -> c_int;
    fn pi05_model_prefix_tokens() -> c_int;
    fn pi05_model_max_valid_text_tokens() -> c_int;
    fn pi05_model_configure_vision_trt(
        handle: *mut c_void,
        helper: *const c_char,
        engine: *const c_char,
    ) -> c_int;
    fn pi05_model_configure_prefix_trt(
        handle: *mut c_void,
        helper: *const c_char,
        engine_dir: *const c_char,
        layer_mask: u32,
    ) -> c_int;
    #[cfg(feature = "capture-failure-test")]
    fn pi05_model_diagnostic_capture_failure(handle: *mut c_void, mode: c_int) -> c_int;
}
fn last_error() -> String {
    unsafe { CStr::from_ptr(pi05_model_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// A session belongs to its creating thread, including destruction.
/// ```compile_fail
/// use dexinf_model_pi05::model::Model;
/// fn send<T: Send>() {} send::<Model>();
/// ```
/// ```compile_fail
/// use dexinf_model_pi05::model::Model;
/// fn sync<T: Sync>() {} sync::<Model>();
/// ```
pub struct Model {
    handle: NonNull<c_void>,
    pub weights_sha256: String,
    prefix_tokens: usize,
    max_valid_text_tokens: usize,
    _thread_owner: PhantomData<Rc<()>>,
}

pub use crate::config::SamplingMode;
impl SamplingMode {
    fn native(self) -> Result<NativeSamplingConfig, String> {
        let (mode, diffusion_steps, target_time, velocity_clip) = match self {
            Self::LegacyEulerT10 => (0, 10, 0.0, 0.0),
            Self::RawEulerN1 => (1, 1, 0.0, 0.0),
            Self::RawEulerSteps(steps) => {
                if !(1..=10).contains(&steps) {
                    return Err("PI0.5 raw Euler steps must be an integer from 1 through 10".into());
                }
                (3, steps, 0.0, 0.0)
            }
            Self::Snapflow1 => (2, 1, 0.0, 20.0),
        };
        Ok(NativeSamplingConfig {
            abi_version: 1,
            struct_size: std::mem::size_of::<NativeSamplingConfig>() as u32,
            mode,
            diffusion_steps,
            target_time,
            velocity_clip,
        })
    }
}

pub struct VisionTrtConfig<'a> {
    pub helper: &'a Path,
    pub engine: &'a Path,
    pub prefix_tokens: usize,
}

pub struct PrefixTrtConfig<'a> {
    pub helper: &'a Path,
    pub engine_dir: &'a Path,
    pub layer_mask: u32,
    pub prefix_tokens: usize,
}

pub struct TrtConfig<'a> {
    pub provider: &'a Path,
    pub vision: Option<VisionTrtConfig<'a>>,
    pub prefix: Option<PrefixTrtConfig<'a>>,
}
impl Model {
    pub fn configure_thor_scales(&mut self, scales: &[[f32; 2]; 17]) -> Result<(), String> {
        if scales.iter().flatten().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err("Invalid PI0.5 Thor calibration ranges".into());
        }
        // Historical SM89 kits do not export this additive ABI. Resolve it
        // only for verified Thor bundles, preserving their existing linkage.
        let symbol = unsafe {
            dlsym(
                std::ptr::null_mut(),
                c"pi05_model_configure_thor_scales".as_ptr(),
            )
        };
        if symbol.is_null() {
            return Err("PI0.5 native model lacks Thor calibration ABI".into());
        }
        let configure: unsafe extern "C" fn(*mut c_void, *const f32, usize) -> c_int =
            unsafe { std::mem::transmute(symbol) };
        if unsafe { configure(self.handle.as_ptr(), scales.as_ptr().cast(), 34) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub const IMAGE_ELEMENTS: usize = 3 * 3 * 224 * 224;
    pub const TOKEN_COUNT: usize = 200;
    pub const ACTION_ELEMENTS: usize = 10 * 32;

    pub fn image_lut(&self) -> Result<[f32; 256], String> {
        let mut values = [0.; 256];
        if unsafe { pi05_model_image_lut(self.handle.as_ptr(), values.as_mut_ptr(), values.len()) }
            != 0
        {
            return Err(last_error());
        }
        if values.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite PI0.5 image LUT".into());
        }
        Ok(values)
    }
    pub fn sample_noise(&mut self) -> Result<Vec<f32>, String> {
        let mut noise = vec![0.; Self::ACTION_ELEMENTS];
        if unsafe { pi05_model_sample_noise(self.handle.as_ptr(), noise.as_mut_ptr(), noise.len()) }
            != 0
        {
            return Err(last_error());
        }
        if noise.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite PI0.5 sampled noise".into());
        }
        Ok(noise)
    }

    #[cfg(feature = "capture-failure-test")]
    #[doc(hidden)]
    pub fn diagnostic_capture_failure(&mut self, mode: i32) -> Result<(), String> {
        if unsafe { pi05_model_diagnostic_capture_failure(self.handle.as_ptr(), mode) } != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    /// The caller must keep the verified weights file immutable while it is
    /// mapped during this call. All native weights are copied before return.
    pub fn load(
        vision: &Path,
        weights: &Path,
        expected_sha256: &str,
        device: i32,
        trt: Option<TrtConfig<'_>>,
    ) -> Result<Self, String> {
        Self::load_impl(vision, weights, expected_sha256, device, trt, None)
    }

    pub fn load_configured(
        vision: &Path,
        weights: &Path,
        expected_sha256: &str,
        device: i32,
        trt: Option<TrtConfig<'_>>,
        sampling: SamplingMode,
    ) -> Result<Self, String> {
        Self::load_impl(
            vision,
            weights,
            expected_sha256,
            device,
            trt,
            Some(sampling),
        )
    }

    fn load_impl(
        vision: &Path,
        weights: &Path,
        expected_sha256: &str,
        device: i32,
        trt: Option<TrtConfig<'_>>,
        sampling: Option<SamplingMode>,
    ) -> Result<Self, String> {
        if !cfg!(target_endian = "little") {
            return Err("PI0.5 requires little-endian BF16 weights".into());
        }
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Expected a complete weights SHA-256".into());
        }
        let file = File::open(weights).map_err(|e| e.to_string())?;
        // Read-only mmap, scoped to synchronous constructors. No borrowed
        // descriptor/name/shape pointer is kept by C++ after model creation.
        let mapped = unsafe { MmapOptions::new().map(&file) }.map_err(|e| e.to_string())?;
        let digest = format!("{:x}", Sha256::digest(&mapped));
        if digest != expected_sha256.to_ascii_lowercase() {
            return Err("PI0.5 weights SHA-256 differs".into());
        }
        let tensors = SafeTensors::deserialize(&mapped).map_err(|e| e.to_string())?;
        let mut entries = tensors.tensors();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let expected_count = if sampling == Some(SamplingMode::Snapflow1) {
            815
        } else {
            811
        };
        if entries.len() != expected_count {
            return Err(format!("Expected {expected_count} PI0.5 inference tensors"));
        }
        let expected_f32 = if sampling == Some(SamplingMode::Snapflow1) {
            126
        } else {
            0
        };
        if entries
            .iter()
            .filter(|(_, tensor)| tensor.dtype() == Dtype::F32)
            .count()
            != expected_f32
        {
            return Err("PI0.5 mixed-dtype tensor inventory differs".into());
        }
        let mut names = Vec::with_capacity(entries.len());
        let mut shapes = Vec::with_capacity(entries.len());
        for (name, tensor) in &entries {
            let allowed_dtype = if sampling == Some(SamplingMode::Snapflow1) {
                matches!(tensor.dtype(), Dtype::BF16 | Dtype::F32)
            } else {
                tensor.dtype() == Dtype::BF16
            };
            if !allowed_dtype || tensor.shape().is_empty() || tensor.shape().len() > 4 {
                return Err(format!("PI0.5 tensor dtype/rank differs: {name}"));
            }
            let elements = tensor
                .shape()
                .iter()
                .try_fold(1usize, |n, &d| if d == 0 { None } else { n.checked_mul(d) })
                .ok_or_else(|| format!("PI0.5 shape overflow/empty: {name}"))?;
            let element_bytes = if tensor.dtype() == Dtype::BF16 { 2 } else { 4 };
            if elements.checked_mul(element_bytes) != Some(tensor.data().len())
                || tensor.data().as_ptr() as usize % element_bytes != 0
            {
                return Err(format!("PI0.5 tensor bytes/alignment differ: {name}"));
            }
            names.push(CString::new(name.as_str()).map_err(|e| e.to_string())?);
            shapes.push(
                tensor
                    .shape()
                    .iter()
                    .map(|&d| i64::try_from(d))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?,
            );
        }
        let bf16_descriptors: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(i, (_, tensor))| Bf16Weight {
                name: names[i].as_ptr(),
                data: tensor.data().as_ptr().cast(),
                elements: tensor.data().len() / 2,
                shape: shapes[i].as_ptr(),
                rank: shapes[i].len(),
            })
            .collect();
        let descriptors: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(i, (_, tensor))| Weight {
                name: names[i].as_ptr(),
                data: tensor.data().as_ptr().cast(),
                elements: tensor.data().len() / if tensor.dtype() == Dtype::BF16 { 2 } else { 4 },
                shape: shapes[i].as_ptr(),
                rank: shapes[i].len(),
                dtype: if tensor.dtype() == Dtype::BF16 { 1 } else { 2 },
            })
            .collect();
        let artifact = CString::new(vision.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        let mut raw = std::ptr::null_mut();
        let status = if let Some(mode) = sampling {
            let native = mode.native()?;
            unsafe {
                pi05_model_create_configured(
                    artifact.as_ptr(),
                    device,
                    descriptors.as_ptr(),
                    descriptors.len(),
                    &native,
                    &mut raw,
                )
            }
        } else {
            unsafe {
                pi05_model_create(
                    artifact.as_ptr(),
                    device,
                    bf16_descriptors.as_ptr(),
                    bf16_descriptors.len(),
                    &mut raw,
                )
            }
        };
        if status != 0 {
            return Err(last_error());
        }
        let handle = NonNull::new(raw).ok_or("PI0.5 returned a null model")?;
        let configured_prefix = unsafe { pi05_model_prefix_tokens() };
        let max_valid_text_tokens = unsafe { pi05_model_max_valid_text_tokens() };
        if configured_prefix <= 0
            || max_valid_text_tokens <= 0
            || max_valid_text_tokens as usize > Self::TOKEN_COUNT
        {
            unsafe { pi05_model_destroy(handle.as_ptr()) };
            return Err("PI0.5 native text geometry is invalid".into());
        }
        if let Some(config) = trt {
            let configure = || -> Result<(), String> {
                let provider = CString::new(config.provider.as_os_str().as_bytes())
                    .map_err(|e| e.to_string())?;
                // Keep the exact verified provider mapped for process lifetime.
                // The helper's DT_NEEDED then resolves this already-loaded SONAME.
                if unsafe { dlopen(provider.as_ptr(), 2 | 0x100) }.is_null() {
                    let error = unsafe { dlerror() };
                    return Err(if error.is_null() {
                        "Cannot load bundled TensorRT provider".into()
                    } else {
                        unsafe { CStr::from_ptr(error) }
                            .to_string_lossy()
                            .into_owned()
                    });
                }
                if let Some(value) = config.vision {
                    if value.prefix_tokens != configured_prefix as usize {
                        return Err("PI0.5 vision TRT prefix geometry differs".into());
                    }
                    let helper = CString::new(value.helper.as_os_str().as_bytes())
                        .map_err(|e| e.to_string())?;
                    let engine = CString::new(value.engine.as_os_str().as_bytes())
                        .map_err(|e| e.to_string())?;
                    if unsafe {
                        pi05_model_configure_vision_trt(
                            handle.as_ptr(),
                            helper.as_ptr(),
                            engine.as_ptr(),
                        )
                    } != 0
                    {
                        return Err(last_error());
                    }
                }
                if let Some(value) = config.prefix {
                    if value.prefix_tokens != configured_prefix as usize {
                        return Err("PI0.5 prefix TRT geometry differs".into());
                    }
                    if value.layer_mask == 0 || value.layer_mask & !0x1ffff != 0 {
                        return Err(
                            "PI0.5 prefix TRT layer mask must contain only 17 layer bits".into(),
                        );
                    }
                    let helper = CString::new(value.helper.as_os_str().as_bytes())
                        .map_err(|e| e.to_string())?;
                    let engines = CString::new(value.engine_dir.as_os_str().as_bytes())
                        .map_err(|e| e.to_string())?;
                    if unsafe {
                        pi05_model_configure_prefix_trt(
                            handle.as_ptr(),
                            helper.as_ptr(),
                            engines.as_ptr(),
                            value.layer_mask,
                        )
                    } != 0
                    {
                        return Err(last_error());
                    }
                }
                Ok(())
            };
            if let Err(error) = configure() {
                unsafe { pi05_model_destroy(handle.as_ptr()) };
                return Err(error);
            }
        }
        Ok(Self {
            handle,
            weights_sha256: digest,
            prefix_tokens: configured_prefix as usize,
            max_valid_text_tokens: max_valid_text_tokens as usize,
            _thread_owner: PhantomData,
        })
    }

    pub fn prefix_tokens(&self) -> usize {
        self.prefix_tokens
    }

    pub fn max_valid_text_tokens(&self) -> usize {
        self.max_valid_text_tokens
    }

    pub fn forward(
        &mut self,
        images: &[f32],
        tokens: &[i32],
        mask: &[u8],
        noise: &[f32],
    ) -> Result<Vec<f32>, String> {
        if images.len() != Self::IMAGE_ELEMENTS
            || tokens.len() != Self::TOKEN_COUNT
            || mask.len() != Self::TOKEN_COUNT
            || noise.len() != Self::ACTION_ELEMENTS
        {
            return Err("PI0.5 prepared input shape differs".into());
        }
        let mut output = vec![0.; Self::ACTION_ELEMENTS];
        if unsafe {
            pi05_model_forward(
                self.handle.as_ptr(),
                images.as_ptr(),
                images.len(),
                tokens.as_ptr(),
                mask.as_ptr(),
                tokens.len(),
                noise.as_ptr(),
                noise.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        } != 0
        {
            return Err(last_error());
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite PI0.5 normalized action".into());
        }
        Ok(output)
    }
}
impl Drop for Model {
    fn drop(&mut self) {
        if unsafe { pi05_model_destroy(self.handle.as_ptr()) } != 0 {
            let _ = writeln!(
                std::io::stderr().lock(),
                "PI0.5 model destruction failed: {}",
                last_error()
            );
        }
    }
}
