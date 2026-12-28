//! The C ABI is defined in runtime/native/dm1/abi.h.
use super::{
    contract::{Config, LIBRARY},
    input::{MAX_HISTORY, RGB_BYTES},
    prompt::Prompt,
};
use crate::bundle::Bundle;
use anyhow::{Context, Result, bail, ensure};
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    os::fd::AsRawFd,
    ptr::NonNull,
};

#[repr(C)]
struct Input {
    current: *const u8,
    history: *const u8,
    ids: *const i64,
    positions: *const i64,
    images: *const i64,
    videos: *const i64,
    frames: i64,
    length: i64,
    image_count: i64,
    video_count: i64,
    visible: i64,
    suffix_pos: i64,
    seed: u64,
    draft: *const u32,
    draft_count: i64,
}

pub(super) struct VisionView<'a> {
    pub current: &'a [u8],
    pub history: &'a [u8],
    pub current_size: (usize, usize),
    pub image_size: (usize, usize),
    pub history_frames: usize,
    pub history_size: (usize, usize),
    pub video_size: (usize, usize),
}

#[repr(C)]
struct View {
    current: *const u8,
    history: *const u8,
    current_height: i64,
    current_width: i64,
    image_height: i64,
    image_width: i64,
    history_frames: i64,
    history_height: i64,
    history_width: i64,
    video_height: i64,
    video_width: i64,
}

impl TryFrom<&VisionView<'_>> for View {
    type Error = anyhow::Error;

    fn try_from(v: &VisionView<'_>) -> Result<Self> {
        let rgb_bytes = |frames: usize, (height, width): (usize, usize)| {
            height
                .checked_mul(width)?
                .checked_mul(3)?
                .checked_mul(frames)
        };
        ensure!(
            rgb_bytes(1, v.current_size) == Some(v.current.len())
                && rgb_bytes(v.history_frames, v.history_size) == Some(v.history.len())
                && v.history_frames <= MAX_HISTORY,
            "inconsistent DM1 view dimensions"
        );
        Ok(Self {
            current: v.current.as_ptr(),
            history: v.history.as_ptr(),
            current_height: v.current_size.0.try_into()?,
            current_width: v.current_size.1.try_into()?,
            image_height: v.image_size.0.try_into()?,
            image_width: v.image_size.1.try_into()?,
            history_frames: v.history_frames.try_into()?,
            history_height: v.history_size.0.try_into()?,
            history_width: v.history_size.1.try_into()?,
            video_height: v.video_size.0.try_into()?,
            video_width: v.video_size.1.try_into()?,
        })
    }
}

#[repr(C)]
struct InputV2 {
    base: Input,
    action_mask: u64,
    cot: i32,
    view_count: i32,
    views: *const View,
}

#[repr(C)]
pub(super) struct Output {
    pub actions: [f32; 3200],
    pub noise: [f32; 3200],
    tokens: [u32; 2560],
    count: u32,
}

impl Output {
    pub fn ids(&self) -> &[u32] {
        &self.tokens[..self.count as usize]
    }
}

type Create = unsafe extern "C" fn(
    c_int,
    *const c_char,
    c_int,
    c_int,
    c_int,
    *mut c_char,
    usize,
) -> *mut c_void;
type Infer =
    unsafe extern "C" fn(*mut c_void, *const Input, *mut Output, *mut c_char, usize) -> c_int;
type InferV2 =
    unsafe extern "C" fn(*mut c_void, *const InputV2, *mut Output, *mut c_char, usize) -> c_int;
type Destroy = unsafe extern "C" fn(*mut c_void);

struct Library(NonNull<c_void>);
impl Library {
    fn symbol(&self, name: &CStr) -> Result<NonNull<c_void>> {
        // SAFETY: The library handle is live and the symbol name is NUL terminated.
        NonNull::new(unsafe { libc::dlsym(self.0.as_ptr(), name.as_ptr()) })
            .with_context(|| format!("missing DM1 symbol {name:?}"))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: One close per successful dlopen, after the policy has been dropped.
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

/// CUDA ordinals here are the exact visible ordinals passed to the TP engine.
pub(super) fn gpu_uuids(first: usize, tp: usize) -> Result<Vec<[u8; 16]>> {
    // SAFETY: CUDA's driver ABI uses int device handles and a 16-byte CUuuid.
    // The driver is live for every symbol call, and no device context is created.
    unsafe {
        let driver = Library(
            NonNull::new(libc::dlopen(
                c"libcuda.so.1".as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
            ))
            .context("cannot open CUDA driver")?,
        );
        let init = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32) -> c_int>(
            driver.symbol(c"cuInit")?.as_ptr(),
        );
        let get = std::mem::transmute::<
            *mut c_void,
            unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
        >(driver.symbol(c"cuDeviceGet")?.as_ptr());
        let uuid = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut u8, c_int) -> c_int>(
            driver.symbol(c"cuDeviceGetUuid_v2")?.as_ptr(),
        );
        ensure!(init(0) == 0, "cannot initialize CUDA driver");
        let mut devices = Vec::with_capacity(tp);
        for rank in 0..tp {
            let mut handle = 0;
            let mut bytes = [0u8; 16];
            let ordinal = first
                .checked_add(rank)
                .context("invalid DM1 device ordinal")?
                .try_into()?;
            ensure!(
                get(&mut handle, ordinal) == 0 && uuid(bytes.as_mut_ptr(), handle) == 0,
                "cannot resolve UUID of DM1 device {ordinal}"
            );
            devices.push(bytes);
        }
        Ok(devices)
    }
}

pub(super) struct Policy {
    _library: Library,
    handle: NonNull<c_void>,
    infer: Infer,
    infer_v2: Option<InferV2>,
    destroy: Destroy,
}

// SAFETY: A session has a single owner. Native calls bind their own CUDA device and stream.
unsafe impl Send for Policy {}

impl Drop for Policy {
    fn drop(&mut self) {
        // SAFETY: This is the unique owner of the handle returned by create_v1.
        unsafe { (self.destroy)(self.handle.as_ptr()) };
    }
}

impl Policy {
    pub(super) fn load(
        bundle: &Bundle,
        cfg: &Config,
        first: usize,
        target: &str,
        flash: bool,
    ) -> Result<Self> {
        let path = CString::new(bundle.file(LIBRARY)?.as_os_str().as_encoded_bytes())?;
        let target = CString::new(target)?;
        let weights = cfg.verify_weights()?;
        let mut error = [0 as c_char; 2048];
        // SAFETY: Only the inventory-checked bundle library is loaded. Versioned functions
        // match abi.h. NODELETE keeps CUDA and LibTorch TLS destructors valid at exit.
        unsafe {
            let raw = libc::dlopen(
                path.as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
            );
            let Some(raw) = NonNull::new(raw) else {
                let reason = libc::dlerror();
                ensure!(!reason.is_null(), "cannot load DM1 native library");
                bail!(
                    "cannot load DM1 native library: {}",
                    CStr::from_ptr(reason).to_string_lossy()
                );
            };
            let lib = Library(raw);
            let version = std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                lib.symbol(c"dexinf_dm1_abi_version_v1")?.as_ptr(),
            );
            ensure!(version() == 1, "unsupported DM1 native ABI version");
            let fleet_version = flash
                .then(|| lib.symbol(c"dexinf_dm1_abi_version_v2").ok())
                .flatten();
            let (create_symbol, infer_v2) = match fleet_version {
                Some(symbol) => {
                    let version = std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(
                        symbol.as_ptr(),
                    );
                    ensure!(version() == 2, "unsupported DM1 fleet native ABI version");
                    let infer = std::mem::transmute::<*mut c_void, InferV2>(
                        lib.symbol(c"dexinf_dm1_infer_v2")?.as_ptr(),
                    );
                    (c"dexinf_dm1_create_v2", Some(infer))
                }
                None => (c"dexinf_dm1_create_v1", None),
            };
            let create =
                std::mem::transmute::<*mut c_void, Create>(lib.symbol(create_symbol)?.as_ptr());
            let infer = std::mem::transmute::<*mut c_void, Infer>(
                lib.symbol(c"dexinf_dm1_infer_v1")?.as_ptr(),
            );
            let destroy = std::mem::transmute::<*mut c_void, Destroy>(
                lib.symbol(c"dexinf_dm1_destroy_v1")?.as_ptr(),
            );
            let raw = create(
                weights.as_raw_fd(),
                target.as_ptr(),
                first.try_into()?,
                cfg.tp_size.try_into()?,
                cfg.speculative_cot_k.into(),
                error.as_mut_ptr(),
                error.len(),
            );
            error[2047] = 0;
            let handle = NonNull::new(raw).with_context(|| {
                format!(
                    "DM1 initialization failed: {}",
                    CStr::from_ptr(error.as_ptr()).to_string_lossy()
                )
            })?;
            Ok(Self {
                _library: lib,
                handle,
                infer,
                infer_v2,
                destroy,
            })
        }
    }

    pub(super) fn supports_fleet(&self) -> bool {
        self.infer_v2.is_some()
    }

    pub(super) fn predict(
        &mut self,
        current: &[u8],
        history: &[u8],
        p: &Prompt,
        seed: u64,
        draft: &[u32],
    ) -> Result<Output> {
        let input = build_input(current, history, p, seed, draft, false)?;
        // SAFETY: The prompt and fixed RGB buffers stay live for this synchronous call.
        self.call(|model, output, error, cap| unsafe {
            (self.infer)(model, &input, output, error, cap)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_fleet(
        &mut self,
        current: &[u8],
        history: &[u8],
        views: &[VisionView<'_>],
        p: &Prompt,
        seed: u64,
        draft: &[u32],
        cot: bool,
        action_mask: u64,
    ) -> Result<Output> {
        let infer = self
            .infer_v2
            .context("DM1 fleet requires a native v2 bundle")?;
        ensure!(
            views.len() <= 4 && action_mask != 0 && (cot || draft.is_empty()),
            "invalid DM1 fleet request"
        );
        let views = views
            .iter()
            .map(View::try_from)
            .collect::<Result<Vec<_>>>()?;
        let input = InputV2 {
            base: build_input(current, history, p, seed, draft, !views.is_empty())?,
            action_mask,
            cot: i32::from(cot),
            view_count: views.len().try_into()?,
            views: views.as_ptr(),
        };
        // SAFETY: The prompt and all view buffers are borrowed for this synchronous call.
        self.call(|model, output, error, cap| unsafe { infer(model, &input, output, error, cap) })
    }

    fn call(
        &self,
        f: impl FnOnce(*mut c_void, *mut Output, *mut c_char, usize) -> c_int,
    ) -> Result<Output> {
        let mut output = Output {
            actions: [0.; 3200],
            noise: [0.; 3200],
            tokens: [0; 2560],
            count: 0,
        };
        let mut error = [0 as c_char; 2048];
        let rc = f(
            self.handle.as_ptr(),
            &mut output,
            error.as_mut_ptr(),
            error.len(),
        );
        error[2047] = 0;
        // SAFETY: The stack buffer is NUL-terminated.
        check_status(rc, unsafe { CStr::from_ptr(error.as_ptr()) })?;
        ensure!(
            output.count as usize <= output.tokens.len()
                && output.actions.iter().all(|v| v.is_finite()),
            "invalid native DM1 output"
        );
        Ok(output)
    }
}

fn build_input(
    current: &[u8],
    history: &[u8],
    p: &Prompt,
    seed: u64,
    draft: &[u32],
    variable_views: bool,
) -> Result<Input> {
    let length = p.ids.len();
    ensure!(
        variable_views
            || (current.len() == RGB_BYTES
                && history.len().is_multiple_of(RGB_BYTES)
                && history.len() <= MAX_HISTORY * RGB_BYTES),
        "inconsistent DM1 RGB dimensions"
    );
    ensure!(
        (1..=4096).contains(&length)
            && p.positions.len() == 3 * length
            && p.img_idx
                .iter()
                .chain(&p.vid_idx)
                .all(|i| (0..length as i64).contains(i))
            && draft.len() <= 2560,
        "inconsistent DM1 prompt dimensions"
    );
    Ok(Input {
        current: current.as_ptr(),
        history: history.as_ptr(),
        ids: p.ids.as_ptr(),
        positions: p.positions.as_ptr(),
        images: p.img_idx.as_ptr(),
        videos: p.vid_idx.as_ptr(),
        frames: (history.len() / RGB_BYTES) as i64,
        length: length as i64,
        image_count: p.img_idx.len() as i64,
        video_count: p.vid_idx.len() as i64,
        visible: p.visible,
        suffix_pos: p.suffix_pos,
        seed,
        draft: draft.as_ptr(),
        draft_count: draft.len() as i64,
    })
}

fn check_status(rc: c_int, error: &CStr) -> Result<()> {
    match rc {
        0 => Ok(()),
        1 => Err(crate::factory::IncompleteModelResponse.into()),
        _ => bail!("DM1 inference failed: {}", error.to_string_lossy()),
    }
}

#[test]
fn only_truncated_generation_is_recoverable() {
    assert!(check_status(0, c"").is_ok());
    for rc in [1, -1, 2] {
        let err = check_status(rc, c"test").unwrap_err();
        assert_eq!(err.is::<crate::factory::IncompleteModelResponse>(), rc == 1);
    }
}
