use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    io::Write,
    marker::PhantomData,
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::NonNull,
    rc::Rc,
};

unsafe extern "C" {
    fn pi05_vision_create(
        artifact: *const c_char,
        device: c_int,
        handle: *mut *mut c_void,
    ) -> c_int;
    fn pi05_vision_forward(
        handle: *mut c_void,
        image: *const f32,
        image_elements: usize,
        output: *mut u16,
        output_elements: usize,
    ) -> c_int;
    fn pi05_vision_destroy(handle: *mut c_void) -> c_int;
    fn pi05_vision_last_error() -> *const c_char;
}

fn last_error() -> String {
    // Copy immediately: the native TLS buffer changes on the next ABI call.
    unsafe { CStr::from_ptr(pi05_vision_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Owns a vision handle on its creating thread; deliberately neither Send nor Sync.
///
/// ```compile_fail
/// use dexinf_model_pi05::vision::Vision;
/// fn requires_send<T: Send>() {}
/// requires_send::<Vision>();
/// ```
/// ```compile_fail
/// use dexinf_model_pi05::vision::Vision;
/// fn requires_sync<T: Sync>() {}
/// requires_sync::<Vision>();
/// ```
pub struct Vision {
    handle: NonNull<c_void>,
    _thread_owner: PhantomData<Rc<()>>,
}

impl Vision {
    pub const IMAGE_ELEMENTS: usize = 3 * 224 * 224;
    pub const OUTPUT_ELEMENTS: usize = 256 * 2048;

    pub fn load(artifact: &Path, device: i32) -> Result<Self, String> {
        let path = CString::new(artifact.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        let mut handle = std::ptr::null_mut();
        if unsafe { pi05_vision_create(path.as_ptr(), device, &mut handle) } != 0 {
            return Err(last_error());
        }
        let handle = NonNull::new(handle).ok_or("PI0.5 vision returned a null handle")?;
        Ok(Self {
            handle,
            _thread_owner: PhantomData,
        })
    }

    /// Prepared CPU NCHW FP32 to CPU BF16 bits; this is a vision stage, not policy inference.
    pub fn forward(&mut self, image: &[f32]) -> Result<Vec<u16>, String> {
        if image.len() != Self::IMAGE_ELEMENTS || image.iter().any(|x| !x.is_finite()) {
            return Err("PI0.5 image must have 150528 finite FP32 elements".into());
        }
        let mut output = vec![0; Self::OUTPUT_ELEMENTS];
        if unsafe {
            pi05_vision_forward(
                self.handle.as_ptr(),
                image.as_ptr(),
                image.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        } != 0
        {
            return Err(last_error());
        }
        Ok(output)
    }
}

impl Drop for Vision {
    fn drop(&mut self) {
        if unsafe { pi05_vision_destroy(self.handle.as_ptr()) } != 0 {
            // Never unwind in Drop; !Send/!Sync prevents the ordinary wrong-thread case.
            let _ = writeln!(
                std::io::stderr().lock(),
                "PI0.5 vision destruction failed: {}",
                last_error()
            );
        }
    }
}
