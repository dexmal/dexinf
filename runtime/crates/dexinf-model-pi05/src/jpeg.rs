use std::ffi::{CStr, c_char, c_int};
unsafe extern "C" {
    fn pi05_decode_jpeg(
        input: *const u8,
        bytes: usize,
        output: *mut u8,
        elements: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
}
pub fn decode(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut output = vec![0; 224 * 224 * 3];
    let mut error = [0 as c_char; 2048];
    if unsafe {
        pi05_decode_jpeg(
            bytes.as_ptr(),
            bytes.len(),
            output.as_mut_ptr(),
            output.len(),
            error.as_mut_ptr(),
            error.len(),
        )
    } != 0
    {
        return Err(unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_string_lossy()
            .into_owned());
    }
    Ok(output)
}
