//! Native SentencePiece wrapper with the pinned PI0.5 prompt cleaning rules.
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
    fn pi05_tokenizer_create(model: *const c_char, handle: *mut *mut c_void) -> c_int;
    fn pi05_tokenizer_encode(
        handle: *mut c_void,
        prompt: *const c_char,
        bytes: usize,
        tokens: *mut i32,
        mask: *mut u8,
        capacity: usize,
    ) -> c_int;
    fn pi05_tokenizer_destroy(handle: *mut c_void) -> c_int;
    fn pi05_tokenizer_last_error() -> *const c_char;
}
fn error() -> String {
    unsafe { CStr::from_ptr(pi05_tokenizer_last_error()) }
        .to_string_lossy()
        .into_owned()
}
pub struct Tokenizer {
    handle: NonNull<c_void>,
    _owner: PhantomData<Rc<()>>,
}
impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let path = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        let mut raw = std::ptr::null_mut();
        if unsafe { pi05_tokenizer_create(path.as_ptr(), &mut raw) } != 0 {
            return Err(error());
        }
        Ok(Self {
            handle: NonNull::new(raw).ok_or("Null PI0.5 tokenizer")?,
            _owner: PhantomData,
        })
    }
    pub fn encode(&mut self, prompt: &str) -> Result<([i32; 200], [u8; 200]), String> {
        // Python str.strip also treats U+001C..U+001F as whitespace.
        let cleaned = prompt
            .trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
            .replace('_', " ")
            .replace('\n', " ");
        let mut tokens = [0; 200];
        let mut mask = [0; 200];
        if unsafe {
            pi05_tokenizer_encode(
                self.handle.as_ptr(),
                cleaned.as_ptr().cast(),
                cleaned.len(),
                tokens.as_mut_ptr(),
                mask.as_mut_ptr(),
                200,
            )
        } != 0
        {
            return Err(error());
        }
        Ok((tokens, mask))
    }
}
impl Drop for Tokenizer {
    fn drop(&mut self) {
        if unsafe { pi05_tokenizer_destroy(self.handle.as_ptr()) } != 0 {
            let _ = writeln!(
                std::io::stderr().lock(),
                "PI0.5 tokenizer destruction failed: {}",
                error()
            );
        }
    }
}
