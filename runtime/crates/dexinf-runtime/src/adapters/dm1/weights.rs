//! Linux keeps the verified snapshot alive only while native weights are loaded.
use anyhow::{Context, Result};
use std::{
    fs::File,
    io,
    os::fd::{AsRawFd, FromRawFd},
};

pub(super) fn snapshot() -> Result<File> {
    // SAFETY: The name is NUL-terminated. A successful syscall returns a fresh fd.
    let fd = unsafe {
        libc::memfd_create(
            c"dexinf-dm1".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error()).context("creating DM1 weight snapshot");
    }
    // SAFETY: Only this File owns the new descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

pub(super) fn seal(file: &File) -> Result<()> {
    let flags = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
    // SAFETY: F_ADD_SEALS takes a live fd and an integer bit mask.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, flags) } < 0 {
        return Err(io::Error::last_os_error()).context("sealing DM1 weight snapshot");
    }
    Ok(())
}

#[test]
fn seal_prevents_writes_and_truncation() {
    use std::io::Write;
    use std::os::unix::fs::FileExt;
    let mut file = snapshot().unwrap();
    file.write_all(b"input").unwrap();
    seal(&file).unwrap();
    assert!(file.write_at(b"x", 0).is_err());
    assert!(file.set_len(0).is_err());
    assert!(file.set_len(24).is_err());
    let mut buf = [0; 5];
    file.read_exact_at(&mut buf, 0).unwrap();
    assert_eq!(&buf, b"input");
}
