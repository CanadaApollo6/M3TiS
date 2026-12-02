//! Hardened `dir_fd`-pinned POSIX private cache directory and atomic staging helpers.
//!
//! Shared by `prefix_disk` (`M3TISPFX` v2) and `weight_cache` (`M3TISWGT` v1) so both stores
//! enforce identical owner-only (`0700`/`0600`), symlink-safe (`O_NOFOLLOW`/`O_PATH`), non-blocking
//! (`O_NONBLOCK`), and `flock`-coordinated invariants.

use crate::prefix_disk::StreamingHasher;
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
unsafe extern "C" {
    pub(crate) fn flock(fd: i32, operation: i32) -> i32;
    pub(crate) fn geteuid() -> u32;
    fn openat(dirfd: i32, pathname: *const std::ffi::c_char, flags: i32, ...) -> i32;
    fn unlinkat(dirfd: i32, pathname: *const std::ffi::c_char, flags: i32) -> i32;
    fn renameat(
        olddirfd: i32,
        oldpath: *const std::ffi::c_char,
        newdirfd: i32,
        newpath: *const std::ffi::c_char,
    ) -> i32;
}

#[cfg(unix)]
pub(crate) const LOCK_EX: i32 = 2;
#[cfg(unix)]
pub(crate) const LOCK_NB: i32 = 4;
#[cfg(unix)]
pub(crate) const LOCK_UN: i32 = 8;

#[cfg(target_os = "linux")]
pub(crate) const O_RDONLY: i32 = 0;
#[cfg(target_os = "linux")]
pub(crate) const O_RDWR: i32 = 2;
#[cfg(target_os = "linux")]
pub(crate) const O_CREAT: i32 = 0o100;
#[cfg(target_os = "linux")]
pub(crate) const O_EXCL: i32 = 0o200;
#[cfg(target_os = "linux")]
pub(crate) const O_NONBLOCK: i32 = 0o4000;
#[cfg(target_os = "linux")]
pub(crate) const O_CLOEXEC: i32 = 0o2000000;
#[cfg(target_os = "linux")]
const O_PATH: i32 = 0o10000000;
#[cfg(target_os = "linux")]
const AT_FDCWD: i32 = -100;
#[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
const O_DIRECTORY: i32 = 0o200000;
#[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
pub(crate) const O_DIRECT: i32 = 0o40000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_DIRECTORY: i32 = 0o40000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0o100000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
pub(crate) const O_DIRECT: i32 = 0o200000;
#[cfg(target_os = "linux")]
const ELOOP: i32 = 40;

pub(crate) static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) fn is_lower_hex(s: &str, exact_len: usize) -> bool {
    s.len() == exact_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(crate) fn is_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

pub(crate) fn validate_basename(name: &str) -> io::Result<CString> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid cache entry filename: {name:?}"),
        ));
    }
    CString::new(name).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "cache entry filename contains interior NUL byte",
        )
    })
}

pub(crate) fn openat_nofollow(
    dir_fd: RawFd,
    name: &str,
    flags: i32,
    mode: u32,
    label: &str,
) -> io::Result<File> {
    let cname = validate_basename(name)?;
    let fd = unsafe {
        openat(
            dir_fd,
            cname.as_ptr(),
            flags | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK,
            mode,
        )
    };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ELOOP) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{label} entry {name} must not be a symlink"),
            ));
        }
        return Err(err);
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

pub(crate) fn unlinkat_name(dir_fd: RawFd, name: &str) -> io::Result<()> {
    let cname = validate_basename(name)?;
    let rc = unsafe { unlinkat(dir_fd, cname.as_ptr(), 0) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(crate) fn renameat_name(dir_fd: RawFd, old_name: &str, new_name: &str) -> io::Result<()> {
    let cold = validate_basename(old_name)?;
    let cnew = validate_basename(new_name)?;
    let rc = unsafe { renameat(dir_fd, cold.as_ptr(), dir_fd, cnew.as_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(crate) fn stat_at_nofollow(
    dir_fd: RawFd,
    name: &str,
) -> io::Result<Option<fs::Metadata>> {
    let cname = validate_basename(name)?;
    let fd = unsafe { openat(dir_fd, cname.as_ptr(), O_PATH | O_NOFOLLOW | O_CLOEXEC, 0u32) };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::NotFound {
            return Ok(None);
        }
        return Err(err);
    }
    let f = unsafe { File::from_raw_fd(fd) };
    Ok(Some(f.metadata()?))
}

pub(crate) fn list_dir_names(dir_fd: RawFd) -> io::Result<Vec<String>> {
    let mut out = Vec::new();
    for ent in fs::read_dir(format!("/proc/self/fd/{dir_fd}"))? {
        let ent = ent?;
        if let Some(name) = ent.file_name().to_str() {
            out.push(name.to_owned());
        }
    }
    Ok(out)
}

pub(crate) fn validate_regular_private_file(file: &File, label: &str) -> io::Result<fs::Metadata> {
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{label} file must be a regular file"),
        ));
    }
    #[cfg(unix)]
    {
        let euid = unsafe { geteuid() };
        if meta.uid() != euid || (meta.permissions().mode() & 0o077) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{label} file has invalid ownership or permissions"),
            ));
        }
    }
    Ok(meta)
}

pub(crate) struct DirLock {
    file: File,
}

impl DirLock {
    pub(crate) fn acquire_at(dir_fd: RawFd, lock_name: &str, label: &str) -> io::Result<Self> {
        let file = openat_nofollow(dir_fd, lock_name, O_RDWR | O_CREAT, 0o600, label)?;
        validate_regular_private_file(&file, &format!("{label} lockfile"))?;
        #[cfg(unix)]
        loop {
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                break;
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        Ok(Self { file })
    }
}

impl Drop for DirLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

fn normalize_leaf_path(path: &Path) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    let mut b = path.as_os_str().as_bytes();
    loop {
        if b.len() > 1 && b.ends_with(b"/") {
            b = &b[..b.len() - 1];
        } else if b.len() > 2 && b.ends_with(b"/.") {
            b = &b[..b.len() - 2];
        } else {
            break;
        }
    }
    PathBuf::from(std::ffi::OsStr::from_bytes(b))
}

fn validate_os_basename(name: &std::ffi::OsStr) -> io::Result<CString> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes == b"." || bytes == b".." || bytes.contains(&b'/') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid cache directory basename",
        ));
    }
    CString::new(bytes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "cache directory basename contains interior NUL byte",
        )
    })
}

pub(crate) fn open_private_dir(dir: &Path, label: &str) -> io::Result<File> {
    use std::os::unix::ffi::OsStrExt;
    // Strip trailing `/` and `/.` so Linux pathname resolution never follows a symlinked final component.
    let clean = normalize_leaf_path(dir);
    let existed = match fs::symlink_metadata(&clean) {
        Ok(_) => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(e),
    };
    if !existed {
        let mut b = fs::DirBuilder::new();
        b.recursive(true).mode(0o700);
        b.create(&clean)?;
    }
    let dir_f = if let Some(leaf) = clean.file_name() {
        let parent = match clean.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let cparent = CString::new(parent.as_os_str().as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "cache parent path contains interior NUL byte",
            )
        })?;
        // Open parent with O_PATH so traverse-only (0o100/0o111) parent directories are accepted.
        let pfd = unsafe {
            openat(
                AT_FDCWD,
                cparent.as_ptr(),
                O_PATH | O_DIRECTORY | O_CLOEXEC,
                0u32,
            )
        };
        if pfd < 0 {
            return Err(io::Error::last_os_error());
        }
        let parent_f = unsafe { File::from_raw_fd(pfd) };
        let cname = validate_os_basename(leaf)?;
        let fd = unsafe {
            openat(
                parent_f.as_raw_fd(),
                cname.as_ptr(),
                O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC,
                0u32,
            )
        };
        if fd < 0 {
            let e = io::Error::last_os_error();
            let is_symlink_reject = e.raw_os_error() == Some(ELOOP)
                || (e.kind() == io::ErrorKind::NotADirectory
                    && fs::symlink_metadata(&clean).is_ok_and(|m| m.file_type().is_symlink()));
            if is_symlink_reject {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("{label} directory {} must not be a symlink", dir.display()),
                ));
            }
            return Err(e);
        }
        unsafe { File::from_raw_fd(fd) }
    } else {
        OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
            .open(&clean)
            .map_err(|e| {
                let is_symlink_reject = e.raw_os_error() == Some(ELOOP)
                    || (e.kind() == io::ErrorKind::NotADirectory
                        && fs::symlink_metadata(&clean)
                            .is_ok_and(|m| m.file_type().is_symlink()));
                if is_symlink_reject {
                    io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("{label} directory {} must not be a symlink", dir.display()),
                    )
                } else {
                    e
                }
            })?
    };
    let fd_meta = dir_f.metadata()?;
    if !fd_meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} path {} is not a directory", dir.display()),
        ));
    }
    #[cfg(unix)]
    {
        let euid = unsafe { geteuid() };
        if fd_meta.uid() != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{label} directory {} is owned by uid {}, expected {euid}",
                    dir.display(),
                    fd_meta.uid()
                ),
            ));
        }
    }
    let mode = fd_meta.permissions().mode() & 0o777;
    if (mode & 0o077) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "{label} directory {} has mode {:04o}; expected owner-only 0700 (use a dedicated private directory)",
                dir.display(),
                mode
            ),
        ));
    }
    Ok(dir_f)
}

fn random_staging_nonce() -> u128 {
    let mut bytes = [0u8; 16];
    if let Ok(mut f) = File::open("/dev/urandom") {
        if f.read_exact(&mut bytes).is_ok() {
            return u128::from_le_bytes(bytes);
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let addr = (&bytes as *const [u8; 16]) as usize as u64;
    let mut h1 = StreamingHasher::new();
    h1.update(&nanos.to_le_bytes());
    h1.update(&std::process::id().to_le_bytes());
    h1.update(&seq.to_le_bytes());
    h1.update(&addr.to_le_bytes());
    let lo = h1.finish();
    h1.update(&lo.to_le_bytes());
    let hi = h1.finish();
    ((hi as u128) << 64) | (lo as u128)
}

/// Create and exclusively `flock` a uniquely named staging file relative to `dir_fd` while
/// `DirLock` is held so abandoned-file reclamation can never race against a live writer file.
pub(crate) fn create_locked_tmp_file_under_dir_lock(
    dir_fd: RawFd,
    fname: &str,
    label: &str,
) -> io::Result<(String, File)> {
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nonce = random_staging_nonce();
        let tmp_name = format!(
            "{fname}.tmp.{}.{seq}.{nonce:032x}",
            std::process::id()
        );
        match openat_nofollow(dir_fd, &tmp_name, O_RDWR | O_CREAT | O_EXCL, 0o600, label) {
            Ok(f) => {
                #[cfg(unix)]
                loop {
                    let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX) };
                    if rc == 0 {
                        break;
                    }
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    let _ = unlinkat_name(dir_fd, &tmp_name);
                    return Err(err);
                }
                return Ok((tmp_name, f));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("failed to allocate unique {label} staging file"),
    ))
}

/// Try non-blocking exclusive `flock` on an abandoned staging file candidate; returns `true` iff acquired.
pub(crate) fn try_flock_ex_nb(file: &File) -> bool {
    #[cfg(unix)]
    unsafe {
        flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) == 0
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        true
    }
}
