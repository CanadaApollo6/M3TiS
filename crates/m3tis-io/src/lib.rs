//! Zero-thread, lock-free Linux Dual-Ring `io_uring` + `O_DIRECT` engine for M3TiS.
//!
//! Architecture:
//! - Single-owner design: `DualRingIo` owns two independent `IoRing` instances (`demand` and
//!   `prefetch`) using `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN` (or optional
//!   `IORING_SETUP_SQPOLL`). Zero host mutexes, zero worker thread spawns, zero ring contention.
//! - Direct zero-copy DMA from NVMe/dm-crypt straight into 4K-aligned CUDA pinned Host RAM
//!   (`cuMemHostAlloc`), with optional `IORING_REGISTER_BUFFERS` (`read_fixed`) to bypass
//!   per-I/O kernel `pin_user_pages` overhead.
//! - Tracks live NVMe bandwidth EMA (`bw_gbps_ema`) so callers auto-tune speculative prefetch
//!   depth `P = floor(gpu_window_s * bw_bytes_per_s / expert_bytes)` dynamically.

use std::ffi::{CString, c_int, c_uint, c_void};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const SECTOR_BYTES: usize = 4096;
pub const MAX_BATCH_SQES: usize = 256;
pub const MAX_WRITE_INFLIGHT: usize = 4;

const AT_FDCWD: RawFd = -100;
const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;
const O_DIRECT: c_int = 0x4000;
const F_DUPFD_CLOEXEC: c_int = 1030;

#[repr(C)]
struct M3tisUring {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn open(path: *const std::ffi::c_char, oflag: c_int, ...) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;

    fn m3tis_open_rw_at(dir_fd: c_int, path: *const std::ffi::c_char, create: c_int) -> c_int;
    fn m3tis_open_tmp_rw_at(dir_fd: c_int) -> c_int;
    fn m3tis_unlink_at(dir_fd: c_int, name: *const std::ffi::c_char) -> c_int;
    fn m3tis_try_set_nocow(fd: c_int) -> c_int;
    fn m3tis_probe_direct(fd: c_int) -> c_int;
    fn m3tis_disable_direct(fd: c_int) -> c_int;
    fn m3tis_is_tmpfs(fd: c_int) -> c_int;
    fn m3tis_fallocate_or_set_len(fd: c_int, len: i64) -> c_int;
    fn geteuid() -> u32;

    fn m3tis_uring_init_flags(entries: c_uint, want_sqpoll: c_int, single_issuer: c_int, out_errno: *mut c_int) -> *mut M3tisUring;
    fn m3tis_uring_cancel_all(h: *mut M3tisUring, user_data: u64) -> c_int;
    fn m3tis_uring_cancel_one(h: *mut M3tisUring, target_ud: u64, cancel_ud: u64) -> c_int;
    fn m3tis_uring_is_sqpoll(h: *const M3tisUring) -> c_int;
    fn m3tis_uring_destroy(h: *mut M3tisUring);
    fn m3tis_uring_register_buffers(
        h: *mut M3tisUring,
        ptrs: *const *mut c_void,
        lens: *const usize,
        count: c_uint,
    ) -> c_int;
    fn m3tis_uring_queue_read_prio(
        h: *mut M3tisUring,
        fd: c_int,
        buf: *mut c_void,
        len: c_uint,
        offset: u64,
        user_data: u64,
        fixed_buf_idx: c_int,
        ioprio: u16,
    ) -> c_int;
    fn m3tis_uring_queue_write_prio(
        h: *mut M3tisUring,
        fd: c_int,
        buf: *const c_void,
        len: c_uint,
        offset: u64,
        user_data: u64,
        fixed_buf_idx: c_int,
        ioprio: u16,
    ) -> c_int;
    fn m3tis_uring_queue_fsync(h: *mut M3tisUring, fd: c_int, user_data: u64, datasync: c_int) -> c_int;
    fn m3tis_uring_sq_ready(h: *const M3tisUring) -> c_uint;
    fn m3tis_uring_submit(h: *mut M3tisUring) -> c_int;
    fn m3tis_uring_submit_and_wait(h: *mut M3tisUring, wait_nr: c_uint) -> c_int;
    fn m3tis_uring_reap(
        h: *mut M3tisUring,
        out_ud: *mut u64,
        out_res: *mut i32,
        max_cqes: c_uint,
        wait_nr: c_uint,
    ) -> c_int;
    fn m3tis_uring_reap_timeout(
        h: *mut M3tisUring,
        out_ud: *mut u64,
        out_res: *mut i32,
        max_cqes: c_uint,
        wait_nr: c_uint,
        timeout_ns: u64,
    ) -> c_int;
}

fn checked_rc(rc: c_int) -> io::Result<c_int> {
    if rc < 0 { Err(io::Error::from_raw_os_error(-rc)) } else { Ok(rc) }
}

/// Set NOCOW while the file is empty. Unsupported filesystems return false.
pub fn try_set_nocow(fd: RawFd) -> io::Result<bool> {
    checked_rc(unsafe { m3tis_try_set_nocow(fd) }).map(|rc| rc != 0)
}

/// Enable O_DIRECT and check it with an aligned read on this descriptor.
pub fn probe_direct(fd: RawFd) -> io::Result<bool> {
    checked_rc(unsafe { m3tis_probe_direct(fd) }).map(|rc| rc != 0)
}

/// Linux tmpfs may accept O_DIRECT even though it keeps the file in memory.
pub fn is_tmpfs(fd: RawFd) -> io::Result<bool> {
    checked_rc(unsafe { m3tis_is_tmpfs(fd) }).map(|rc| rc != 0)
}

/// Restore buffered writes on an open descriptor after probing direct I/O.
pub fn disable_direct(fd: RawFd) -> io::Result<()> {
    checked_rc(unsafe { m3tis_disable_direct(fd) }).map(|_| ())
}

/// Reserve at least `len` bytes, extending the file if allocation is unsupported.
pub fn fallocate_or_set_len(fd: RawFd, len: u64) -> io::Result<()> {
    let len =
        i64::try_from(len).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file too large"))?;
    checked_rc(unsafe { m3tis_fallocate_or_set_len(fd, len) }).map(|_| ())
}

// mountinfo octal-escapes whitespace and backslashes, including in non-UTF-8 paths.
fn mount_path(field: &[u8]) -> PathBuf {
    let mut bytes = Vec::with_capacity(field.len());
    let mut i = 0;
    while i < field.len() {
        if field[i] == b'\\'
            && let Some(digits) = field.get(i + 1..i + 4)
            && digits[0] <= b'3'
            && digits.iter().all(|b| (b'0'..=b'7').contains(b))
        {
            bytes.push((digits[0] - b'0') * 64 + (digits[1] - b'0') * 8 + (digits[2] - b'0'));
            i += 4;
        } else {
            bytes.push(field[i]);
            i += 1;
        }
    }
    PathBuf::from(std::ffi::OsStr::from_bytes(&bytes))
}

fn mounted_device(path: &Path) -> Option<u64> {
    let path = path.canonicalize().ok()?;
    let mounts = std::fs::read("/proc/self/mountinfo").ok()?;
    let (_, source) = mounts
        .split(|&b| b == b'\n')
        .filter_map(|line| {
            let mut fields = line.split(|&b| b == b' ');
            let mount = mount_path(fields.nth(4)?);
            if !path.starts_with(&mount) {
                return None;
            }
            fields.find(|&f| f == b"-")?;
            Some((mount, mount_path(fields.nth(1)?)))
        })
        .max_by_key(|(mount, _)| mount.as_os_str().len())?;
    if !source.starts_with("/dev") {
        return None;
    }
    let meta = source.metadata().ok()?;
    meta.file_type().is_block_device().then(|| meta.rdev())
}

/// Physical block device and its active Linux queue scheduler.
pub fn backing_scheduler_for_path(path: &Path) -> Option<(String, String)> {
    // Linux dev_t splits each number into low and high bits (sys/sysmacros.h).
    let major = |dev: u64| ((dev >> 8) & 0xfff) | ((dev >> 32) & 0xfffff000);
    let mut dev = path.metadata().ok()?.dev();
    if major(dev) == 0 {
        dev = mounted_device(path)?;
    }
    let minor = (dev & 0xff) | ((dev >> 12) & 0xffffff00);
    let mut device = PathBuf::from(format!("/sys/dev/block/{}:{minor}", major(dev))).canonicalize().ok()?;
    loop {
        if device.join("partition").exists() {
            device.pop();
            continue;
        }
        // Follow the physical queue behind a device-mapper volume.
        if let Some(slave) = std::fs::read_dir(device.join("slaves"))
            .ok()
            .and_then(|entries| entries.filter_map(Result::ok).map(|e| e.path()).min())
        {
            device = slave.canonicalize().ok()?;
            continue;
        }
        let queue = std::fs::read_to_string(device.join("queue/scheduler")).ok()?;
        let active = queue.split_whitespace().find_map(|s| s.strip_prefix('[')?.strip_suffix(']'))?;
        return Some((device.file_name()?.to_str()?.to_owned(), active.to_owned()));
    }
}

/// Owned file descriptor with aligned direct I/O when supported by the filesystem.
pub struct DirectFile {
    fd: RawFd,
    pub len: u64,
    pub direct: bool,
}

impl DirectFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let meta = std::fs::metadata(path)?;
        let len = meta.len();
        let cpath = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in path"))?;

        let mut fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC | O_DIRECT) };
        let mut direct = true;
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(22 /* EINVAL */) {
                direct = false;
                fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC) };
            } else {
                return Err(err);
            }
        }
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        // Probe one 4K aligned read to verify filesystem truly permits O_DIRECT.
        if direct && len >= SECTOR_BYTES as u64 {
            #[repr(align(4096))]
            struct Page([u8; SECTOR_BYTES]);
            let mut probe = Page([0u8; SECTOR_BYTES]);
            let n = unsafe { pread(fd, probe.0.as_mut_ptr() as *mut c_void, SECTOR_BYTES, 0) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(22 /* EINVAL */) {
                    unsafe { close(fd) };
                    direct = false;
                    fd = unsafe { open(cpath.as_ptr(), O_RDONLY | O_CLOEXEC) };
                    if fd < 0 {
                        return Err(io::Error::last_os_error());
                    }
                }
            }
        }
        Ok(Self { fd, len, direct })
    }

    /// Exclusively create a private backing file and reserve its sector-rounded capacity.
    /// If reservation fails after creation, the new file still exists.
    pub fn create_rw(path: &Path, prealloc_len: u64) -> io::Result<Self> {
        Self::rw_at(AT_FDCWD, path, true, prealloc_len, false)
    }

    pub fn open_rw(path: &Path) -> io::Result<Self> {
        Self::rw_at(AT_FDCWD, path, false, 0, false)
    }

    /// Open one private regular file beneath a caller-validated directory descriptor.
    /// Creation is exclusive. Serialize resizing of existing files under the directory lock.
    pub fn open_rw_at(dir_fd: RawFd, name: &str, create: bool, prealloc_len: u64) -> io::Result<Self> {
        Self::validate_name(dir_fd, name)?;
        Self::rw_at(dir_fd, Path::new(name), create, prealloc_len, true)
    }

    fn validate_name(dir_fd: RawFd, name: &str) -> io::Result<()> {
        if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\0']) || dir_fd < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected directory fd and basename"));
        }
        Ok(())
    }

    fn rounded_len(prealloc_len: u64) -> io::Result<u64> {
        prealloc_len
            .checked_next_multiple_of(SECTOR_BYTES as u64)
            .filter(|&n| n <= i64::MAX as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "backing file too large"))
    }

    /// Create anonymous backing storage in a caller-owned private directory.
    pub fn create_unlinked_rw_at(dir_fd: RawFd, fallback_name: &str, prealloc_len: u64) -> io::Result<Self> {
        Self::validate_name(dir_fd, fallback_name)?;
        let len = Self::rounded_len(prealloc_len)?;
        let file = match checked_rc(unsafe { m3tis_open_tmp_rw_at(dir_fd) }) {
            Ok(fd) => unsafe { File::from_raw_fd(fd) },
            Err(e) if matches!(e.raw_os_error(), Some(95 | 21 | 22 | 2)) => {
                let name = CString::new(fallback_name)?;
                let fd = unsafe { m3tis_open_rw_at(dir_fd, name.as_ptr(), 1) };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                let file = unsafe { File::from_raw_fd(fd) };
                checked_rc(unsafe { m3tis_unlink_at(dir_fd, name.as_ptr()) })?;
                file
            }
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        if meta.nlink() != 0 || meta.mode() & 0o7777 != 0o600 {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, "expected unlinked mode 0600 file"));
        }
        Self::prepare_rw(file, true, len, true)
    }

    fn rw_at(dir_fd: RawFd, path: &Path, create: bool, prealloc_len: u64, private: bool) -> io::Result<Self> {
        let len = Self::rounded_len(prealloc_len)?;
        let path = CString::new(path.as_os_str().as_bytes())?;
        let fd = unsafe { m3tis_open_rw_at(dir_fd, path.as_ptr(), create.into()) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Self::prepare_rw(unsafe { File::from_raw_fd(fd) }, create, len, private)
    }

    fn prepare_rw(file: File, create: bool, len: u64, private: bool) -> io::Result<Self> {
        let fd = file.as_raw_fd();
        let meta = file.metadata()?;
        if !meta.is_file() || (private && (meta.mode() & 0o077 != 0 || meta.uid() != unsafe { geteuid() })) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "invalid backing file type or permissions",
            ));
        }
        if create {
            try_set_nocow(fd)?;
        }
        fallocate_or_set_len(fd, len)?;
        let direct = probe_direct(fd)?;
        let len = file.metadata()?.len();
        Ok(Self { fd: file.into_raw_fd(), len, direct })
    }

    /// Open an independent `O_DIRECT` (with buffered fallback) descriptor referring to the exact
    /// same underlying inode as `src_fd` via `/proc/self/fd/<fd>`, immune to path or symlink swaps,
    /// and verify its `(dev, ino, len)` identity against `src_fd`.
    pub fn open_from_fd(src_fd: RawFd) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let proc_path = std::path::PathBuf::from(format!("/proc/self/fd/{src_fd}"));
        let expected = std::fs::metadata(&proc_path)?;
        let df = Self::open(&proc_path)?;
        let actual = std::fs::metadata(format!("/proc/self/fd/{}", df.fd))?;
        if actual.dev() != expected.dev()
            || actual.ino() != expected.ino()
            || actual.len() != expected.len()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "DirectFile::open_from_fd inode identity mismatch",
            ));
        }
        Ok(df)
    }

    #[inline]
    pub fn fd(&self) -> RawFd {
        self.fd
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        let dup_fd = unsafe { fcntl(self.fd, F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            fd: dup_fd,
            len: self.len,
            direct: self.direct,
        })
    }
}

impl Drop for DirectFile {
    fn drop(&mut self) {
        unsafe { close(self.fd) };
    }
}

/// One zero-copy 4K-aligned read request targeting pinned Host RAM.
#[derive(Debug, Clone, Copy)]
pub struct ReadOp {
    pub fd: RawFd,
    pub offset: u64,
    pub dst: *mut u8,
    pub len: usize,
    pub user_data: u64,
    /// Optional registered fixed-buffer index (`>= 0` uses `io_uring_prep_read_fixed`).
    pub fixed_buf_idx: i32,
}

/// A positional write from caller-owned memory. Buffered descriptors allow arbitrary lengths.
#[derive(Debug, Clone, Copy)]
pub struct WriteOp {
    pub fd: RawFd,
    pub offset: u64,
    pub src: *const u8,
    pub len: usize,
    pub user_data: u64,
    pub fixed_buf_idx: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoPriority {
    Default,
    CriticalRead,
    PrefetchRead,
    BackgroundWrite,
}

// Linux IOPRIO_PRIO_VALUE(class, level) reserves the top three bits for the class.
const RT: u16 = 1 << 13;
const BEST_EFFORT: u16 = 2 << 13;
const IDLE: u16 = 3 << 13;

impl IoPriority {
    fn requested(self) -> u16 {
        match self {
            Self::Default => 0,
            Self::CriticalRead => RT,
            Self::PrefetchRead => BEST_EFFORT | 4,
            Self::BackgroundWrite => IDLE,
        }
    }

    fn fallback(self, err: &io::Error) -> Option<u16> {
        match (self, err.raw_os_error()) {
            (Self::CriticalRead, Some(1 | 13)) => Some(BEST_EFFORT),
            (Self::BackgroundWrite, Some(1 | 13 | 22 | 95)) => Some(BEST_EFFORT | 7),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum Request {
    Read(ReadOp),
    Write(WriteOp),
    Fsync(RawFd, bool),
}

impl From<ReadOp> for Request {
    fn from(read: ReadOp) -> Self {
        Self::Read(read)
    }
}

impl From<WriteOp> for Request {
    fn from(write: WriteOp) -> Self {
        Self::Write(write)
    }
}

impl Request {
    fn user_data(self) -> u64 {
        match self {
            Self::Read(op) => op.user_data,
            Self::Write(op) => op.user_data,
            Self::Fsync(..) => 0,
        }
    }

    fn len(self) -> usize {
        match self {
            Self::Read(op) => op.len,
            Self::Write(op) => op.len,
            Self::Fsync(..) => 0,
        }
    }

    fn queue(self, ring: &IoRing, ud: u64) -> c_int {
        let fixed = |idx| if ring.registered_bufs { idx } else { -1 };
        unsafe {
            match self {
                Self::Read(op) => {
                    debug_assert_eq!(op.offset % SECTOR_BYTES as u64, 0);
                    debug_assert_eq!((op.dst as usize) % SECTOR_BYTES, 0);
                    debug_assert_eq!(op.len % SECTOR_BYTES, 0);
                    m3tis_uring_queue_read_prio(
                        ring.raw,
                        op.fd,
                        op.dst.cast(),
                        op.len as c_uint,
                        op.offset,
                        ud,
                        fixed(op.fixed_buf_idx),
                        ring.ioprio,
                    )
                }
                Self::Write(op) => m3tis_uring_queue_write_prio(
                    ring.raw,
                    op.fd,
                    op.src.cast(),
                    op.len as c_uint,
                    op.offset,
                    ud,
                    fixed(op.fixed_buf_idx),
                    ring.ioprio,
                ),
                Self::Fsync(fd, datasync) => m3tis_uring_queue_fsync(ring.raw, fd, ud, datasync.into()),
            }
        }
    }

    fn complete(self, res: i32) -> io::Result<()> {
        if res < 0 {
            return Err(io::Error::from_raw_os_error(-res));
        }
        if res as usize != self.len() {
            let (kind, name) = match self {
                Self::Read(_) => (io::ErrorKind::UnexpectedEof, "read"),
                Self::Write(_) => (io::ErrorKind::WriteZero, "write"),
                Self::Fsync(..) => (io::ErrorKind::InvalidData, "fsync"),
            };
            return Err(io::Error::new(
                kind,
                format!("short io_uring {name}: got {res} bytes, expected {}", self.len()),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct IoStats {
    pub bytes: u64,
    pub ops: u64,
    pub submissions: u64,
}

/// One dedicated Linux `io_uring` instance (single-owner, zero locks).
pub struct IoRing {
    raw: *mut M3tisUring,
    pub entries: u32,
    pub sqpoll: bool,
    pub registered_bufs: bool,
    single_issuer: bool,
    inflight_sqes: usize,
    inflight_ids: Vec<u64>,
    poisoned: bool,
    retired: bool,
    ioprio: u16,
    // Keep the request until its final CQE to validate length and retry EINTR.
    writes: Vec<WriteOp>,
}

#[derive(Clone, Copy)]
struct Deadline<'a> {
    at: Instant,
    should_abort: &'a dyn Fn() -> bool,
    message: &'static str,
}

impl Deadline<'_> {
    fn slice(self) -> io::Result<Duration> {
        let aborted = (self.should_abort)();
        let remaining = self.at.saturating_duration_since(Instant::now());
        if aborted || remaining.is_zero() {
            return Err(io::Error::new(io::ErrorKind::TimedOut, self.message));
        }
        Ok(remaining.min(Duration::from_millis(5)))
    }
}

impl IoRing {
    pub fn new(entries: u32, want_sqpoll: bool) -> io::Result<Self> {
        Self::new_with_priority(entries, want_sqpoll, IoPriority::Default)
    }

    pub fn new_with_priority(entries: u32, want_sqpoll: bool, priority: IoPriority) -> io::Result<Self> {
        Self::with_flags(entries, want_sqpoll, priority, true)
    }

    pub fn new_transferable_with_priority(entries: u32, want_sqpoll: bool, priority: IoPriority) -> io::Result<Self> {
        Self::with_flags(entries, want_sqpoll, priority, false)
    }

    fn with_flags(entries: u32, want_sqpoll: bool, priority: IoPriority, single_issuer: bool) -> io::Result<Self> {
        let mut err_no: c_int = 0;
        let raw = unsafe { m3tis_uring_init_flags(entries, want_sqpoll.into(), single_issuer.into(), &mut err_no) };
        if raw.is_null() {
            return Err(io::Error::from_raw_os_error(err_no));
        }
        let sqpoll = unsafe { m3tis_uring_is_sqpoll(raw) != 0 };
        let mut ring = Self {
            raw,
            entries,
            sqpoll,
            registered_bufs: false,
            single_issuer,
            inflight_sqes: 0,
            inflight_ids: Vec::with_capacity(MAX_BATCH_SQES),
            poisoned: false,
            retired: false,
            ioprio: priority.requested(),
            writes: Vec::new(),
        };
        if matches!(priority, IoPriority::CriticalRead | IoPriority::BackgroundWrite) {
            ring.probe_effective_ioprio(priority)?;
        }
        Ok(ring)
    }

    fn probe_effective_ioprio(&mut self, priority: IoPriority) -> io::Result<()> {
        // A NOP does not validate read/write priority. A zero-byte SQE on /dev/null
        // exercises the permission check without borrowing memory or changing a file.
        let probe = File::options().read(true).write(true).open("/dev/null")?;
        let fd = probe.as_raw_fd();
        let request = if priority == IoPriority::CriticalRead {
            Request::Read(ReadOp {
                fd,
                offset: 0,
                dst: std::ptr::null_mut(),
                len: 0,
                user_data: 0,
                fixed_buf_idx: -1,
            })
        } else {
            Request::Write(WriteOp {
                fd,
                offset: 0,
                src: std::ptr::null(),
                len: 0,
                user_data: 0,
                fixed_buf_idx: -1,
            })
        };
        if let Err((err, drained)) = self.batch_sync(&[request], &mut IoStats::default(), None) {
            self.ioprio = priority.fallback(&err).filter(|_| drained).ok_or(err)?;
            self.batch_sync(&[request], &mut IoStats::default(), None).map_err(|(e, _)| e)?;
        }
        Ok(())
    }

    pub fn effective_priority(&self) -> u16 {
        self.ioprio
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned || self.retired
    }

    #[inline]
    pub fn inflight_sqes(&self) -> usize {
        self.inflight_sqes
    }

    /// Register pinned host slab buffers with the kernel (`IORING_REGISTER_BUFFERS`) so `read_fixed`
    /// skips per-I/O `pin_user_pages` overhead. Note: Linux limits single iovec length to <= 1 GiB
    /// on older kernels; callers can chunk large slabs into <= 1 GiB registered buffers.
    pub fn register_buffers(&mut self, slices: &[(*mut u8, usize)]) -> io::Result<()> {
        if slices.is_empty() {
            return Ok(());
        }
        let ptrs: Vec<*mut c_void> = slices.iter().map(|&(p, _)| p as *mut c_void).collect();
        let lens: Vec<usize> = slices.iter().map(|&(_, l)| l).collect();
        let ret = unsafe {
            m3tis_uring_register_buffers(
                self.raw,
                ptrs.as_ptr(),
                lens.as_ptr(),
                slices.len() as c_uint,
            )
        };
        if ret < 0 {
            return Err(io::Error::from_raw_os_error(-ret));
        }
        self.registered_bufs = true;
        Ok(())
    }

    fn require_idle(&self) -> io::Result<()> {
        if self.is_poisoned() || self.inflight_sqes != 0 || self.sq_ready() != 0 {
            return Err(io::Error::other("io_uring ring busy or retired"));
        }
        Ok(())
    }

    fn capacity(&self) -> usize {
        (self.entries as usize).min(MAX_BATCH_SQES)
    }

    // Callers preflight capacity and ownership. Count each queued SQE even on
    // submit failure: the kernel may already have acquired its buffer.
    fn submit_requests<T: Copy + Into<Request>>(
        &mut self,
        ops: &[T],
        sync: bool,
        deadline: Option<Deadline<'_>>,
        stats: &mut IoStats,
    ) -> Result<usize, (io::Error, usize)> {
        if ops.iter().any(|&op| op.into().len() > i32::MAX as usize) {
            return Err((io::Error::new(io::ErrorKind::InvalidInput, "request exceeds CQE byte count"), 0));
        }
        for (i, &op) in ops.iter().enumerate() {
            let op = op.into();
            let ud = if sync { i as u64 } else { op.user_data() };
            let ret = op.queue(self, ud);
            if ret < 0 {
                self.poisoned |= i > 0;
                return Err((io::Error::from_raw_os_error(-ret), i));
            }
            self.inflight_sqes += 1;
            self.inflight_ids.push(ud);
        }
        let mut wait = sync && deadline.is_none();
        let mut stalls = 0;
        let mut retry_submit = false;
        while self.sq_ready() > 0 {
            // Waiting for one allows a partial submit to return before its suffix is submitted.
            let ret = loop {
                if retry_submit && let Some(limit) = deadline && let Err(e) = limit.slice() {
                    self.poisoned = true;
                    return Err((e, ops.len()));
                }
                retry_submit = true;
                let rc = unsafe {
                    if wait { m3tis_uring_submit_and_wait(self.raw, 1) } else { m3tis_uring_submit(self.raw) }
                };
                if rc != -4 { // EINTR
                    break rc;
                }
            };
            wait = false;
            if ret < 0 {
                self.poisoned = true;
                return Err((io::Error::from_raw_os_error(-ret), ops.len()));
            }
            if ret > 0 {
                stats.submissions += 1;
                stalls = 0;
            } else {
                stalls += 1;
                if stalls >= 64 && self.sq_ready() != 0 {
                    self.poisoned = true;
                    return Err((
                        io::Error::new(io::ErrorKind::WriteZero, "io_uring submission stalled"),
                        ops.len(),
                    ));
                }
            }
        }
        Ok(ops.len())
    }

    fn reap(
        &mut self,
        ud: &mut [u64],
        res: &mut [i32],
        wait_nr: u32,
        deadline: Option<Deadline<'_>>,
    ) -> io::Result<usize> {
        let cap = ud.len().min(res.len()).min(MAX_BATCH_SQES);
        let got = if let Some(limit) = deadline {
            let slice = limit.slice().inspect_err(|_| self.poisoned = true)?;
            unsafe {
                m3tis_uring_reap_timeout(
                    self.raw,
                    ud.as_mut_ptr(),
                    res.as_mut_ptr(),
                    cap as u32,
                    1,
                    slice.as_nanos() as u64,
                )
            }
        } else {
            unsafe { m3tis_uring_reap(self.raw, ud.as_mut_ptr(), res.as_mut_ptr(), cap as u32, wait_nr) }
        };
        if got < 0 || (deadline.is_none() && got == 0 && wait_nr > 0 && cap > 0) {
            self.poisoned = true;
            return Err(if got < 0 {
                io::Error::from_raw_os_error(-got)
            } else {
                io::Error::new(io::ErrorKind::UnexpectedEof, "missing io_uring completion")
            });
        }
        let n = got as usize;
        self.inflight_sqes = self.inflight_sqes.saturating_sub(n);
        for &id in &ud[..n] {
            if let Some(pos) = self.inflight_ids.iter().position(|&x| x == id) {
                self.inflight_ids.swap_remove(pos);
            }
        }
        Ok(n)
    }

    fn sync_chunk<T: Copy + Into<Request>>(
        &mut self,
        ops: &[T],
        stats: &mut IoStats,
        interrupted: &mut Vec<Request>,
        deadline: Option<Deadline<'_>>,
    ) -> Result<(), (io::Error, bool)> {
        if let Some(limit) = deadline {
            limit.slice().map_err(|e| (e, true))?;
        }
        self.submit_requests(ops, true, deadline, stats).map_err(|(e, n)| (e, n == 0))?;
        let mut ud = [0; MAX_BATCH_SQES];
        let mut res = [0; MAX_BATCH_SQES];
        let mut first_err = None;
        while self.inflight_sqes > 0 {
            let n = self.reap(&mut ud, &mut res, self.inflight_sqes as u32, deadline).map_err(|e| (e, false))?;
            for i in 0..n {
                let Some(&op) = ops.get(ud[i] as usize) else {
                    self.poisoned = true;
                    return Err((
                        io::Error::new(io::ErrorKind::InvalidData, "unknown io_uring completion"),
                        false,
                    ));
                };
                let op = op.into();
                match op.complete(res[i]) {
                    Ok(()) => {
                        stats.bytes += op.len() as u64;
                        stats.ops += 1;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => interrupted.push(op),
                    Err(e) => {
                        first_err.get_or_insert(e);
                    }
                }
            }
        }
        first_err.map_or(Ok(()), |e| Err((e, true)))
    }

    fn batch_sync<T: Copy + Into<Request>>(
        &mut self,
        ops: &[T],
        stats: &mut IoStats,
        deadline: Option<Deadline<'_>>,
    ) -> Result<(), (io::Error, bool)> {
        if ops.is_empty() {
            return Ok(());
        }
        self.require_idle().map_err(|e| (e, true))?;
        let mut interrupted = Vec::new();
        for chunk in ops.chunks(self.capacity()) {
            self.sync_chunk(chunk, stats, &mut interrupted, deadline)?;
            while let Some(retry) = interrupted.pop() {
                self.sync_chunk(&[retry], stats, &mut interrupted, deadline)?;
            }
        }
        Ok(())
    }

    /// Submit aligned demand reads and await every CQE. The error flag is true
    /// when none of this batch's targets can still be in use by the ring.
    pub fn read_batch_sync_checked(
        &mut self,
        ops: &[ReadOp],
        stats: &mut IoStats,
    ) -> Result<(), (io::Error, bool)> {
        self.batch_sync(ops, stats, None)
    }

    /// Submit aligned reads and wait until completion, abort, or the deadline.
    ///
    /// # Safety
    /// Every `ReadOp.dst` must be valid and writable for its length and exclusively owned
    /// by the ring until `Ok(())` or `Err((_, true))`. After `Err((_, false))` the kernel
    /// may still write unconfirmed destinations. Keep them exclusively available until the
    /// ring has been cancelled and reaped to zero in-flight SQEs, or retire the ring and
    /// retain those destinations indefinitely. If the abort callback panics, treat the
    /// batch as unconfirmed.
    pub unsafe fn read_batch_sync_until(
        &mut self,
        ops: &[ReadOp],
        stats: &mut IoStats,
        deadline: Instant,
        should_abort: impl Fn() -> bool,
    ) -> Result<(), (io::Error, bool)> {
        self.batch_sync(
            ops,
            stats,
            Some(Deadline {
                at: deadline,
                should_abort: &should_abort,
                message: "io_uring read aborted or timed out",
            }),
        )
    }

    /// Submit positional writes and verify every byte count before returning.
    ///
    /// # Safety
    /// Each source must be readable for its length and immutable through completion.
    /// On an error with a false drain flag, retain the affected sources.
    pub unsafe fn write_batch_sync_checked(
        &mut self,
        ops: &[WriteOp],
        stats: &mut IoStats,
    ) -> Result<(), (io::Error, bool)> {
        self.batch_sync(ops, stats, None)
    }

    pub fn fsync_sync(&mut self, fd: RawFd, datasync: bool) -> io::Result<()> {
        self.batch_sync(&[Request::Fsync(fd, datasync)], &mut IoStats::default(), None).map_err(|(e, _)| e)
    }

    /// Submit a batch of 4K-aligned reads and block until every SQE completes (demand path).
    pub fn read_batch_sync(&mut self, ops: &[ReadOp], stats: &mut IoStats) -> io::Result<()> {
        self.read_batch_sync_checked(ops, stats).map_err(|(e, _)| e)
    }

    /// Number of queued SQEs not yet consumed by the kernel.
    #[inline]
    pub fn sq_ready(&self) -> usize {
        unsafe { m3tis_uring_sq_ready(self.raw) as usize }
    }

    /// Submit an entire async read batch non-blocking. Requires an idle, clean ring
    /// (`!poisoned && inflight_sqes == 0 && sq_ready == 0`) so leftover SQEs or CQEs never bleed
    /// across batches. On failure, returns `(err, queued_sqes)` where `queued_sqes` is the number
    /// of SQEs published into the SQ ring.
    pub fn submit_async_checked(
        &mut self,
        ops: &[ReadOp],
        stats: &mut IoStats,
    ) -> Result<usize, (io::Error, usize)> {
        if ops.is_empty() {
            return Ok(0);
        }
        assert!(ops.len() <= self.capacity());
        self.require_idle().map_err(|e| (e, 0))?;
        self.submit_requests(ops, false, None, stats)
    }

    /// Append async writes with distinct in-flight IDs. `reap_async` checks their CQE lengths.
    /// On error the count includes every new SQE that may still refer to its source.
    ///
    /// # Safety
    /// Keep each source allocation readable and unchanged, and its descriptor open, until
    /// completion. An interrupted write can use both again during a subsequent reap.
    pub unsafe fn submit_write_async_checked(
        &mut self,
        ops: &[WriteOp],
        stats: &mut IoStats,
    ) -> Result<usize, (io::Error, usize)> {
        unsafe { self.submit_writes(ops, stats, None) }
    }

    unsafe fn submit_writes(
        &mut self,
        ops: &[WriteOp],
        stats: &mut IoStats,
        deadline: Option<Deadline<'_>>,
    ) -> Result<usize, (io::Error, usize)> {
        if ops.is_empty() {
            return Ok(0);
        }
        if self.is_poisoned()
            || self.sq_ready() != 0
            || self.writes.len() != self.inflight_sqes
            || ops.len() > self.capacity().saturating_sub(self.inflight_sqes)
        {
            return Err((io::Error::other("write ring busy or retired"), 0));
        }
        for (i, op) in ops.iter().enumerate() {
            if self.writes.iter().chain(&ops[..i]).any(|w| w.user_data == op.user_data) {
                return Err((io::Error::new(io::ErrorKind::InvalidInput, "duplicate in-flight write ID"), 0));
            }
        }
        let result = self.submit_requests(ops, false, deadline, stats);
        let queued = match &result {
            Ok(n) | Err((_, n)) => *n,
        };
        self.writes.extend_from_slice(&ops[..queued]);
        result
    }

    /// Submit up to `entries` reads NON-BLOCKING (returns in ~5 µs after `io_uring_enter`).
    pub fn submit_async(&mut self, ops: &[ReadOp], stats: &mut IoStats) -> io::Result<usize> {
        self.submit_async_checked(ops, stats).map_err(|(e, _)| e)
    }

    /// Reap completions from an async batch.
    /// `wait_nr = 0`: strictly non-blocking user-space CQ peek.
    /// A positive wait blocks when no completions are ready.
    /// For writes, an error may cover multiple reaped CQEs. Drain outstanding writes
    /// before releasing their sources. Transport errors can leave sources in flight.
    pub fn reap_async(
        &mut self,
        out_ud: &mut [u64],
        out_res: &mut [i32],
        wait_nr: u32,
        stats: &mut IoStats,
    ) -> io::Result<usize> {
        self.reap_async_until(out_ud, out_res, wait_nr, stats, None)
    }

    fn reap_async_until(
        &mut self,
        out_ud: &mut [u64],
        out_res: &mut [i32],
        wait_nr: u32,
        stats: &mut IoStats,
        deadline: Option<Deadline<'_>>,
    ) -> io::Result<usize> {
        loop {
            let wait = wait_nr.min(self.inflight_sqes as u32);
            let n = self.reap(out_ud, out_res, wait, deadline)?;
            if self.writes.is_empty() {
                if self.inflight_sqes == 0 && self.sq_ready() == 0 && !self.retired {
                    self.poisoned = false;
                }
                for &r in &out_res[..n] {
                    if r > 0 {
                        stats.bytes += r as u64;
                        stats.ops += 1;
                    }
                }
                return Ok(n);
            }
            let mut first_err = None;
            let mut completed = 0;
            let mut interrupted = Vec::new();
            for i in 0..n {
                let Some(idx) = self.writes.iter().position(|op| op.user_data == out_ud[i]) else {
                    self.poisoned = true;
                    first_err.get_or_insert(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "unknown write completion",
                    ));
                    continue;
                };
                let op = self.writes.swap_remove(idx);
                match Request::Write(op).complete(out_res[i]) {
                    Ok(()) => {
                        stats.bytes += op.len as u64;
                        stats.ops += 1;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                        interrupted.push(op);
                        continue;
                    }
                    Err(e) => {
                        first_err.get_or_insert(e);
                    }
                }
                out_ud[completed] = out_ud[i];
                out_res[completed] = out_res[i];
                completed += 1;
            }
            if let Some(e) = first_err {
                return Err(e);
            }
            if !interrupted.is_empty() {
                // These sources remain borrowed until a final CQE is returned.
                if let Some(limit) = deadline {
                    limit.slice().inspect_err(|_| self.poisoned = true)?;
                }
                unsafe { self.submit_writes(&interrupted, stats, deadline) }.map_err(|(e, _)| e)?;
            }
            if completed != 0 || wait_nr == 0 || n == 0 {
                return Ok(completed);
            }
        }
    }

    pub fn into_retired(self) -> RetiredIoRing {
        assert!(!self.single_issuer, "single-issuer ring cannot change threads");
        RetiredIoRing(self)
    }

    fn unused_cancel_id(&self) -> u64 {
        let mut id = u64::MAX;
        while self.inflight_ids.contains(&id) {
            id = id.wrapping_sub(1);
        }
        id
    }

    fn submit_remaining(&mut self) -> bool {
        let mut stalls = 0;
        while self.sq_ready() != 0 {
            match unsafe { m3tis_uring_submit(self.raw) } {
                -4 => {} // EINTR
                -11 | -16 | 0 => {
                    stalls += 1;
                    if stalls >= 64 {
                        return false;
                    }
                    std::thread::yield_now();
                }
                rc if rc < 0 => return false,
                _ => stalls = 0,
            }
        }
        true
    }

    /// Cancel and drain all in-flight SQEs on the owning thread, permanently retiring this ring.
    /// Returns `true` only when every in-flight operation has been reaped and its buffers
    /// are no longer referenced by the kernel.
    pub fn cancel_and_drain(&mut self) -> bool {
        self.retired = true;
        self.poisoned = true;
        self.cancel_and_drain_inner(true)
    }

    fn cancel_and_drain_inner(&mut self, try_cancel_all: bool) -> bool {
        let mut ids = [0; MAX_BATCH_SQES];
        let mut results = [0; MAX_BATCH_SQES];
        let mut need_per_id = !try_cancel_all;
        if try_cancel_all {
            let cancel_id = self.unused_cancel_id();
            let mut cancel_pending = false;
            while self.inflight_sqes != 0 {
                // A failed or partial submit may have left counted SQEs in the submission queue.
                if !self.submit_remaining() {
                    return false;
                }
                let rc = unsafe { m3tis_uring_cancel_all(self.raw, cancel_id) };
                if rc != -16 {
                    // Count the single-shot cancel SQE so all completions drain cleanly.
                    self.inflight_sqes += 1;
                    cancel_pending = true;
                    if (rc < 0 && rc != -4 && rc != -11) || !self.submit_remaining() {
                        return false;
                    }
                    break;
                }
                // No room for the cancel SQE yet.
                if self.reap(&mut ids[..1], &mut results[..1], 1, None).is_err() {
                    return false;
                }
            }
            while self.inflight_sqes != 0 {
                let Ok(n) = self.reap(&mut ids, &mut results, 1, None) else {
                    return false;
                };
                if cancel_pending {
                    for i in 0..n {
                        if ids[i] == cancel_id {
                            cancel_pending = false;
                            if results[i] == -22 {
                                // Linux < 5.19 rejects IORING_ASYNC_CANCEL_ALL|ANY with EINVAL.
                                need_per_id = true;
                            }
                        }
                    }
                    if need_per_id {
                        break;
                    }
                }
            }
        }
        if need_per_id && self.inflight_sqes != 0 {
            // Linux 5.5..5.18 fallback: cancel one outstanding request at a time by user_data
            // (flags = 0), waiting for an original completion with that ID before issuing another
            // cancel for the same ID so duplicate user_data requests cannot cancel the same op twice.
            while let Some(&target_ud) = self.inflight_ids.last() {
                if !self.submit_remaining() {
                    return false;
                }
                let count_before = self.inflight_ids.iter().filter(|&&id| id == target_ud).count();
                let cancel_id = self.unused_cancel_id();
                let rc = unsafe { m3tis_uring_cancel_one(self.raw, target_ud, cancel_id) };
                if rc == -16 {
                    if self.reap(&mut ids[..1], &mut results[..1], 1, None).is_err() {
                        return false;
                    }
                    continue;
                }
                self.inflight_sqes += 1;
                if (rc < 0 && rc != -4 && rc != -11) || !self.submit_remaining() {
                    return false;
                }
                let mut cancel_done = false;
                while self.inflight_sqes != 0 {
                    let Ok(n) = self.reap(&mut ids, &mut results, 1, None) else {
                        return false;
                    };
                    for &id in &ids[..n] {
                        if id == cancel_id {
                            cancel_done = true;
                        }
                    }
                    let count_now = self.inflight_ids.iter().filter(|&&id| id == target_ud).count();
                    if cancel_done && count_now < count_before {
                        break;
                    }
                }
            }
            while self.inflight_sqes != 0 {
                if self.reap(&mut ids, &mut results, 1, None).is_err() {
                    return false;
                }
            }
        }
        self.writes.clear();
        self.inflight_ids.clear();
        true
    }
}

/// Exclusive cleanup ownership of a ring created without the single-issuer flag.
pub struct RetiredIoRing(IoRing);

// SAFETY: construction checks the setup flags and consumes the only owner. Cleanup
// only cancels and reaps requests, never dereferencing or reusing the caller's buffers.
unsafe impl Send for RetiredIoRing {}

impl RetiredIoRing {
    /// On false, unconfirmed request buffers must stay allocated and untouched.
    pub fn cancel_and_drain(&mut self) -> bool {
        self.0.cancel_and_drain()
    }
}

impl Drop for IoRing {
    fn drop(&mut self) {
        unsafe { m3tis_uring_destroy(self.raw) };
    }
}

/// Dedicated background writes with a bounded queue and per-ID read-after-write barriers.
pub struct BoundedWriteRing {
    ring: IoRing,
    max_inflight: usize,
    stats: IoStats,
    // A failed completion must also fail later barriers for IDs already reaped.
    failure: Option<io::Error>,
}

impl BoundedWriteRing {
    pub fn new(entries: u32, max_inflight: usize) -> io::Result<Self> {
        let ring = IoRing::new_with_priority(entries, false, IoPriority::BackgroundWrite)?;
        Ok(Self::with_ring(ring, max_inflight))
    }

    pub fn new_transferable(entries: u32, max_inflight: usize) -> io::Result<Self> {
        let ring = IoRing::new_transferable_with_priority(entries, false, IoPriority::BackgroundWrite)?;
        Ok(Self::with_ring(ring, max_inflight))
    }

    fn with_ring(ring: IoRing, max_inflight: usize) -> Self {
        let max_inflight = max_inflight.clamp(1, MAX_WRITE_INFLIGHT.min(ring.capacity()));
        Self { ring, max_inflight, stats: IoStats::default(), failure: None }
    }

    pub fn stats(&self) -> IoStats {
        self.stats
    }
    pub fn inflight(&self) -> usize {
        self.ring.writes.len()
    }
    pub fn max_inflight(&self) -> usize {
        self.max_inflight
    }
    pub fn priority(&self) -> IoPriority {
        IoPriority::BackgroundWrite
    }

    fn copy_error(e: &io::Error) -> io::Error {
        match e.raw_os_error() {
            Some(errno) => io::Error::from_raw_os_error(errno),
            None => io::Error::new(e.kind(), e.to_string()),
        }
    }

    /// A write or barrier failed. Later completions cannot clear that failure.
    pub fn is_failed(&self) -> bool {
        self.failure.is_some()
    }

    fn status(&self) -> io::Result<()> {
        self.failure.as_ref().map_or(Ok(()), |e| Err(Self::copy_error(e)))
    }

    fn record_error(&mut self, e: io::Error) -> io::Error {
        self.failure.get_or_insert_with(|| Self::copy_error(&e));
        e
    }

    /// True while this write is unconfirmed. Use a barrier to check its result.
    pub fn is_pending(&self, id: u64) -> bool {
        self.ring.writes.iter().any(|op| op.user_data == id)
    }

    fn reap(&mut self, wait_nr: u32, deadline: Option<Deadline<'_>>) -> io::Result<usize> {
        let mut ids = [0; MAX_BATCH_SQES];
        let mut results = [0; MAX_BATCH_SQES];
        self.ring
            .reap_async_until(&mut ids, &mut results, wait_nr, &mut self.stats, deadline)
            .map_err(|e| self.record_error(e))
    }

    /// Wait for capacity, then submit one write without waiting for its completion.
    ///
    /// # Safety
    /// Keep the descriptor valid and the source readable and immutable until a successful
    /// barrier for this ID or a flush. After errors, flush outstanding work. If inflight()
    /// remains nonzero after flush fails, the kernel may still reference those sources.
    pub unsafe fn submit_or_drain(&mut self, op: WriteOp) -> io::Result<()> {
        self.status()?;
        if self.is_pending(op.user_data) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "duplicate in-flight write ID"));
        }
        if self.inflight() >= self.max_inflight {
            self.reap(1, None)?;
        }
        match unsafe { self.ring.submit_write_async_checked(&[op], &mut self.stats) } {
            Ok(_) => Ok(()),
            Err((e, _)) if !self.ring.is_poisoned() && e.kind() == io::ErrorKind::InvalidInput => Err(e),
            Err((e, _)) => Err(self.record_error(e)),
        }
    }

    pub fn reap_ready(&mut self) -> io::Result<usize> {
        self.status()?;
        self.reap(0, None)
    }

    /// Wait for a previously submitted ID. An already reaped successful write returns immediately.
    pub fn drain_until(&mut self, user_data: u64) -> io::Result<()> {
        self.status()?;
        while self.is_pending(user_data) {
            self.reap(1, None)?;
        }
        Ok(())
    }

    /// Retire the ring on timeout. Keep the sources of unconfirmed writes alive.
    pub fn drain_until_checked(
        &mut self,
        user_data: u64,
        deadline: Instant,
        should_abort: impl Fn() -> bool,
    ) -> io::Result<()> {
        self.status()?;
        let limit = Deadline {
            at: deadline,
            should_abort: &should_abort,
            message: "io_uring write aborted or timed out",
        };
        while self.is_pending(user_data) {
            self.reap(1, Some(limit))?;
        }
        Ok(())
    }

    /// Reap all writes, including siblings of a failed CQE. A transport failure retires
    /// the ring and leaves all unconfirmed sources counted by `inflight()`.
    pub fn flush(&mut self) -> io::Result<()> {
        while self.inflight() != 0 {
            let pending = self.inflight();
            // A failed submit can leave SQEs without a future CQE. Only peek on a retired ring.
            let wait = u32::from(!self.ring.is_poisoned());
            let _ = self.reap(wait, None);
            if self.ring.is_poisoned() && self.inflight() == pending {
                break;
            }
        }
        self.status()
    }

    pub fn into_retired(mut self) -> RetiredWriteRing {
        assert!(!self.ring.single_issuer, "single-issuer ring cannot change threads");
        self.ring.poisoned = true;
        RetiredWriteRing(self)
    }
}

/// Exclusive cleanup ownership of a transferable bounded writer.
pub struct RetiredWriteRing(BoundedWriteRing);

// SAFETY: like RetiredIoRing, the only exposed operation cancels and reaps on one owner.
unsafe impl Send for RetiredWriteRing {}

impl RetiredWriteRing {
    /// On false, unconfirmed write sources must stay allocated and untouched.
    pub fn cancel_and_drain(&mut self) -> bool {
        self.0.ring.cancel_and_drain()
    }
}

impl Drop for BoundedWriteRing {
    fn drop(&mut self) {
        if !self.ring.is_poisoned() {
            let _ = self.flush();
        }
    }
}

/// Dual-Ring async I/O engine (`demand` + `prefetch`) with live NVMe bandwidth EMA for
/// auto-scaling speculative prefetch depth `P = floor(gpu_window_s * bw_ema / expert_bytes)`.
pub struct DualRingIo {
    pub demand: IoRing,
    pub prefetch: IoRing,
    pub demand_stats: IoStats,
    pub prefetch_stats: IoStats,
    /// Exponential moving average of effective NVMe read bandwidth (bytes/sec).
    pub bw_bps_ema: f64,
}

impl DualRingIo {
    pub fn new(entries: u32, want_sqpoll: bool) -> io::Result<Self> {
        Self::with_priorities(entries, want_sqpoll, IoPriority::Default, IoPriority::Default)
    }

    pub fn new_prioritized(entries: u32, want_sqpoll: bool) -> io::Result<Self> {
        Self::with_priorities(entries, want_sqpoll, IoPriority::CriticalRead, IoPriority::PrefetchRead)
    }

    fn with_priorities(
        entries: u32,
        want_sqpoll: bool,
        demand: IoPriority,
        prefetch: IoPriority,
    ) -> io::Result<Self> {
        let demand = IoRing::new_with_priority(entries, want_sqpoll, demand)?;
        let prefetch = IoRing::new_with_priority(entries, want_sqpoll, prefetch)?;
        Ok(Self {
            demand,
            prefetch,
            demand_stats: IoStats::default(),
            prefetch_stats: IoStats::default(),
            bw_bps_ema: 6.0e9, // calibrated prior for 990 PRO LUKS2, updated live
        })
    }

    pub fn read_demand_checked(&mut self, ops: &[ReadOp]) -> Result<(), (io::Error, bool)> {
        if ops.is_empty() {
            return Ok(());
        }
        let b0 = self.demand_stats.bytes;
        let t0 = Instant::now();
        self.demand.read_batch_sync_checked(ops, &mut self.demand_stats)?;
        let dt = t0.elapsed().as_secs_f64();
        let read_b = self.demand_stats.bytes.saturating_sub(b0);
        if read_b >= 4 * 1024 * 1024 && dt > 1e-5 {
            let sample = (read_b as f64) / dt;
            self.bw_bps_ema = 0.85 * self.bw_bps_ema + 0.15 * sample;
        }
        Ok(())
    }

    pub fn read_demand(&mut self, ops: &[ReadOp]) -> io::Result<()> {
        self.read_demand_checked(ops).map_err(|(e, _)| e)
    }

    /// Compute optimal speculative prefetch count `P` matched to the measured GPU compute window `W`.
    pub fn optimal_prefetch_depth(&self, gpu_window_secs: f64, expert_bytes: usize, max_cap: usize) -> usize {
        if gpu_window_secs <= 0.0 || expert_bytes == 0 || max_cap == 0 {
            return 0;
        }
        let est = (gpu_window_secs * self.bw_bps_ema / (expert_bytes as f64)).floor() as usize;
        est.clamp(1, max_cap)
    }
}

#[cfg(test)]
#[path = "../tests/support/backing.rs"]
mod backing_test;

#[cfg(test)]
mod tests {
    use super::backing_test::{assert_nocow_uncompressed, compress_directory, resident_pages};
    use super::*;
    use std::io::Write;

    use std::os::unix::fs::{FileExt, PermissionsExt};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(parent: &Path) -> Self {
            static SEQUENCE: AtomicU64 = AtomicU64::new(0);
            let path = parent.join(format!(
                "m3tis-write-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    fn backing_dir() -> TestDir {
        let parent = std::env::var_os("M3TIS_NVME_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::current_exe().unwrap().parent().unwrap().to_owned());
        TestDir::new(&parent)
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[repr(align(4096))]
    struct Page([u8; SECTOR_BYTES]);

    fn write_op(fd: RawFd, src: &[u8], offset: u64, user_data: u64) -> WriteOp {
        WriteOp { fd, offset, src: src.as_ptr(), len: src.len(), user_data, fixed_buf_idx: -1 }
    }

    fn read_op(fd: RawFd, dst: &mut Page, offset: u64) -> ReadOp {
        ReadOp { fd, offset, dst: dst.0.as_mut_ptr(), len: SECTOR_BYTES, user_data: 37, fixed_buf_idx: -1 }
    }

    #[test]
    fn priority_probe_matches_real_read_and_write_permissions() {
        let mut raw = IoRing::new(4, false).unwrap();
        assert_eq!(raw.effective_priority(), 0);
        let default = DualRingIo::new(4, false).unwrap();
        assert_eq!((default.demand.effective_priority(), default.prefetch.effective_priority()), (0, 0));
        let rings = DualRingIo::new_prioritized(4, false).unwrap();
        assert_eq!(rings.prefetch.effective_priority(), 0x4004);
        let zero = File::open("/dev/zero").unwrap();
        let null = File::options().write(true).open("/dev/null").unwrap();
        let mut page = Page([0; SECTOR_BYTES]);
        let mut stats = IoStats::default();
        raw.ioprio = 0x2000;
        let rt = raw.read_batch_sync(&[read_op(zero.as_raw_fd(), &mut page, 0)], &mut stats);
        let rt_errno = rt.as_ref().err().and_then(io::Error::raw_os_error);
        if rt.is_err() {
            assert!(matches!(rt_errno, Some(1 | 13)));
        }
        assert_eq!(rings.demand.effective_priority(), if rt.is_ok() { 0x2000 } else { 0x4000 });
        raw.ioprio = 0x6000;
        let op = write_op(null.as_raw_fd(), &page.0, 0, 0);
        let idle = unsafe { raw.write_batch_sync_checked(&[op], &mut stats) };
        let idle_errno = idle.as_ref().err().and_then(|(e, _)| e.raw_os_error());
        let background = IoRing::new_with_priority(4, false, IoPriority::BackgroundWrite).unwrap();
        assert_eq!(background.effective_priority(), if idle.is_ok() { 0x6000 } else { 0x4007 });
        for errno in [1, 13, 22, 95] {
            assert_eq!(
                IoPriority::BackgroundWrite.fallback(&io::Error::from_raw_os_error(errno)),
                Some(0x4007)
            );
        }
        assert!(IoPriority::BackgroundWrite.fallback(&io::Error::from_raw_os_error(5)).is_none());
        // Force a real invalid-class CQE on the background probe to exercise its fallback
        // on kernels (like this one) that accept the ordinary IDLE request.
        raw.ioprio = 4 << 13;
        raw.probe_effective_ioprio(IoPriority::BackgroundWrite).unwrap();
        assert_eq!(raw.effective_priority(), 0x4007);
        unsafe { raw.write_batch_sync_checked(&[op], &mut stats) }.unwrap();
        eprintln!(
            "RT errno={rt_errno:?}, critical={:#06x}, prefetch={:#06x}, IDLE errno={idle_errno:?}, background={:#06x}",
            rings.demand.effective_priority(),
            rings.prefetch.effective_priority(),
            background.effective_priority()
        );
    }

    #[test]
    fn direct_rw_fixed_write_roundtrip_and_private_openat() {
        let dir = backing_dir();
        let path = dir.0.join("backing");
        let file = DirectFile::create_rw(&path, SECTOR_BYTES as u64 + 1).unwrap();
        assert_eq!(file.len, 2 * SECTOR_BYTES as u64);
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        assert!(
            matches!(DirectFile::create_rw(&path, 0), Err(e) if e.kind() == io::ErrorKind::AlreadyExists)
        );
        assert!(DirectFile::create_rw(&dir.0.join("overflow"), u64::MAX).is_err());
        assert!(!dir.0.join("overflow").exists());
        let mut src = Page([0xa7; SECTOR_BYTES]);
        let mut ring = IoRing::new_with_priority(2, false, IoPriority::BackgroundWrite).unwrap();
        ring.register_buffers(&[(src.0.as_mut_ptr(), SECTOR_BYTES)]).unwrap();
        let mut op = write_op(file.fd(), &src.0, SECTOR_BYTES as u64, 123);
        op.fixed_buf_idx = 0;
        let mut stats = IoStats::default();
        unsafe { ring.write_batch_sync_checked(&[op], &mut stats) }.unwrap();
        assert_eq!((stats.ops, stats.bytes), (1, SECTOR_BYTES as u64));
        ring.fsync_sync(file.fd(), true).unwrap();
        ring.fsync_sync(file.fd(), false).unwrap();
        assert!(ring.fsync_sync(-1, true).is_err());
        let reopen = DirectFile::open_rw(&path).unwrap();
        assert_eq!((reopen.len, reopen.direct), (file.len, file.direct));
        let d = File::open(&dir.0).unwrap();
        let pinned = DirectFile::open_rw_at(d.as_raw_fd(), "backing", false, 1).unwrap();
        assert_eq!(pinned.len, file.len);
        let mut dst = Page([0; SECTOR_BYTES]);
        ring.read_batch_sync(&[read_op(pinned.fd(), &mut dst, SECTOR_BYTES as u64)], &mut stats).unwrap();
        assert_eq!(dst.0, src.0);
        eprintln!("NVMe backing direct={} len={} mode=0600", file.direct, file.len);
        let new = DirectFile::open_rw_at(d.as_raw_fd(), "empty", true, 0).unwrap();
        assert_eq!(new.len, 0);
        std::os::unix::fs::symlink(&path, dir.0.join("link")).unwrap();
        assert!(DirectFile::open_rw(&dir.0.join("link")).is_err());
        for name in ["link", ".", "..", "../backing", "/tmp/backing", ""] {
            assert!(DirectFile::open_rw_at(d.as_raw_fd(), name, false, 0).is_err());
        }
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(DirectFile::open_rw_at(d.as_raw_fd(), "backing", false, 0),
            Err(e) if e.kind() == io::ErrorKind::PermissionDenied));
    }

    #[test]
    fn anonymous_backing_keeps_private_direct_io_on_the_resolved_device() {
        let dir = backing_dir();
        let compressed = compress_directory(&dir.0);
        let d = File::open(&dir.0).unwrap();
        let f = DirectFile::create_unlinked_rw_at(d.as_raw_fd(), "private", 4100).unwrap();
        assert_eq!(dir.0.read_dir().unwrap().count(), 0);
        let meta = std::fs::metadata(format!("/proc/self/fd/{}", f.fd())).unwrap();
        assert!(meta.is_file());
        assert_eq!((meta.nlink(), meta.mode() & 0o7777, meta.len()), (0, 0o600, 8192));
        if compressed {
            assert_nocow_uncompressed(f.fd());
        }
        assert!(f.direct);
        let mut ring = IoRing::new(2, false).unwrap();
        let mut stats = IoStats::default();
        let src = Page([0x5a; SECTOR_BYTES]);
        let mut dst = std::mem::ManuallyDrop::new(Box::new(Page([0; SECTOR_BYTES])));
        unsafe { ring.write_batch_sync_checked(&[write_op(f.fd(), &src.0, 4096, 1)], &mut stats) }.unwrap();
        // SAFETY: even a panic on an unconfirmed timeout retains the destination.
        unsafe {
            ring.read_batch_sync_until(
                &[read_op(f.fd(), &mut dst, 4096)],
                &mut stats,
                Instant::now() + Duration::from_secs(2),
                || false,
            )
        }.unwrap();
        let dst = std::mem::ManuallyDrop::into_inner(dst);
        assert_eq!(dst.0, src.0);
        let descriptor = File::open(format!("/proc/self/fd/{}", f.fd())).unwrap();
        assert_eq!(resident_pages(&descriptor), 0);
        let (device, scheduler) = backing_scheduler_for_path(&dir.0).expect("backing block device");
        let queue = std::fs::read_to_string(format!("/sys/class/block/{device}/queue/scheduler")).unwrap();
        assert!(queue.split_whitespace().any(|s| s == format!("[{scheduler}]")));
        eprintln!("private backing device={device} scheduler={scheduler} direct={}", f.direct);
    }

    #[test]
    fn bounded_read_reports_whether_targets_are_still_borrowed() {
        use std::cell::Cell;
        use std::sync::mpsc;
        let mut dst = std::mem::ManuallyDrop::new(Box::new(Page([0; SECTOR_BYTES])));
        let zero = File::open("/dev/zero").unwrap();
        let mut ring = IoRing::new(2, false).unwrap();
        let op = read_op(zero.as_raw_fd(), &mut dst, 0);
        let mut stats = IoStats::default();
        let deadline = Instant::now() + Duration::from_secs(10);
        // SAFETY: abort is unconditional before submission.
        let (e, drained) = unsafe { ring.read_batch_sync_until(&[op], &mut stats, deadline, || true) }.unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::TimedOut);
        assert!(drained && !ring.is_poisoned());
        assert_eq!(ring.inflight_sqes(), 0);

        let mut other = std::mem::ManuallyDrop::new(Box::new(Page([0; SECTOR_BYTES])));
        let bad = read_op(-1, &mut other, 0);
        // SAFETY: both distinct pages remain live and exclusive until their CQEs arrive.
        let (e, drained) = unsafe { ring.read_batch_sync_until(&[bad, op], &mut stats, deadline, || false) }.unwrap_err();
        assert_eq!(e.raw_os_error(), Some(9));
        assert!(drained && !ring.is_poisoned());
        assert_eq!((stats.ops, ring.inflight_sqes()), (1, 0));

        for use_deadline in [true, false] {
            let (reader, writer) = io::pipe().unwrap();
            let op = read_op(reader.as_raw_fd(), &mut dst, 0);
            let (done, release) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let _ = release.recv_timeout(Duration::from_secs(2));
                drop(writer);
            });
            let calls = Cell::new(0);
            let start = Instant::now();
            let until = if use_deadline { start + Duration::from_millis(25) } else { deadline };
            // SAFETY: the outstanding read is reaped below before dst is reused.
            let result = unsafe {
                ring.read_batch_sync_until(&[op], &mut stats, until, || {
                    calls.set(calls.get() + 1);
                    !use_deadline && calls.get() == 6
                })
            };
            let elapsed = start.elapsed();
            let outstanding = (ring.is_poisoned(), ring.inflight_sqes());
            let _ = done.send(());
            worker.join().unwrap();
            if ring.inflight_sqes() != 0 {
                ring.reap_async(&mut [0], &mut [0], 1, &mut stats).unwrap();
            }
            let (e, drained) = result.unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::TimedOut);
            assert!(!drained);
            assert_eq!(outstanding, (true, 1));
            assert!(elapsed < Duration::from_secs(1), "blocked read lasted {elapsed:?}");
        }
        drop(std::mem::ManuallyDrop::into_inner(dst));
        drop(std::mem::ManuallyDrop::into_inner(other));
    }

    #[test]
    fn retired_ring_reaps_the_read_and_cancel_while_pipe_stays_open() {
        for try_cancel_all in [true, false] {
            let (reader, writer) = io::pipe().unwrap();
            let mut ring = IoRing::new_transferable_with_priority(1, false, IoPriority::Default).unwrap();
            let mut dst = std::mem::ManuallyDrop::new(Box::new(Page([0; SECTOR_BYTES])));
            let op = ReadOp { user_data: u64::MAX, ..read_op(reader.as_raw_fd(), &mut dst, 0) };
            ring.submit_async(&[op], &mut IoStats::default()).unwrap();
            let mut retired = ring.into_retired();
            let (done, finished) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                let drained = retired.0.cancel_and_drain_inner(try_cancel_all);
                drop(retired);
                if drained { drop(std::mem::ManuallyDrop::into_inner(dst)); }
                done.send(drained).unwrap();
            });
            let cancelled = finished.recv_timeout(Duration::from_secs(2));
            drop(writer);
            worker.join().unwrap();
            assert_eq!(cancelled, Ok(true));
        }
    }

    #[test]
    fn retired_ring_per_id_cancel_fallback_drains_multiple_blocked_requests() {
        for ids in [[u64::MAX, 7], [u64::MAX, u64::MAX]] {
            let (r1, w1) = io::pipe().unwrap();
            let (r2, w2) = io::pipe().unwrap();
            let mut ring = IoRing::new_transferable_with_priority(2, false, IoPriority::Default).unwrap();
            let mut d1 = std::mem::ManuallyDrop::new(Box::new(Page([0; SECTOR_BYTES])));
            let mut d2 = std::mem::ManuallyDrop::new(Box::new(Page([0; SECTOR_BYTES])));
            let ops = [
                ReadOp { user_data: ids[0], ..read_op(r1.as_raw_fd(), &mut d1, 0) },
                ReadOp { user_data: ids[1], ..read_op(r2.as_raw_fd(), &mut d2, 0) },
            ];
            ring.submit_async(&ops, &mut IoStats::default()).unwrap();
            let mut retired = ring.into_retired();
            let (done, finished) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                let drained = retired.0.cancel_and_drain_inner(false);
                drop(retired);
                if drained {
                    drop(std::mem::ManuallyDrop::into_inner(d1));
                    drop(std::mem::ManuallyDrop::into_inner(d2));
                }
                done.send(drained).unwrap();
            });
            let cancelled = finished.recv_timeout(Duration::from_secs(2));
            drop(w1);
            drop(w2);
            worker.join().unwrap();
            assert_eq!(cancelled, Ok(true));
        }
    }

    #[test]
    fn bounded_write_timeout_retains_pending_source_and_fails_later_barriers() {
        use std::cell::Cell;
        use std::sync::mpsc;
        for expired in [true, false] {
            let (reader, mut writer) = io::pipe().unwrap();
            let cap = unsafe { fcntl(writer.as_raw_fd(), 1032) }; // F_GETPIPE_SZ
            assert!(cap > 0);
            writer.write_all(&vec![0; cap as usize]).unwrap();
            let mut ring = BoundedWriteRing::new(2, 2).unwrap();
            unsafe { ring.submit_or_drain(write_op(writer.as_raw_fd(), b"x", u64::MAX, 3)) }.unwrap();
            let (done, release) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let _ = release.recv_timeout(Duration::from_secs(2));
                drop(reader);
            });
            let start = Instant::now();
            let deadline = if expired { start } else { start + Duration::from_secs(10) };
            let calls = Cell::new(0);
            let result = ring.drain_until_checked(3, deadline, || {
                calls.set(calls.get() + 1);
                !expired && calls.get() == 4
            });
            let elapsed = start.elapsed();
            let _ = done.send(());
            worker.join().unwrap();
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::TimedOut);
            assert!(elapsed < Duration::from_secs(1), "blocked write lasted {elapsed:?}");
            assert!(ring.is_pending(3) && ring.ring.is_poisoned());
            assert_eq!(ring.inflight(), 1);
            assert_eq!(ring.drain_until(100).unwrap_err().kind(), io::ErrorKind::TimedOut);
        }
    }

    #[test]
    fn sync_and_async_write_batches_preserve_offsets_counts_and_ids() {
        let dir = TestDir::new(&std::env::temp_dir());
        let path = dir.0.join("batch");
        let f = File::options().write(true).create_new(true).open(&path).unwrap();
        let sources = [b"abc", b"def", b"ghi", b"jkl", b"mno"];
        let mut ops: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(i, &src)| write_op(f.as_raw_fd(), src, (i * 3) as u64, 90 - i as u64))
            .collect();
        let mut stats = IoStats::default();
        let mut ring = IoRing::new(2, false).unwrap();
        unsafe { ring.write_batch_sync_checked(&ops, &mut stats) }.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"abcdefghijklmno");
        for op in &mut ops {
            op.offset += 15;
        }
        let mut completed = Vec::new();
        for batch in ops.chunks(2) {
            unsafe { ring.submit_write_async_checked(batch, &mut stats) }.unwrap();
            assert!(ring.fsync_sync(f.as_raw_fd(), true).is_err());
            while ring.inflight_sqes() != 0 {
                let mut ids = [0; 2];
                let mut results = [0; 2];
                let n = ring.reap_async(&mut ids, &mut results, 1, &mut stats).unwrap();
                assert!(results[..n].iter().all(|&result| result == 3));
                completed.extend_from_slice(&ids[..n]);
            }
        }
        completed.sort_unstable();
        assert_eq!(completed, [86, 87, 88, 89, 90]);
        assert_eq!((stats.ops, stats.bytes), (10, 30));
        assert_eq!(std::fs::read(&path).unwrap(), b"abcdefghijklmnoabcdefghijklmno");
    }

    #[test]
    fn bounded_capacity_id_barriers_reap_and_flush() {
        let dir = TestDir::new(&std::env::temp_dir());
        let f = File::options().create_new(true).read(true).write(true).open(dir.0.join("data")).unwrap();
        let src = [42, 13, 99];
        let mut ring = BoundedWriteRing::new(8, 2).unwrap();
        assert_eq!(BoundedWriteRing::new(1, 0).unwrap().max_inflight(), 1);
        assert_eq!(BoundedWriteRing::new(32, 8).unwrap().max_inflight(), 4);
        assert_eq!(ring.priority(), IoPriority::BackgroundWrite);
        assert_eq!(ring.reap_ready().unwrap(), 0);
        for i in 0..25 {
            let op = write_op(f.as_raw_fd(), &src, i * 3, i);
            unsafe { ring.submit_or_drain(op) }.unwrap();
            assert!(ring.inflight() <= 2);
            if i == 0 {
                assert_eq!(
                    unsafe { ring.submit_or_drain(op) }.unwrap_err().kind(),
                    io::ErrorKind::InvalidInput
                );
            }
            if i == 1 {
                assert_eq!(ring.inflight(), 2);
            }
        }
        ring.drain_until_checked(24, Instant::now() + Duration::from_secs(2), || false).unwrap();
        assert!(!ring.is_pending(24));
        ring.drain_until_checked(24, Instant::now(), || true).unwrap();
        let mut data = [0; 3];
        f.read_exact_at(&mut data, 72).unwrap();
        assert_eq!(data, src);
        ring.drain_until(0).unwrap(); // completed incidentally under backpressure
        ring.flush().unwrap();
        assert_eq!((ring.inflight(), ring.stats().ops, ring.stats().bytes), (0, 25, 75));
        let op = write_op(f.as_raw_fd(), &src, 0, 24);
        unsafe { ring.submit_or_drain(op) }.unwrap();
        let start = Instant::now();
        while ring.reap_ready().unwrap() == 0 {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::yield_now();
        }
        assert_eq!(ring.inflight(), 0);
    }

    #[test]
    fn id_barrier_does_not_wait_for_unrelated_blocked_write() {
        use std::io::Read;
        use std::sync::mpsc;
        use std::time::Duration;

        let (mut reader, mut writer) = std::io::pipe().unwrap();
        let cap = unsafe { fcntl(writer.as_raw_fd(), 1032) }; // F_GETPIPE_SZ
        assert!(cap > 0);
        writer.write_all(&vec![0; cap as usize]).unwrap();
        let null = File::options().write(true).open("/dev/null").unwrap();
        let mut ring = BoundedWriteRing::new(4, 2).unwrap();
        let src = [0x51];
        let (done, barrier) = mpsc::channel();
        std::thread::scope(|scope| {
            let writer = writer;
            let release_pipe = scope.spawn(move || {
                let in_time = barrier.recv_timeout(Duration::from_secs(5)).is_ok();
                reader.read_exact(&mut vec![0; cap as usize]).unwrap();
                reader.read_exact(&mut [0; 1]).unwrap();
                in_time
            });
            unsafe {
                ring.submit_or_drain(write_op(writer.as_raw_fd(), &src, u64::MAX, 1)).unwrap();
                ring.submit_or_drain(write_op(null.as_raw_fd(), &src, 0, 2)).unwrap();
            }
            ring.drain_until(2).unwrap();
            done.send(()).unwrap();
            assert!(release_pipe.join().unwrap(), "barrier waited for unrelated write");
            ring.flush().unwrap();
        });
        assert_eq!((ring.inflight(), ring.stats().ops), (0, 2));
    }

    #[test]
    fn error_in_one_write_retires_barriers_and_flush_reaps_siblings() {
        let null = File::options().write(true).open("/dev/null").unwrap();
        let source = [42; 19];
        let mut ring = BoundedWriteRing::new(4, 4).unwrap();
        for (id, fd) in [(1, -1), (2, null.as_raw_fd()), (3, null.as_raw_fd())] {
            unsafe { ring.submit_or_drain(write_op(fd, &source, 0, id)) }.unwrap();
        }
        let err = ring.drain_until(1).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(9)); // EBADF
        assert_eq!(ring.flush().unwrap_err().raw_os_error(), Some(9));
        assert_eq!(ring.inflight(), 0);
        assert_eq!(ring.stats().ops, 2);
        assert!(ring.drain_until(1).is_err());
        assert!(unsafe { ring.submit_or_drain(write_op(null.as_raw_fd(), &source, 0, 4)) }.is_err());
    }

    #[test]
    fn real_short_writes_fail_sync_async_and_bounded_paths() {
        // A nonblocking pipe with no reader consuming data returns a positive
        // short write when asked for more than its entire capacity.
        let (reader, writer) = std::io::pipe().unwrap();
        let fd = writer.as_raw_fd();
        let capacity = unsafe { fcntl(fd, 1032) }; // F_GETPIPE_SZ
        assert!(capacity > 0);
        assert_eq!(unsafe { fcntl(fd, 4, 0o4000) }, 0); // F_SETFL, O_NONBLOCK
        let src = vec![0x6d; 2 * capacity as usize];
        let op = write_op(fd, &src, u64::MAX, 80);
        let mut ring = IoRing::new(4, false).unwrap();
        let mut stats = IoStats::default();
        let (err, drained) = unsafe { ring.write_batch_sync_checked(&[op], &mut stats) }.unwrap_err();
        assert!(drained);
        assert_eq!(err.kind(), io::ErrorKind::WriteZero);
        let mut received = vec![0; capacity as usize];
        use std::io::Read;
        (&reader).read_exact(&mut received).unwrap();
        assert_eq!(received, src[..capacity as usize]);
        unsafe { ring.submit_write_async_checked(&[op], &mut stats) }.unwrap();
        assert_eq!(
            ring.reap_async(&mut [0], &mut [0], 1, &mut stats).unwrap_err().kind(),
            io::ErrorKind::WriteZero
        );
        (&reader).read_exact(&mut received).unwrap();
        assert_eq!(stats.ops, 0);
        let mut bounded = BoundedWriteRing::new(2, 1).unwrap();
        unsafe { bounded.submit_or_drain(op) }.unwrap();
        assert_eq!(bounded.flush().unwrap_err().kind(), io::ErrorKind::WriteZero);
        assert_eq!((bounded.stats().ops, bounded.inflight()), (0, 0));
    }

    fn demand_reads_during_writeback(samples: usize, require_direct: bool) -> Vec<std::time::Duration> {
        use std::sync::mpsc::{TryRecvError, sync_channel};

        let dir = backing_dir();
        const BLOCK: usize = 256 * 1024;
        const READ_BLOCKS: usize = 16;
        const WRITE_BLOCKS: usize = 32;
        #[repr(align(4096))]
        struct Block([u8; BLOCK]);
        let path = dir.0.join("contention");
        let backing = DirectFile::create_rw(&path, ((READ_BLOCKS + WRITE_BLOCKS) * BLOCK) as u64).unwrap();
        if require_direct {
            assert!(backing.direct, "latency benchmark requires O_DIRECT");
        }
        let mut seed = 1u32;
        let mut pattern = unsafe { Box::<Block>::new_zeroed().assume_init() };
        for bytes in pattern.0.chunks_exact_mut(4) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            bytes.copy_from_slice(&seed.to_le_bytes());
        }
        let mut reads = IoRing::new_with_priority(4, false, IoPriority::CriticalRead).unwrap();
        let mut stats = IoStats::default();
        for i in 0..READ_BLOCKS {
            let op = write_op(backing.fd(), &pattern.0, (i * BLOCK) as u64, 0);
            unsafe { reads.write_batch_sync_checked(&[op], &mut stats) }.unwrap();
        }
        reads.fsync_sync(backing.fd(), true).unwrap();
        std::thread::scope(|scope| {
            let (started, wait_started) = sync_channel(0);
            let (progress, wait_progress) = sync_channel(0);
            let (stop, stopping) = sync_channel::<()>(0);
            let src = &pattern.0;
            let file = &backing;
            let worker = scope.spawn(move || {
                let mut writes = BoundedWriteRing::new(8, 4).unwrap();
                let mut i = 0;
                loop {
                    let offset = (READ_BLOCKS + (i % WRITE_BLOCKS)) * BLOCK;
                    unsafe { writes.submit_or_drain(write_op(file.fd(), src, offset as u64, i as u64)) }
                        .unwrap();
                    i += 1;
                    if i == 4 {
                        started.send(()).unwrap();
                    }
                    if i == 8 {
                        progress.send(()).unwrap();
                    }
                    if !matches!(stopping.try_recv(), Err(TryRecvError::Empty)) {
                        break;
                    }
                }
                writes.flush().unwrap();
                assert_eq!(writes.stats().bytes, (i * BLOCK) as u64);
                writes.stats().ops
            });
            wait_started.recv().unwrap();
            let mut page = Page([0; SECTOR_BYTES]);
            let mut timings = Vec::with_capacity(samples);
            let mut read_stats = IoStats::default();
            for i in 0..samples {
                if i == samples / 2 {
                    wait_progress.recv().unwrap();
                }
                let offset = (i * 173 % (READ_BLOCKS * BLOCK / SECTOR_BYTES)) * SECTOR_BYTES;
                let op = read_op(backing.fd(), &mut page, offset as u64);
                let start = Instant::now();
                reads.read_batch_sync(&[op], &mut read_stats).unwrap();
                timings.push(start.elapsed());
                let at = offset % BLOCK;
                assert_eq!(page.0, pattern.0[at..at + SECTOR_BYTES]);
            }
            drop(stop);
            let written = worker.join().unwrap();
            assert!(written >= 8);
            assert_eq!(read_stats.bytes, (samples * SECTOR_BYTES) as u64);
            reads
                .read_batch_sync(
                    &[read_op(backing.fd(), &mut page, (READ_BLOCKS * BLOCK) as u64)],
                    &mut stats,
                )
                .unwrap();
            assert_eq!(page.0, pattern.0[..SECTOR_BYTES]);
            eprintln!(
                "{samples} verified 4 KiB demand reads, {written} concurrent 256 KiB background writes"
            );
            timings
        })
    }

    #[test]
    fn critical_reads_and_bounded_writes_share_nvme_file() {
        demand_reads_during_writeback(32, false);
    }

    /// Set M3TIS_NVME_TEST_DIR to choose the NVMe mount (defaults to the test executable directory).
    #[test]
    #[ignore = "NVMe latency benchmark"]
    fn nvme_critical_read_latency_under_writeback() {
        let mut times = demand_reads_during_writeback(1000, true);
        times.sort_unstable();
        eprintln!("critical read p50={:?} p99={:?}", times[499], times[989]);
    }

    #[test]
    fn dual_ring_sync_and_nonblocking_async_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("m3tis_io_test_{}.bin", std::process::id()));
        let mut data = vec![0u8; 4 * SECTOR_BYTES];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&data).unwrap();
            f.sync_all().unwrap();
        }
        let df = DirectFile::open(&tmp).unwrap();
        let mut io = DualRingIo::new(32, false).unwrap();

        #[repr(align(4096))]
        struct AlignedBuf([u8; 4 * SECTOR_BYTES]);
        let mut dst1 = Box::new(AlignedBuf([0u8; 4 * SECTOR_BYTES]));
        let mut dst2 = Box::new(AlignedBuf([0u8; 4 * SECTOR_BYTES]));

        // 1. Synchronous demand batch
        let ops1 = [
            ReadOp { fd: df.fd(), offset: 0, dst: dst1.0.as_mut_ptr(), len: 2 * SECTOR_BYTES, user_data: 10, fixed_buf_idx: -1 },
            ReadOp { fd: df.fd(), offset: (2 * SECTOR_BYTES) as u64, dst: unsafe { dst1.0.as_mut_ptr().add(2 * SECTOR_BYTES) }, len: 2 * SECTOR_BYTES, user_data: 11, fixed_buf_idx: -1 },
        ];
        io.read_demand(&ops1).unwrap();
        assert_eq!(&dst1.0[..], &data[..]);

        // 2. Non-blocking async prefetch submit + drain
        let ops2 = [
            ReadOp { fd: df.fd(), offset: 0, dst: dst2.0.as_mut_ptr(), len: 4 * SECTOR_BYTES, user_data: 99, fixed_buf_idx: -1 },
        ];
        let submitted = io.prefetch.submit_async(&ops2, &mut io.prefetch_stats).unwrap();
        assert_eq!(submitted, 1);
        let mut ud = [0u64; 8];
        let mut res = [0i32; 8];
        let got = io.prefetch.reap_async(&mut ud, &mut res, 1, &mut io.prefetch_stats).unwrap();
        assert_eq!(got, 1);
        assert_eq!(ud[0], 99);
        assert_eq!(res[0] as usize, 4 * SECTOR_BYTES);
        assert_eq!(&dst2.0[..], &data[..]);

        // 3. Truncated file triggers short read -> must fail with UnexpectedEof instead of publishing stale bytes
        std::fs::OpenOptions::new().write(true).open(&tmp).unwrap().set_len(SECTOR_BYTES as u64).unwrap();
        let err = io.read_demand(&ops1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn direct_file_open_from_fd_stays_pinned_across_symlink_swap() {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;
        let base = std::env::temp_dir().join(format!("m3tis_df_swap_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let f1_path = base.join("v1.bin");
        let f2_path = base.join("v2.bin");
        let link_path = base.join("active.bin");
        std::fs::File::create(&f1_path).unwrap().write_all(&vec![1u8; SECTOR_BYTES]).unwrap();
        std::fs::File::create(&f2_path).unwrap().write_all(&vec![2u8; SECTOR_BYTES]).unwrap();
        std::os::unix::fs::symlink(&f1_path, &link_path).unwrap();

        let opened = std::fs::File::open(&link_path).unwrap();
        // Swap symlink to v2.bin after `opened` was captured.
        std::fs::remove_file(&link_path).unwrap();
        std::os::unix::fs::symlink(&f2_path, &link_path).unwrap();

        let df = DirectFile::open_from_fd(opened.as_raw_fd()).unwrap();
        let mut io = DualRingIo::new(8, false).unwrap();
        #[repr(align(4096))]
        struct AlignedPage([u8; SECTOR_BYTES]);
        let mut dst = Box::new(AlignedPage([0u8; SECTOR_BYTES]));
        let ops = [ReadOp {
            fd: df.fd(),
            offset: 0,
            dst: dst.0.as_mut_ptr(),
            len: SECTOR_BYTES,
            user_data: 1,
            fixed_buf_idx: -1,
        }];
        io.read_demand(&ops).unwrap();
        assert_eq!(dst.0[0], 1, "open_from_fd must stay pinned to original inode v1.bin");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn wide_ring_submits_full_max_batch_in_one_submission() {
        use std::io::Write;
        let tmp = std::env::temp_dir().join(format!("m3tis_wide_batch_{}.bin", std::process::id()));
        let mut data = vec![0u8; MAX_BATCH_SQES * SECTOR_BYTES];
        for (i, chunk) in data.chunks_exact_mut(SECTOR_BYTES).enumerate() {
            chunk[0] = (i & 0xff) as u8;
            chunk[SECTOR_BYTES - 1] = ((i.wrapping_mul(31) ^ 0x5a) & 0xff) as u8;
        }
        std::fs::File::create(&tmp).unwrap().write_all(&data).unwrap();
        let df = DirectFile::open(&tmp).unwrap();

        #[repr(align(4096))]
        #[derive(Clone)]
        struct AlignedPage([u8; SECTOR_BYTES]);
        // Declare `dsts` before `ring` so `ring` unregisters and exits before `dsts` is freed.
        let mut dsts = vec![AlignedPage([0u8; SECTOR_BYTES]); MAX_BATCH_SQES].into_boxed_slice();
        let mut ring = IoRing::new(MAX_BATCH_SQES as u32, false).unwrap();
        let fixed_idx = if ring
            .register_buffers(&[(dsts.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(dsts.as_ref()))])
            .is_ok()
        {
            0
        } else {
            -1
        };
        let ops: Vec<ReadOp> = (0..MAX_BATCH_SQES)
            .map(|i| {
                // Reverse page order to exercise scattered offsets within one batch.
                let page = MAX_BATCH_SQES - 1 - i;
                ReadOp {
                    fd: df.fd(),
                    offset: (page * SECTOR_BYTES) as u64,
                    dst: dsts[i].0.as_mut_ptr(),
                    len: SECTOR_BYTES,
                    user_data: i as u64,
                    fixed_buf_idx: fixed_idx,
                }
            })
            .collect();
        let mut stats = IoStats::default();
        if let Err((err, drained)) = ring.read_batch_sync_checked(&ops, &mut stats) {
            if !drained && !ring.cancel_and_drain() {
                std::mem::forget(dsts);
            }
            let _ = std::fs::remove_file(&tmp);
            panic!("wide batch read failed: {err}");
        }
        assert_eq!(stats.ops, MAX_BATCH_SQES as u64);
        assert_eq!(stats.submissions, 1, "256-entry ring must submit 256 ops in one batch");
        for i in 0..MAX_BATCH_SQES {
            let page = MAX_BATCH_SQES - 1 - i;
            assert_eq!(dsts[i].0[0], (page & 0xff) as u8);
            assert_eq!(dsts[i].0[SECTOR_BYTES - 1], ((page.wrapping_mul(31) ^ 0x5a) & 0xff) as u8);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn cancel_and_drain_permanently_retires_ring() {
        let zero = File::open("/dev/zero").unwrap();
        #[repr(align(4096))]
        struct AlignedPage([u8; SECTOR_BYTES]);
        let mut dst = Box::new(AlignedPage([0u8; SECTOR_BYTES]));
        let mut ring = IoRing::new(4, false).unwrap();
        assert!(ring.cancel_and_drain());
        assert!(ring.is_poisoned());
        // Empty reap_async must not clear permanent retirement.
        let mut stats = IoStats::default();
        assert_eq!(ring.reap_async(&mut [], &mut [], 0, &mut stats).unwrap(), 0);
        assert!(ring.is_poisoned());
        let op = ReadOp {
            fd: zero.as_raw_fd(),
            offset: 0,
            dst: dst.0.as_mut_ptr(),
            len: SECTOR_BYTES,
            user_data: 1,
            fixed_buf_idx: -1,
        };
        let (err, drained) = ring.read_batch_sync_checked(&[op], &mut stats).unwrap_err();
        assert!(drained);
        assert_eq!(err.kind(), io::ErrorKind::Other);
    }
}
