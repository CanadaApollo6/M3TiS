use std::ffi::{c_int, c_long, c_ulong};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;

const COMPR: c_long = 0x4;
const NOCOW: c_long = 0x800000;
const FLAGS_IOCTL: c_ulong = 0x6600 | (size_of::<c_long>() as c_ulong) << 16;

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

fn flags(fd: RawFd) -> c_long {
    let mut value: c_long = 0;
    assert_eq!(unsafe { ioctl(fd, 0x80000001 | FLAGS_IOCTL, &mut value) }, 0);
    value
}

/// Exercise inherited +c on Btrfs. Other backing filesystems still run the direct I/O checks.
pub fn compress_directory(path: &Path) -> bool {
    let fs = std::process::Command::new("stat").args(["-f", "-c", "%T"]).arg(path).output().unwrap();
    assert!(fs.status.success());
    if fs.stdout != b"btrfs\n" { return false; }
    let dir = File::open(path).unwrap();
    let value = flags(dir.as_raw_fd()) | COMPR;
    if unsafe { ioctl(dir.as_raw_fd(), 0x40000002 | FLAGS_IOCTL, &value) } < 0 {
        let e = io::Error::last_os_error();
        assert!(matches!(e.raw_os_error(), Some(22 | 25 | 95)), "set Btrfs +c: {e}");
        return false;
    }
    assert_ne!(flags(dir.as_raw_fd()) & COMPR, 0);
    eprintln!("testing inherited FS_COMPR_FL on Btrfs");
    true
}

pub fn assert_nocow_uncompressed(fd: RawFd) {
    assert_eq!(flags(fd) & (NOCOW | COMPR), NOCOW);
}

pub fn resident_pages(file: &File) -> usize {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn getpagesize() -> i32;
    }
    let len = file.metadata().unwrap().len() as usize;
    let mut pages = vec![0; len.div_ceil(unsafe { getpagesize() } as usize)];
    unsafe {
        let addr = mmap(std::ptr::null_mut(), len, 0, 2, file.as_raw_fd(), 0); // PROT_NONE, MAP_PRIVATE
        assert_ne!(addr as isize, -1);
        let rc = mincore(addr, len, pages.as_mut_ptr());
        assert_eq!(munmap(addr, len), 0);
        assert_eq!(rc, 0);
    }
    pages.iter().filter(|p| *p & 1 != 0).count()
}
