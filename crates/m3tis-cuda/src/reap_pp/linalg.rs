//! Stream-bound handles. Only the offline solver opens these libraries.
use super::{ReapPpSolver, Result};
use crate::{CuDevicePtr as Ptr, CuStream, RTLD_LAZY, RTLD_LOCAL, Stream, dlopen, load_sym};
use std::ffi::{CString, c_void};

type Raw = *mut c_void;
type Create = unsafe extern "C" fn(*mut Raw) -> i32;
type Destroy = unsafe extern "C" fn(Raw) -> i32;
type SetStream = unsafe extern "C" fn(Raw, CuStream) -> i32;
type Gemm<T> = unsafe extern "C" fn(
    Raw,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const T,
    Ptr,
    i32,
    Ptr,
    i32,
    *const T,
    Ptr,
    i32,
) -> i32;
type Trsm =
    unsafe extern "C" fn(Raw, i32, i32, i32, i32, i32, i32, *const f32, Ptr, i32, Ptr, i32) -> i32;
type WorkSize = unsafe extern "C" fn(Raw, i32, i32, Ptr, i32, *mut i32) -> i32;
type RunFactor = unsafe extern "C" fn(Raw, i32, i32, Ptr, i32, Ptr, i32, Ptr) -> i32;
type Solve = unsafe extern "C" fn(Raw, i32, i32, i32, Ptr, i32, Ptr, i32, Ptr) -> i32;

const LOWER: i32 = 0;
const UPPER: i32 = 1;
const TRANSPOSE: i32 = 1;
const NORMAL: i32 = 0;

fn check(code: i32, name: &str) -> Result<()> {
    if code != 0 {
        return Err(format!("{name} failed with status {code}").into());
    }
    Ok(())
}

struct Library(Raw);
impl Library {
    fn open(names: &[&str]) -> Result<Self> {
        for name in names {
            let name = CString::new(*name)?;
            let lib = unsafe { dlopen(name.as_ptr(), RTLD_LOCAL | RTLD_LAZY) };
            if !lib.is_null() {
                return Ok(Self(lib));
            }
        }
        Err(format!("REAP++ requires one of {}", names.join(", ")).into())
    }
    unsafe fn symbol<T>(&self, name: &str) -> Result<T> {
        unsafe { load_sym(self.0, name) }
            .map_err(|_| format!("missing REAP++ symbol {name}").into())
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn dlclose(h: Raw) -> i32;
        }
        unsafe {
            dlclose(self.0);
        }
    }
}

struct Handle {
    raw: Raw,
    destroy: Destroy,
    lib: Library,
}
impl Handle {
    fn new(names: &[&str], prefix: &str, suffix: &str, stream: &Stream) -> Result<Self> {
        let lib = Library::open(names)?;
        unsafe {
            let create: Create = lib.symbol(&format!("{prefix}Create{suffix}"))?;
            let destroy: Destroy = lib.symbol(&format!("{prefix}Destroy{suffix}"))?;
            let set: SetStream = lib.symbol(&format!("{prefix}SetStream{suffix}"))?;
            let mut raw = std::ptr::null_mut();
            check(create(&mut raw), prefix)?;
            let handle = Self { raw, destroy, lib };
            check(set(raw, stream.raw), "SetStream")?;
            Ok(handle)
        }
    }
}
impl Drop for Handle {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.raw);
        }
    }
}

pub(super) struct Ops<T> {
    gemm: Gemm<T>,
    potrf: (WorkSize, RunFactor),
    potri: (WorkSize, RunFactor),
    potrs: Solve,
}
impl<T> Ops<T> {
    unsafe fn new(blas: &Library, solver: &Library, ty: &str) -> Result<Self> {
        let prefix = format!("cusolverDn{ty}");
        unsafe {
            Ok(Self {
                gemm: blas.symbol(&format!("cublas{ty}gemm_v2"))?,
                potrf: (
                    solver.symbol(&format!("{prefix}potrf_bufferSize"))?,
                    solver.symbol(&format!("{prefix}potrf"))?,
                ),
                potri: (
                    solver.symbol(&format!("{prefix}potri_bufferSize"))?,
                    solver.symbol(&format!("{prefix}potri"))?,
                ),
                potrs: solver.symbol(&format!("{prefix}potrs"))?,
            })
        }
    }
}

pub(super) struct Linalg {
    blas: Handle,
    solver: Handle,
    trsm: Trsm,
    pub single: Ops<f32>,
    pub double: Ops<f64>,
}
impl Linalg {
    pub fn new(stream: &Stream) -> Result<Self> {
        let blas = Handle::new(
            &["libcublas.so", "libcublas.so.13", "libcublas.so.12"],
            "cublas",
            "_v2",
            stream,
        )?;
        let solver = Handle::new(
            &[
                "libcusolver.so",
                "libcusolver.so.13",
                "libcusolver.so.12",
                "libcusolver.so.11",
            ],
            "cusolverDn",
            "",
            stream,
        )?;
        unsafe {
            Ok(Self {
                single: Ops::new(&blas.lib, &solver.lib, "S")?,
                double: Ops::new(&blas.lib, &solver.lib, "D")?,
                trsm: blas.lib.symbol("cublasStrsm_v2")?,
                blas,
                solver,
            })
        }
    }

    // Column-major C = A^T B or A B^T. B is always contiguous. The leading
    // dimensions of A and C can include other columns of the row-major W.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm<T: From<f32>>(
        &self,
        ops: &Ops<T>,
        transpose: bool,
        m: usize,
        n: usize,
        k: usize,
        a: Ptr,
        lda: usize,
        b: Ptr,
        c: Ptr,
        ldc: usize,
        accumulate: bool,
    ) -> Result<()> {
        let (ta, tb, ldb) = if transpose {
            (TRANSPOSE, NORMAL, k)
        } else {
            (NORMAL, TRANSPOSE, n)
        };
        let beta = if accumulate { 1.0f32 } else { 0.0 };
        unsafe {
            check(
                (ops.gemm)(
                    self.blas.raw,
                    ta,
                    tb,
                    m as i32,
                    n as i32,
                    k as i32,
                    &T::from(1.),
                    a,
                    lda as i32,
                    b,
                    ldb as i32,
                    &T::from(beta),
                    c,
                    ldc as i32,
                ),
                "cuBLAS gemm",
            )
        }
    }

    // Column-major C = A B, both operands contiguous.
    pub fn product(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: Ptr,
        b: Ptr,
        c: Ptr,
        accumulate: bool,
    ) -> Result<()> {
        let beta = if accumulate { 1f32 } else { 0. };
        unsafe {
            check(
                (self.single.gemm)(
                    self.blas.raw,
                    NORMAL,
                    NORMAL,
                    m as i32,
                    n as i32,
                    k as i32,
                    &1.,
                    a,
                    m as i32,
                    b,
                    k as i32,
                    &beta,
                    c,
                    m as i32,
                ),
                "cuBLAS product",
            )
        }
    }

    // Column-major upper U. Overwrite U12 with U11^-1 U12. No later
    // iteration reads these rows. W^T_tail += gain^T (Q - W_block)^T.
    pub fn update(&self, u: Ptr, w: Ptr, err: Ptr, lat: usize, k: usize, i: usize) -> Result<()> {
        let j = i + 32;
        let u11 = u + ((i * k + i) * 4) as u64;
        let gain = u + ((j * k + i) * 4) as u64;
        unsafe {
            check(
                (self.trsm)(
                    self.blas.raw,
                    0,
                    UPPER,
                    NORMAL,
                    0,
                    32,
                    (k - j) as i32,
                    &1.,
                    u11,
                    k as i32,
                    gain,
                    k as i32,
                ),
                "cublasStrsm",
            )?;
        }
        self.gemm(
            &self.single,
            true,
            k - j,
            lat,
            32,
            gain,
            k,
            err,
            w + (4 * j) as u64,
            k,
            true,
        )
    }
}

pub(super) enum Factor {
    Lower,
    InvertLower,
    Upper,
}

impl ReapPpSolver {
    fn check_info(&self, info: &super::Buffer, op: &str) -> Result<()> {
        let code = self.download::<i32>(info, 1)?[0];
        if code != 0 {
            return Err(format!("cuSOLVER {op} info={code}").into());
        }
        Ok(())
    }
    pub(super) fn factor<T>(&self, ops: &Ops<T>, a: Ptr, k: usize, action: Factor) -> Result<()> {
        let handle = self.linalg.solver.raw;
        let invert = matches!(action, Factor::InvertLower);
        let triangle = if matches!(action, Factor::Upper) {
            UPPER
        } else {
            LOWER
        };
        let (size, run) = if invert { ops.potri } else { ops.potrf };
        let name = if invert { "potri" } else { "potrf" };
        let mut len = 0;
        let n = k as i32;
        unsafe {
            check(
                size(handle, triangle, n, a, n, &mut len),
                "cuSOLVER buffer size",
            )?;
        }
        if len < 0 {
            return Err("invalid cuSOLVER workspace size".into());
        }
        let work = self.scratch(len.max(1) as usize * size_of::<T>())?;
        let info = self.scratch(4)?;
        unsafe {
            check(
                run(handle, triangle, n, a, n, work.ptr(), len, info.ptr()),
                name,
            )?;
        }
        self.check_info(&info, name)
    }
    pub(super) fn solve<T>(
        &self,
        ops: &Ops<T>,
        a: Ptr,
        b: Ptr,
        k: usize,
        lat: usize,
    ) -> Result<()> {
        let info = self.scratch(4)?;
        let n = k as i32;
        unsafe {
            check(
                (ops.potrs)(
                    self.linalg.solver.raw,
                    LOWER,
                    n,
                    lat as i32,
                    a,
                    n,
                    b,
                    n,
                    info.ptr(),
                ),
                "potrs",
            )?;
        }
        self.check_info(&info, "potrs")
    }
}
