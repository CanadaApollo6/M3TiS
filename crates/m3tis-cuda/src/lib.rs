//! Thin, zero-overhead CUDA Driver API (`libcuda.so.1`) wrapper for M3TiS.
//!
//! Uses direct `dlopen`/`dlsym` (zero cudart/bindgen bloat), RAII ownership for `DeviceBuf`,
//! `PinnedHostBuf` (`cuMemHostAlloc` 4K-aligned for zero-copy `O_DIRECT` + async PCIe DMA),
//! `Stream`, `Event`, and embedded `sm_86` `.cubin` kernels compiled by `nvcc`.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fmt;
use std::ptr;
use std::sync::Arc;

pub mod ark_gdn;
pub mod deepseek_v4_ops;
pub mod dflash2;
pub mod dflash_gen;
pub mod dice;
pub mod dosa_plus;
pub mod ernie55_ops;
pub mod exl3;
pub mod exl3_dense;
pub mod exl3_requant;
pub mod glm_ops;
pub mod inkling2_dspark;
pub mod inkling2_ops;
pub mod linear;
pub mod mistral5_ops;
pub mod muse_glimmer;
pub mod nemotron_h_ops;
pub mod nvfp4_moe;
pub mod qwen35_ops;
pub mod qwen4_exp_ops;
pub mod reap_pp;
pub mod sparse_kv_pool;
pub mod tiered_kv;
pub mod vision;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_RELAXED: c_uint = 2;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const RTLD_LAZY: c_int = 1;
const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[derive(Debug, Clone)]
pub struct CudaError {
    pub op: &'static str,
    pub code: CuResult,
    pub msg: String,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CUDA {} failed (code {}): {}", self.op, self.code, self.msg)
    }
}
impl std::error::Error for CudaError {}

pub type Result<T> = std::result::Result<T, CudaError>;

#[repr(C)]
struct CopyAttributes {
    source_order: c_uint,
    source_location: [c_int; 2],
    destination_location: [c_int; 2],
    flags: c_uint,
}

type CopyBatch = unsafe extern "C" fn(
    *mut CuDevicePtr, *mut CuDevicePtr, *mut usize, usize,
    *mut CopyAttributes, *mut usize, usize, CuStream,
) -> CuResult;

#[allow(non_snake_case)]
struct DriverApi {
    cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    cuDeviceGet: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut CuContext, CuDevice) -> CuResult,
    cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(CuDevice) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    cuMemGetInfo_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
    cuMemAlloc_v2: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cuMemFree_v2: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CuResult,
    cuMemHostGetDevicePointer_v2:
        unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult,
    cuMemsetD32Async: unsafe extern "C" fn(CuDevicePtr, c_uint, usize, CuStream) -> CuResult,
    cuMemcpyBatchAsync_v2: Option<CopyBatch>,
    cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    cuMemcpyDtoDAsync_v2:
        unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cuStreamDestroy_v2: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamQuery: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamWaitEvent: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,
    cuStreamBeginCapture_v2: unsafe extern "C" fn(CuStream, c_uint) -> CuResult,
    cuStreamEndCapture: unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult,
    cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult,
    cuGraphLaunch: unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult,
    cuGraphDestroy: unsafe extern "C" fn(CuGraph) -> CuResult,
    cuGraphExecDestroy: unsafe extern "C" fn(CuGraphExec) -> CuResult,
    cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cuEventDestroy_v2: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    cuModuleLoadData: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    cuModuleGetFunction:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cuLaunchKernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cuGetErrorString: unsafe extern "C" fn(CuResult, *mut *const c_char) -> CuResult,
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T> {
    let cname = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(lib, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(CudaError {
            op: "dlsym",
            code: -1,
            msg: format!("missing symbol {name} in libcuda.so.1"),
        });
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

impl DriverApi {
    fn load() -> Result<Self> {
        let libname = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(libname.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if lib.is_null() {
            return Err(CudaError {
                op: "dlopen",
                code: -1,
                msg: "failed to load libcuda.so.1".into(),
            });
        }
        unsafe {
            Ok(Self {
                cuInit: load_sym(lib, "cuInit")?,
                cuDeviceGet: load_sym(lib, "cuDeviceGet")?,
                cuDeviceGetName: load_sym(lib, "cuDeviceGetName")?,
                cuDeviceGetAttribute: load_sym(lib, "cuDeviceGetAttribute")?,
                cuDevicePrimaryCtxRetain: load_sym(lib, "cuDevicePrimaryCtxRetain")?,
                cuDevicePrimaryCtxRelease_v2: load_sym(lib, "cuDevicePrimaryCtxRelease_v2")?,
                cuCtxSetCurrent: load_sym(lib, "cuCtxSetCurrent")?,
                cuCtxSynchronize: load_sym(lib, "cuCtxSynchronize")?,
                cuMemGetInfo_v2: load_sym(lib, "cuMemGetInfo_v2")?,
                cuMemAlloc_v2: load_sym(lib, "cuMemAlloc_v2")?,
                cuMemFree_v2: load_sym(lib, "cuMemFree_v2")?,
                cuMemHostAlloc: load_sym(lib, "cuMemHostAlloc")?,
                cuMemFreeHost: load_sym(lib, "cuMemFreeHost")?,
                cuMemHostGetDevicePointer_v2: load_sym(lib, "cuMemHostGetDevicePointer_v2")?,
                cuMemsetD32Async: load_sym(lib, "cuMemsetD32Async")?,
                cuMemcpyBatchAsync_v2: load_sym(lib, "cuMemcpyBatchAsync_v2").ok(),
                cuMemcpyHtoDAsync_v2: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
                cuMemcpyDtoHAsync_v2: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
                cuMemcpyDtoDAsync_v2: load_sym(lib, "cuMemcpyDtoDAsync_v2")?,
                cuStreamCreate: load_sym(lib, "cuStreamCreate")?,
                cuStreamDestroy_v2: load_sym(lib, "cuStreamDestroy_v2")?,
                cuStreamQuery: load_sym(lib, "cuStreamQuery")?,
                cuStreamSynchronize: load_sym(lib, "cuStreamSynchronize")?,
                cuStreamWaitEvent: load_sym(lib, "cuStreamWaitEvent")?,
                cuStreamBeginCapture_v2: load_sym(lib, "cuStreamBeginCapture_v2")?,
                cuStreamEndCapture: load_sym(lib, "cuStreamEndCapture")?,
                cuGraphInstantiateWithFlags: load_sym(lib, "cuGraphInstantiateWithFlags")?,
                cuGraphLaunch: load_sym(lib, "cuGraphLaunch")?,
                cuGraphDestroy: load_sym(lib, "cuGraphDestroy")?,
                cuGraphExecDestroy: load_sym(lib, "cuGraphExecDestroy")?,
                cuEventCreate: load_sym(lib, "cuEventCreate")?,
                cuEventDestroy_v2: load_sym(lib, "cuEventDestroy_v2")?,
                cuEventRecord: load_sym(lib, "cuEventRecord")?,
                cuEventSynchronize: load_sym(lib, "cuEventSynchronize")?,
                cuEventElapsedTime: load_sym(lib, "cuEventElapsedTime")?,
                cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
                cuModuleUnload: load_sym(lib, "cuModuleUnload")?,
                cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
                cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
                cuGetErrorString: load_sym(lib, "cuGetErrorString")?,
            })
        }
    }

    #[inline]
    fn check(&self, code: CuResult, op: &'static str) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let mut s: *const c_char = ptr::null();
        let msg = unsafe {
            if (self.cuGetErrorString)(code, &mut s) == CUDA_SUCCESS && !s.is_null() {
                CStr::from_ptr(s).to_string_lossy().into_owned()
            } else {
                "unknown CUDA error".into()
            }
        };
        Err(CudaError { op, code, msg })
    }
}

/// Owned handle to a retained primary CUDA context on one GPU.
pub struct CudaContext {
    api: Arc<DriverApi>,
    device: CuDevice,
    ctx: CuContext,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Arc<Self>> {
        let api = Arc::new(DriverApi::load()?);
        unsafe {
            api.check((api.cuInit)(0), "cuInit")?;
            let mut device: CuDevice = 0;
            api.check((api.cuDeviceGet)(&mut device, device_ordinal), "cuDeviceGet")?;
            let mut name_buf = [0u8; 256];
            api.check(
                (api.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, device),
                "cuDeviceGetName",
            )?;
            let name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            let mut sm_major = 0;
            let mut sm_minor = 0;
            api.check(
                (api.cuDeviceGetAttribute)(
                    &mut sm_major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    device,
                ),
                "cuDeviceGetAttribute(major)",
            )?;
            api.check(
                (api.cuDeviceGetAttribute)(
                    &mut sm_minor,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                    device,
                ),
                "cuDeviceGetAttribute(minor)",
            )?;
            let mut ctx: CuContext = ptr::null_mut();
            api.check(
                (api.cuDevicePrimaryCtxRetain)(&mut ctx, device),
                "cuDevicePrimaryCtxRetain",
            )?;
            api.check((api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            Ok(Arc::new(Self {
                api,
                device,
                ctx,
                name,
                sm_major,
                sm_minor,
            }))
        }
    }

    pub fn bind_current(&self) -> Result<()> {
        unsafe { self.api.check((self.api.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            self.api
                .check((self.api.cuMemGetInfo_v2)(&mut free, &mut total), "cuMemGetInfo")?;
        }
        Ok((free, total))
    }

    pub fn stream(self: &Arc<Self>) -> Result<Stream> {
        let mut raw: CuStream = ptr::null_mut();
        unsafe {
            self.api
                .check((self.api.cuStreamCreate)(&mut raw, CU_STREAM_NON_BLOCKING), "cuStreamCreate")?;
        }
        Ok(Stream {
            ctx: Arc::clone(self),
            raw,
        })
    }

    pub fn event(self: &Arc<Self>) -> Result<Event> {
        self.event_with(CU_EVENT_DISABLE_TIMING)
    }

    /// An event that notes when the GPU reached it, for [`Event::us_until`].
    pub fn timing_event(self: &Arc<Self>) -> Result<Event> {
        self.event_with(0)
    }

    fn event_with(self: &Arc<Self>, flags: c_uint) -> Result<Event> {
        let mut raw: CuEvent = ptr::null_mut();
        unsafe {
            self.api
                .check((self.api.cuEventCreate)(&mut raw, flags), "cuEventCreate")?;
        }
        Ok(Event {
            ctx: Arc::clone(self),
            raw,
        })
    }

    pub fn alloc_device(self: &Arc<Self>, bytes: usize) -> Result<DeviceBuf> {
        assert!(bytes > 0);
        let mut ptr: CuDevicePtr = 0;
        unsafe {
            self.api
                .check((self.api.cuMemAlloc_v2)(&mut ptr, bytes), "cuMemAlloc")?;
        }
        Ok(DeviceBuf {
            ctx: Arc::clone(self),
            ptr,
            len: bytes,
        })
    }

    /// Allocate 4K-aligned page-locked pinned host RAM (`cuMemHostAlloc`) suitable for both
    /// zero-copy Linux `O_DIRECT` `io_uring` DMA and async PCIe HtoD/DtoH transfers.
    pub fn alloc_pinned(self: &Arc<Self>, bytes: usize) -> Result<PinnedHostBuf> {
        assert!(bytes > 0);
        // Round allocation size to 4K so NVIDIA's small-block sub-allocator never breaks 4K O_DIRECT alignment.
        let alloc_bytes = (bytes + 4095) & !4095;
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe {
            self.api.check(
                (self.api.cuMemHostAlloc)(
                    &mut ptr,
                    alloc_bytes,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                ),
                "cuMemHostAlloc",
            )?;
        }
        Ok(PinnedHostBuf {
            ctx: Arc::clone(self),
            ptr: ptr as *mut u8,
            len: bytes,
        })
    }

    pub fn load_module(self: &Arc<Self>, image: &[u8]) -> Result<CudaModule> {
        let mut raw: CuModule = ptr::null_mut();
        unsafe {
            self.api.check(
                (self.api.cuModuleLoadData)(&mut raw, image.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
        }
        Ok(CudaModule {
            ctx: Arc::clone(self),
            raw,
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            self.api.check((self.api.cuCtxSynchronize)(), "cuCtxSynchronize")
        }
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuDevicePrimaryCtxRelease_v2)(self.device);
        }
    }
}

pub struct Stream {
    ctx: Arc<CudaContext>,
    pub raw: CuStream,
}

impl Stream {
    pub fn is_complete(&self) -> Result<bool> {
        let result = unsafe { (self.ctx.api.cuStreamQuery)(self.raw) };
        if result == 600 { return Ok(false); } // CUDA_ERROR_NOT_READY
        self.ctx.api.check(result, "cuStreamQuery")?;
        Ok(true)
    }

    pub fn wait(&self, ev: &Event) -> Result<()> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuStreamWaitEvent)(self.raw, ev.raw, 0), "cuStreamWaitEvent")
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuStreamSynchronize)(self.raw), "cuStreamSynchronize")
        }
    }

    /// Async PCIe host-to-device copy from pinned memory offset to device pointer.
    ///
    /// # Safety
    /// Caller must ensure `src[..len]` remains valid and unmodified until `self` completes,
    /// and `dst_ptr..dst_ptr+len` is valid device memory.
    pub unsafe fn htod_async(&self, dst_ptr: CuDevicePtr, src: *const u8, len: usize) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyHtoDAsync_v2)(dst_ptr, src as *const c_void, len, self.raw),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    /// Submit independent pinned-host transfers together on drivers with the v2 batch API.
    /// # Safety
    /// The source ranges must remain readable and unchanged until the stream completes.
    /// Every destination range must be valid, disjoint from the others, and large enough.
    pub unsafe fn htod_batch<const N: usize>(&self, copies: [(CuDevicePtr, *const u8, usize); N]) -> Result<()> {
        let Some(copy) = self.ctx.api.cuMemcpyBatchAsync_v2 else {
            for (dst, src, len) in copies {
                unsafe { self.htod_async(dst, src, len)?; }
            }
            return Ok(());
        };
        let mut destinations = copies.map(|(dst, _, _)| dst);
        let mut sources = copies.map(|(_, src, _)| src as CuDevicePtr);
        let mut sizes = copies.map(|(_, _, len)| len);
        // CU_MEMCPY_SRC_ACCESS_ORDER_STREAM also orders reads after a preceding event wait.
        let mut attr = CopyAttributes {
            source_order: 1, source_location: [0; 2], destination_location: [0; 2], flags: 0,
        };
        let mut start = 0;
        let status = unsafe { copy(destinations.as_mut_ptr(), sources.as_mut_ptr(), sizes.as_mut_ptr(),
                                   N, &mut attr, &mut start, 1, self.raw) };
        self.ctx.api.check(status, "cuMemcpyBatchAsync_v2")
    }

    /// # Safety
    /// Caller must ensure `dst[..len]` remains valid until `self` completes.
    pub unsafe fn dtoh_async(&self, dst: *mut u8, src_ptr: CuDevicePtr, len: usize) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyDtoHAsync_v2)(dst as *mut c_void, src_ptr, len, self.raw),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    pub fn dtod_async(&self, dst_ptr: CuDevicePtr, src_ptr: CuDevicePtr, len: usize) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyDtoDAsync_v2)(dst_ptr, src_ptr, len, self.raw),
                "cuMemcpyDtoDAsync",
            )
        }
    }

    pub fn memset_d32_async(&self, dst_ptr: CuDevicePtr, val: u32, count_u32: usize) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemsetD32Async)(dst_ptr, val, count_u32, self.raw),
                "cuMemsetD32Async",
            )
        }
    }

    /// Begin thread-local CUDA stream capture into an executable graph.
    pub fn begin_capture(&self) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuStreamBeginCapture_v2)(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture_v2",
            )
        }
    }

    /// Begin relaxed CUDA stream capture: the capturing thread may still allocate device
    /// memory, for instance scratch sized by the captured work itself.
    pub fn begin_capture_relaxed(&self) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuStreamBeginCapture_v2)(self.raw, CU_STREAM_CAPTURE_MODE_RELAXED),
                "cuStreamBeginCapture_v2",
            )
        }
    }

    /// Abort an in-progress stream capture without instantiating a graph.
    pub fn abort_capture(&self) {
        let mut graph: CuGraph = ptr::null_mut();
        unsafe {
            let _ = (self.ctx.api.cuStreamEndCapture)(self.raw, &mut graph);
            if !graph.is_null() {
                let _ = (self.ctx.api.cuGraphDestroy)(graph);
            }
        }
    }

    /// End stream capture and instantiate a replayable `CudaGraphExec`.
    pub fn end_capture_instantiate(&self) -> Result<CudaGraphExec> {
        let mut graph: CuGraph = ptr::null_mut();
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuStreamEndCapture)(self.raw, &mut graph),
                "cuStreamEndCapture",
            )?;
            let mut exec: CuGraphExec = ptr::null_mut();
            let res = self.ctx.api.check(
                (self.ctx.api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0),
                "cuGraphInstantiateWithFlags",
            );
            let _ = (self.ctx.api.cuGraphDestroy)(graph);
            res?;
            Ok(CudaGraphExec {
                ctx: Arc::clone(&self.ctx),
                raw: exec,
            })
        }
    }
}

/// Owned, instantiated CUDA executable graph (`CUgraphExec`).
pub struct CudaGraphExec {
    ctx: Arc<CudaContext>,
    raw: CuGraphExec,
}

unsafe impl Send for CudaGraphExec {}

impl CudaGraphExec {
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuGraphLaunch)(self.raw, stream.raw), "cuGraphLaunch")
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuGraphExecDestroy)(self.raw);
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuStreamDestroy_v2)(self.raw);
        }
    }
}

pub struct Event {
    ctx: Arc<CudaContext>,
    pub raw: CuEvent,
}

impl Event {
    pub fn record(&self, stream: &Stream) -> Result<()> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuEventRecord)(self.raw, stream.raw), "cuEventRecord")
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuEventSynchronize)(self.raw), "cuEventSynchronize")
        }
    }

    /// Microseconds from this event to `later`. Both must come from [`CudaContext::timing_event`],
    /// be recorded, and have completed.
    pub fn us_until(&self, later: &Event) -> Result<f64> {
        let mut ms = 0f32;
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuEventElapsedTime)(&mut ms, self.raw, later.raw), "cuEventElapsedTime")?;
        }
        Ok(ms as f64 * 1e3)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuEventDestroy_v2)(self.raw);
        }
    }
}

pub struct DeviceBuf {
    ctx: Arc<CudaContext>,
    ptr: CuDevicePtr,
    len: usize,
}

impl DeviceBuf {
    #[inline]
    pub fn ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    #[inline]
    pub fn at(&self, byte_offset: usize) -> CuDevicePtr {
        debug_assert!(byte_offset <= self.len);
        self.ptr + byte_offset as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuMemFree_v2)(self.ptr);
        }
    }
}

pub struct PinnedHostBuf {
    ctx: Arc<CudaContext>,
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedHostBuf {}

impl PinnedHostBuf {
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_i32_mut(&mut self) -> &mut [i32] {
        assert_eq!(self.len % 4, 0);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut i32, self.len / 4) }
    }

    #[inline]
    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        assert_eq!(self.len % 4, 0);
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut f32, self.len / 4) }
    }

    /// Zero-copy GPU-mapped device pointer (`CU_MEMHOSTALLOC_DEVICEMAP`) into this pinned host buffer.
    pub fn device_ptr(&self) -> Result<CuDevicePtr> {
        let mut dev_ptr: CuDevicePtr = 0;
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemHostGetDevicePointer_v2)(&mut dev_ptr, self.ptr as *mut c_void, 0),
                "cuMemHostGetDevicePointer_v2",
            )?;
        }
        Ok(dev_ptr)
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuMemFreeHost)(self.ptr as *mut c_void);
        }
    }
}

pub struct CudaModule {
    ctx: Arc<CudaContext>,
    raw: CuModule,
}

impl CudaModule {
    pub fn function(&self, name: &str) -> Result<CudaFunction> {
        let cname = CString::new(name).unwrap();
        let mut func: CuFunction = ptr::null_mut();
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuModuleGetFunction)(&mut func, self.raw, cname.as_ptr()),
                "cuModuleGetFunction",
            )?;
        }
        Ok(CudaFunction {
            ctx: Arc::clone(&self.ctx),
            raw: func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.ctx.api.cuModuleUnload)(self.raw);
        }
    }
}

pub struct CudaFunction {
    ctx: Arc<CudaContext>,
    raw: CuFunction,
}

impl CudaFunction {
    /// # Safety
    /// Caller must match the kernel's exact C ABI parameter types and buffer lifetimes.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        stream: &Stream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuLaunchKernel)(
                    self.raw,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem,
                    stream.raw,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }
}

const ROUTER_REMAP_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/router_remap.cubin"));

/// Embedded `sm_86` router, DynTopK, FSR remap, resident-renorm, and DMA checksum kernels.
pub struct RouterRemapKernels {
    _module: CudaModule,
    remap: CudaFunction,
    remap_resident_renorm: CudaFunction,
    sigmoid_dyntopk: CudaFunction,
    xor_checksum: CudaFunction,
}

impl RouterRemapKernels {
    pub fn load(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = ctx.load_module(ROUTER_REMAP_CUBIN)?;
        let remap = module.function("m3tis_fsr_remap_i32")?;
        let remap_resident_renorm = module.function("m3tis_fsr_remap_resident_renorm")?;
        let sigmoid_dyntopk = module.function("m3tis_sigmoid_topk_dyntopk_f32")?;
        let xor_checksum = module.function("m3tis_slab_xor_checksum_u32")?;
        Ok(Self {
            _module: module,
            remap,
            remap_resident_renorm,
            sigmoid_dyntopk,
            xor_checksum,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn remap_resident_renorm(
        &self,
        stream: &Stream,
        mut in_picks: CuDevicePtr,
        mut in_wts: CuDevicePtr,
        mut out_picks: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        mut layer_map: CuDevicePtr,
        mut rows: i32,
        mut top_k: i32,
        mut logical_experts: i32,
        mut skip_in: i32,
        mut skip_out: i32,
        mut target_scale: f32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 11] = [
            &mut in_picks as *mut _ as *mut c_void,
            &mut in_wts as *mut _ as *mut c_void,
            &mut out_picks as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut layer_map as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut top_k as *mut _ as *mut c_void,
            &mut logical_experts as *mut _ as *mut c_void,
            &mut skip_in as *mut _ as *mut c_void,
            &mut skip_out as *mut _ as *mut c_void,
            &mut target_scale as *mut _ as *mut c_void,
        ];
        unsafe {
            self.remap_resident_renorm
                .launch((rows as u32, 1, 1), (32, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn remap_i32(
        &self,
        stream: &Stream,
        mut in_picks: CuDevicePtr,
        mut out_picks: CuDevicePtr,
        mut layer_map: CuDevicePtr,
        mut count: i32,
        mut logical_experts: i32,
        mut skip_in: i32,
        mut skip_out: i32,
    ) -> Result<()> {
        let threads = 256u32;
        let blocks = ((count as u32) + threads - 1) / threads;
        let mut args: [*mut c_void; 7] = [
            &mut in_picks as *mut _ as *mut c_void,
            &mut out_picks as *mut _ as *mut c_void,
            &mut layer_map as *mut _ as *mut c_void,
            &mut count as *mut _ as *mut c_void,
            &mut logical_experts as *mut _ as *mut c_void,
            &mut skip_in as *mut _ as *mut c_void,
            &mut skip_out as *mut _ as *mut c_void,
        ];
        unsafe { self.remap.launch((blocks, 1, 1), (threads, 1, 1), 0, stream, &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sigmoid_topk_dyntopk(
        &self,
        stream: &Stream,
        logits: CuDevicePtr,
        bias: CuDevicePtr,
        out_picks: CuDevicePtr,
        out_wts: CuDevicePtr,
        rows: i32,
        experts: i32,
        top_k: i32,
        scale: f32,
        dyn_mass: f32,
        dyn_min_k: i32,
        shared_id: i32,
    ) -> Result<()> {
        self.sigmoid_topk_residency(
            stream, logits, bias, out_picks, out_wts, rows, experts, top_k, scale, dyn_mass,
            dyn_min_k, shared_id, 0, 0.0, top_k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sigmoid_topk_residency(
        &self,
        stream: &Stream,
        mut logits: CuDevicePtr,
        mut bias: CuDevicePtr,
        mut out_picks: CuDevicePtr,
        mut out_wts: CuDevicePtr,
        mut rows: i32,
        mut experts: i32,
        mut top_k: i32,
        mut scale: f32,
        mut dyn_mass: f32,
        mut dyn_min_k: i32,
        mut shared_id: i32,
        mut layer_map: CuDevicePtr,
        mut residency_bias: f32,
        mut strict_k: i32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 14] = [
            &mut logits as *mut _ as *mut c_void,
            &mut bias as *mut _ as *mut c_void,
            &mut out_picks as *mut _ as *mut c_void,
            &mut out_wts as *mut _ as *mut c_void,
            &mut rows as *mut _ as *mut c_void,
            &mut experts as *mut _ as *mut c_void,
            &mut top_k as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
            &mut dyn_mass as *mut _ as *mut c_void,
            &mut dyn_min_k as *mut _ as *mut c_void,
            &mut shared_id as *mut _ as *mut c_void,
            &mut layer_map as *mut _ as *mut c_void,
            &mut residency_bias as *mut _ as *mut c_void,
            &mut strict_k as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sigmoid_dyntopk
                .launch((rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
        }
    }

    pub fn xor_checksum_u32(
        &self,
        stream: &Stream,
        mut data: CuDevicePtr,
        mut out_xor: CuDevicePtr,
        mut n_words: u64,
    ) -> Result<()> {
        stream.memset_d32_async(out_xor, 0, 1)?;
        let blocks = 256u32;
        let threads = 256u32;
        let mut args: [*mut c_void; 3] = [
            &mut data as *mut _ as *mut c_void,
            &mut out_xor as *mut _ as *mut c_void,
            &mut n_words as *mut _ as *mut c_void,
        ];
        unsafe {
            self.xor_checksum
                .launch((blocks, 1, 1), (threads, 1, 1), 0, stream, &mut args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // These test buffers contain plain numeric elements with no padding or invalid bit patterns.
    pub(crate) trait Scalar: Copy + Default {}
    impl Scalar for u8 {}
    impl Scalar for u16 {}
    impl Scalar for u64 {}
    impl Scalar for i32 {}
    impl Scalar for f32 {}

    pub(crate) fn upload<T: Scalar>(ctx: &Arc<CudaContext>, stream: &Stream, data: &[T]) -> DeviceBuf {
        let buf = ctx.alloc_device(std::mem::size_of_val(data)).unwrap();
        unsafe { stream.htod_async(buf.ptr(), data.as_ptr().cast(), buf.len()).unwrap() };
        stream.synchronize().unwrap();
        buf
    }

    pub(crate) fn read<T: Scalar>(stream: &Stream, buf: &DeviceBuf) -> Vec<T> {
        assert_eq!(buf.len() % size_of::<T>(), 0);
        let mut data = vec![T::default(); buf.len() / size_of::<T>()];
        unsafe { stream.dtoh_async(data.as_mut_ptr().cast(), buf.ptr(), buf.len()).unwrap() };
        stream.synchronize().unwrap();
        data
    }

    #[test]
    fn gpu_inkling2_small_router_no_shared_expert() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let router = RouterRemapKernels::load(&ctx).unwrap();
        let inkling = nvfp4_moe::Nvfp4MoeKernels::load(&ctx).unwrap();
        let (experts, top_k, scale) = (384usize, 8usize, 8.0f64);
        let logits: Vec<_> = (0..experts).map(|e| e as f32 / 80.0 - 2.0).collect();
        let prob: Vec<_> = logits.iter().map(|&x| 1.0 / (1.0 + (-f64::from(x)).exp())).collect();
        let map: Vec<i32> = (0..experts).map(|e| if e % 3 == 0 { (e / 3) as i32 } else { -1 }).collect();
        let dl = upload(&ctx, &stream, &logits);
        let dm = upload(&ctx, &stream, &map);
        let bias = upload(&ctx, &stream, &vec![0.0f32; experts]);
        let buf = || ctx.alloc_device((top_k + 1) * 4).unwrap();
        let (p, w, mp, mw) = (buf(), buf(), buf(), buf());

        for (bonus, mass) in [(0.0f32, 0.0), (0.125, 0.0), (0.125, 0.5)] {
            router
                .sigmoid_topk_residency(
                    &stream,
                    dl.ptr(),
                    0,
                    p.ptr(),
                    w.ptr(),
                    1,
                    experts as i32,
                    top_k as i32,
                    scale as f32,
                    mass,
                    2,
                    -1,
                    dm.ptr(),
                    bonus,
                    2,
                )
                .unwrap();
            let mut chosen = Vec::new();
            for rank in 0..top_k {
                let score =
                    |e: usize| prob[e] + if rank >= 2 && map[e] >= 0 { f64::from(bonus) } else { 0.0 };
                let e = (0..experts)
                    .filter(|e| !chosen.contains(e))
                    .max_by(|&a, &b| score(a).total_cmp(&score(b)))
                    .unwrap();
                chosen.push(e);
            }
            if mass > 0.0 {
                chosen.sort_by(|&a, &b| prob[b].total_cmp(&prob[a]));
                let target = f64::from(mass) * chosen.iter().map(|&e| prob[e]).sum::<f64>();
                let mut cum = 0.0;
                let keep = chosen
                    .iter()
                    .position(|&e| {
                        cum += prob[e];
                        cum >= target
                    })
                    .unwrap()
                    + 1;
                chosen.truncate(keep.max(2));
            }
            let sum = chosen.iter().map(|&e| prob[e]).sum::<f64>();
            let resident_sum = chosen.iter().filter(|&&e| map[e] >= 0).map(|&e| prob[e]).sum::<f64>();
            let mut ids = vec![-1; top_k + 1];
            let mut weights = vec![0.0; top_k + 1];
            let mut mapped = ids.clone();
            let mut renorm = weights.clone();
            for (rank, &e) in chosen.iter().enumerate() {
                ids[rank] = e as i32;
                weights[rank] = scale * prob[e] / sum;
                mapped[rank] = map[e];
                if map[e] >= 0 {
                    renorm[rank] = scale * prob[e] / resident_sum;
                }
            }
            let check = |p: &DeviceBuf, w: &DeviceBuf, ids: &[i32], weights: &[f64]| {
                assert_eq!(&read::<i32>(&stream, p)[..ids.len()], ids);
                for (actual, expected) in read::<f32>(&stream, w).into_iter().zip(weights) {
                    if *expected == 0.0 {
                        assert_eq!(actual, 0.0);
                    }
                    assert!((f64::from(actual) - expected).abs() < 1e-6);
                }
            };
            check(&p, &w, &ids, &weights);
            router
                .remap_resident_renorm(
                    &stream,
                    p.ptr(),
                    w.ptr(),
                    mp.ptr(),
                    mw.ptr(),
                    dm.ptr(),
                    1,
                    top_k as i32,
                    experts as i32,
                    -1,
                    -1,
                    scale as f32,
                )
                .unwrap();
            check(&mp, &mw, &mapped, &renorm);
            if bonus == 0.0 {
                inkling
                    .moe_router(
                        &stream,
                        dl.ptr(),
                        bias.ptr(),
                        p.ptr(),
                        w.ptr(),
                        1,
                        experts,
                        top_k,
                        scale as f32,
                    )
                    .unwrap();
                check(&p, &w, &ids[..top_k], &weights[..top_k]);
            }
        }
    }

    #[test]
    fn gpu_pinned_remap_and_fused_dyntopk_sm86() {
        let ctx = CudaContext::new(0).expect("open RTX 3090");
        assert!(ctx.sm_major >= 8, "expected sm_8x, got {}.{}", ctx.sm_major, ctx.sm_minor);
        let stream = ctx.stream().unwrap();
        let kernels = RouterRemapKernels::load(&ctx).expect("load sm_86 cubin");

        // 1. Verify pinned host alignment (4K) & fused sigmoid + DynTopK kernel
        let e = 288usize;
        let mut h_logits = ctx.alloc_pinned(e * 4).unwrap();
        assert_eq!((h_logits.as_ptr() as usize) % 4096, 0);
        for v in h_logits.as_f32_mut().iter_mut() {
            *v = -6.0;
        }
        // Make 4 dominant experts (mass >> 80%) and 4 weak tail experts
        for &idx in &[10usize, 42, 100, 250] {
            h_logits.as_f32_mut()[idx] = 5.0;
        }
        for &idx in &[1usize, 2, 3, 4] {
            h_logits.as_f32_mut()[idx] = -2.0;
        }
        let d_logits = ctx.alloc_device(e * 4).unwrap();
        let d_picks = ctx.alloc_device(9 * 4).unwrap();
        let d_wts = ctx.alloc_device(9 * 4).unwrap();
        let mut h_picks = ctx.alloc_pinned(9 * 4).unwrap();
        let mut h_wts = ctx.alloc_pinned(9 * 4).unwrap();

        unsafe {
            stream.htod_async(d_logits.ptr(), h_logits.as_ptr(), e * 4).unwrap();
        }
        kernels
            .sigmoid_topk_dyntopk(
                &stream,
                d_logits.ptr(),
                0,
                d_picks.ptr(),
                d_wts.ptr(),
                1,
                e as i32,
                8,
                2.5,
                0.80,
                4,
                288,
            )
            .unwrap();
        unsafe {
            stream.dtoh_async(h_picks.as_mut_ptr(), d_picks.ptr(), 9 * 4).unwrap();
            stream.dtoh_async(h_wts.as_mut_ptr(), d_wts.ptr(), 9 * 4).unwrap();
        }
        stream.synchronize().unwrap();

        let p = &h_picks.as_i32_mut()[..9];
        let w = &h_wts.as_f32_mut()[..9];
        // Top 4 kept, bottom 4 pruned to shared_id (288) with weight 0, slot 8 = shared (288, 1.0)
        assert_eq!(p[4..9], [288, 288, 288, 288, 288]);
        assert_eq!(w[4..8], [0.0, 0.0, 0.0, 0.0]);
        assert!((w[0..4].iter().sum::<f32>() - 2.5).abs() < 1e-4);
        assert_eq!(w[8], 1.0);

        // 2. Verify FSR remap kernel
        let mut h_map = ctx.alloc_pinned(e * 4).unwrap();
        h_map.as_i32_mut().fill(-1);
        h_map.as_i32_mut()[10] = 7;
        h_map.as_i32_mut()[42] = 19;
        h_map.as_i32_mut()[100] = 3;
        h_map.as_i32_mut()[250] = 55;
        let d_map = ctx.alloc_device(e * 4).unwrap();
        let d_mapped = ctx.alloc_device(9 * 4).unwrap();
        unsafe {
            stream.htod_async(d_map.ptr(), h_map.as_ptr(), e * 4).unwrap();
        }
        kernels
            .remap_i32(&stream, d_picks.ptr(), d_mapped.ptr(), d_map.ptr(), 9, 288, 288, 566)
            .unwrap();
        unsafe {
            stream.dtoh_async(h_picks.as_mut_ptr(), d_mapped.ptr(), 9 * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let mut slots: Vec<i32> = h_picks.as_i32_mut()[0..4].to_vec();
        slots.sort();
        assert_eq!(slots, vec![3, 7, 19, 55]);
        assert_eq!(h_picks.as_i32_mut()[4..9], [566, 566, 566, 566, 566]);

        // 3. Verify zero-sync resident-only mask & renorm when 2 of 4 picked experts are absent (-1)
        h_map.as_i32_mut()[100] = -1;
        h_map.as_i32_mut()[250] = -1;
        unsafe {
            stream.htod_async(d_map.ptr(), h_map.as_ptr(), e * 4).unwrap();
        }
        let d_wts_out = ctx.alloc_device(9 * 4).unwrap();
        kernels
            .remap_resident_renorm(
                &stream,
                d_picks.ptr(),
                d_wts.ptr(),
                d_mapped.ptr(),
                d_wts_out.ptr(),
                d_map.ptr(),
                1,
                8,
                288,
                288,
                566,
                2.5,
            )
            .unwrap();
        unsafe {
            stream.dtoh_async(h_picks.as_mut_ptr(), d_mapped.ptr(), 9 * 4).unwrap();
            stream.dtoh_async(h_wts.as_mut_ptr(), d_wts_out.ptr(), 9 * 4).unwrap();
        }
        stream.synchronize().unwrap();
        let kept_slots: Vec<i32> = h_picks.as_i32_mut()[..8]
            .iter()
            .copied()
            .filter(|&s| s != 566)
            .collect();
        assert_eq!(kept_slots.len(), 2);
        let sum_kept: f32 = h_wts.as_f32_mut()[..8].iter().sum();
        assert!((sum_kept - 2.5).abs() < 1e-4, "renorm sum failed: {sum_kept}");
        assert_eq!(h_wts.as_f32_mut()[8], 1.0);
    }

    #[test]
    fn cuda_graph_capture_and_replay() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.stream().unwrap();
        let kernels = RouterRemapKernels::load(&ctx).unwrap();

        let d_in = ctx.alloc_device(4 * 4).unwrap();
        let d_out = ctx.alloc_device(4 * 4).unwrap();
        let d_map = ctx.alloc_device(8 * 4).unwrap();
        let mut h_in = ctx.alloc_pinned(4 * 4).unwrap();
        let mut h_out = ctx.alloc_pinned(4 * 4).unwrap();
        let mut h_map = ctx.alloc_pinned(8 * 4).unwrap();
        h_map.as_i32_mut().copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        unsafe {
            stream.htod_async(d_map.ptr(), h_map.as_ptr(), 8 * 4).unwrap();
        }
        stream.synchronize().unwrap();

        stream.begin_capture().unwrap();
        kernels
            .remap_i32(&stream, d_in.ptr(), d_out.ptr(), d_map.ptr(), 4, 8, 8, 99)
            .unwrap();
        let graph = stream.end_capture_instantiate().unwrap();

        // Replay 1
        h_in.as_i32_mut().copy_from_slice(&[0, 2, 5, 7]);
        unsafe {
            stream.htod_async(d_in.ptr(), h_in.as_ptr(), 4 * 4).unwrap();
        }
        graph.launch(&stream).unwrap();
        unsafe {
            stream.dtoh_async(h_out.as_mut_ptr(), d_out.ptr(), 4 * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_out.as_i32_mut(), &[10, 30, 60, 80]);

        // Replay 2 with updated input
        h_in.as_i32_mut().copy_from_slice(&[7, 4, 1, 8]);
        unsafe {
            stream.htod_async(d_in.ptr(), h_in.as_ptr(), 4 * 4).unwrap();
        }
        graph.launch(&stream).unwrap();
        unsafe {
            stream.dtoh_async(h_out.as_mut_ptr(), d_out.ptr(), 4 * 4).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(h_out.as_i32_mut(), &[80, 50, 20, 99]);
    }
}
