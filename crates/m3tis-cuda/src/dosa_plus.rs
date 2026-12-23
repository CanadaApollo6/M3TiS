//! DoSA++ screening and exact Q4 reranking. The module owns one reusable,
//! stream-ordered workspace. Keep it alive across graph capture and replay.
use crate::{
    CuDevicePtr, CudaContext, CudaError, CudaFunction, CudaModule, DeviceBuf, Result, Stream,
};
use std::{
    mem::{offset_of, size_of},
    sync::Arc,
};

const GROUP_BYTES: usize = 91_184;
const CHUNK: usize = 32;
const CAP: u32 = 16_384;

pub fn scratch_bytes(rows: usize) -> usize {
    rows.min(CHUNK).div_ceil(4) * GROUP_BYTES
}

#[derive(Clone, Copy, Debug)]
pub struct DosaConfig {
    /// Zero selects the token or pooled default at the point of use.
    pub min_keys: usize,
    /// Zero selects four times K.
    pub target: u32,
    pub seed_recent: u32,
    pub sink_keys: u32,
}
impl Default for DosaConfig {
    fn default() -> Self {
        Self {
            min_keys: 0,
            target: 0,
            seed_recent: 2048,
            sink_keys: 128,
        }
    }
}
impl DosaConfig {
    pub fn threshold(&self, ratio: u32) -> usize {
        match self.min_keys {
            0 if ratio == 1 => 24_576,
            0 => (49_152 / (ratio.max(1) as usize)).max(12_288),
            n => n,
        }
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum Kind {
    #[default]
    Ernie,
    DeepSeek,
    Glm,
}

// CUDA's by-value Launch parameter, including its trailing alignment padding.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Launch {
    pub q: CuDevicePtr,
    pub keys: CuDevicePtr,
    pub prefix: CuDevicePtr,
    pub w: CuDevicePtr,
    pub pos: CuDevicePtr,
    pub ctrl: CuDevicePtr,
    pub scores: CuDevicePtr,
    pub out: CuDevicePtr,
    pub lens: CuDevicePtr,
    pub groups: CuDevicePtr,
    pub kind: Kind,
    pub rows: u32,
    pub heads: u32,
    pub width: u32,
    pub topk: u32,
    pub stride: u32,
    pub ratio: u32,
    pub split: u32,
    pub ring: u32,
    pub start: u32,
    pub offset: u32,
    pub trunk: u32,
    pub branch: u32,
    pub min_keys: u32,
    pub target: u32,
    pub recent: u32,
    pub sinks: u32,
    pub qscale: f32,
    pub wscale: f32,
    pub pad: u32,
}
const _: () = {
    assert!(size_of::<Launch>() == 160);
    assert!(offset_of!(Launch, kind) == 80);
    assert!(offset_of!(Launch, qscale) == 148);
};

pub struct DosaPlusOps {
    _module: CudaModule,
    workspace: DeviceBuf,
    config: DosaConfig,
    init: CudaFunction,
    probe: CudaFunction,
    fold: CudaFunction,
    screen: CudaFunction,
    finish: CudaFunction,
    rerank: CudaFunction,
    select: CudaFunction,
}

impl DosaPlusOps {
    pub fn load(ctx: &Arc<CudaContext>, config: DosaConfig) -> Result<Self> {
        let module = ctx.load_module(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/dosa_plus_ops.cubin"
        )))?;
        Ok(Self {
            init: module.function("dosa_init")?,
            probe: module.function("dosa_probe")?,
            fold: module.function("dosa_fold_and_calibrate")?,
            screen: module.function("dosa_coarse_screen_q4")?,
            finish: module.function("dosa_finish_union")?,
            rerank: module.function("dosa_shared_rerank_q4")?,
            select: module.function("dosa_select_topk")?,
            workspace: ctx.alloc_device(scratch_bytes(CHUNK))?,
            config,
            _module: module,
        })
    }

    /// Reject unsupported shapes before enqueueing anything. Device history
    /// can be shorter than width, including on a subsequent graph replay.
    pub fn eligible(&self, width: u32, ratio: u32, topk: u32) -> bool {
        matches!(topk, 512 | 2048) && width > topk && width as usize >= self.config.threshold(ratio)
    }

    pub(crate) fn run(&self, s: &Stream, mut a: Launch) -> Result<()> {
        if s.ctx.ctx != self.workspace.ctx.ctx
            || !self.eligible(a.width, a.ratio, a.topk)
            || a.rows == 0
            || a.width > i32::MAX as u32 - 256
            || a.rows > i32::MAX as u32
            || !matches!(a.heads, 32 | 64)
            || a.ratio == 0
        {
            return Err(CudaError {
                op: "DoSA++",
                code: 1,
                msg: "invalid context or shape".into(),
            });
        }
        a.min_keys = self.config.threshold(a.ratio) as u32;
        a.target = if self.config.target == 0 {
            4 * a.topk
        } else {
            self.config.target.min(CAP)
        };
        a.recent = self.config.seed_recent.min(a.width);
        a.sinks = self.config.sink_keys.min(a.width);
        a.groups = self.workspace.ptr();
        let rows = a.rows;
        for offset in (0..rows).step_by(CHUNK) {
            let mut b = a;
            b.offset = offset;
            b.rows = (rows - offset).min(CHUNK as u32);
            let r = u64::from(offset);
            b.q += r * u64::from(a.heads) * 256;
            b.w += r * u64::from(a.heads) * if a.kind == Kind::Ernie { 4 } else { 2 };
            if a.pos != 0 {
                b.pos += r * 4;
            }
            if a.lens != 0 {
                b.lens += r * 4;
            }
            b.scores += r * u64::from(a.width) * 4;
            b.out += r * u64::from(a.stride) * 4;
            let groups = b.rows.div_ceil(4);
            let grid = |tile| {
                let n = a.width.div_ceil(tile);
                (groups, n.min(65535), n.div_ceil(65535))
            };
            let launch = |f: &CudaFunction, grid, threads| unsafe {
                f.launch(
                    grid,
                    (threads, 1, 1),
                    0,
                    s,
                    &mut [std::ptr::from_ref(&b).cast_mut().cast()],
                )
            };
            launch(&self.init, (groups, 1, 1), 32)?;
            launch(&self.probe, (b.rows, 64, 1), 256)?;
            launch(&self.fold, (b.rows, 1, 1), 256)?;
            launch(&self.screen, grid(16), 256)?;
            launch(&self.finish, (groups, 1, 1), 32)?;
            launch(
                &self.rerank,
                grid(if a.kind == Kind::Glm { 32 } else { 64 }),
                128,
            )?;
            launch(&self.select, (b.rows, 1, 1), 256)?;
        }
        Ok(())
    }

    /// Select 512 pools, expand tokens and append the causal or tree tail.
    /// # Safety
    /// Same stream, lifetimes and non-overlapping storage as GLM score/select.
    /// q, w and keys are BF16 [rows,32,128], [rows,32] and [ring,128].
    /// Scores, tokens, counts are [rows,width], [rows,stride], [rows].
    /// Optional ctrl points to three i32 values. Order workspace use on one stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn glm(
        &self,
        s: &Stream,
        q: u64,
        w: u64,
        keys: u64,
        scores: u64,
        out: u64,
        lens: u64,
        start: usize,
        width: usize,
        ring: usize,
        stride: usize,
        rows: usize,
        trunk: usize,
        branch: usize,
        ctrl: u64,
        qscale: f32,
        wscale: f32,
    ) -> Result<()> {
        if ring == 0
            || stride < 2051
            || (q | keys) % 16 != 0
            || [start, width, ring, stride, rows, trunk, branch]
                .iter()
                .any(|&x| x > i32::MAX as usize)
        {
            return Err(CudaError {
                op: "DoSA++ GLM",
                code: 1,
                msg: "invalid pool dimensions".into(),
            });
        }
        self.run(
            s,
            Launch {
                kind: Kind::Glm,
                q,
                w,
                keys,
                scores,
                out,
                lens,
                ctrl,
                start: start as u32,
                width: width as u32,
                ring: ring as u32,
                stride: stride as u32,
                rows: rows as u32,
                trunk: trunk as u32,
                branch: branch as u32,
                ratio: 4,
                heads: 32,
                topk: 512,
                qscale,
                wscale,
                ..Launch::default()
            },
        )
    }
}

#[cfg(test)]
mod tests;
