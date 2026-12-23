//! Tiered EXL3 expert execution for Inkling-2.

use crate::engine::LoadOptions;
use crate::glm53::{ForwardOpts, read_mem_available_gib};
use crate::inkling2::Inkling2Config;
use crate::pack_identity::{INDEX, check_meta_for_layout, check_sample, check_shards};
use m3tis_cache::scales::{Exl3HostScales, Exl3ScaleBank, NUM_SCALES, PF_SCALE_SLOTS};
use m3tis_cache::{PF_STAGE_SLOTS, PF_WAVE_SLOTS, PoolStats, TieredExpertPool};
use m3tis_cuda::exl3::{
    Codebook, Exl3ExpertsView, Exl3MoeKernels, Exl3MoeScratch, Exl3PrefillScratch, InputDType,
};
use m3tis_cuda::inkling2_ops::Inkling2OpsKernels;
use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, PinnedHostBuf, RouterRemapKernels, Stream};
use m3tis_format::{Exl3BlockMap, PackCatalog};
use m3tis_format::json::{JsonVal, parse_json};
use m3tis_format::reap::ReapProfile;
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAX_DEMAND_KEYS: usize = 64;
const DECODE_ROWS: usize = 16;
const PREFILL_PAIRS: usize = 1024;
const PREFILL_TILES: usize = 128;
const GIB: f64 = (1u64 << 30) as f64;

pub(crate) struct Inkling2Exl3Moe {
    ctx: Arc<CudaContext>,
    pub(crate) pool: TieredExpertPool,
    scales: Exl3ScaleBank,
    exl3: Exl3MoeKernels,
    router_remap: RouterRemapKernels,
    exl3_sc: Exl3MoeScratch,
    pf: PrefillScratch,
    vram_ptrs: [DeviceBuf; 3],
    d_picks: DeviceBuf,
    d_wts: DeviceBuf,
    d_mapped: DeviceBuf,
    d_wts_renorm: DeviceBuf,
    d_moe_out_f32: DeviceBuf,
    h_picks: PinnedHostBuf,
    h_wts: PinnedHostBuf,
    active_keys: Vec<usize>,
    strict_keys: Vec<usize>,
    skipped_cold: Vec<usize>,
    fwd_opts: ForwardOpts,
    stats_base: PoolStats,
    pub(crate) reap_profile: Option<ReapProfile>,
    pub(crate) reap_trace_dir: Option<PathBuf>,
}

impl Inkling2Exl3Moe {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        pack_path: &Path,
        pack: &PackCatalog,
        cfg: &Inkling2Config,
        opts: &LoadOptions,
        max_rows: usize,
        host_scales: Exl3HostScales,
        block_map: Option<&Exl3BlockMap>,
    ) -> Result<Self, Box<dyn Error>> {
        let routed_inter = block_map.map_or(cfg.inter, |m| m.kept_inter);
        let exl3 = Exl3MoeKernels::load(ctx)?;
        let router_remap = RouterRemapKernels::load(ctx)?;
        let slots = cfg.top_k + 1;
        let exl3_sc = Exl3MoeScratch::alloc(ctx, DECODE_ROWS, slots, cfg.hidden, routed_inter, 4)?;
        let pf = PrefillScratch::alloc(ctx, cfg, routed_inter)?;
        let d_picks = ctx.alloc_device(max_rows * slots * 4)?;
        let d_wts = ctx.alloc_device(max_rows * slots * 4)?;
        let d_mapped = ctx.alloc_device(DECODE_ROWS * slots * 4)?;
        let d_wts_renorm = ctx.alloc_device(DECODE_ROWS * slots * 4)?;
        let d_moe_out_f32 = ctx.alloc_device(max_rows * cfg.hidden * 4)?;
        let h_picks = ctx.alloc_pinned(max_rows * slots * 4)?;
        let h_wts = ctx.alloc_pinned(max_rows * slots * 4)?;

        let (free, _) = ctx.mem_info()?;
        let min_expert_bytes = pack
            .entries
            .iter()
            .filter(|e| !e.is_pruned())
            .map(|e| e.total_disk_bytes())
            .min()
            .ok_or("Inkling-2 expert pack has no live experts")?;
        let scale_bytes = (0..NUM_SCALES)
            .map(|s| host_scales.ram_slice(s).len())
            .sum::<usize>()
            / pack.total_experts();
        let vram_gib = opts.vram_gib.filter(|gib| *gib > 0.0).unwrap_or_else(|| {
            let free = free as f64
                - opts.vram_headroom_gib.max(1.2) * GIB
                - (PF_SCALE_SLOTS * scale_bytes) as f64;
            // Bound scale mirrors and pointer tables using the smallest expert slot size.
            let trellis_share =
                min_expert_bytes as f64 / (min_expert_bytes + scale_bytes + 24) as f64;
            free.max(0.0) * trellis_share / GIB
        });
        let ram_gib = if opts.ram_gib > 0.0 {
            opts.ram_gib
        } else {
            read_mem_available_gib().map_or(0.0, |available| {
                (available - 16.2).max(0.0)
            })
        };
        let pool = TieredExpertPool::open_bounded(
            ctx,
            pack_path,
            vram_gib,
            ram_gib,
            opts.ram_policy,
            opts.sqpoll,
            MAX_DEMAND_KEYS,
        )?;
        pool.catalog.require_exl3()?;
        // The pool reopens the pack after the (potentially long) scale load.
        let blocks = Exl3BlockMap::for_pack(pack_path, &pool.catalog, cfg.hidden, cfg.inter)?;
        if pool.catalog.entries != pack.entries || blocks.as_ref() != block_map {
            return Err("Inkling-2 pack layout or block masks changed during load".into());
        }
        let scales = host_scales.with_vram(ctx, pool.vram_slots())?;
        let (vram_ptrs, _) = pool.build_exl3_slot_tables(ctx, stream, opts.exl3_k2)?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            pool,
            scales,
            exl3,
            router_remap,
            exl3_sc,
            pf,
            vram_ptrs,
            d_picks,
            d_wts,
            d_mapped,
            d_wts_renorm,
            d_moe_out_f32,
            h_picks,
            h_wts,
            active_keys: Vec::with_capacity(MAX_DEMAND_KEYS),
            strict_keys: Vec::with_capacity(MAX_DEMAND_KEYS),
            skipped_cold: Vec::with_capacity(MAX_DEMAND_KEYS),
            fwd_opts: ForwardOpts::default(),
            stats_base: PoolStats::default(),
            reap_profile: None,
            reap_trace_dir: None,
        })
    }

    pub(crate) fn prewarm(
        &mut self,
        stream: &Stream,
        opts: &LoadOptions,
    ) -> Result<(usize, usize, f64), Box<dyn Error>> {
        if opts.prewarm_vram {
            self.pool.prewarm_vram(
                stream,
                &mut self.scales,
                opts.prewarm_cold,
                opts.prewarm_ram,
            )
        } else {
            Ok((0, 0, 0.0))
        }
    }

    pub(crate) fn expert_vram_bytes(&self) -> usize {
        self.pool.expert_vram_bytes()
            + self.scales.strides.iter().sum::<usize>() * (self.pool.vram_slots() + PF_SCALE_SLOTS)
    }

    pub(crate) fn stats(&self) -> PoolStats {
        crate::engine::pool_stats_delta(self.pool.stats, self.stats_base)
    }

    pub(crate) fn reap_active(&self) -> bool {
        self.reap_profile.is_some() || self.reap_trace_dir.is_some()
    }

    pub(crate) fn reset_stats(&mut self) {
        self.stats_base = self.pool.stats;
    }

    pub(crate) fn apply_forward_options(&mut self, opts: ForwardOpts) {
        self.fwd_opts = opts;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &mut self,
        cfg: &Inkling2Config,
        stream: &Stream,
        ops: &Inkling2OpsKernels,
        layer_idx: usize,
        router_logits: CuDevicePtr,
        router_bias: CuDevicePtr,
        input: CuDevicePtr,
        output: CuDevicePtr,
        rows: usize,
        is_decode_step: bool,
    ) -> Result<(), Box<dyn Error>> {
        let base = layer_idx * cfg.num_experts;
        let layer_map = self.pool.dev_map_ptr() + (base * 4) as u64;
        let slots = cfg.top_k + 1;
        let reap_active = self.reap_profile.is_some() || (!is_decode_step && self.reap_trace_dir.is_some());
        let opts = if !reap_active && is_decode_step && rows <= DECODE_ROWS {
            self.fwd_opts
        } else {
            ForwardOpts::default()
        };
        let mass_gate = !reap_active && is_decode_step && opts.nvme_mass > 0.0;
        self.route(
            cfg,
            stream,
            router_logits,
            router_bias,
            rows,
            layer_map,
            opts,
        )?;
        if rows > DECODE_ROWS || reap_active {
            self.read_routes(stream, rows * slots, true)?;
            if !is_decode_step && let Some(dir) = &self.reap_trace_dir {
                let mut hidden = vec![0u16; rows * cfg.hidden];
                unsafe { stream.dtoh_async(hidden.as_mut_ptr().cast(), input, hidden.len() * 2)? };
                stream.synchronize()?;
                // Streaming prefill consumes d_wts directly, including route_scale. Only
                // budgeted decode with skipped experts uses d_wts_renorm.
                write_prefill_trace(
                    dir, layer_idx, cfg.hidden, cfg.top_k, &hidden,
                    &self.h_picks.as_i32_mut()[..rows * slots],
                    &self.h_wts.as_f32_mut()[..rows * slots],
                )?;
            }
            self.stream_prefill(cfg, stream, base, rows, input)?;
        } else {
            self.read_routes(stream, rows * slots, mass_gate)?;
            self.active_keys.clear();
            let mut fits = true;
            'rows: for row in self.h_picks.as_i32_mut()[..rows * slots].chunks_exact(slots) {
                for &expert in &row[..cfg.top_k] {
                    if expert < 0 {
                        continue;
                    }
                    let key = base + expert as usize;
                    if !self.active_keys.contains(&key) {
                        if self.active_keys.len() == MAX_DEMAND_KEYS {
                            fits = false;
                            break 'rows;
                        }
                        self.active_keys.push(key);
                    }
                }
            }
            if fits && self.pool.can_demand(&self.active_keys) {
                for &expert in self.h_picks.as_i32_mut()[..rows * slots]
                    .iter()
                    .filter(|&&e| e >= 0)
                {
                    self.pool.expert_hits[base + expert as usize] += 1;
                }
                self.run_decode(cfg, stream, base, rows, input, layer_map, opts)?;
            } else {
                // A streaming fallback must also undo any residency/DynTopK routing decisions.
                if opts.residency_bias > 0.0 || opts.dyn_topk_mass > 0.0 {
                    self.route(
                        cfg,
                        stream,
                        router_logits,
                        router_bias,
                        rows,
                        layer_map,
                        ForwardOpts::default(),
                    )?;
                }
                self.read_routes(stream, rows * slots, true)?;
                self.stream_prefill(cfg, stream, base, rows, input)?;
            }
        }
        ops.f32_to_bf16(stream, self.d_moe_out_f32.ptr(), output, rows * cfg.hidden)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn route(
        &self,
        cfg: &Inkling2Config,
        stream: &Stream,
        router_logits: CuDevicePtr,
        router_bias: CuDevicePtr,
        rows: usize,
        layer_map: CuDevicePtr,
        opts: ForwardOpts,
    ) -> m3tis_cuda::Result<()> {
        self.router_remap.sigmoid_topk_residency(
            stream,
            router_logits,
            router_bias,
            self.d_picks.ptr(),
            self.d_wts.ptr(),
            rows as i32,
            cfg.num_experts as i32,
            cfg.top_k as i32,
            cfg.route_scale,
            opts.dyn_topk_mass,
            opts.dyn_topk_min_k.min(cfg.top_k) as i32,
            -1,
            layer_map,
            opts.residency_bias,
            opts.residency_strict_k.min(cfg.top_k) as i32,
        )
    }

    fn read_routes(
        &mut self,
        stream: &Stream,
        picks: usize,
        read_wts: bool,
    ) -> m3tis_cuda::Result<()> {
        unsafe {
            stream.dtoh_async(self.h_picks.as_mut_ptr(), self.d_picks.ptr(), picks * 4)?;
            if read_wts {
                stream.dtoh_async(self.h_wts.as_mut_ptr(), self.d_wts.ptr(), picks * 4)?;
            }
        }
        stream.synchronize()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decode(
        &mut self,
        cfg: &Inkling2Config,
        stream: &Stream,
        base: usize,
        rows: usize,
        input: CuDevicePtr,
        layer_map: CuDevicePtr,
        opts: ForwardOpts,
    ) -> Result<(), Box<dyn Error>> {
        let slots = cfg.top_k + 1;
        let use_mass = opts.nvme_mass > 0.0;
        let use_budget = use_mass || (1..cfg.top_k).contains(&opts.nvme_strict_k);
        self.skipped_cold.clear();
        if use_budget {
            self.pool.poll_spec_only()?;
            self.strict_keys.clear();
            let picks = self.h_picks.as_i32_mut();
            let weights = self.h_wts.as_f32_mut();
            for row in 0..rows {
                let off = row * slots;
                select_strict_keys(
                    &self.pool,
                    &picks[off..off + cfg.top_k],
                    &weights[off..off + cfg.top_k],
                    base,
                    opts,
                    &mut self.strict_keys,
                );
            }
            self.pool.demand_with_scales_budget(
                stream,
                base,
                cfg.num_experts,
                &self.active_keys,
                &self.strict_keys,
                !use_mass,
                &mut self.scales,
                &mut self.skipped_cold,
            )?;
        } else {
            self.pool.demand_with_scales(
                stream,
                base,
                cfg.num_experts,
                &self.active_keys,
                &mut self.scales,
            )?;
        }

        let skip_out = self.pool.vram_slots() as i32;
        let wts = if self.skipped_cold.is_empty() {
            self.router_remap.remap_i32(
                stream,
                self.d_picks.ptr(),
                self.d_mapped.ptr(),
                layer_map,
                (rows * slots) as i32,
                cfg.num_experts as i32,
                -1,
                skip_out,
            )?;
            self.d_wts.ptr()
        } else {
            self.router_remap.remap_resident_renorm(
                stream,
                self.d_picks.ptr(),
                self.d_wts.ptr(),
                self.d_mapped.ptr(),
                self.d_wts_renorm.ptr(),
                layer_map,
                rows as i32,
                cfg.top_k as i32,
                cfg.num_experts as i32,
                -1,
                skip_out,
                cfg.route_scale,
            )?;
            self.d_wts_renorm.ptr()
        };
        let view = self.experts_view(cfg, false);
        self.exl3.run_moe(
            stream,
            &view,
            &self.exl3_sc,
            input,
            cfg.hidden,
            InputDType::Bf16,
            self.d_mapped.ptr(),
            wts,
            self.d_moe_out_f32.ptr(),
            rows,
            slots,
            false,
        )?;
        self.pool.mark_compute_done(stream)?;
        if !self.skipped_cold.is_empty() && opts.spec_prefetch_p > 0 {
            let _ = self
                .pool
                .start_spec_prefetch(&self.skipped_cold, opts.spec_prefetch_p);
        }
        Ok(())
    }

    fn experts_view(&self, cfg: &Inkling2Config, staging: bool) -> Exl3ExpertsView {
        let (ptrs, k2, scale, experts) = if staging {
            (
                std::array::from_fn(|p| self.pool.pf_stage_ptr_table(p)),
                std::array::from_fn(|p| self.pool.pf_stage_k2_ptr(p)),
                std::array::from_fn(|s| self.scales.pf_vram_ptr(s)),
                PF_STAGE_SLOTS,
            )
        } else {
            (
                self.vram_ptrs.each_ref().map(DeviceBuf::ptr),
                std::array::from_fn(|p| self.pool.vram_k2_ptr(p)),
                std::array::from_fn(|s| self.scales.vram_ptr(s)),
                self.pool.vram_slots(),
            )
        };
        let [gt_ptrs, ut_ptrs, dt_ptrs] = ptrs;
        let [k2_g, k2_u, k2_d] = k2;
        let [suh_g, suh_u, svh_g, svh_u, suh_d, svh_d] = scale;
        Exl3ExpertsView {
            gt_ptrs,
            ut_ptrs,
            dt_ptrs,
            k2_g,
            k2_u,
            k2_d,
            suh_g,
            suh_u,
            svh_g,
            svh_u,
            suh_d,
            svh_d,
            experts,
            dims: cfg.hidden,
            inter: self.scales.inter,
            swiglu_limit: cfg.gate_softcap,
            up_limit: cfg.up_softcap,
            act_mode: 2,
            codebook: Codebook::Mcg,
        }
    }

    fn stream_prefill(
        &mut self,
        cfg: &Inkling2Config,
        stream: &Stream,
        base: usize,
        rows: usize,
        input: CuDevicePtr,
    ) -> Result<(), Box<dyn Error>> {
        self.pool.pf_begin(stream)?;
        let out = self.d_moe_out_f32.ptr();
        stream.memset_d32_async(out, 0, rows * cfg.hidden)?;
        let vram_view = self.experts_view(cfg, false);
        let stage_view = self.experts_view(cfg, true);
        let slots = cfg.top_k + 1;
        let picks = &self.h_picks.as_i32_mut()[..rows * slots];
        let weights = &self.h_wts.as_f32_mut()[..rows * slots];
        let pf = &mut self.pf;
        for tokens in &mut pf.tokens {
            tokens.clear();
        }
        for (row, (picks, weights)) in picks
            .chunks_exact(slots)
            .zip(weights.chunks_exact(slots))
            .enumerate()
        {
            for (&expert, &weight) in picks[..cfg.top_k].iter().zip(weights) {
                if expert >= 0 && (weight != 0.0 || self.reap_profile.is_some()) {
                    let expert = expert as usize;
                    pf.tokens[expert].push((row as i32, weight));
                    self.pool.expert_hits[base + expert] += 1;
                }
            }
        }

        pf.vram.clear();
        pf.vram_scales.clear();
        pf.ram.clear();
        pf.nvme.clear();
        for (expert, tokens) in pf.tokens.iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let key = base + expert;
            if let Some(slot) = self.pool.vram_cache.peek(key) {
                pf.vram.push((expert, slot));
                pf.vram_scales.push((key, slot));
            } else if self.pool.ram_cache.peek(key).is_some() {
                pf.ram.push(key);
            } else {
                pf.nvme.push(key);
            }
        }
        pf.nvme
            .sort_unstable_by_key(|&key| self.pool.catalog.entries[key].components[0].offset);
        let mut nvme_waves = pf.nvme.chunks(PF_WAVE_SLOTS).enumerate().peekable();
        if let Some(&(_, keys)) = nvme_waves.peek() {
            self.pool.pf_submit_nvme_wave(0, keys)?;
        }

        self.pool.record_pf_vram_hits(pf.vram.len());
        self.pool
            .pf_sync_vram_scales(stream, &pf.vram_scales, &mut self.scales)?;
        if base == 0 {
            if let Some(ref mut profile) = self.reap_profile {
                profile.add_tokens(rows as u64);
            }
        }
        let mut waves = PrefillWaves {
            ctx: &self.ctx,
            stream,
            exl3: &self.exl3,
            base,
            input,
            out,
            tokens: &pf.tokens,
            tiles: &mut pf.tiles,
            reap_profile: self.reap_profile.as_mut(),
        };
        waves.emit(&vram_view, &pf.vram)?;

        let mut ram_waves = pf.ram.chunks(PF_WAVE_SLOTS).enumerate();
        while let Some((wave, keys)) = nvme_waves.next() {
            // While the next disk wave is in flight, stage up to two RAM waves.
            for (wave, keys) in ram_waves.by_ref().take(2) {
                waves.stage(
                    &mut self.pool,
                    &self.scales,
                    &stage_view,
                    base,
                    keys,
                    wave % 2,
                    true,
                )?;
            }
            self.pool.pf_reap_nvme_wave()?;
            if let Some(&(next, next_keys)) = nvme_waves.peek() {
                self.pool.pf_submit_nvme_wave(next % 2, next_keys)?;
            }
            waves.stage(
                &mut self.pool,
                &self.scales,
                &stage_view,
                base,
                keys,
                wave % 2,
                false,
            )?;
        }
        for (wave, keys) in ram_waves {
            waves.stage(
                &mut self.pool,
                &self.scales,
                &stage_view,
                base,
                keys,
                wave % 2,
                true,
            )?;
        }
        self.pool.pf_end()?;
        self.pool.mark_compute_done(stream)?;
        Ok(())
    }
}

pub(crate) fn validate_pack(
    dir: &Path,
    st: &SafetensorsIndex,
    pack_path: &Path,
    pack: &PackCatalog,
    cfg: &Inkling2Config,
) -> Result<Option<Exl3BlockMap>, Box<dyn Error>> {
    pack.require_exl3()?;
    if cfg.hidden % 128 != 0 || cfg.inter % 128 != 0 {
        return Err("Inkling-2 EXL3 expert dimensions must be multiples of 128".into());
    }
    if pack.layers != cfg.num_layers || pack.experts_per_layer != cfg.num_experts {
        return Err(format!(
            "Inkling-2 expert pack has {} layers × {} experts, expected {} × {}",
            pack.layers, pack.experts_per_layer, cfg.num_layers, cfg.num_experts,
        )
        .into());
    }
    for l in 0..pack.layers {
        let live_l = pack.layer_live_count(l);
        if live_l < cfg.top_k {
            return Err(format!(
                "Inkling-2 pruned pack layer {l} has {live_l} live experts, fewer than top_k={}",
                cfg.top_k
            )
            .into());
        }
    }
    let blocks = Exl3BlockMap::for_pack(pack_path, pack, cfg.hidden, cfg.inter)?;
    let mut present = 0;
    let mut first_missing = None;
    for e in &pack.entries {
        if e.is_pruned() {
            continue;
        }
        for (j, projection) in ["gate", "up", "down"].iter().enumerate() {
            let key = format!("model.llm.layers.{}.mlp.experts.{}.{projection}_proj", e.layer, e.expert);
            let c = e.components[j];
            if !matches!(c.k2, 2 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16) {
                return Err(format!("no grouped Inkling-2 EXL3 kernel for {key} with k2={}", c.k2).into());
            }
            let (k, n) = if j == 2 { (cfg.inter, cfg.hidden) } else { (cfg.hidden, cfg.inter) };
            let shape = [k / 16, n / 16, c.k2 as usize * 8];
            let source_bytes = shape.iter().product::<usize>() * 2;
            let marker = format!("{key}.mcg");
            if !st.tensors.contains_key(&marker) {
                return Err(format!("missing Inkling-2 MCG codebook marker {marker}").into());
            }
            let trellis = format!("{key}.trellis");
            let trellis_ok = match st.tensors.get(&trellis) {
                Some(t) => {
                    present += 1;
                    t.shape == shape && t.dtype == "I16" && t.nbytes == source_bytes
                }
                None => {
                    first_missing.get_or_insert(trellis);
                    true
                }
            };
            if !trellis_ok || (blocks.is_none() && c.len != source_bytes) {
                return Err(format!("Inkling-2 expert pack geometry disagrees with {key} (k2={})", c.k2).into());
            }
        }
    }
    let path = dir.join(INDEX);
    let index = match std::fs::read(&path) {
        Ok(raw) => {
            let parsed = parse_json(&raw)
                .map_err(|e| format!("cannot parse {} ({e})", path.display()))?;
            check_shards(dir, &parsed, &[])?;
            Some(parsed)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("cannot read {} ({e})", path.display()).into()),
    };

    if let Some(missing) = first_missing {
        if present > 0 {
            return Err(format!(
                "missing tensor {missing} alongside {present} other routed trellises in {}",
                dir.display(),
            )
            .into());
        }
        if index.is_none() {
            return Err(format!("Inkling-2 slim bundle needs {}", path.display()).into());
        }
    }

    if let Some(index) = &index {
        let meta = index.get("metadata").unwrap_or(&JsonVal::Null);
        if present == 0 || has_pack_identity_meta(meta) {
            let at = |e: String| format!("{}: {e}", path.display());
            // A full-width sidecar must not bypass provenance checks.
            let sliced = blocks.as_ref().is_some_and(|m| m.kept_inter < m.orig_inter);
            check_meta_for_layout(meta, pack, sliced).map_err(at)?;
            if !sliced {
                check_sample(meta, pack, pack_path).map_err(at)?;
            }
        }
    }
    Ok(blocks)
}

fn write_prefill_trace(
    dir: &Path, layer: usize, hidden: usize, top_k: usize, input: &[u16],
    picks: &[i32], weights: &[f32],
) -> std::io::Result<()> {
    // Drop the unused shared-expert slot at the end of *each* router row.
    let tags: Vec<_> = picks.chunks_exact(top_k + 1).flat_map(|r| &r[..top_k]).copied().collect();
    let weights: Vec<_> = weights.chunks_exact(top_k + 1).flat_map(|r| &r[..top_k]).copied().collect();
    let mut file = std::fs::OpenOptions::new().create(true).append(true)
        .open(dir.join(format!("layer_{layer:02}.bin")))?;
    m3tis_format::reap::write_trace_frame(&mut file, layer, hidden, top_k, input, &tags, &weights)
}

/// Both disk caches must distinguish different masks even when the packed widths match.
pub(crate) fn block_cache_tag(map: Option<&Exl3BlockMap>) -> String {
    let Some(map) = map else { return String::new() };
    let mut hash = crate::prefix_disk::StreamingHasher::new();
    for &mask in &map.masks {
        hash.update(&mask.to_le_bytes());
    }
    format!(":blocks={}:{}:{:016x}", map.orig_inter, map.kept_inter, hash.finish())
}

/// The pinned host bank is populated before VRAM slots are allocated. Read only the
/// intermediate scales through scratch, keeping the original safetensors intact.
pub(crate) fn load_block_scale_slab(
    st: &SafetensorsIndex,
    map: &Exl3BlockMap,
    sc: usize,
    slab: &mut [u8],
    scratch: &mut [u8],
) -> std::io::Result<()> {
    let suffix = [
        "gate_proj.suh", "up_proj.suh", "gate_proj.svh",
        "up_proj.svh", "down_proj.suh", "down_proj.svh",
    ][sc];
    let stride = slab.len() / map.masks.len();
    for (key, dst) in slab.chunks_exact_mut(stride).enumerate() {
        let mask = map.mask(key);
        if mask == 0 {
            dst.fill(0);
            continue;
        }
        let layer = key / map.experts_per_layer;
        let expert = key % map.experts_per_layer;
        let name = format!("model.llm.layers.{layer}.mlp.experts.{expert}.{suffix}");
        if (2..=4).contains(&sc) {
            st.read_into(&name, scratch)?;
            m3tis_format::exl3_ref::copy_exl3_scale_blocks(scratch, map.orig_inter, mask, dst);
        } else {
            st.read_into(&name, dst)?;
        }
    }
    Ok(())
}

fn has_pack_identity_meta(meta: &JsonVal) -> bool {
    const KEYS: [&str; 7] = [
        "m3tis_pack_bytes",
        "m3tis_pack_layers",
        "m3tis_pack_experts",
        "m3tis_pack_k2",
        "m3tis_pack_sample_sha256",
        "m3tis_pack_sample_bytes",
        "m3tis_pack_sample_stride",
    ];
    KEYS.iter().any(|k| meta.get(k).is_some())
}

fn select_strict_keys(
    pool: &TieredExpertPool,
    picks: &[i32],
    weights: &[f32],
    base: usize,
    opts: ForwardOpts,
    strict: &mut Vec<usize>,
) {
    let mut coverage = 0.0;
    let mut candidates = [(false, 0usize, 0f32); 16];
    let mut n = 0;
    for (rank, &expert) in picks.iter().enumerate() {
        if expert < 0 {
            continue;
        }
        let key = base + expert as usize;
        if rank < opts.nvme_strict_k && !strict.contains(&key) {
            strict.push(key);
        }
        if opts.nvme_mass > 0.0 {
            if strict.contains(&key) || pool.vram_cache.peek(key).is_some() {
                coverage += weights[rank];
            } else {
                let cold =
                    pool.ram_cache.peek(key).is_none() && pool.ram_cache.pending(key).is_none();
                candidates[n] = (cold, key, weights[rank]);
                n += 1;
            }
        }
    }
    if opts.nvme_mass > 0.0 {
        let target = opts.nvme_mass * weights.iter().sum::<f32>();
        candidates[..n].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.2.total_cmp(&a.2)));
        for &(_, key, weight) in &candidates[..n] {
            if coverage >= target {
                break;
            }
            strict.push(key);
            coverage += weight;
        }
    }
}

struct PrefillScratch {
    tokens: Vec<Vec<(i32, f32)>>,
    vram: Vec<(usize, usize)>,
    vram_scales: Vec<(usize, usize)>,
    ram: Vec<usize>,
    nvme: Vec<usize>,
    tiles: PrefillTiles,
}

impl PrefillScratch {
    fn alloc(ctx: &Arc<CudaContext>, cfg: &Inkling2Config, routed_inter: usize) -> m3tis_cuda::Result<Self> {
        let experts = cfg.num_experts;
        Ok(Self {
            tokens: vec![Vec::new(); experts],
            vram: Vec::with_capacity(experts),
            vram_scales: Vec::with_capacity(experts),
            ram: Vec::with_capacity(experts),
            nvme: Vec::with_capacity(experts),
            tiles: PrefillTiles {
                sc: Exl3PrefillScratch::alloc(
                    ctx,
                    PREFILL_PAIRS,
                    PREFILL_TILES,
                    cfg.hidden,
                    routed_inter,
                )?,
                seq: 0,
                pair_row: Vec::with_capacity(PREFILL_PAIRS),
                pair_slot: Vec::with_capacity(PREFILL_PAIRS),
                pair_wt: Vec::with_capacity(PREFILL_PAIRS),
                pair_key: Vec::with_capacity(PREFILL_PAIRS),
                tile_slot: Vec::with_capacity(PREFILL_TILES),
                tile_off: Vec::with_capacity(PREFILL_TILES),
                tile_cnt: Vec::with_capacity(PREFILL_TILES),
                reap_l2: Vec::new(),
                reap_max: Vec::new(),
            },
        })
    }
}

struct PrefillTiles {
    sc: Exl3PrefillScratch,
    seq: usize,
    pair_row: Vec<i32>,
    pair_slot: Vec<i32>,
    pair_wt: Vec<f32>,
    pair_key: Vec<usize>,
    tile_slot: Vec<i32>,
    tile_off: Vec<i32>,
    tile_cnt: Vec<i32>,
    reap_l2: Vec<f32>,
    reap_max: Vec<f32>,
}

struct PrefillWaves<'a> {
    ctx: &'a Arc<CudaContext>,
    stream: &'a Stream,
    exl3: &'a Exl3MoeKernels,
    base: usize,
    input: CuDevicePtr,
    out: CuDevicePtr,
    tokens: &'a [Vec<(i32, f32)>],
    tiles: &'a mut PrefillTiles,
    reap_profile: Option<&'a mut ReapProfile>,
}

impl PrefillWaves<'_> {
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        pool: &mut TieredExpertPool,
        scales: &Exl3ScaleBank,
        view: &Exl3ExpertsView,
        base: usize,
        keys: &[usize],
        buf: usize,
        ram: bool,
    ) -> Result<(), Box<dyn Error>> {
        let mut slots = [(0, 0); PF_WAVE_SLOTS];
        for (i, &key) in keys.iter().enumerate() {
            slots[i] = (key - base, buf * PF_WAVE_SLOTS + i);
        }
        pool.pf_stage_htod_wave(self.stream, buf, keys, ram, scales)?;
        self.emit(view, &slots[..keys.len()])?;
        pool.pf_mark_wave_compute_done(self.stream, buf)?;
        Ok(())
    }

    fn emit(
        &mut self,
        view: &Exl3ExpertsView,
        experts: &[(usize, usize)],
    ) -> m3tis_cuda::Result<()> {
        for &(expert, slot) in experts {
            for tokens in self.tokens[expert].chunks(16) {
                if self.tiles.pair_row.len() + tokens.len() > self.tiles.sc.max_pairs
                    || self.tiles.tile_slot.len() == self.tiles.sc.max_tiles
                {
                    self.flush(view)?;
                }
                self.tiles.tile_slot.push(slot as i32);
                self.tiles.tile_off.push(self.tiles.pair_row.len() as i32);
                self.tiles.tile_cnt.push(tokens.len() as i32);
                for &(row, weight) in tokens {
                    self.tiles.pair_row.push(row);
                    self.tiles.pair_slot.push(slot as i32);
                    self.tiles.pair_wt.push(weight);
                    self.tiles.pair_key.push(self.base + expert);
                }
            }
        }
        self.flush(view)
    }

    fn flush(&mut self, view: &Exl3ExpertsView) -> m3tis_cuda::Result<()> {
        let t = &mut self.tiles;
        if t.pair_row.is_empty() {
            return Ok(());
        }
        let result = if let Some(ref mut profile) = self.reap_profile {
            let res = self.exl3.run_prefill_wave_reap(
                self.ctx,
                self.stream,
                view,
                &mut t.sc,
                t.seq,
                self.input,
                view.dims,
                self.out,
                &t.pair_row,
                &t.pair_slot,
                &t.pair_wt,
                &t.tile_slot,
                &t.tile_off,
                &t.tile_cnt,
                &mut t.reap_l2,
                &mut t.reap_max,
            );
            if res.is_ok() {
                for p in 0..t.pair_row.len() {
                    profile.observe(
                        t.pair_key[p],
                        t.pair_wt[p],
                        t.reap_l2[p],
                        t.reap_max[p],
                    );
                }
            }
            res
        } else {
            self.exl3.run_prefill_wave(
                self.stream,
                view,
                &mut t.sc,
                t.seq,
                self.input,
                view.dims,
                self.out,
                &t.pair_row,
                &t.pair_slot,
                &t.pair_wt,
                &t.tile_slot,
                &t.tile_off,
                &t.tile_cnt,
            )
        };
        t.seq = 1 - t.seq;
        t.pair_row.clear();
        t.pair_slot.clear();
        t.pair_wt.clear();
        t.pair_key.clear();
        t.tile_slot.clear();
        t.tile_off.clear();
        t.tile_cnt.clear();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::exl3_ref::{f32_to_bf16, reference_exl3_matvec};
    use m3tis_format::image::Sha256;
    use m3tis_format::safetensors::TensorLoc;
    use std::fs::{self, OpenOptions};
    use std::os::unix::fs::FileExt;

    struct TempDir(std::path::PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn pack_fixture(label: &str) -> (TempDir, Inkling2Config, PackCatalog, SafetensorsIndex) {
        let dir = TempDir(std::env::temp_dir().join(format!("m3tis-inkling-{label}-{}", std::process::id())));
        fs::create_dir(&dir.0).unwrap();
        fs::write(dir.0.join("config.json"), r#"{"model_type":"inkling2","num_hidden_layers":1,
            "hidden_size":128,"n_routed_experts":1,"num_experts_per_tok":1,"intermediate_size":256}"#).unwrap();
        let cfg = Inkling2Config::from_ckpt_dir(&dir.0).unwrap();
        let pack_path = dir.0.join("experts.m3tis");
        let two_bit = vec![0; 128 * 256 / 4];
        let three_bit = vec![0; 128 * 256 * 3 / 8];
        PackCatalog::write_v2(&pack_path, 1, 1, &[(0, [
            (&two_bit, 2), (&three_bit, 3), (&two_bit, 2),
        ])]).unwrap();
        let pack = PackCatalog::open(&pack_path).unwrap();

        fs::write(dir.0.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
        let mut st = SafetensorsIndex::open_dir(&dir.0).unwrap();
        for projection in ["gate", "up", "down"] {
            st.tensors.insert(format!("model.llm.layers.0.mlp.experts.0.{projection}_proj.mcg"), TensorLoc {
                shard_idx: 0, dtype: "I32".into(), shape: vec![], file_offset: 0, nbytes: 4,
            });
        }
        (dir, cfg, pack, st)
    }

    #[test]
    fn full_checkpoint_requires_matching_trellis_geometry_in_every_projection() {
        let (dir, cfg, mut pack, mut st) = pack_fixture("full-pack");
        let path = dir.0.join("experts.m3tis");
        for (j, projection) in ["gate", "up", "down"].iter().enumerate() {
            let c = pack.entries[0].components[j];
            let (k, n) = if j == 2 { (16, 8) } else { (8, 16) };
            st.tensors.insert(format!("model.llm.layers.0.mlp.experts.0.{projection}_proj.trellis"), TensorLoc {
                shard_idx: 0, dtype: "I16".into(), shape: vec![k, n, c.k2 as usize * 8],
                file_offset: 0, nbytes: c.len,
            });
        }
        validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap();
        let down = "model.llm.layers.0.mlp.experts.0.down_proj";
        let original = pack.entries[0].components[2];
        pack.entries[0].components[2].k2 = 6;
        pack.entries[0].components[2].len = 128 * 256 * 3 / 8;
        let err = validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains(down) && err.contains("geometry"), "{err}");
        pack.entries[0].components[2] = original;
        st.tensors.remove(&format!("{down}.trellis")).unwrap();
        let err = validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains(&format!("{down}.trellis")) && err.contains("2 other routed trellises"), "{err}");
    }

    #[test]
    fn real_inkling2_small_cpu_preflight_if_present() -> Result<(), Box<dyn Error>> {
        let dir = Path::new("/mnt/models/m3tis/Inkling-2-Small-M3TiS-v2");
        if dir.join("experts.m3tis").is_file() {
            let arch = crate::engine::preflight_engine_cpu(dir, Path::new(""), &LoadOptions::default())?;
            assert_eq!(arch, crate::engine::ModelArch::Inkling2);
        }
        Ok(())
    }

    #[test]
    fn block_scales_and_cache_identity_follow_each_expert_mask() -> Result<(), Box<dyn Error>> {
        use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta};
        let (dir, _, _, _) = pack_fixture("block-scales");
        let path = dir.0.join("scales.safetensors");
        let mut map = Exl3BlockMap {
            layers: 2, experts_per_layer: 2, orig_inter: 512, kept_inter: 256,
            masks: vec![0b0011, 0, 0, 0b1010],
        };
        let names = [
            "gate_proj.suh", "up_proj.suh", "gate_proj.svh",
            "up_proj.svh", "down_proj.suh", "down_proj.svh",
        ];
        let mut meta = Vec::new();
        let mut data = Vec::new();
        for layer in 0..2 {
            for (sc, suffix) in names.iter().enumerate() {
                let n = if (2..=4).contains(&sc) { 512 } else { 128 };
                meta.push(TensorMeta {
                    name: format!("model.llm.layers.{layer}.mlp.experts.{layer}.{suffix}"),
                    dtype: "F16".into(), shape: vec![n], nbytes: n as u64 * 2,
                });
                data.push((0..n).flat_map(|i| ((layer * 8192 + sc * 512 + i) as u16).to_le_bytes())
                    .collect::<Vec<_>>());
            }
        }
        let mut writer = SafetensorsShardWriter::create(&path, &meta, None)?;
        for bytes in &data {
            writer.write_tensor_bytes(bytes)?;
        }
        writer.finish()?;
        let original = fs::read(&path)?;
        let st = SafetensorsIndex::open_file(&path)?;
        let mut scratch = vec![0; map.orig_inter * 2];
        for sc in 0..NUM_SCALES {
            let stride = if (2..=4).contains(&sc) { 512 } else { 256 };
            let mut slab = vec![0xff; 4 * stride];
            load_block_scale_slab(&st, &map, sc, &mut slab, &mut scratch)?;
            assert_eq!(slab[..stride], data[sc][..stride]);
            assert!(slab[stride..3 * stride].iter().all(|&v| v == 0));
            let src = &data[NUM_SCALES + sc];
            let expected = if stride == 512 {
                [&src[256..512], &src[768..1024]].concat()
            } else {
                src.clone()
            };
            assert_eq!(&slab[3 * stride..], expected);
        }
        assert_eq!(fs::read(&path)?, original);
        let fingerprint = |blocks: Option<&Exl3BlockMap>| {
            let tag = block_cache_tag(blocks);
            crate::weight_cache::compute_weight_fingerprint(&[format!("exl3-scales{tag}").as_bytes()])
        };
        let a = fingerprint(Some(&map));
        assert_ne!(a, fingerprint(None));
        let prefix = block_cache_tag(Some(&map));
        map.masks[3] = 0b0101;
        assert_ne!(a, fingerprint(Some(&map)));
        assert_ne!(prefix, block_cache_tag(Some(&map)));
        Ok(())
    }

    #[test]
    fn prefill_trace_preserves_scaled_weights_and_drops_each_shared_slot() -> Result<(), Box<dyn Error>> {
        let (dir, _, _, _) = pack_fixture("trace");
        write_prefill_trace(&dir.0, 3, 2, 2, &[1, 2, 3, 4],
            &[7, 4, -1, 5, 9, -1], &[6., 2., 0., 3., 5., 0.])?;
        write_prefill_trace(&dir.0, 3, 2, 2, &[5, 6], &[3, 4, -1], &[1., 7., 0.])?;
        let trace = m3tis_format::reap::ReapTrace::read(&fs::read(dir.0.join("layer_03.bin"))?, 3)?;
        assert_eq!(trace.latent_in, [1, 2, 3, 4, 5, 6]);
        assert_eq!(trace.tags, [7, 4, 5, 9, 3, 4]);
        assert_eq!(trace.weights, [6., 2., 3., 5., 1., 7.]);
        Ok(())
    }

    #[test]
    fn block_pack_checks_source_trellises_and_slim_identity() -> Result<(), Box<dyn Error>> {
        let (dir, cfg, source, mut st) = pack_fixture("blocks");
        let path = dir.0.join("sliced.m3tis");
        let two = vec![0x12; 128 * 128 / 4];
        let three = vec![0x34; 128 * 128 * 3 / 8];
        PackCatalog::write_v2(&path, 1, 1, &[(0, [(&two, 2), (&three, 3), (&two, 2)])])?;
        let pack = PackCatalog::open(&path)?;
        let index = format!(r#"{{
            "metadata":{{"m3tis_pack_bytes":{},"m3tis_pack_layers":1,"m3tis_pack_experts":1,
                "m3tis_pack_k2":[4,6,4]}},
            "weight_map":{{"model.llm.layers.0.mlp.experts.0.gate_proj.mcg":"model.safetensors"}}
        }}"#, source.file_bytes);
        fs::write(dir.0.join(INDEX), &index)?;
        assert!(validate_pack(&dir.0, &st, &path, &pack, &cfg).is_err());
        let map = Exl3BlockMap {
            layers: 1, experts_per_layer: 1, orig_inter: 256, kept_inter: 128, masks: vec![2],
        };
        map.write(&Exl3BlockMap::path(&path))?;
        validate_pack(&dir.0, &st, &path, &pack, &cfg)?;
        fs::write(dir.0.join(INDEX), index.replace("[4,6,4]", "[4,4,4]"))?;
        assert!(validate_pack(&dir.0, &st, &path, &pack, &cfg).is_err());
        fs::write(dir.0.join(INDEX), index)?;

        for (j, proj) in ["gate", "up", "down"].iter().enumerate() {
            let c = source.entries[0].components[j];
            let (k, n) = if j == 2 { (16, 8) } else { (8, 16) };
            st.tensors.insert(format!("model.llm.layers.0.mlp.experts.0.{proj}_proj.trellis"), TensorLoc {
                shard_idx: 0, dtype: "I16".into(), shape: vec![k, n, c.k2 as usize * 8],
                file_offset: 0, nbytes: c.len,
            });
        }
        validate_pack(&dir.0, &st, &path, &pack, &cfg)?;
        let down = st.tensors.get_mut("model.llm.layers.0.mlp.experts.0.down_proj.trellis").unwrap();
        down.nbytes = pack.entries[0].components[2].len;
        assert!(validate_pack(&dir.0, &st, &path, &pack, &cfg).is_err());
        Ok(())
    }

    #[test]
    fn slim_bundle_requires_matching_widths_and_sampled_pack_bytes() {
        let (dir, cfg, pack, st) = pack_fixture("slim-pack");
        let path = dir.0.join("experts.m3tis");
        let index_path = dir.0.join(INDEX);
        let mut hash = Sha256::new();
        hash.update(&[0; 2 * 1024]);
        let sha256: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        let index = format!(r#"{{
            "metadata":{{"m3tis_pack_bytes":{},"m3tis_pack_layers":1,"m3tis_pack_experts":1,
                "m3tis_pack_k2":[4,6,4],"m3tis_pack_sample_stride":2,"m3tis_pack_sample_bytes":1024,
                "m3tis_pack_sample_sha256":"{sha256}"}},
            "weight_map":{{"model.llm.layers.0.mlp.experts.0.gate_proj.mcg":"model.safetensors"}}
        }}"#, pack.file_bytes);
        fs::write(&index_path, &index).unwrap();
        fs::write(dir.0.join("mtp.safetensors"), b"").unwrap();
        validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap();

        let stray = dir.0.join("stray.safetensors");
        fs::write(&stray, b"").unwrap();
        let err = validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains("stray.safetensors"), "{err}");
        fs::remove_file(&stray).unwrap();

        fs::write(&index_path, index.replace("[4,6,4]", "[4,4,4]")).unwrap();
        let err = validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains("projection 1") && err.contains("k2"), "{err}");
        fs::write(&index_path, index).unwrap();

        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all_at(&[1], pack.entries[0].components[2].offset).unwrap();
        let err = validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains("content differs") && err.contains("sampled SHA-256"), "{err}");

        // A no-op block map still has the original byte layout and must check the sample.
        let sidecar = Exl3BlockMap::path(&path);
        Exl3BlockMap {
            layers: 1, experts_per_layer: 1, orig_inter: 256, kept_inter: 256, masks: vec![3],
        }.write(&sidecar).unwrap();
        let err = validate_pack(&dir.0, &st, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains("sampled SHA-256"), "{err}");
        fs::remove_file(sidecar).unwrap();

        // Adding routed trellises (unlisted or listed) must NOT bypass shard-list or digest checks.
        let mut st_full = st;
        for (j, projection) in ["gate", "up", "down"].iter().enumerate() {
            let c = pack.entries[0].components[j];
            let (k, n) = if j == 2 { (16, 8) } else { (8, 16) };
            st_full.tensors.insert(
                format!("model.llm.layers.0.mlp.experts.0.{projection}_proj.trellis"),
                TensorLoc {
                    shard_idx: 0,
                    dtype: "I16".into(),
                    shape: vec![k, n, c.k2 as usize * 8],
                    file_offset: 0,
                    nbytes: c.len,
                },
            );
        }
        let stray = dir.0.join("unlisted-experts.safetensors");
        fs::write(&stray, b"").unwrap();
        let err = validate_pack(&dir.0, &st_full, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains("unlisted-experts.safetensors"), "{err}");
        fs::remove_file(&stray).unwrap();

        let err = validate_pack(&dir.0, &st_full, &path, &pack, &cfg).unwrap_err().to_string();
        assert!(err.contains("content differs") && err.contains("sampled SHA-256"), "{err}");
    }

    #[test]
    fn pruned_slim_bundle_retains_live_width_and_provenance_sample_checks_s3() {
        let dir = TempDir(std::env::temp_dir().join(format!(
            "m3tis-inkling-slim-pruned-s3-{}",
            std::process::id()
        )));
        fs::create_dir(&dir.0).unwrap();
        fs::write(
            dir.0.join("config.json"),
            r#"{"model_type":"inkling2","num_hidden_layers":1,
            "hidden_size":128,"n_routed_experts":2,"num_experts_per_tok":1,"intermediate_size":256}"#,
        )
        .unwrap();
        let cfg = Inkling2Config::from_ckpt_dir(&dir.0).unwrap();
        let orig_path = dir.0.join("experts.m3tis");
        let two_bit = vec![0x11u8; 128 * 256 / 4];
        let three_bit = vec![0x22u8; 128 * 256 * 3 / 8];
        PackCatalog::write_v2(
            &orig_path,
            1,
            2,
            &[
                (0, [(&two_bit, 2), (&three_bit, 3), (&two_bit, 2)]),
                (1, [(&two_bit, 2), (&three_bit, 3), (&two_bit, 2)]),
            ],
        )
        .unwrap();
        let orig_pack = PackCatalog::open(&orig_path).unwrap();

        fs::write(dir.0.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
        let mut st = SafetensorsIndex::open_dir(&dir.0).unwrap();
        for e in 0..2 {
            for projection in ["gate", "up", "down"] {
                st.tensors.insert(
                    format!("model.llm.layers.0.mlp.experts.{e}.{projection}_proj.mcg"),
                    TensorLoc {
                        shard_idx: 0,
                        dtype: "I32".into(),
                        shape: vec![],
                        file_offset: 0,
                        nbytes: 4,
                    },
                );
            }
        }
        // Stride=2 samples components 0 (e0.gate), 2 (e0.down), 4 (e1.up).
        let mut hash = Sha256::new();
        hash.update(&two_bit[..1024]);
        hash.update(&two_bit[..1024]);
        hash.update(&three_bit[..1024]);
        let sha256: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        let index_path = dir.0.join(INDEX);
        let index = format!(
            r#"{{
            "metadata":{{"m3tis_pack_bytes":{},"m3tis_pack_layers":1,"m3tis_pack_experts":2,
                "m3tis_pack_k2":[4,6,4,4,6,4],"m3tis_pack_sample_stride":2,"m3tis_pack_sample_bytes":1024,
                "m3tis_pack_sample_sha256":"{sha256}"}},
            "weight_map":{{"model.llm.layers.0.mlp.experts.0.gate_proj.mcg":"model.safetensors"}}
        }}"#,
            orig_pack.file_bytes
        );
        fs::write(&index_path, &index).unwrap();

        // Legitimate pruned copy (prunes expert 1, which owns sampled component 4) passes!
        let pruned_path = dir.0.join("experts_pruned.m3tis");
        PackCatalog::write_pruned_copy(&orig_path, &pruned_path, &[true, false], None).unwrap();
        let pruned_pack = PackCatalog::open(&pruned_path).unwrap();
        validate_pack(&dir.0, &st, &pruned_path, &pruned_pack, &cfg).unwrap();

        // 1. Live k2 mismatch against bundle metadata MUST be rejected even with a tombstone.
        fs::write(&index_path, index.replace("[4,6,4,4,6,4]", "[6,6,4,4,6,4]")).unwrap();
        let err_k2 = validate_pack(&dir.0, &st, &pruned_path, &pruned_pack, &cfg)
            .unwrap_err()
            .to_string();
        assert!(err_k2.contains("projection 0") && err_k2.contains("k2"), "{err_k2}");
        fs::write(&index_path, &index).unwrap();

        // 2. Modifying a live sampled byte in the pruned pack MUST be rejected.
        let file = OpenOptions::new().write(true).open(&pruned_path).unwrap();
        file.write_all_at(&[0xFF], pruned_pack.entries[0].components[2].offset)
            .unwrap();
        let err_mod = validate_pack(&dir.0, &st, &pruned_path, &pruned_pack, &cfg)
            .unwrap_err()
            .to_string();
        assert!(err_mod.contains("live sampled bytes were modified"), "{err_mod}");

        // 3. A foreign pruned pack built from different weights MUST be rejected.
        let foreign_orig = dir.0.join("foreign_orig.m3tis");
        let foreign_pruned = dir.0.join("foreign_pruned.m3tis");
        let alt_two = vec![0x99u8; 128 * 256 / 4];
        PackCatalog::write_v2(
            &foreign_orig,
            1,
            2,
            &[
                (0, [(&alt_two, 2), (&three_bit, 3), (&alt_two, 2)]),
                (1, [(&alt_two, 2), (&three_bit, 3), (&alt_two, 2)]),
            ],
        )
        .unwrap();
        PackCatalog::write_pruned_copy(&foreign_orig, &foreign_pruned, &[true, false], None)
            .unwrap();
        let foreign_pack = PackCatalog::open(&foreign_pruned).unwrap();
        let err_for = validate_pack(&dir.0, &st, &foreign_pruned, &foreign_pack, &cfg)
            .unwrap_err()
            .to_string();
        assert!(err_for.contains("source sampled SHA-256"), "{err_for}");

        // 4. S13: when EVERY original stride-sampled position is pruned (e.g. stride=6 hits only
        //    pruned expert 0 while live expert 1 survives), independent live-component sampling
        //    must STILL catch replacing live expert 1's bytes!
        let mut hash_s6 = Sha256::new();
        hash_s6.update(&two_bit[..1024]); // comp 0 (expert 0 gate) is the ONLY sample at stride=6
        let sha_s6: String = hash_s6.finalize().iter().map(|b| format!("{b:02x}")).collect();
        let idx_s6 = format!(
            r#"{{
            "metadata":{{"m3tis_pack_bytes":{},"m3tis_pack_layers":1,"m3tis_pack_experts":2,
                "m3tis_pack_k2":[4,6,4,4,6,4],"m3tis_pack_sample_stride":6,"m3tis_pack_sample_bytes":1024,
                "m3tis_pack_sample_sha256":"{sha_s6}"}},
            "weight_map":{{"model.llm.layers.0.mlp.experts.0.gate_proj.mcg":"model.safetensors"}}
        }}"#,
            orig_pack.file_bytes
        );
        fs::write(&index_path, &idx_s6).unwrap();
        let pruned_s13_path = dir.0.join("experts_pruned_s13.m3tis");
        PackCatalog::write_pruned_copy(&orig_path, &pruned_s13_path, &[false, true], None).unwrap();
        let pruned_s13 = PackCatalog::open(&pruned_s13_path).unwrap();
        validate_pack(&dir.0, &st, &pruned_s13_path, &pruned_s13, &cfg).unwrap();
        // Mutating surviving expert 1's gate projection (live_comp_idx = 0) must be caught!
        let file13 = OpenOptions::new().write(true).open(&pruned_s13_path).unwrap();
        file13
            .write_all_at(&[0xEE], pruned_s13.entries[1].components[0].offset)
            .unwrap();
        let err_s13 = validate_pack(&dir.0, &st, &pruned_s13_path, &pruned_s13, &cfg)
            .unwrap_err()
            .to_string();
        assert!(err_s13.contains("live sampled bytes were modified"), "{err_s13}");

        // 5. S16: when provenance exists AND every original sampled component survives
        //    (stride=3 hits comp 0=e0.gate & comp 3=e1.gate; prune e0? no: use 3 experts,
        //    stride=6 hits comp 0=e0.gate and comp 6=e2.gate, prune e1!), mutating comp 6
        //    (original sample #1, which is live_comp_idx=3 != 0 mod 6!) MUST STILL be rejected!
        let dir16 = TempDir(std::env::temp_dir().join(format!(
            "m3tis-inkling-slim-pruned-s16-{}",
            std::process::id()
        )));
        fs::create_dir(&dir16.0).unwrap();
        fs::write(
            dir16.0.join("config.json"),
            r#"{"model_type":"inkling2","num_hidden_layers":1,
            "hidden_size":128,"n_routed_experts":3,"num_experts_per_tok":1,"intermediate_size":256}"#,
        )
        .unwrap();
        let cfg16 = Inkling2Config::from_ckpt_dir(&dir16.0).unwrap();
        let orig16 = dir16.0.join("experts.m3tis");
        PackCatalog::write_v2(
            &orig16,
            1,
            3,
            &[
                (0, [(&two_bit, 2), (&three_bit, 3), (&two_bit, 2)]),
                (1, [(&two_bit, 2), (&three_bit, 3), (&two_bit, 2)]),
                (2, [(&two_bit, 2), (&three_bit, 3), (&two_bit, 2)]),
            ],
        )
        .unwrap();
        let orig16_pack = PackCatalog::open(&orig16).unwrap();
        fs::write(dir16.0.join("model.safetensors"), b"\x02\x00\x00\x00\x00\x00\x00\x00{}").unwrap();
        let mut st16 = SafetensorsIndex::open_dir(&dir16.0).unwrap();
        for e in 0..3 {
            for projection in ["gate", "up", "down"] {
                st16.tensors.insert(
                    format!("model.llm.layers.0.mlp.experts.{e}.{projection}_proj.mcg"),
                    TensorLoc {
                        shard_idx: 0,
                        dtype: "I32".into(),
                        shape: vec![],
                        file_offset: 0,
                        nbytes: 4,
                    },
                );
            }
        }
        let mut h16 = Sha256::new();
        h16.update(&two_bit[..1024]); // comp 0 (e0.gate)
        h16.update(&two_bit[..1024]); // comp 6 (e2.gate)
        let sha16: String = h16.finalize().iter().map(|b| format!("{b:02x}")).collect();
        fs::write(
            dir16.0.join(INDEX),
            format!(
                r#"{{
            "metadata":{{"m3tis_pack_bytes":{},"m3tis_pack_layers":1,"m3tis_pack_experts":3,
                "m3tis_pack_k2":[4,6,4,4,6,4,4,6,4],"m3tis_pack_sample_stride":6,"m3tis_pack_sample_bytes":1024,
                "m3tis_pack_sample_sha256":"{sha16}"}},
            "weight_map":{{"model.llm.layers.0.mlp.experts.0.gate_proj.mcg":"model.safetensors"}}
        }}"#,
                orig16_pack.file_bytes
            ),
        )
        .unwrap();
        let pruned16_path = dir16.0.join("experts_pruned.m3tis");
        // Prune expert 1 -> comp 0 (e0.gate) and comp 6 (e2.gate) both survive!
        PackCatalog::write_pruned_copy(&orig16, &pruned16_path, &[true, false, true], None).unwrap();
        let pruned16 = PackCatalog::open(&pruned16_path).unwrap();
        validate_pack(&dir16.0, &st16, &pruned16_path, &pruned16, &cfg16).unwrap();
        // Mutate e2.gate (orig comp 6, compacted live_comp_idx=3 -> NOT on compacted stride=6!).
        let f16 = OpenOptions::new().write(true).open(&pruned16_path).unwrap();
        f16.write_all_at(&[0xDD], pruned16.entries[2].components[0].offset).unwrap();
        let err16 = validate_pack(&dir16.0, &st16, &pruned16_path, &pruned16, &cfg16)
            .unwrap_err()
            .to_string();
        assert!(err16.contains("sampled SHA-256"), "{err16}");
    }

    #[test]
    fn gpu_tiered_inkling_matches_cpu_for_decode_verify_and_streaming_prefill() {
        const E: usize = 80;
        const K: usize = 8;
        const D: usize = 128;
        const ROWS: usize = 160;
        let dir = TempDir(
            std::env::temp_dir().join(format!("m3tis-inkling-pool-{}", std::process::id())),
        );
        std::fs::create_dir(&dir.0).unwrap();
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"inkling2","num_hidden_layers":2,
            "hidden_size":128,"n_routed_experts":80,"num_experts_per_tok":8,"intermediate_size":128}"#).unwrap();
        let cfg = Inkling2Config::from_ckpt_dir(&dir.0).unwrap();
        let path = dir.0.join("experts.m3tis");
        let mut seed = 0xa823_e1c5_b7e9_d2f1u64;
        let trellises: Vec<[Vec<u8>; 3]> = (0..2 * E)
            .map(|_| {
                std::array::from_fn(|_| {
                    (0..D * D / 16)
                        .flat_map(|_| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            (seed as u32).to_le_bytes()
                        })
                        .collect()
                })
            })
            .collect();
        let payloads: Vec<_> = trellises
            .iter()
            .enumerate()
            .map(|(key, components)| (key as u32, components.each_ref().map(|c| (c.as_slice(), 2))))
            .collect();
        PackCatalog::write_v2(&path, 2, E, &payloads).unwrap();

        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).unwrap();
        let mut scales = Exl3HostScales::alloc(&ctx, 2 * E, D, D).unwrap();
        let scale_bits = [0x3c00u16, 0x3c00, 0x3c00, 0x4000, 0x3c00, 0x2000];
        for (s, bits) in scale_bits.into_iter().enumerate() {
            for bytes in scales.ram_slice_mut(s).chunks_exact_mut(2) {
                bytes.copy_from_slice(&bits.to_le_bytes());
            }
        }
        let opts = LoadOptions {
            vram_gib: Some(0.001),
            ram_gib: 0.002,
            ..LoadOptions::default()
        };
        let pack = PackCatalog::open(&path).unwrap();
        let mut moe =
            Inkling2Exl3Moe::open(&ctx, &stream, &path, &pack, &cfg, &opts, ROWS, scales, None).unwrap();

        let x: Vec<_> = (0..D)
            .map(|i| f32_to_bf16(((i * 73 % 193) as f32 - 96.0) / 64.0))
            .collect();
        let xf: Vec<_> = x
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let s = scale_bits.map(|bits| [bits; D]);
        let expected: Vec<_> = trellises
            .iter()
            .map(|[g, u, d]| {
                let gate = reference_exl3_matvec(&xf, g, 4, &s[0], &s[2], D, D);
                let up = reference_exl3_matvec(&xf, u, 4, &s[1], &s[3], D, D);
                let mid: Vec<_> = gate
                    .into_iter()
                    .zip(up)
                    .map(|(g, u)| {
                        let (g, u) = (f64::from(g), f64::from(u));
                        (4.0 * (g / 4.0).tanh() / (1.0 + (-g).exp()) * 25.0 * (u / 25.0).tanh())
                            as f32
                    })
                    .collect();
                reference_exl3_matvec(&mid, d, 4, &s[4], &s[5], D, D)
            })
            .collect();

        let input = ctx.alloc_device(ROWS * D * 2).unwrap();
        let output = ctx.alloc_device(ROWS * D * 2).unwrap();
        let logits = ctx.alloc_device(ROWS * E * 4).unwrap();
        let x = x.repeat(ROWS);
        unsafe {
            stream
                .htod_async(input.ptr(), x.as_ptr().cast(), input.len())
                .unwrap()
        };
        stream.synchronize().unwrap();

        for (layer, rows, decode, strict, mass, group_count) in [
            (0, 1, true, 0, 0.0, 1),
            (0, 8, true, 0, 0.0, 10),
            // More than 64 active keys must fall back to exact streaming.
            (0, 16, true, 1, 0.0, 10),
            // A fully cold layer uses only the first expert under the mass gate.
            (1, 1, true, 1, 0.125, 1),
            (1, 8, true, 0, 0.0, 10),
            (0, ROWS, false, 1, 0.125, 10),
            (1, ROWS, false, 0, 0.0, 10),
        ] {
            moe.apply_forward_options(ForwardOpts {
                nvme_strict_k: strict,
                nvme_mass: mass,
                spec_prefetch_p: 0,
                ..ForwardOpts::default()
            });
            let group = |r: usize| ((r * 7 + r / 10) % group_count) * K;
            let mut host_logits = vec![-8.0f32; rows * E];
            for (r, logits) in host_logits.chunks_exact_mut(E).enumerate() {
                logits[group(r)..group(r) + K].fill(0.0);
            }
            unsafe {
                stream
                    .htod_async(logits.ptr(), host_logits.as_ptr().cast(), rows * E * 4)
                    .unwrap()
            };
            let before = moe.stats();
            moe.forward(
                &cfg,
                &stream,
                &ops,
                layer,
                logits.ptr(),
                0,
                input.ptr(),
                output.ptr(),
                rows,
                decode,
            )
            .unwrap();

            let mut got = vec![0u16; rows * D];
            unsafe {
                stream
                    .dtoh_async(got.as_mut_ptr().cast(), output.ptr(), rows * D * 2)
                    .unwrap()
            };
            stream.synchronize().unwrap();
            if layer == 0 && rows == ROWS {
                let delta = crate::engine::pool_stats_delta(moe.stats(), before);
                assert!(
                    delta.disk_misses > 0 && delta.ram_hits > 0 && delta.vram_hits > 0,
                    "{delta:?}"
                );
            }
            let strict_row = layer == 1 && rows == 1;
            let mut sq_error = 0.0;
            let mut sq_ref = 0.0;
            for (r, row) in got.chunks_exact(D).enumerate() {
                let start = layer * E + group(r);
                for (i, &value) in row.iter().enumerate() {
                    let reference: f32 = if strict_row {
                        expected[start][i] * K as f32
                    } else {
                        expected[start..start + K]
                            .iter()
                            .map(|expert| expert[i])
                            .sum()
                    };
                    let actual = f32::from_bits(u32::from(value) << 16);
                    sq_error += f64::from(actual - reference).powi(2);
                    sq_ref += f64::from(reference).powi(2);
                }
            }
            let rel_l2 = (sq_error / sq_ref).sqrt();
            assert!(
                rel_l2 < 0.009,
                "layer={layer} rows={rows} strict={strict}, relative L2={rel_l2}"
            );
        }
        let stats = moe.stats();
        assert!(
            stats.disk_misses > 0 && stats.vram_hits > 0 && stats.nvme_tail_skipped == 7,
            "{stats:?}"
        );
        moe.reset_stats();
        assert_eq!(moe.stats().disk_bytes, 0);
    }

    #[test]
    fn gpu_inkling_reap_calibration_and_pruned_pack_end_to_end() {
        const E: usize = 32;
        const K: usize = 4;
        const D: usize = 128;
        const ROWS: usize = 24;
        let dir = TempDir(
            std::env::temp_dir().join(format!("m3tis-inkling-reap-{}", std::process::id())),
        );
        std::fs::create_dir(&dir.0).unwrap();
        std::fs::write(
            dir.0.join("config.json"),
            r#"{"model_type":"inkling2","num_hidden_layers":1,
            "hidden_size":128,"n_routed_experts":32,"num_experts_per_tok":4,"intermediate_size":128}"#,
        )
        .unwrap();
        let cfg = Inkling2Config::from_ckpt_dir(&dir.0).unwrap();
        let path = dir.0.join("experts.m3tis");
        let mut seed = 0x51a7_3c91_b2e4_7d03u64;
        let trellises: Vec<[Vec<u8>; 3]> = (0..E)
            .map(|_| {
                std::array::from_fn(|_| {
                    (0..D * D / 16)
                        .flat_map(|_| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            (seed as u32).to_le_bytes()
                        })
                        .collect()
                })
            })
            .collect();
        let payloads: Vec<_> = trellises
            .iter()
            .enumerate()
            .map(|(key, components)| (key as u32, components.each_ref().map(|c| (c.as_slice(), 2))))
            .collect();
        PackCatalog::write_v2(&path, 1, E, &payloads).unwrap();

        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let ops = Inkling2OpsKernels::load(&ctx).unwrap();
        let scale_bits = [0x3c00u16, 0x3c00, 0x3c00, 0x4000, 0x3c00, 0x2000];
        let make_scales = || {
            let mut scales = Exl3HostScales::alloc(&ctx, E, D, D).unwrap();
            for (s, bits) in scale_bits.into_iter().enumerate() {
                for bytes in scales.ram_slice_mut(s).chunks_exact_mut(2) {
                    bytes.copy_from_slice(&bits.to_le_bytes());
                }
            }
            scales
        };
        let opts = LoadOptions {
            vram_gib: Some(0.05),
            ram_gib: 0.05,
            ..LoadOptions::default()
        };
        let pack = PackCatalog::open(&path).unwrap();
        let mut moe =
            Inkling2Exl3Moe::open(&ctx, &stream, &path, &pack, &cfg, &opts, ROWS, make_scales(), None)
                .unwrap();

        let x: Vec<_> = (0..D)
            .map(|i| f32_to_bf16(((i * 53 % 179) as f32 - 89.0) / 64.0))
            .collect();
        let xf: Vec<_> = x
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect();
        let s = scale_bits.map(|bits| [bits; D]);
        let expected: Vec<Vec<f32>> = trellises
            .iter()
            .map(|[g, u, d]| {
                let gate = reference_exl3_matvec(&xf, g, 4, &s[0], &s[2], D, D);
                let up = reference_exl3_matvec(&xf, u, 4, &s[1], &s[3], D, D);
                let mid: Vec<_> = gate
                    .into_iter()
                    .zip(up)
                    .map(|(g, u)| {
                        let (g, u) = (f64::from(g), f64::from(u));
                        (4.0 * (g / 4.0).tanh() / (1.0 + (-g).exp()) * 25.0 * (u / 25.0).tanh())
                            as f32
                    })
                    .collect();
                reference_exl3_matvec(&mid, d, 4, &s[4], &s[5], D, D)
            })
            .collect();

        let input = ctx.alloc_device(ROWS * D * 2).unwrap();
        let out_plain = ctx.alloc_device(ROWS * D * 2).unwrap();
        let out_reap = ctx.alloc_device(ROWS * D * 2).unwrap();
        let logits = ctx.alloc_device(ROWS * E * 4).unwrap();
        let x_rep = x.repeat(ROWS);
        unsafe {
            stream
                .htod_async(input.ptr(), x_rep.as_ptr().cast(), input.len())
                .unwrap();
        }
        let mut host_logits = vec![-6.0f32; ROWS * E];
        for (r, row) in host_logits.chunks_exact_mut(E).enumerate() {
            let start = (r % 4) * K;
            for k in 0..K {
                row[start + k] = 1.0 + 0.1 * k as f32;
            }
        }
        unsafe {
            stream
                .htod_async(logits.ptr(), host_logits.as_ptr().cast(), ROWS * E * 4)
                .unwrap();
        }
        stream.synchronize().unwrap();

        // 1. Plain vs REAP-calibrated streaming prefill must match bit-for-bit and record exact stats.
        moe.forward(&cfg, &stream, &ops, 0, logits.ptr(), 0, input.ptr(), out_plain.ptr(), ROWS, false)
            .unwrap();
        moe.reap_profile = Some(ReapProfile::new(1, E));
        moe.reap_trace_dir = Some(dir.0.clone());
        moe.forward(&cfg, &stream, &ops, 0, logits.ptr(), 0, input.ptr(), out_reap.ptr(), ROWS, false)
            .unwrap();
        let mut plain_h = vec![0u16; ROWS * D];
        let mut reap_h = vec![0u16; ROWS * D];
        unsafe {
            stream.dtoh_async(plain_h.as_mut_ptr().cast(), out_plain.ptr(), ROWS * D * 2).unwrap();
            stream.dtoh_async(reap_h.as_mut_ptr().cast(), out_reap.ptr(), ROWS * D * 2).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(plain_h, reap_h, "REAP calibration altered prefill output");

        moe.reap_trace_dir = None;
        let trace = m3tis_format::reap::ReapTrace::read(&fs::read(dir.0.join("layer_00.bin")).unwrap(), 0).unwrap();
        assert_eq!(trace.latent_in, x_rep);
        for r in 0..ROWS {
            let src = r * (K + 1);
            assert_eq!(trace.tags[r * K..][..K], moe.h_picks.as_i32_mut()[src..][..K]);
            assert_eq!(trace.weights[r * K..][..K], moe.h_wts.as_f32_mut()[src..][..K]);
        }
        let prof = moe.reap_profile.take().unwrap();
        assert_eq!(prof.total_tokens, ROWS as u64);
        for e in 0..16 {
            assert_eq!(prof.stats[e].count, (ROWS / 4) as u64);
            let ref_l2 = expected[e].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            let got_l2 = prof.stats[e].ean_sum / prof.stats[e].count as f64;
            assert!((got_l2 - ref_l2).abs() / ref_l2.max(1e-6) < 0.01, "e={e}: got={got_l2} ref={ref_l2}");
            let ref_max = expected[e].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!((prof.stats[e].max_activation - ref_max).abs() < 0.05, "e={e}: max got={} ref={ref_max}", prof.stats[e].max_activation);
        }
        for e in 16..E {
            assert_eq!(prof.stats[e].count, 0);
        }

        // 2. Prune experts 16..32 into a tombstoned pack and verify router masking + decode & prefill.
        let live_mask: Vec<bool> = (0..E).map(|e| e < 16).collect();
        let pruned_path = dir.0.join("experts_pruned.m3tis");
        PackCatalog::write_pruned_copy(&path, &pruned_path, &live_mask, None).unwrap();
        let pruned_pack = PackCatalog::open(&pruned_path).unwrap();
        assert!(pruned_pack.has_pruned());
        assert_eq!(pruned_pack.live_experts(), 16);

        let mut moe_pruned = Inkling2Exl3Moe::open(
            &ctx, &stream, &pruned_path, &pruned_pack, &cfg, &opts, ROWS, make_scales(), None,
        )
        .unwrap();
        let mut bias_h = vec![0.0f32; E];
        for e in 16..E {
            bias_h[e] = f32::NEG_INFINITY;
        }
        let d_bias = ctx.alloc_device(E * 4).unwrap();
        unsafe {
            stream.htod_async(d_bias.ptr(), bias_h.as_ptr().cast(), E * 4).unwrap();
        }
        // Give pruned experts huge logits (+20.0) so unmasked routing would fail closed!
        let mut hostile_logits = vec![0.0f32; ROWS * E];
        for row in hostile_logits.chunks_exact_mut(E) {
            for e in 0..4 {
                row[e] = 2.0;
            }
            for e in 16..E {
                row[e] = 20.0;
            }
        }
        unsafe {
            stream.htod_async(logits.ptr(), hostile_logits.as_ptr().cast(), ROWS * E * 4).unwrap();
        }
        stream.synchronize().unwrap();
        // Decode (1 row) and prefill (ROWS) must both avoid pruned experts completely.
        moe_pruned
            .forward(&cfg, &stream, &ops, 0, logits.ptr(), d_bias.ptr(), input.ptr(), out_reap.ptr(), 1, true)
            .unwrap();
        moe_pruned
            .forward(&cfg, &stream, &ops, 0, logits.ptr(), d_bias.ptr(), input.ptr(), out_reap.ptr(), ROWS, false)
            .unwrap();
        stream.synchronize().unwrap();
        assert!(moe_pruned.pool.expert_hits[16..E].iter().all(|&h| h == 0));
        assert!(moe_pruned.pool.expert_hits[0..4].iter().all(|&h| h > 0));
    }
}
