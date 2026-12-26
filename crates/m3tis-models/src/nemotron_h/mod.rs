//! Nemotron-H (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) inference engine.
//!
//! Architecture highlights:
//! - Hybrid 52-layer pattern (`23 M` Mamba-2 + `23 E` MoE + `6 *` pure-NoPE GQA)
//! - Host-RAM BF16 embeddings (saves `672 MiB` VRAM on Cascade 3 30B)
//! - Native EXL3 MUL1 dense projections (`Exl3DenseKernels`) and contiguous per-layer resident
//!   EXL3 ReLU² MoE (`Exl3MoeKernels::run_moe_relu2_resident` with padded `inter` masking)
//! - Also supports raw BF16/F16/F32 checkpoints (`BF16`/`Q4`/`Q3` dense modes)
//! - Chunked prefill + full-model 1-token CUDA Driver Graph decode (`M3TIS_NO_GRAPH=1` escape hatch)
//! - RAM + `M3TISPFX` v2 NVMe disk prefix cache

pub mod config;
mod layers;
mod prefix_cache;
pub mod state;
pub mod weights;

pub use self::config::{BlockKind, NemotronHConfig};
use self::layers::{MAX_PREFILL_CHUNK, Scratch, run_forward_rows};
use self::prefix_cache::PrefixCache;
pub use self::state::NemotronHState;
pub use self::weights::{DenseMode, NemotronHWeights};
use crate::engine::{
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, LoadOptions, ModelArch,
};
use crate::glm53::{GenerateResult, LoadSummary, SpecDecodeStats};
use m3tis_cache::PoolStats;
use m3tis_cuda::exl3::Exl3MoeKernels;
use m3tis_cuda::exl3_dense::Exl3DenseKernels;
use m3tis_cuda::glm_ops::GlmOpsKernels;
use m3tis_cuda::inkling2_ops::Inkling2OpsKernels;
use m3tis_cuda::linear::LinearKernels;
use m3tis_cuda::nemotron_h_ops::NemotronHOps;
use m3tis_cuda::{CudaContext, CudaGraphExec, Stream};
use m3tis_format::reap::ReapProfile;
use m3tis_format::safetensors::SafetensorsIndex;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

const MIB: f64 = (1u64 << 20) as f64;
/// Cascade 3 tokenizer special token IDs (`<think>` = 12, `</think>` = 13).
pub const THINK_OPEN_ID: i32 = 12;
pub const THINK_CLOSE_ID: i32 = 13;

pub struct NemotronHEngine {
    _ctx: Arc<CudaContext>,
    stream: Stream,
    pub cfg: NemotronHConfig,
    pub weights: NemotronHWeights,
    pub state: NemotronHState,
    scratch: Scratch,
    nh_ops: NemotronHOps,
    glm_ops: GlmOpsKernels,
    inkling_ops: Inkling2OpsKernels,
    linear: LinearKernels,
    exl3_dense: Option<Exl3DenseKernels>,
    exl3_moe: Option<Exl3MoeKernels>,
    decode_graph: Option<CudaGraphExec>,
    graphs_enabled: bool,
    prefix_cache: PrefixCache,
    reap_trace_dir: Option<PathBuf>,
    reap_profile: Option<ReapProfile>,
    load_summary: LoadSummary,
    #[cfg(test)]
    fail_on_prefill_chunk: Option<usize>,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub(crate) fn sample_logits_host(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    min_p: f32,
    seed: u64,
    step: u64,
) -> i32 {
    let vocab = logits.len();
    let inv_t = 1.0 / (temperature.max(1e-6) as f64);
    let mut max_logit = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if vf.is_finite() && vf > max_logit {
            max_logit = vf;
        }
    }
    if !max_logit.is_finite() {
        return 0;
    }

    let mut cands: Vec<(usize, f64)> = Vec::with_capacity(vocab.min(1024));
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let vf = v as f64;
        if vf.is_finite() {
            let p = ((vf - max_logit) * inv_t).exp();
            if p > 0.0 {
                sum += p;
                cands.push((i, p));
            }
        }
    }
    if cands.is_empty() || sum <= 0.0 {
        return 0;
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Apply min_p relative to top probability before nucleus cutoff.
    if min_p > 0.0 {
        let thresh = cands[0].1 * (min_p as f64);
        let keep = cands.iter().take_while(|&&(_, p)| p >= thresh).count().max(1);
        cands.truncate(keep);
    }

    let total_after_min: f64 = cands.iter().map(|&(_, p)| p).sum();
    let cutoff = if (0.0..1.0).contains(&top_p) {
        total_after_min * (top_p as f64)
    } else {
        total_after_min
    };
    let mut acc = 0.0f64;
    let mut keep = 0usize;
    for &(_, p) in &cands {
        acc += p;
        keep += 1;
        if acc >= cutoff {
            break;
        }
    }
    cands.truncate(keep.max(1));

    let norm: f64 = cands.iter().map(|&(_, p)| p).sum();
    let eff_seed = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
    let r = (splitmix64(eff_seed ^ step.wrapping_mul(0xD1B5_4A32_D192_ED03)) >> 11) as f64
        / ((1u64 << 53) as f64);
    let target = r * norm;
    let mut cur = 0.0f64;
    for &(id, p) in &cands {
        cur += p;
        if cur >= target {
            return id as i32;
        }
    }
    cands.last().map_or(0, |&(id, _)| id as i32)
}

impl NemotronHEngine {
    pub fn preflight_cpu(ckpt_dir: &Path) -> Result<NemotronHConfig> {
        let cfg = NemotronHConfig::from_ckpt_dir(ckpt_dir)?;
        let st = SafetensorsIndex::open_dir(ckpt_dir)?;
        weights::validate_cpu_headers(&cfg, &st)?;
        Ok(cfg)
    }

    pub fn load(ctx: &Arc<CudaContext>, ckpt_dir: &Path, opts: &LoadOptions) -> Result<Self> {
        opts.reject_weight_patch()?;
        crate::engine::validate_lora_arch(crate::engine::ModelArch::NemotronH, opts)?;
        let t0 = Instant::now();
        let cfg = NemotronHConfig::from_ckpt_dir(ckpt_dir)?;
        let mut st = SafetensorsIndex::open_dir(ckpt_dir)?;
        let is_exl3 = weights::checkpoint_has_exl3(&st);
        let mode = DenseMode::select(is_exl3, opts);

        let stream = ctx.stream()?;
        let nh_ops = NemotronHOps::load(ctx)?;
        let glm_ops = GlmOpsKernels::load(ctx)?;
        let inkling_ops = Inkling2OpsKernels::load(ctx)?;
        let linear = LinearKernels::load(ctx)?;

        let weights = NemotronHWeights::load(ctx, &stream, &linear, &cfg, &mut st, mode)?;
        let exl3_dense = if weights.has_any_exl3_dense() {
            Some(Exl3DenseKernels::load(ctx)?)
        } else {
            None
        };
        let exl3_moe = if weights.has_any_exl3_moe() {
            Some(Exl3MoeKernels::load(ctx)?)
        } else {
            None
        };

        let max_ctx = opts.max_ctx.min(cfg.max_position_embeddings).max(1);
        let state = NemotronHState::new(ctx, &stream, &cfg, max_ctx)?;
        let scratch = Scratch::new(ctx, &cfg, &weights)?;
        let graphs_enabled =
            weights.all_experts_exl3 && std::env::var("M3TIS_NO_GRAPH").as_deref() != Ok("1");
        let prefix_cache = PrefixCache::new(opts, &cfg, &weights);

        let load_summary = LoadSummary {
            load_secs: t0.elapsed().as_secs_f64(),
            dense_vram_mib: weights.vram_bytes as f64 / MIB,
            drafter_vram_mib: 0.0,
            state_vram_mib: (state.vram_bytes + scratch.vram_bytes) as f64 / MIB,
            expert_vram_mib: 0.0,
            vram_slots: 0,
            vram_hot_slots: 0,
            vram_cold_slots: 0,
            ram_slots: 0,
            ram_hot_slots: 0,
            ram_cold_slots: 0,
            direct_io: false,
            fixed_io: false,
            prewarm_loaded: 0,
            prewarm_ram_loaded: 0,
            prewarm_secs: 0.0,
        };

        Ok(Self {
            _ctx: Arc::clone(ctx),
            stream,
            cfg,
            weights,
            state,
            scratch,
            nh_ops,
            glm_ops,
            inkling_ops,
            linear,
            exl3_dense,
            exl3_moe,
            decode_graph: None,
            graphs_enabled,
            prefix_cache,
            reap_trace_dir: None,
            reap_profile: None,
            load_summary,
            #[cfg(test)]
            fail_on_prefill_chunk: None,
        })
    }

    fn validate_tokens(&self, tokens: &[i32]) -> Result<()> {
        if tokens.is_empty() {
            return Err("nemotron_h prompt must be non-empty".into());
        }
        if tokens.len() > self.state.max_ctx {
            return Err(format!(
                "nemotron_h prompt length {} exceeds max_ctx {}",
                tokens.len(),
                self.state.max_ctx
            )
            .into());
        }
        for (i, &t) in tokens.iter().enumerate() {
            if t < 0 || (t as usize) >= self.cfg.vocab_size {
                return Err(format!(
                    "nemotron_h token[{i}]={t} out of range 0..{}",
                    self.cfg.vocab_size
                )
                .into());
            }
        }
        Ok(())
    }

    fn stage_tokens(&mut self, tokens: &[i32]) -> Result<()> {
        self.weights
            .embed
            .gather_into(tokens, &mut self.scratch.h_embed_stage)?;
        let bytes = self.scratch.h_embed_stage.len() * 2;
        unsafe {
            self.stream.htod_async(
                self.scratch.hidden.ptr(),
                self.scratch.h_embed_stage.as_ptr().cast(),
                bytes,
            )?;
        }
        Ok(())
    }

    fn reap_active(&self) -> bool {
        self.reap_profile.is_some() || self.reap_trace_dir.is_some()
    }

    fn forward_one_token(&mut self, tok: i32, pos: usize) -> Result<()> {
        if pos >= self.state.max_ctx {
            return Err(format!(
                "nemotron_h position {pos} exceeds max_ctx {}",
                self.state.max_ctx
            )
            .into());
        }
        self.stage_tokens(&[tok])?;
        if self.graphs_enabled && !self.reap_active() {
            self.stream
                .memset_d32_async(self.scratch.d_ctrl.ptr(), pos as u32, 1)?;
            if self.decode_graph.is_none() {
                self.stream.begin_capture()?;
                let cap_res = run_forward_rows(
                    &self.stream,
                    &self.cfg,
                    &self.weights,
                    &mut self.state,
                    &self.scratch,
                    &self.nh_ops,
                    &self.glm_ops,
                    &self.inkling_ops,
                    &self.linear,
                    self.exl3_dense.as_ref(),
                    self.exl3_moe.as_ref(),
                    None,
                    None,
                    1,
                    0,
                    true,
                    true,
                );
                if let Err(err) = cap_res {
                    self.stream.abort_capture();
                    return Err(err);
                }
                self.decode_graph = Some(self.stream.end_capture_instantiate()?);
            }
            self.decode_graph.as_ref().unwrap().launch(&self.stream)?;
        } else {
            run_forward_rows(
                &self.stream,
                &self.cfg,
                &self.weights,
                &mut self.state,
                &self.scratch,
                &self.nh_ops,
                &self.glm_ops,
                &self.inkling_ops,
                &self.linear,
                self.exl3_dense.as_ref(),
                self.exl3_moe.as_ref(),
                None,
                None,
                1,
                pos,
                false,
                true,
            )?;
        }
        Ok(())
    }

    fn reset_after_error(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.state.reset(&self.stream);
        self.decode_graph = None;
    }

    fn ingest_range(&mut self, tokens: &[i32], start_pos: usize) -> Result<()> {
        let mut off = 0usize;
        #[cfg(test)]
        let mut chunk_idx = 0usize;
        while off < tokens.len() {
            #[cfg(test)]
            if self.fail_on_prefill_chunk == Some(chunk_idx) {
                self.fail_on_prefill_chunk = None;
                return Err(format!("injected prefill failure on chunk {chunk_idx}").into());
            }
            let chunk = (tokens.len() - off).min(MAX_PREFILL_CHUNK);
            let is_last = off + chunk == tokens.len();
            let pos0 = start_pos + off;
            // Even a one-token prefill tail needs a host trace and calibration observation.
            if chunk == 1 && is_last && !self.reap_active() {
                self.forward_one_token(tokens[off], pos0)?;
            } else {
                self.stage_tokens(&tokens[off..off + chunk])?;
                run_forward_rows(
                    &self.stream,
                    &self.cfg,
                    &self.weights,
                    &mut self.state,
                    &self.scratch,
                    &self.nh_ops,
                    &self.glm_ops,
                    &self.inkling_ops,
                    &self.linear,
                    self.exl3_dense.as_ref(),
                    self.exl3_moe.as_ref(),
                    self.reap_trace_dir.as_deref(),
                    self.reap_profile.as_mut(),
                    chunk,
                    pos0,
                    false,
                    is_last,
                )?;
            }
            off += chunk;
            #[cfg(test)]
            {
                chunk_idx += 1;
            }
        }
        self.stream.synchronize()?;
        if let Some(profile) = &mut self.reap_profile {
            profile.add_tokens(tokens.len() as u64);
        }
        self.state.pos = start_pos + tokens.len();
        self.state.prefix_tokens.truncate(start_pos);
        self.state.prefix_tokens.extend_from_slice(tokens);
        self.state.has_logits = true;
        Ok(())
    }

    fn sample_last_logits(
        &mut self,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        step: u64,
    ) -> Result<i32> {
        if temperature <= 1e-5 {
            self.glm_ops.argmax_f32(
                &self.stream,
                self.state.last_logits.ptr(),
                self.scratch.greedy_id.ptr(),
                self.scratch.greedy_val.ptr(),
                1,
                self.cfg.vocab_size,
            )?;
            let mut id = 0i32;
            unsafe {
                self.stream.dtoh_async(
                    (&mut id as *mut i32).cast(),
                    self.scratch.greedy_id.ptr(),
                    4,
                )?;
            }
            self.stream.synchronize()?;
            Ok(id.clamp(0, self.cfg.vocab_size.saturating_sub(1) as i32))
        } else {
            let v = self.cfg.vocab_size;
            self.scratch.h_logits.resize(v, 0.0);
            unsafe {
                self.stream.dtoh_async(
                    self.scratch.h_logits.as_mut_ptr().cast(),
                    self.state.last_logits.ptr(),
                    v * 4,
                )?;
            }
            self.stream.synchronize()?;
            Ok(sample_logits_host(
                &self.scratch.h_logits,
                temperature,
                top_p,
                min_p,
                seed,
                step,
            ))
        }
    }

    /// Run a fresh forward pass on `tokens` and return the final-position FP32 logits.
    pub fn forward_logits(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.validate_tokens(tokens)?;
        let res = (|| -> Result<Vec<f32>> {
            self.state.reset(&self.stream)?;
            self.ingest_range(tokens, 0)?;
            let v = self.cfg.vocab_size;
            let mut out = vec![0.0f32; v];
            unsafe {
                self.stream
                    .dtoh_async(out.as_mut_ptr().cast(), self.state.last_logits.ptr(), v * 4)?;
            }
            self.stream.synchronize()?;
            Ok(out)
        })();
        if res.is_err() {
            self.reset_after_error();
        }
        res
    }

    pub fn last_logits_host(&self) -> Result<Vec<f32>> {
        let v = self.cfg.vocab_size;
        let mut out = vec![0.0f32; v];
        unsafe {
            self.stream
                .dtoh_async(out.as_mut_ptr().cast(), self.state.last_logits.ptr(), v * 4)?;
        }
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn has_decode_graph(&self) -> bool {
        self.decode_graph.is_some()
    }

    #[cfg(test)]
    pub(super) fn set_graphs_enabled(&mut self, enabled: bool) {
        self.graphs_enabled = enabled;
        if !enabled {
            self.decode_graph = None;
        }
    }
}

#[cfg(test)]
mod tests;

impl InferenceEngine for NemotronHEngine {
    fn arch(&self) -> ModelArch {
        ModelArch::NemotronH
    }

    fn chat_template(&self) -> ChatTemplateKind {
        ChatTemplateKind::NemotronH
    }

    fn load_summary(&self) -> &LoadSummary {
        &self.load_summary
    }

    fn decode_settings(&self) -> Option<String> {
        Some(format!(
            "dense={} graph={} prefix_cache={}",
            self.weights.dense_mode.as_str(),
            self.graphs_enabled,
            self.prefix_cache.enabled()
        ))
    }

    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }

    fn has_drafter(&self) -> bool {
        false
    }

    fn pool_stats(&self) -> PoolStats {
        PoolStats::default()
    }

    fn expert_hits(&self) -> &[u64] {
        &[]
    }

    fn health(&self) -> EngineHealth {
        EngineHealth {
            arch: self.arch().as_str(),
            pure_attention: false,
            drafter: false,
            vision: false,
            max_ctx: self.state.max_ctx,
            vram_slots: 0,
            ram_slots: 0,
            vram_am_pinned: 0,
            ram_am_pinned: 0,
            address_protected_layers: Vec::new(),
        }
    }

    fn set_reap_trace_dir(&mut self, dir: Option<&Path>) -> Result<()> {
        if let Some(path) = dir {
            std::fs::create_dir_all(path)?;
        }
        self.reap_trace_dir = dir.map(Path::to_owned);
        Ok(())
    }

    fn set_reap_calibration(&mut self, enable: bool) -> Result<()> {
        self.reap_profile = enable.then(|| {
            ReapProfile::new(self.cfg.num_moe_layers, self.cfg.n_routed_experts)
                .with_top_k(self.cfg.num_experts_per_tok)
        });
        Ok(())
    }

    fn take_reap_profile(&mut self) -> Option<ReapProfile> {
        self.reap_profile.take()
    }

    fn think_token_ids(&self) -> Option<(i32, i32)> {
        Some((THINK_OPEN_ID, THINK_CLOSE_ID))
    }

    fn generate_stream(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult> {
        if !req.vision_spans.is_empty() {
            return Err("nemotron_h does not have a vision encoder".into());
        }
        // Validate every bound and token ID BEFORE touching state or prefix cache so a bad
        // request never corrupts prior cached state.
        self.validate_tokens(req.prompt_tokens)?;

        let res = self.generate_stream_inner(req, on_token);
        if res.is_err() {
            self.reset_after_error();
        }
        res
    }
}

impl NemotronHEngine {
    fn generate_stream_inner(
        &mut self,
        req: &GenerateRequest<'_>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenerateResult> {
        let t_pf = Instant::now();
        let reap_active = self.reap_active();
        let hit = if reap_active {
            self.state.reset(&self.stream)?;
            prefix_cache::PrefixHit::default()
        } else {
            self.prefix_cache
                .prepare(&self.stream, &self.cfg, &mut self.state, req.prompt_tokens)?
        };
        if hit.tokens < req.prompt_tokens.len() {
            self.ingest_range(&req.prompt_tokens[hit.tokens..], hit.tokens)?;
        }
        let prefill_secs = t_pf.elapsed().as_secs_f64();

        if !reap_active && self.prefix_cache.enabled() && self.state.pos == req.prompt_tokens.len() {
            if let Err(err) = self
                .prefix_cache
                .save(&self.stream, &self.cfg, &self.state, hit)
            {
                eprintln!("[prefix-cache] Nemotron-H snapshot save failed: {err}");
            }
        }

        let mut generated = Vec::new();
        let mut finish_reason = "length";
        let t_dec = Instant::now();
        let mut decode_steps = 0usize;

        for step in 0..req.max_tokens {
            let next_tok = self.sample_last_logits(
                req.temperature,
                req.top_p,
                req.min_p,
                req.seed,
                step as u64,
            )?;
            generated.push(next_tok);
            let keep_going = on_token(next_tok);
            if self.cfg.is_eos(next_tok) {
                finish_reason = "stop";
                break;
            }
            if !keep_going {
                finish_reason = "stop";
                break;
            }
            if step + 1 == req.max_tokens {
                break;
            }
            if self.state.pos >= self.state.max_ctx {
                finish_reason = "length";
                break;
            }
            let pos = self.state.pos;
            self.forward_one_token(next_tok, pos)?;
            self.state.pos = pos + 1;
            self.state.prefix_tokens.push(next_tok);
            self.state.has_logits = true;
            decode_steps += 1;
        }
        self.stream.synchronize()?;

        Ok(GenerateResult {
            prompt_tokens: req.prompt_tokens.len(),
            prefix_cached_tokens: hit.tokens,
            prefix_from_disk: hit.disk,
            generated_tokens: generated,
            decode_steps,
            prefill_secs,
            decode_secs: t_dec.elapsed().as_secs_f64(),
            spec_stats: SpecDecodeStats::default(),
            finish_reason,
        })
    }
}

#[cfg(test)]
mod reap_tests {
    use super::*;
    use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta, dtype_nbytes};
    use std::fs;

    struct Checkpoint(PathBuf);

    impl Drop for Checkpoint {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sliced_checkpoint(tag: &str) -> Result<Checkpoint> {
        let path = std::env::temp_dir().join(format!("nemotron-sliced-{tag}-{}", std::process::id()));
        fs::create_dir(&path)?;
        let dir = Checkpoint(path);
        fs::write(dir.0.join("config.json"), r#"{
            "model_type":"nemotron_h","num_hidden_layers":2,"hybrid_override_pattern":"-E",
            "hidden_size":128,"vocab_size":128,"tie_word_embeddings":true,"intermediate_size":128,
            "n_routed_experts":1,"num_experts_per_tok":1,"routed_scaling_factor":2.5,
            "moe_intermediate_size":1024,"n_shared_experts":1,"moe_shared_expert_intermediate_size":3712
        }"#)?;
        let mut meta = Vec::new();
        let mut add = |name: &str, dtype: &str, shape: Vec<usize>| {
            let nbytes = dtype_nbytes(dtype, &shape).unwrap();
            meta.push(TensorMeta { name: name.into(), dtype: dtype.into(), shape, nbytes });
        };
        add("backbone.embeddings.weight", "BF16", vec![128, 128]);
        add("backbone.norm_f.weight", "BF16", vec![128]);
        add("backbone.layers.0.norm.weight", "BF16", vec![128]);
        add("backbone.layers.0.mixer.up_proj.weight", "BF16", vec![128, 128]);
        add("backbone.layers.0.mixer.down_proj.weight", "BF16", vec![128, 128]);
        add("backbone.layers.1.norm.weight", "BF16", vec![128]);
        add("backbone.layers.1.mixer.gate.weight", "BF16", vec![1, 128]);
        add("backbone.layers.1.mixer.gate.e_score_correction_bias", "F32", vec![1]);
        for (name, k, n, k2) in [
            ("experts.0.up_proj", 128, 1024, 7),
            ("experts.0.down_proj", 1024, 128, 10),
            ("shared_experts.up_proj", 128, 3712, 8),
            ("shared_experts.down_proj", 3712, 128, 8),
        ] {
            let p = format!("backbone.layers.1.mixer.{name}");
            add(&format!("{p}.mul1"), "I32", vec![]);
            add(&format!("{p}.trellis"), "I16", vec![k / 16, n / 16, k2 * 8]);
            add(&format!("{p}.suh"), "F16", vec![k]);
            add(&format!("{p}.svh"), "F16", vec![n]);
        }
        let mut writer = SafetensorsShardWriter::create(&dir.0.join("model.safetensors"), &meta, None)?;
        for t in &meta {
            let word = match t.dtype.as_str() {
                "BF16" if !t.name.contains(".mixer.") => 0x3f80u16,
                "F16" => 0x3000,
                "I16" => {
                    let bytes: Vec<_> = (0..t.nbytes as u32)
                        .map(|i| (i.wrapping_mul(0x9e3779b9) >> 24) as u8).collect();
                    writer.write_tensor_bytes(&bytes)?;
                    continue;
                }
                _ => 0,
            };
            writer.write_tensor_bytes(&word.to_le_bytes().repeat(t.nbytes as usize / 2))?;
        }
        writer.finish()?;
        Ok(dir)
    }

    #[test]
    fn sliced_exl3_preserves_shared_width() -> Result<()> {
        let dir = sliced_checkpoint("cpu")?;
        let mut cfg = NemotronHEngine::preflight_cpu(&dir.0)?;
        assert_eq!(cfg.moe_intermediate_size, 1024);
        assert_eq!(cfg.moe_shared_expert_intermediate_size, 3712);
        assert_eq!(cfg.num_moe_layers, 1);
        cfg.moe_intermediate_size = 1856;
        assert!(weights::validate_cpu_headers(&cfg, &SafetensorsIndex::open_dir(&dir.0)?).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU"]
    fn sliced_exl3_reap_prefill_gpu() -> Result<()> {
        let dir = sliced_checkpoint("gpu")?;
        let opts = LoadOptions { max_ctx: 128, prefix_cache_slots: 2, ..LoadOptions::default() };
        let mut engine = NemotronHEngine::load(&CudaContext::new(0)?, &dir.0, &opts)?;
        let tokens = [3; MAX_PREFILL_CHUNK + 1];
        let req = GenerateRequest {
            prompt_tokens: &tokens, vision_spans: &[], max_tokens: 0, max_drafts: 0,
            conf_threshold: 0.0, temperature: 0.0, top_p: 1.0, min_p: 0.0,
            seed: 42, fwd_opts: Default::default(),
        };
        engine.generate_stream(&req, &mut |_| false)?;
        let logits = engine.last_logits_host()?;
        engine.set_reap_calibration(true)?;
        engine.set_reap_trace_dir(Some(&dir.0))?;
        for _ in 0..2 {
            let result = engine.generate_stream(&req, &mut |_| false)?;
            assert_eq!(result.prefix_cached_tokens, 0);
            assert_eq!(engine.last_logits_host()?, logits);
        }
        engine.set_reap_trace_dir(None)?;
        let profile = engine.take_reap_profile().unwrap();
        let rows = 2 * tokens.len();
        assert_eq!(profile.total_tokens, rows as u64);
        assert_eq!(profile.stats[0].count, rows as u64);
        assert!(profile.stats[0].ean_sum > 0.0);
        assert_eq!(profile.stats[0].weighted_freq_sum, rows as f64 * 2.5);
        engine.forward_logits(&tokens)?;
        let trace = m3tis_format::reap::ReapTrace::read(&fs::read(dir.0.join("layer_00.bin"))?, 0)?;
        assert_eq!(trace.tags, vec![0; rows]);
        assert_eq!(trace.weights, vec![2.5; rows]);
        assert_eq!(trace.latent_in, vec![0x3f80; rows * 128]);
        Ok(())
    }
}
