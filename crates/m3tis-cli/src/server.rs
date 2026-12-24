//! Zero-dependency OpenAI-compatible HTTP/1.1 + SSE inference server (`m3tis serve`).
//!
//! Endpoints:
//! - `GET  /health`                : Live status, architecture, context window, VRAM/RAM slots, drafter state
//! - `GET  /stats`                 : Live decode progress, last request's speed, session totals
//! - `GET  /v1/models`             : OpenAI model catalog
//! - `POST /v1/chat/completions`   : OpenAI Chat Completions (streaming SSE & JSON) with `<think>`
//!                                   -> `reasoning_content` and `<tool_call>` -> `tool_calls` support
//! - `POST /v1/completions`        : Raw text completion endpoint (streaming SSE & JSON)

use m3tis_cache::PoolStats;
use m3tis_format::chat::{
    deepseek_v41, intellect4, DeepseekV41StreamParser, Intellect4StreamParser,
    format_deepseek_v41_messages_segments, format_intellect4_messages_segments,
    ernie55, format_ernie55_messages_segments_with_spans, format_glm53_messages_with_spans,
    format_inkling2_messages_segments_with_spans, format_mistral5_messages_segments_with_spans,
    format_muse_glimmer_messages_segments_with_spans, format_nemotron_h_messages_segments_with_spans,
    format_qwen35_messages_segments_with_spans,
    format_qwen38_messages_segments_with_spans, format_qwen4_messages_segments_with_spans,
    parse_ernie55_tools, parse_openai_message_content, parse_openai_tools,
    parse_openai_tools_ernie55, parse_tool_call_args_kv, ControlTag, Ernie55StreamParser,
    Glm53StreamParser, Inkling2StreamParser, MessagePayloadSpan, Mistral5ControlTag,
    Mistral5StreamParser, MuseGlimmerControlTag, MuseGlimmerStreamParser, ParsedToolCall,
    PromptSegment, RichChatMessage, StreamDelta, ToolCallMsg, ToolSpec,
};
use m3tis_format::image::{decode_image_url_with_budget, pixtral_image_tokens, DecodedImage};
use m3tis_format::json::{json_quote, parse_json, JsonVal};
use m3tis_format::tokenizer::{BpeTokenizer, StreamDecoder};
use m3tis_models::akv::AkvCacheOps;
use m3tis_models::engine::{
    aggregate_batch_metrics, derive_branch_seed, BatchEvent, BatchSeqResult, BatchSeqSpec,
    ChatTemplateKind, EngineHealth, GenerateRequest, InferenceEngine, SharedPrefixBatchRequest,
    SharedPrefixBatchResult, MAX_SHARED_PREFIX_BATCH,
};
use m3tis_models::glm53::{ForwardOpts, GenerateResult, SpecDecodeStats};
use m3tis_models::vision::{EncodedImage, VisionEmbedSpan, VisionImageLayout, VisionSpec};
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub fwd_opts: ForwardOpts,
    pub max_drafts: usize,
    pub draft_conf: f64,
    pub default_thinking: bool,
    pub default_thinking_budget: Option<usize>,
}

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

const HTTP_WORKERS: usize = 12;
const MAX_INFLIGHT_GEN: usize = 8;
const CONN_QUEUE_CAP: usize = 32;
const JOB_QUEUE_CAP: usize = MAX_INFLIGHT_GEN;
const TOKEN_CHANNEL_CAP: usize = 256;
const GPU_TOKEN_SEND_DEADLINE: Duration = Duration::from_secs(2);
const COALESCE_WAIT: Duration = Duration::from_millis(5);
const MIN_SHARED_PREFIX_FOR_DIVERGENT: usize = 16;
const MAX_COALESCE_SUFFIX_LEN: usize = 64;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_LINES: usize = 128;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const HEADER_READ_DEADLINE: Duration = Duration::from_secs(5);
const REQUEST_READ_DEADLINE: Duration = Duration::from_secs(30);
const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(60);
/// Host RAM budget for cached encoded visual embeddings across turns in `m3tis serve`.
const VISION_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
const VISION_CACHE_MAX_ENTRIES: usize = 64;

struct CachedVisionEntry {
    encoded: Arc<EncodedImage>,
    bytes: usize,
    last_used: u64,
}

/// Bounded RAM LRU cache of `Arc<EncodedImage>` keyed by decoded-image `content_sha256`.
///
/// Eliminates redundant vision-tower streaming on multi-turn chats, prefix-cache hits,
/// repeated/shared images within a request, and `n > 1` / coalesced batches across all
/// vision architectures while keeping GPU idle VRAM at 0 MiB.
struct EncodedVisionCache {
    max_bytes: usize,
    max_entries: usize,
    used_bytes: usize,
    clock: u64,
    entries: HashMap<[u8; 32], CachedVisionEntry>,
}

impl EncodedVisionCache {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            max_bytes,
            max_entries,
            used_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    fn insert(&mut self, sha: [u8; 32], encoded: Arc<EncodedImage>) {
        let bytes = encoded.embeds_bf16.len().saturating_mul(2);
        if self.max_bytes == 0 || self.max_entries == 0 || bytes > self.max_bytes {
            return;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.used_bytes.saturating_add(bytes) > self.max_bytes)
        {
            let Some(&evict_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.bytes);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(
            sha,
            CachedVisionEntry {
                encoded,
                bytes,
                last_used: self.clock,
            },
        );
    }

    /// Resolve `images` via LRU cache, deduplicating uncached misses and invoking `encode_fn`
    /// at most once for the unique uncached subset. Returns `(resolved, cache_hits, newly_encoded)`.
    fn encode_or_get_with<F>(
        &mut self,
        images: &[DecodedImage],
        mut encode_fn: F,
    ) -> Result<(Vec<Arc<EncodedImage>>, usize, usize), Box<dyn Error>>
    where
        F: FnMut(&[DecodedImage]) -> Result<Vec<EncodedImage>, Box<dyn Error>>,
    {
        if images.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        let mut out: Vec<Option<Arc<EncodedImage>>> = vec![None; images.len()];
        let mut hits = 0usize;
        let mut unique_miss_shas: Vec<[u8; 32]> = Vec::new();
        let mut unique_miss_src_idx: Vec<usize> = Vec::new();
        let mut miss_slot_by_sha: HashMap<[u8; 32], usize> = HashMap::new();
        let mut pending_fill: Vec<(usize, usize)> = Vec::new();

        for (i, img) in images.iter().enumerate() {
            let sha = img.content_sha256();
            if let Some(entry) = self.entries.get_mut(&sha) {
                self.clock = self.clock.wrapping_add(1);
                entry.last_used = self.clock;
                out[i] = Some(Arc::clone(&entry.encoded));
                hits += 1;
            } else if let Some(&miss_idx) = miss_slot_by_sha.get(&sha) {
                pending_fill.push((i, miss_idx));
            } else {
                let miss_idx = unique_miss_shas.len();
                unique_miss_shas.push(sha);
                unique_miss_src_idx.push(i);
                miss_slot_by_sha.insert(sha, miss_idx);
                pending_fill.push((i, miss_idx));
            }
        }

        let newly_encoded = unique_miss_shas.len();
        if newly_encoded > 0 {
            // Zero-copy fast path when every image in the request is a distinct cache miss.
            let encoded_new = if newly_encoded == images.len() {
                encode_fn(images)?
            } else {
                let subset: Vec<DecodedImage> = unique_miss_src_idx
                    .iter()
                    .map(|&idx| images[idx].clone())
                    .collect();
                encode_fn(&subset)?
            };
            if encoded_new.len() != newly_encoded {
                return Err(format!(
                    "vision encoder returned {} image(s) for {newly_encoded} requested",
                    encoded_new.len()
                )
                .into());
            }
            let mut arcs: Vec<Arc<EncodedImage>> = Vec::with_capacity(newly_encoded);
            for (sha, enc) in unique_miss_shas.into_iter().zip(encoded_new.into_iter()) {
                let arc = Arc::new(enc);
                self.insert(sha, Arc::clone(&arc));
                arcs.push(arc);
            }
            for (out_idx, miss_idx) in pending_fill {
                out[out_idx] = Some(Arc::clone(&arcs[miss_idx]));
            }
        }

        let resolved: Vec<Arc<EncodedImage>> = out
            .into_iter()
            .map(|o| o.expect("all image slots must be resolved"))
            .collect();
        Ok((resolved, hits, newly_encoded))
    }

    fn encode_or_get(
        &mut self,
        engine: &mut dyn InferenceEngine,
        images: &[DecodedImage],
    ) -> Result<(Vec<Arc<EncodedImage>>, usize, usize), Box<dyn Error>> {
        self.encode_or_get_with(images, |batch| engine.encode_images(batch))
    }
}

struct ServerMeta {
    chat_template: ChatTemplateKind,
    vision_spec: Option<VisionSpec>,
    max_ctx: usize,
    health: Mutex<EngineHealth>,
    active_gen: AtomicUsize,
}

struct GenPermit<'a>(&'a AtomicUsize);

impl<'a> GenPermit<'a> {
    fn try_acquire(counter: &'a AtomicUsize, limit: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(counter)),
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for GenPermit<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct InferDone {
    choices: Vec<BatchSeqResult>,
    prompt_tokens: usize,
    prefill_tokens: usize,
    prefix_cached_tokens: usize,
    prefix_from_disk: bool,
    prefill_secs: f64,
    decode_secs: f64,
    spec_stats: SpecDecodeStats,
    native_batched: bool,
    batch_size: usize,
    pre_stats: PoolStats,
    post_stats: PoolStats,
}

impl InferDone {
    fn vram_hit_pct(&self) -> f64 {
        let vh = self.post_stats.vram_hits - self.pre_stats.vram_hits;
        let vm = self.post_stats.vram_misses - self.pre_stats.vram_misses;
        100.0 * vh as f64 / (vh + vm + self.cpu_hits()).max(1) as f64
    }

    fn cpu_hits(&self) -> u64 {
        self.post_stats.cpu_hits - self.pre_stats.cpu_hits
    }

    fn htod_mb(&self) -> f64 {
        self.post_stats.ram_to_vram_bytes
            .saturating_sub(self.pre_stats.ram_to_vram_bytes) as f64 / 1e6
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedImageSpan {
    pub image_idx: usize,
    pub token_start: usize,
    pub token_len: usize,
}

fn push_image_placeholder_tokens(
    tokens: &mut Vec<i32>,
    lay: VisionImageLayout,
    image_token_id: i32,
    vision_spec: Option<&VisionSpec>,
) {
    if let Some(VisionSpec::Pixtral(p)) = vision_spec {
        let [_, h_tok, w_tok] = lay.grid_thw;
        tokens.extend(
            pixtral_image_tokens(
                w_tok,
                h_tok,
                p.image_token_id as u32,
                p.image_break_token_id as u32,
                p.image_end_token_id as u32,
            )
            .into_iter()
            .map(|t| t as i32),
        );
    } else {
        tokens.resize(tokens.len() + lay.token_count, image_token_id);
    }
}

/// Tokenize multimodal [`PromptSegment`]s, replacing each [`PromptSegment::ImagePlaceholder`]
/// directly with `layouts[image_idx].token_count` copies of `image_token_id` and recording exact spans.
pub(crate) fn tokenize_prompt_segments(
    tokenizer: &BpeTokenizer,
    segments: &[PromptSegment],
    layouts: &[VisionImageLayout],
    image_token_id: i32,
) -> (Vec<i32>, Vec<PlannedImageSpan>) {
    tokenize_prompt_segments_for_vision(tokenizer, segments, layouts, image_token_id, None)
}

pub(crate) fn tokenize_prompt_segments_for_vision(
    tokenizer: &BpeTokenizer,
    segments: &[PromptSegment],
    layouts: &[VisionImageLayout],
    image_token_id: i32,
    vision_spec: Option<&VisionSpec>,
) -> (Vec<i32>, Vec<PlannedImageSpan>) {
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    for seg in segments {
        match seg {
            PromptSegment::Text(t) => {
                if !t.is_empty() {
                    tokens.extend(tokenizer.encode(t));
                }
            }
            PromptSegment::LiteralText(t) => {
                if !t.is_empty() {
                    tokens.extend(tokenizer.encode_plain_text(t));
                }
            }
            PromptSegment::ImagePlaceholder { image_idx } => {
                let lay = layouts[*image_idx];
                let start = tokens.len();
                push_image_placeholder_tokens(&mut tokens, lay, image_token_id, vision_spec);
                spans.push(PlannedImageSpan {
                    image_idx: *image_idx,
                    token_start: start,
                    token_len: lay.token_count,
                });
            }
        }
    }
    (tokens, spans)
}

/// Tokenize multimodal [`PromptSegment`]s while recording per-segment `(tok_idx, byte_start, byte_end)`
/// offsets matching [`tokenize_prompt_segments`] token-for-token.
#[cfg(test)]
fn tokenize_prompt_segments_with_offsets(
    tokenizer: &BpeTokenizer,
    segments: &[PromptSegment],
    layouts: &[VisionImageLayout],
    image_token_id: i32,
) -> (Vec<i32>, Vec<PlannedImageSpan>, Vec<Vec<(usize, usize, usize)>>) {
    tokenize_prompt_segments_with_offsets_for_vision(
        tokenizer,
        segments,
        layouts,
        image_token_id,
        None,
    )
}

fn tokenize_prompt_segments_with_offsets_for_vision(
    tokenizer: &BpeTokenizer,
    segments: &[PromptSegment],
    layouts: &[VisionImageLayout],
    image_token_id: i32,
    vision_spec: Option<&VisionSpec>,
) -> (Vec<i32>, Vec<PlannedImageSpan>, Vec<Vec<(usize, usize, usize)>>) {
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    let mut seg_offsets = Vec::with_capacity(segments.len());
    for seg in segments {
        let mut off_vec = Vec::new();
        match seg {
            PromptSegment::Text(t) => {
                if !t.is_empty() {
                    for (id, bs, be) in tokenizer.encode_with_offsets(t) {
                        let ti = tokens.len();
                        tokens.push(id);
                        off_vec.push((ti, bs, be));
                    }
                }
            }
            PromptSegment::LiteralText(t) => {
                if !t.is_empty() {
                    for (id, bs, be) in tokenizer.encode_plain_text_with_offsets(t) {
                        let ti = tokens.len();
                        tokens.push(id);
                        off_vec.push((ti, bs, be));
                    }
                }
            }
            PromptSegment::ImagePlaceholder { image_idx } => {
                let lay = layouts[*image_idx];
                let start = tokens.len();
                push_image_placeholder_tokens(&mut tokens, lay, image_token_id, vision_spec);
                spans.push(PlannedImageSpan {
                    image_idx: *image_idx,
                    token_start: start,
                    token_len: lay.token_count,
                });
            }
        }
        seg_offsets.push(off_vec);
    }
    (tokens, spans, seg_offsets)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImageSpanFingerprint {
    token_start: usize,
    token_len: usize,
    sha256: [u8; 32],
}

trait CoalesceCandidate {
    fn prompt_tokens(&self) -> &[i32];
    fn seq_count(&self) -> usize;
    fn image_fingerprints(&self) -> &[ImageSpanFingerprint];
    fn requires_single_sequence(&self) -> bool {
        false
    }
}

struct CoalescedBatch<T> {
    jobs: Vec<T>,
    shared_prefix_len: usize,
    total_seqs: usize,
}

fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn coalesce_batch_jobs<T: CoalesceCandidate>(
    first: T,
    pending: &mut VecDeque<T>,
    max_batch: usize,
) -> CoalescedBatch<T> {
    let mut shared_prefix_len = first.prompt_tokens().len();
    let mut total_seqs = first.seq_count();
    let mut chosen = Vec::with_capacity(max_batch);
    chosen.push(first);

    let mut remaining = VecDeque::with_capacity(pending.len());
    while let Some(cand) = pending.pop_front() {
        let can_fit = total_seqs + cand.seq_count() <= max_batch;
        let cand_lcp = common_prefix_len(chosen[0].prompt_tokens(), cand.prompt_tokens());
        let new_shared = shared_prefix_len.min(cand_lcp);

        let compatible = if can_fit
            && new_shared >= 1
            && !chosen[0].requires_single_sequence()
            && !cand.requires_single_sequence()
        {
            let any_divergent = chosen
                .iter()
                .any(|j| j.prompt_tokens().len() > new_shared)
                || cand.prompt_tokens().len() > new_shared;
            let prefix_ok = !any_divergent || new_shared >= MIN_SHARED_PREFIX_FOR_DIVERGENT;
            let suffix_ok = chosen
                .iter()
                .all(|j| j.prompt_tokens().len() - new_shared <= MAX_COALESCE_SUFFIX_LEN)
                && cand.prompt_tokens().len() - new_shared <= MAX_COALESCE_SUFFIX_LEN;
            let imgs0 = chosen[0].image_fingerprints();
            let imgs_ok = cand.image_fingerprints() == imgs0
                && imgs0
                    .iter()
                    .all(|fp| fp.token_start + fp.token_len <= new_shared);
            prefix_ok && suffix_ok && imgs_ok
        } else {
            false
        };

        if compatible {
            shared_prefix_len = new_shared;
            total_seqs += cand.seq_count();
            chosen.push(cand);
        } else {
            remaining.push_back(cand);
        }
    }
    *pending = remaining;
    CoalescedBatch {
        jobs: chosen,
        shared_prefix_len,
        total_seqs,
    }
}

struct ThinkingBudget {
    limit: usize,
    in_think: bool,
    open: Option<i32>,
    close: i32,
    tool_close: Option<i32>,
    close_ids: Vec<i32>,
    turn_ends: [Option<i32>; 3],
}

impl ThinkingBudget {
    fn new(
        limit: usize,
        template: ChatTemplateKind,
        tokenizer: &BpeTokenizer,
        prompt: &[i32],
    ) -> Option<Self> {
        use ChatTemplateKind::*;
        let (start, end, forced) = match template {
            Mistral5 => ("[THINK]", "[/THINK]", "[/THINK]"),
            ChatMl => ("<think>", "</think>", "\n</think>\n\n"),
            ChatMlQwen38 | ChatMlQwen4 | Glm5 | NemotronH | DeepseekV41 => {
                ("<think>", "</think>", "</think>")
            }
            Ernie55 => (ernie55::THINK, ernie55::THINK_END, ernie55::THINK_END),
            Intellect4 => (intellect4::ENVIRONMENT_CLOSE, intellect4::USER_OPEN, "<｜user｜><｜content｜>"),
            Inkling2 => (
                "<|content_thinking|>",
                "<|end_message|>",
                "<|end_message|><|message_model|><|content_text|>",
            ),
            MuseGlimmer | DeepseekV4Unsupported => return None,
        };
        let close = tokenizer.token_id(end)?;
        let close_ids = tokenizer.encode(forced);
        if !close_ids.contains(&close) || tokenizer.decode(&close_ids, false) != forced {
            return None;
        }
        let (open, in_think, tool_close) = if template == Intellect4 {
            // After the environment, untagged model output is reasoning.
            if close_ids != [128004, 128010] {
                return None;
            }
            (None, true, tokenizer.token_id(intellect4::TOOL_OPEN))
        } else {
            let open = tokenizer.token_id(start)?;
            let last = prompt.iter().rev().find(|&&id| id == open || id == close);
            let tool_close = (template == Ernie55)
                .then(|| tokenizer.token_id(ernie55::CALL))
                .flatten();
            (Some(open), last == Some(&open), tool_close)
        };
        // Some engines deliver the terminal token to the callback before reporting EOS.
        let turn_ends = match template {
            Mistral5 => [tokenizer.token_id("</s>").or(Some(2)), None, None],
            Intellect4 | DeepseekV41 => [Some(1), tokenizer.token_id(intellect4::RETURN), None],
            Inkling2 => [tokenizer.token_id("<|content_model_end_sampling|>"), None, None],
            Glm5 => ["<|endoftext|>", "<|user|>", "<|observation|>"].map(|s| tokenizer.token_id(s)),
            Ernie55 | NemotronH => ControlIds::for_template(template, tokenizer)?.turn_ends,
            _ => [tokenizer.token_id("<|im_end|>"), tokenizer.token_id("<|endoftext|>"), None],
        };
        Some(Self { limit, in_think, open, close, tool_close, close_ids, turn_ends })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutputToken {
    choice: usize,
    id: i32,
    forced: bool,
}

impl OutputToken {
    fn generated(choice: usize, id: i32) -> Self {
        Self { choice, id, forced: false }
    }
}

fn generate_single(
    engine: &mut dyn InferenceEngine,
    req: &GenerateRequest<'_>,
    cache_ops: Option<&AkvCacheOps>,
    budget: Option<ThinkingBudget>,
    mut send: impl FnMut(OutputToken) -> bool,
) -> Result<(GenerateResult, usize), Box<dyn Error>> {
    let Some(mut budget) = budget else {
        let result = engine
            .generate_stream_with_cache_ops(req, cache_ops, &mut |id| send(OutputToken::generated(0, id)))?;
        let prefill = if req.max_tokens == 0 { 0 } else { result.prompt_tokens };
        return Ok((result, prefill));
    };

    let prompt_len = req.prompt_tokens.len() - cache_ops.map_or(0, AkvCacheOps::total_dropped);
    let capacity = req.max_tokens.min(engine.max_ctx().saturating_sub(prompt_len));
    let mut emitted = Vec::new();
    let mut think_tokens = 0;
    let mut budget_hit = false;
    let mut first = engine.generate_stream_with_cache_ops(req, cache_ops, &mut |id| {
        if !send(OutputToken::generated(0, id)) {
            return false;
        }
        emitted.push(id);
        if budget.turn_ends.contains(&Some(id)) {
            return true;
        }
        if id == budget.close || Some(id) == budget.tool_close {
            budget.in_think = false;
        } else if Some(id) == budget.open {
            budget.in_think = true;
        } else if budget.in_think {
            think_tokens += 1;
            budget_hit = think_tokens >= budget.limit
                && capacity.saturating_sub(emitted.len()) > budget.close_ids.len();
        }
        !budget_hit
    })?;
    let mut prefill = first.prompt_tokens;
    if !budget_hit {
        return Ok((first, prefill));
    }

    for id in budget.close_ids {
        if !send(OutputToken { choice: 0, id, forced: true }) {
            return Ok((first, prefill));
        }
        emitted.push(id);
    }
    let prompt = [req.prompt_tokens, &emitted].concat();
    let next = GenerateRequest {
        prompt_tokens: &prompt,
        max_tokens: req.max_tokens - emitted.len(),
        seed: req.seed.wrapping_add(emitted.len() as u64),
        ..*req
    };
    // Drops still refer to the original prefix. Keep the same vision spans and cache semantics.
    let mut forward = |id| send(OutputToken::generated(0, id));
    let second = match cache_ops {
        Some(_) => engine.generate_stream_with_cache_ops(&next, cache_ops, &mut forward)?,
        None => engine.generate_stream(&next, &mut forward)?,
    };
    prefill += second.prompt_tokens.saturating_sub(second.prefix_cached_tokens);
    emitted.extend(second.generated_tokens);
    first.generated_tokens = emitted;
    first.finish_reason = second.finish_reason;
    first.decode_steps += second.decode_steps;
    first.prefill_secs += second.prefill_secs;
    first.decode_secs += second.decode_secs;
    first.spec_stats.rounds += second.spec_stats.rounds;
    first.spec_stats.total_drafted += second.spec_stats.total_drafted;
    first.spec_stats.total_accepted += second.spec_stats.total_accepted;
    first.spec_stats.tree_b_wins += second.spec_stats.tree_b_wins;
    first.spec_stats.tree_b_accepted += second.spec_stats.tree_b_accepted;
    first.spec_stats.draft_secs += second.spec_stats.draft_secs;
    first.spec_stats.verify_secs += second.spec_stats.verify_secs;
    first.spec_stats.commit_secs += second.spec_stats.commit_secs;
    Ok((first, prefill))
}

struct EngineJob {
    prompt_tokens: Vec<i32>,
    images: Vec<DecodedImage>,
    image_spans: Vec<PlannedImageSpan>,
    image_fps: Vec<ImageSpanFingerprint>,
    n: usize,
    max_tokens: usize,
    max_drafts: usize,
    conf_threshold: f64,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    seed: u64,
    fwd_opts: ForwardOpts,
    cache_ops: Option<AkvCacheOps>,
    thinking_budget: Option<ThinkingBudget>,
    choice_cancels: Vec<Arc<AtomicBool>>,
    tok_tx: Option<SyncSender<OutputToken>>,
    done_tx: Option<SyncSender<Result<InferDone, String>>>,
}

impl CoalesceCandidate for EngineJob {
    fn prompt_tokens(&self) -> &[i32] {
        &self.prompt_tokens
    }
    fn seq_count(&self) -> usize {
        self.n
    }
    fn image_fingerprints(&self) -> &[ImageSpanFingerprint] {
        &self.image_fps
    }
    fn requires_single_sequence(&self) -> bool {
        self.cache_ops.is_some() || self.thinking_budget.is_some()
    }
}

#[derive(Debug, Clone)]
struct RawCacheOps {
    drop_ranges: Vec<(usize, usize)>,
    drop_message_indices: Vec<usize>,
    repos: bool,
    allow_hybrid_approx: bool,
}

impl RawCacheOps {
    fn is_empty(&self) -> bool {
        self.drop_ranges.is_empty() && self.drop_message_indices.is_empty()
    }
}

fn parse_exact_usize(v: &JsonVal, field: &str) -> Result<usize, String> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_991.0; // 2^53 - 1
    match v {
        JsonVal::Num(x)
            if x.is_finite()
                && x.fract() == 0.0
                && *x >= 0.0
                && *x <= MAX_EXACT_F64_INT
                && (*x as u64) <= (usize::MAX as u64) =>
        {
            Ok(*x as usize)
        }
        _ => Err(format!("invalid {field}: expected non-negative integer")),
    }
}

fn parse_cache_ops_param(req: &JsonVal, allow_message_indices: bool) -> Result<Option<RawCacheOps>, String> {
    let Some(v) = req.get("cache_ops") else {
        return Ok(None);
    };
    let obj = match v {
        JsonVal::Null => return Ok(None),
        JsonVal::Obj(entries) => entries,
        _ => return Err("invalid cache_ops: expected object or null".to_owned()),
    };
    for (k, _) in obj {
        if !matches!(
            k.as_str(),
            "drop_ranges" | "drop_message_indices" | "repos" | "allow_hybrid_approx"
        ) {
            return Err(format!("unknown cache_ops field '{k}'"));
        }
    }
    let repos = match v.get("repos") {
        None | Some(JsonVal::Null) => true,
        Some(JsonVal::Bool(b)) => *b,
        Some(_) => return Err("invalid cache_ops.repos: expected boolean or null".to_owned()),
    };
    let allow_hybrid_approx = match v.get("allow_hybrid_approx") {
        None | Some(JsonVal::Null) => false,
        Some(JsonVal::Bool(b)) => *b,
        Some(_) => {
            return Err(
                "invalid cache_ops.allow_hybrid_approx: expected boolean or null".to_owned(),
            );
        }
    };
    let mut drop_ranges = Vec::new();
    if let Some(dr_val) = v.get("drop_ranges") {
        match dr_val {
            JsonVal::Null => {}
            JsonVal::Arr(arr) => {
                drop_ranges.reserve(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    let Some(pair) = item.as_arr() else {
                        return Err(format!(
                            "invalid cache_ops.drop_ranges[{i}]: expected [start, end]"
                        ));
                    };
                    if pair.len() != 2 {
                        return Err(format!(
                            "invalid cache_ops.drop_ranges[{i}]: expected 2-element [start, end]"
                        ));
                    }
                    let s = parse_exact_usize(&pair[0], "cache_ops.drop_ranges start")?;
                    let e = parse_exact_usize(&pair[1], "cache_ops.drop_ranges end")?;
                    if s >= e {
                        return Err(format!(
                            "invalid cache_ops.drop_ranges[{i}]: start ({s}) must be < end ({e})"
                        ));
                    }
                    drop_ranges.push((s, e));
                }
            }
            _ => return Err("invalid cache_ops.drop_ranges: expected array or null".to_owned()),
        }
    }
    let mut drop_message_indices = Vec::new();
    if let Some(dmi_val) = v.get("drop_message_indices") {
        match dmi_val {
            JsonVal::Null => {}
            JsonVal::Arr(arr) => {
                if !arr.is_empty() && !allow_message_indices {
                    return Err(
                        "cache_ops.drop_message_indices is only supported on /v1/chat/completions"
                            .to_owned(),
                    );
                }
                drop_message_indices.reserve(arr.len());
                for item in arr {
                    let idx = parse_exact_usize(item, "cache_ops.drop_message_indices entry")?;
                    drop_message_indices.push(idx);
                }
                drop_message_indices.sort_unstable();
                drop_message_indices.dedup();
            }
            _ => {
                return Err(
                    "invalid cache_ops.drop_message_indices: expected array or null".to_owned(),
                );
            }
        }
    }
    let raw = RawCacheOps {
        drop_ranges,
        drop_message_indices,
        repos,
        allow_hybrid_approx,
    };
    if raw.is_empty() {
        Ok(None)
    } else {
        Ok(Some(raw))
    }
}

fn render_chat_segments_with_spans(
    chat_template: ChatTemplateKind,
    messages: &[RichChatMessage],
    tools: &[ToolSpec],
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    parallel_tool_calls: bool,
    has_images: bool,
) -> Result<(Vec<PromptSegment>, Vec<MessagePayloadSpan>), String> {
    match chat_template {
        ChatTemplateKind::Glm5 => {
            if has_images {
                Err("this model does not support image inputs".to_owned())
            } else {
                Ok(format_glm53_messages_with_spans(
                    messages,
                    tools,
                    enable_thinking,
                    reasoning_effort,
                ))
            }
        }
        ChatTemplateKind::ChatMl => {
            format_qwen35_messages_segments_with_spans(messages, tools, enable_thinking)
        }
        ChatTemplateKind::ChatMlQwen38 => format_qwen38_messages_segments_with_spans(
            messages,
            tools,
            enable_thinking,
            reasoning_effort,
        ),
        ChatTemplateKind::ChatMlQwen4 => format_qwen4_messages_segments_with_spans(
            messages,
            tools,
            enable_thinking,
            reasoning_effort,
        ),
        ChatTemplateKind::Inkling2 => format_inkling2_messages_segments_with_spans(
            messages,
            tools,
            enable_thinking,
            reasoning_effort,
        ),
        ChatTemplateKind::DeepseekV41 | ChatTemplateKind::Intellect4 => {
            if has_images && chat_template == ChatTemplateKind::Intellect4 {
                return Err("this model does not support image inputs".to_owned());
            }
            let segments = if chat_template == ChatTemplateKind::Intellect4 {
                format_intellect4_messages_segments(messages, tools, reasoning_effort)?
            } else {
                format_deepseek_v41_messages_segments(
                    messages,
                    tools,
                    enable_thinking,
                    reasoning_effort,
                )?
            };
            Ok((segments, Vec::new()))
        }
        ChatTemplateKind::DeepseekV4Unsupported => Err(
            "DeepSeek-V4 chat formatting is not supported on non-INTELLECT-4 checkpoints; use /v1/completions or --tokens (or an INTELLECT-4 / DeepSeek-V4.1 checkpoint)".to_owned(),
        ),
        ChatTemplateKind::Ernie55 => format_ernie55_messages_segments_with_spans(
            messages,
            tools,
            enable_thinking,
            reasoning_effort,
            parallel_tool_calls,
        ),
        ChatTemplateKind::Mistral5 => format_mistral5_messages_segments_with_spans(
            messages,
            tools,
            enable_thinking,
            reasoning_effort,
        ),
        ChatTemplateKind::MuseGlimmer => format_muse_glimmer_messages_segments_with_spans(
            messages,
            tools,
            enable_thinking,
            reasoning_effort,
        ),
        ChatTemplateKind::NemotronH => {
            format_nemotron_h_messages_segments_with_spans(messages, tools, enable_thinking)
        }
    }
}

/// Map recorded per-message payload byte spans into exact `[tok_start, tok_end)` token ranges using
/// per-segment tokenizer byte offsets. Emits separate ranges for distinct payload parts (e.g.
/// assistant reasoning vs content) so template framing stays intact, never aliases identical
/// messages, and rejects any payload boundary straddled by a BPE token.
fn resolve_payload_spans_to_token_ranges(
    msg_count: usize,
    payload_spans: &[MessagePayloadSpan],
    seg_offsets: &[Vec<(usize, usize, usize)>],
    drop_message_indices: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    if drop_message_indices.is_empty() {
        return Ok(Vec::new());
    }
    for &idx in drop_message_indices {
        if idx >= msg_count {
            return Err(format!(
                "cache_ops.drop_message_indices contains out-of-bounds index {idx} for messages.len()={msg_count}"
            ));
        }
    }
    let mut out = Vec::with_capacity(drop_message_indices.len());
    for &idx in drop_message_indices {
        for sp in payload_spans
            .iter()
            .filter(|sp| sp.msg_idx == idx && sp.byte_start < sp.byte_end)
        {
            let Some(toks) = seg_offsets.get(sp.seg_idx) else {
                return Err(format!(
                    "cache_ops.drop_message_indices[{idx}]: internal segment index out of range"
                ));
            };
            let start_tok = toks
                .iter()
                .find(|&&(_, bs, _)| bs == sp.byte_start)
                .map(|&(ti, _, _)| ti);
            let end_tok = toks
                .iter()
                .rev()
                .find(|&&(_, _, be)| be == sp.byte_end)
                .map(|&(ti, _, _)| ti + 1);
            let exact_no_straddle = toks.iter().all(|&(_, bs, be)| {
                be <= sp.byte_start
                    || bs >= sp.byte_end
                    || (bs >= sp.byte_start && be <= sp.byte_end)
            });
            match (start_tok, end_tok) {
                (Some(s), Some(e)) if s < e && exact_no_straddle => out.push((s, e)),
                _ => {
                    return Err(format!(
                        "cache_ops.drop_message_indices[{idx}]: payload span {}..{} crosses a BPE token boundary and cannot be dropped cleanly without damaging template framing",
                        sp.byte_start, sp.byte_end
                    ));
                }
            }
        }
    }
    Ok(out)
}

fn parse_n_param(req: &JsonVal) -> Result<usize, String> {
    let Some(v) = req.get("n") else {
        return Ok(1);
    };
    match v {
        JsonVal::Null => Ok(1),
        JsonVal::Num(x) => {
            if !x.is_finite() || x.fract() != 0.0 || *x < 1.0 || *x > MAX_SHARED_PREFIX_BATCH as f64 {
                return Err(format!(
                    "parameter 'n' must be an integer in 1..={MAX_SHARED_PREFIX_BATCH}"
                ));
            }
            Ok(*x as usize)
        }
        _ => Err(format!(
            "parameter 'n' must be an integer in 1..={MAX_SHARED_PREFIX_BATCH}"
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StopItem {
    Literal(String),
    /// A control token and the marker it spells in the active protocol.
    Control(ControlTag, &'static str),
    /// Unmatched prefix of a control token cut off by a stop match starting inside it.
    ControlPrefix(ControlTag, String),
}

impl StopItem {
    fn as_str(&self) -> &str {
        match self {
            StopItem::Literal(s) => s.as_str(),
            StopItem::Control(_, marker) => marker,
            StopItem::ControlPrefix(_, s) => s.as_str(),
        }
    }
}

/// Incremental stop-sequence matcher that holds back the longest suffix matching any stop prefix
/// so stops inside a single token piece, across multiple pieces, across control tokens, and at EOF
/// are handled identically across SSE streaming, non-streaming chat, and `/v1/completions`.
struct StopMatcher {
    stops: Vec<String>,
    max_stop_bytes: usize,
    pending: String,
    pending_items: VecDeque<StopItem>,
    matched: bool,
}

impl StopMatcher {
    fn new(raw_stops: Vec<String>) -> Self {
        let stops: Vec<String> = raw_stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_bytes = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_bytes,
            pending: String::new(),
            pending_items: VecDeque::new(),
            matched: false,
        }
    }

    fn matched(&self) -> bool {
        self.matched
    }

    fn earliest_match(&self) -> Option<usize> {
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        earliest
    }

    fn suffix_hold_bytes(&self) -> usize {
        let mut start = self
            .pending
            .len()
            .saturating_sub(self.max_stop_bytes.saturating_sub(1));
        while start < self.pending.len() && !self.pending.is_char_boundary(start) {
            start += 1;
        }
        for (rel_off, _) in self.pending[start..].char_indices() {
            let suf = &self.pending[start + rel_off..];
            if self.stops.iter().any(|s| s.starts_with(suf)) {
                return suf.len();
            }
        }
        0
    }

    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.matched {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_owned(), false);
        }
        self.pending.push_str(piece);
        if let Some(cut) = self.earliest_match() {
            let emit = self.pending[..cut].to_owned();
            self.pending.clear();
            self.matched = true;
            return (emit, true);
        }
        let hold = self.suffix_hold_bytes();
        let emit_len = self.pending.len() - hold;
        let emit = self.pending[..emit_len].to_owned();
        self.pending.drain(..emit_len);
        (emit, false)
    }

    /// Drain up to `byte_budget` bytes from `pending_items`. When `allow_control_prefix` is false
    /// (streaming hold), stops before splitting a `Control` item so `pending` stays in sync with
    /// `pending_items`. When `allow_control_prefix` is true (terminal stop match at `cut`), emits
    /// any unmatched prefix of a cut `Control` item as `StopItem::ControlPrefix`.
    fn drain_items_prefix(
        &mut self,
        mut byte_budget: usize,
        allow_control_prefix: bool,
    ) -> (Vec<StopItem>, usize) {
        let mut out = Vec::new();
        let mut drained = 0usize;
        while byte_budget > 0 {
            let Some(front) = self.pending_items.front_mut() else {
                break;
            };
            match front {
                StopItem::Literal(s) => {
                    if s.len() <= byte_budget {
                        let len = s.len();
                        byte_budget -= len;
                        drained += len;
                        out.push(self.pending_items.pop_front().unwrap());
                    } else {
                        let head = s[..byte_budget].to_owned();
                        s.drain(..byte_budget);
                        drained += byte_budget;
                        if !head.is_empty() {
                            out.push(StopItem::Literal(head));
                        }
                        byte_budget = 0;
                    }
                }
                StopItem::Control(tag, marker) => {
                    let tag = *tag;
                    let tstr = *marker;
                    if tstr.len() <= byte_budget {
                        byte_budget -= tstr.len();
                        drained += tstr.len();
                        out.push(self.pending_items.pop_front().unwrap());
                    } else {
                        if allow_control_prefix {
                            out.push(StopItem::ControlPrefix(
                                tag,
                                tstr[..byte_budget].to_owned(),
                            ));
                            drained += byte_budget;
                        }
                        break;
                    }
                }
                StopItem::ControlPrefix(_, _) => break,
            }
        }
        (out, drained)
    }

    /// Push a typed `Literal` or `Control` item through stop matching while preserving exact
    /// item boundaries so control tokens like `</think>` can match stop sequences cleanly without
    /// ever confusing literal text for control tokens.
    fn push_item(&mut self, item: StopItem) -> (Vec<StopItem>, bool) {
        if self.matched {
            return (Vec::new(), true);
        }
        if item.as_str().is_empty() {
            return (Vec::new(), false);
        }
        if self.stops.is_empty() {
            return (vec![item], false);
        }
        self.pending.push_str(item.as_str());
        self.pending_items.push_back(item);
        if let Some(cut) = self.earliest_match() {
            let (emit, _) = self.drain_items_prefix(cut, true);
            self.pending.clear();
            self.pending_items.clear();
            self.matched = true;
            return (emit, true);
        }
        let hold = self.suffix_hold_bytes();
        let emit_len = self.pending.len() - hold;
        let (emit, drained) = self.drain_items_prefix(emit_len, false);
        self.pending.drain(..drained);
        (emit, false)
    }

    fn finish_items(&mut self) -> Vec<StopItem> {
        self.pending.clear();
        if self.matched {
            self.pending_items.clear();
            Vec::new()
        } else {
            self.pending_items.drain(..).collect()
        }
    }

    fn finish(&mut self) -> String {
        if self.matched {
            String::new()
        } else {
            std::mem::take(&mut self.pending)
        }
    }
}

pub fn run_server(
    engine: &mut dyn InferenceEngine,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr)?;
    let ls = engine.load_summary();
    let vision_spec = engine.vision_spec();
    println!(
        "[m3tis serve] listening on http://{addr} | model={} ({}) | drafter={} | vision={} | vram_slots={} | ram_slots={} | max_ctx={} | thinking={} | workers={}",
        cfg.model_name,
        engine.arch().as_str(),
        engine.has_drafter(),
        vision_spec.as_ref().map_or("none", VisionSpec::arch_name),
        ls.vram_slots,
        ls.ram_slots,
        engine.max_ctx(),
        cfg.default_thinking,
        HTTP_WORKERS,
    );
    println!("[m3tis serve] endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions");

    let meta = Arc::new(ServerMeta {
        chat_template: engine.chat_template(),
        vision_spec,
        max_ctx: engine.max_ctx(),
        health: Mutex::new(engine.health()),
        active_gen: AtomicUsize::new(0),
    });
    let (conn_tx, conn_rx) = mpsc::sync_channel::<TcpStream>(CONN_QUEUE_CAP);
    let conn_rx = Arc::new(Mutex::new(conn_rx));
    let (job_tx, job_rx) = mpsc::sync_channel::<EngineJob>(JOB_QUEUE_CAP);

    std::thread::scope(|s| {
        // Bounded HTTP I/O workers: parse/tokenize/write concurrently without blocking accept or /health
        for _ in 0..HTTP_WORKERS {
            let rx = Arc::clone(&conn_rx);
            let meta = Arc::clone(&meta);
            let job_tx = job_tx.clone();
            s.spawn(move || loop {
                let stream = {
                    let guard = rx.lock().unwrap();
                    guard.recv()
                };
                let Ok(mut stream) = stream else { break };
                if let Err(e) = handle_connection(&mut stream, &meta, &job_tx, tokenizer, cfg) {
                    eprintln!("[serve] connection error: {e}");
                }
            });
        }
        drop(job_tx);

        // Non-blocking TCP accept thread
        s.spawn(move || {
            for incoming in listener.incoming() {
                match incoming {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        let _ = stream.set_write_timeout(Some(SOCKET_WRITE_TIMEOUT));
                        match conn_tx.try_send(stream) {
                            Ok(()) => {}
                            Err(TrySendError::Full(mut s_full)) => {
                                let _ = write_response(
                                    &mut s_full,
                                    503,
                                    "Service Unavailable",
                                    "application/json",
                                    br#"{"error":{"message":"server busy","type":"server_error"}}"#,
                                );
                            }
                            Err(TrySendError::Disconnected(_)) => break,
                        }
                    }
                    Err(e) => eprintln!("[serve] accept error: {e}"),
                }
            }
        });

        meta.run_engine_jobs(engine, job_rx);
    });
    Ok(())
}

impl ServerMeta {
    fn run_engine_jobs(&self, engine: &mut dyn InferenceEngine, job_rx: mpsc::Receiver<EngineJob>) {
        // Dedicated single GPU/CUDA owner loop on the thread that created the CUDA context.
        // Coalesces concurrent shared-prefix requests into a single lockstep GPU batch while
        // keeping single-user (`active_gen == 1`, `n == 1`) requests on the 0ms-overhead B=1 fast path.
        let mut pending: VecDeque<EngineJob> = VecDeque::new();
        let mut vision_cache =
            EncodedVisionCache::new(VISION_CACHE_MAX_BYTES, VISION_CACHE_MAX_ENTRIES);
        loop {
            let first = if let Some(j) = pending.pop_front() {
                j
            } else {
                match job_rx.recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            };
            while let Ok(j) = job_rx.try_recv() {
                pending.push_back(j);
            }
            if first.n < MAX_SHARED_PREFIX_BATCH && !first.requires_single_sequence() {
                let deadline = Instant::now() + COALESCE_WAIT;
                while self.active_gen.load(Ordering::Acquire) > 1 + pending.len() {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if rem.is_zero() {
                        break;
                    }
                    match job_rx.recv_timeout(rem) {
                        Ok(j) => {
                            pending.push_back(j);
                            while let Ok(more) = job_rx.try_recv() {
                                pending.push_back(more);
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout)
                        | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            }

            let batch = coalesce_batch_jobs(first, &mut pending, MAX_SHARED_PREFIX_BATCH);

            if batch.total_seqs == 1 {
                let pre_stats = engine.pool_stats();
                let mut job = batch.jobs.into_iter().next().unwrap();
                let cancel = &job.choice_cancels[0];
                let tok_tx = job.tok_tx.take().unwrap();
                let done_tx = job.done_tx.take().unwrap();
                let mut send_timed_out = false;

                let encoded_res = if job.images.is_empty() {
                    Ok(Vec::new())
                } else {
                    let t_vis = Instant::now();
                    match vision_cache.encode_or_get(engine, &job.images) {
                        Ok((imgs, hits, encoded_n)) => {
                            let n_toks: usize = imgs.iter().map(|i| i.token_count).sum();
                            println!(
                                "[vision] {} image(s) -> {} tokens in {:.1} ms (cached={} encoded={})",
                                imgs.len(),
                                n_toks,
                                t_vis.elapsed().as_secs_f64() * 1e3,
                                hits,
                                encoded_n,
                            );
                            Ok(imgs)
                        }
                        Err(e) => Err(e),
                    }
                };

                let res = match encoded_res {
                    Ok(encoded) => {
                        let vision_spans: Vec<VisionEmbedSpan<'_>> = job
                            .image_spans
                            .iter()
                            .map(|sp| {
                                let img = &encoded[sp.image_idx];
                                VisionEmbedSpan {
                                    token_start: sp.token_start,
                                    token_len: sp.token_len,
                                    grid_thw: img.grid_thw,
                                    embeds_bf16: &img.embeds_bf16,
                                    content_sha256: img.content_sha256,
                                }
                            })
                            .collect();
                        let gen_req = GenerateRequest {
                            prompt_tokens: &job.prompt_tokens,
                            vision_spans: &vision_spans,
                            max_tokens: job.max_tokens,
                            max_drafts: job.max_drafts,
                            conf_threshold: job.conf_threshold,
                            temperature: job.temperature,
                            top_p: job.top_p,
                            min_p: job.min_p,
                            seed: job.seed,
                            fwd_opts: job.fwd_opts,
                        };
                        generate_single(
                            engine,
                            &gen_req,
                            job.cache_ops.as_ref(),
                            job.thinking_budget.take(),
                            |token| {
                                send_tok_with_backpressure(
                                    &tok_tx,
                                    cancel,
                                    token,
                                    &mut send_timed_out,
                                )
                            },
                        )
                    }
                    Err(e) => Err(e),
                };
                drop(tok_tx);
                let post_stats = engine.pool_stats();
                if let Ok(mut h) = self.health.lock() {
                    *h = engine.health();
                }
                let payload = if send_timed_out {
                    Err("stream consumer timed out".to_owned())
                } else {
                    match res {
                        Ok((r, pf_toks)) => {
                            Ok(InferDone {
                                choices: vec![BatchSeqResult {
                                    executed_steps: r.decode_steps,
                                    generated_tokens: r.generated_tokens,
                                    finish_reason: r.finish_reason,
                                    prompt_tokens: r.prompt_tokens,
                                    prefix_cached_tokens: r.prefix_cached_tokens,
                                    prefix_from_disk: r.prefix_from_disk,
                                    shared_prefill_tokens: 0,
                                    shared_prefill_secs: 0.0,
                                    shared_prefill_cached_tokens: None,
                                    shared_prefill_pool_delta: PoolStats::default(),
                                    wave_prefill_tokens: 0,
                                    wave_prefill_secs: 0.0,
                                    scalar_prefill_tokens: pf_toks,
                                    scalar_prefill_secs: r.prefill_secs,
                                    decode_secs: r.decode_secs,
                                    spec_stats: r.spec_stats,
                                    wave_id: 1,
                                    pool_stats_start: pre_stats,
                                    pool_stats: post_stats,
                                    native_batched: false,
                                }],
                                prompt_tokens: r.prompt_tokens,
                                prefill_tokens: pf_toks,
                                prefix_cached_tokens: r.prefix_cached_tokens,
                                prefix_from_disk: r.prefix_from_disk,
                                prefill_secs: r.prefill_secs,
                                decode_secs: r.decode_secs,
                                spec_stats: r.spec_stats,
                                native_batched: false,
                                batch_size: 1,
                                pre_stats,
                                post_stats,
                            })
                        }
                        Err(e) => Err(e.to_string()),
                    }
                };
                let _ = done_tx.send(payload);
            } else {
                let mut jobs = batch.jobs;
                let shared_prefix_len = batch.shared_prefix_len;
                let total_seqs = batch.total_seqs;
                let encoded_res = if jobs[0].images.is_empty() {
                    Ok(Vec::new())
                } else {
                    let t_vis = Instant::now();
                    match vision_cache.encode_or_get(engine, &jobs[0].images) {
                        Ok((imgs, hits, encoded_n)) => {
                            let n_toks: usize = imgs.iter().map(|i| i.token_count).sum();
                            println!(
                                "[vision] {} shared image(s) -> {} tokens in {:.1} ms (cached={} encoded={} batch={total_seqs})",
                                imgs.len(),
                                n_toks,
                                t_vis.elapsed().as_secs_f64() * 1e3,
                                hits,
                                encoded_n,
                            );
                            Ok(imgs)
                        }
                        Err(e) => Err(e),
                    }
                };

                let mut seq_owner: Vec<(usize, usize)> = Vec::with_capacity(total_seqs);
                let mut sinks: Vec<BatchJobSink> = Vec::with_capacity(jobs.len());
                for (ji, job) in jobs.iter_mut().enumerate() {
                    for ci in 0..job.n {
                        seq_owner.push((ji, ci));
                    }
                    sinks.push(BatchJobSink {
                        prompt_tokens: job.prompt_tokens.len(),
                        n: job.n,
                        choice_cancels: job.choice_cancels.clone(),
                        tok_tx: job.tok_tx.take(),
                        done_tx: job.done_tx.take(),
                        choices: vec![None; job.n],
                        remaining: job.n,
                        timed_out: false,
                    });
                }
                let mut dispatcher = CoalescedBatchDispatcher {
                    sinks,
                    seq_owner,
                    total_seqs,
                };

                let batch_res = match encoded_res {
                    Ok(encoded) => {
                        let shared_vision_spans: Vec<VisionEmbedSpan<'_>> = jobs[0]
                            .image_spans
                            .iter()
                            .map(|sp| {
                                let img = &encoded[sp.image_idx];
                                VisionEmbedSpan {
                                    token_start: sp.token_start,
                                    token_len: sp.token_len,
                                    grid_thw: img.grid_thw,
                                    embeds_bf16: &img.embeds_bf16,
                                    content_sha256: img.content_sha256,
                                }
                            })
                            .collect();
                        let mut seqs: Vec<BatchSeqSpec<'_>> = Vec::with_capacity(total_seqs);
                        for job in &jobs {
                            let suffix = &job.prompt_tokens[shared_prefix_len..];
                            for ci in 0..job.n {
                                seqs.push(BatchSeqSpec {
                                    suffix_tokens: suffix,
                                    max_tokens: job.max_tokens,
                                    temperature: job.temperature,
                                    top_p: job.top_p,
                                    min_p: job.min_p,
                                    seed: derive_branch_seed(job.seed, ci),
                                });
                            }
                        }
                        let breq = SharedPrefixBatchRequest {
                            shared_prefix_tokens: &jobs[0].prompt_tokens[..shared_prefix_len],
                            shared_vision_spans: &shared_vision_spans,
                            seqs: &seqs,
                            max_drafts: jobs[0].max_drafts,
                            conf_threshold: jobs[0].conf_threshold,
                            fwd_opts: jobs[0].fwd_opts,
                        };
                        engine.generate_batch_shared_prefix(&breq, &mut |ev| {
                            dispatcher.on_event(ev)
                        })
                    }
                    Err(e) => Err(e),
                };

                if let Ok(mut h) = self.health.lock() {
                    *h = engine.health();
                }

                match batch_res {
                    Ok(res) => dispatcher.finish_ok(res),
                    Err(e) => dispatcher.finish_err(e.to_string()),
                }
            }
        }
    }
}

struct BatchJobSink {
    prompt_tokens: usize,
    n: usize,
    choice_cancels: Vec<Arc<AtomicBool>>,
    tok_tx: Option<SyncSender<OutputToken>>,
    done_tx: Option<SyncSender<Result<InferDone, String>>>,
    choices: Vec<Option<BatchSeqResult>>,
    remaining: usize,
    timed_out: bool,
}

struct CoalescedBatchDispatcher {
    sinks: Vec<BatchJobSink>,
    seq_owner: Vec<(usize, usize)>,
    total_seqs: usize,
}

impl CoalescedBatchDispatcher {
    fn on_event(&mut self, ev: BatchEvent<'_>) -> bool {
        let multi_job = self.sinks.len() > 1;
        match ev {
            BatchEvent::Token { seq_idx, token } => {
                let (ji, ci) = self.seq_owner[seq_idx];
                let sink = &mut self.sinks[ji];
                if sink.timed_out {
                    return false;
                }
                let Some(ref tok_tx) = sink.tok_tx else {
                    return false;
                };
                if multi_job {
                    let ok = send_tok_nonblocking(
                        tok_tx,
                        &sink.choice_cancels[ci],
                        OutputToken::generated(ci, token),
                        &mut sink.timed_out,
                    );
                    if sink.timed_out {
                        // Drop only the stalled client without sleeping on the GPU owner thread.
                        cancel_all(&sink.choice_cancels);
                        sink.tok_tx = None;
                        if let Some(done_tx) = sink.done_tx.take() {
                            let _ = done_tx.send(Err("stream consumer too slow".to_owned()));
                        }
                        return false;
                    }
                    ok
                } else {
                    send_tok_with_backpressure(
                        tok_tx,
                        &sink.choice_cancels[ci],
                        OutputToken::generated(ci, token),
                        &mut sink.timed_out,
                    )
                }
            }
            BatchEvent::BranchDone { seq_idx, result } => {
                let (ji, ci) = self.seq_owner[seq_idx];
                let sink = &mut self.sinks[ji];
                if ci < sink.choices.len() && sink.choices[ci].is_none() {
                    sink.choices[ci] = Some(result.clone());
                    sink.remaining = sink.remaining.saturating_sub(1);
                }
                if multi_job && sink.remaining == 0 {
                    // Complete this HTTP request immediately without waiting for longer coalesced jobs.
                    sink.tok_tx = None;
                    if let Some(done_tx) = sink.done_tx.take() {
                        let payload = if sink.timed_out {
                            Err("stream consumer too slow".to_owned())
                        } else {
                            let choices: Vec<BatchSeqResult> = sink
                                .choices
                                .iter_mut()
                                .filter_map(Option::take)
                                .collect();
                            let agg = aggregate_batch_metrics(&choices);
                            Ok(InferDone {
                                prompt_tokens: sink.prompt_tokens,
                                prefill_tokens: agg.prefill_tokens,
                                choices,
                                prefix_cached_tokens: agg.prefix_cached_tokens,
                                prefix_from_disk: agg.prefix_from_disk,
                                prefill_secs: agg.prefill_secs,
                                decode_secs: agg.decode_secs,
                                spec_stats: agg.spec_stats,
                                native_batched: agg.native_batched,
                                batch_size: self.total_seqs,
                                pre_stats: PoolStats::default(),
                                post_stats: agg.pool_delta,
                            })
                        };
                        let _ = done_tx.send(payload);
                    }
                }
                true
            }
        }
    }

    fn finish_ok(self, res: SharedPrefixBatchResult) {
        let mut seq_iter = res.seqs.into_iter();
        for mut sink in self.sinks {
            let job_choices: Vec<BatchSeqResult> = seq_iter.by_ref().take(sink.n).collect();
            sink.tok_tx = None;
            let Some(done_tx) = sink.done_tx.take() else {
                continue;
            };
            let payload = if sink.timed_out {
                Err("stream consumer timed out".to_owned())
            } else {
                let agg = aggregate_batch_metrics(&job_choices);
                Ok(InferDone {
                    prompt_tokens: sink.prompt_tokens,
                    prefill_tokens: agg.prefill_tokens,
                    choices: job_choices,
                    prefix_cached_tokens: agg.prefix_cached_tokens,
                    prefix_from_disk: agg.prefix_from_disk,
                    prefill_secs: agg.prefill_secs,
                    decode_secs: agg.decode_secs,
                    spec_stats: agg.spec_stats,
                    native_batched: agg.native_batched,
                    batch_size: self.total_seqs,
                    pre_stats: PoolStats::default(),
                    post_stats: agg.pool_delta,
                })
            };
            let _ = done_tx.send(payload);
        }
    }

    fn finish_err(self, msg: String) {
        for mut sink in self.sinks {
            sink.tok_tx = None;
            if let Some(done_tx) = sink.done_tx.take() {
                let _ = done_tx.send(Err(msg.clone()));
            }
        }
    }
}

fn send_tok_nonblocking(
    tok_tx: &SyncSender<OutputToken>,
    cancel: &AtomicBool,
    item: OutputToken,
    send_timed_out: &mut bool,
) -> bool {
    if cancel.load(Ordering::Acquire) {
        return false;
    }
    match tok_tx.try_send(item) {
        Ok(()) => true,
        Err(TrySendError::Disconnected(_)) => false,
        Err(TrySendError::Full(_)) => {
            *send_timed_out = true;
            false
        }
    }
}

fn send_tok_with_backpressure(
    tok_tx: &SyncSender<OutputToken>,
    cancel: &AtomicBool,
    item: OutputToken,
    send_timed_out: &mut bool,
) -> bool {
    if cancel.load(Ordering::Acquire) {
        return false;
    }
    match tok_tx.try_send(item) {
        Ok(()) => true,
        Err(TrySendError::Disconnected(_)) => false,
        Err(TrySendError::Full(mut pending)) => {
            let deadline = Instant::now() + GPU_TOKEN_SEND_DEADLINE;
            loop {
                if cancel.load(Ordering::Acquire) {
                    return false;
                }
                if Instant::now() >= deadline {
                    *send_timed_out = true;
                    return false;
                }
                std::thread::sleep(Duration::from_millis(1));
                match tok_tx.try_send(pending) {
                    Ok(()) => return true,
                    Err(TrySendError::Disconnected(_)) => return false,
                    Err(TrySendError::Full(v)) => pending = v,
                }
            }
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

enum HttpReadErr {
    Timeout,
    HeaderTooLarge,
    BodyTooLarge,
    BadRequest(&'static str),
    Io(io::Error),
}

fn write_http_read_err(stream: &mut TcpStream, err: HttpReadErr) -> Result<(), Box<dyn Error>> {
    match err {
        HttpReadErr::Timeout => {
            let _ = write_response(
                stream,
                408,
                "Request Timeout",
                "application/json",
                br#"{"error":{"message":"request read deadline exceeded","type":"invalid_request_error"}}"#,
            );
            Ok(())
        }
        HttpReadErr::HeaderTooLarge => {
            let _ = write_response(
                stream,
                431,
                "Request Header Fields Too Large",
                "application/json",
                br#"{"error":{"message":"request headers exceed limit","type":"invalid_request_error"}}"#,
            );
            Ok(())
        }
        HttpReadErr::BodyTooLarge => {
            let _ = write_response(
                stream,
                413,
                "Payload Too Large",
                "application/json",
                br#"{"error":{"message":"request body exceeds 64 MiB","type":"invalid_request_error"}}"#,
            );
            Ok(())
        }
        HttpReadErr::BadRequest(msg) => {
            let err = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(msg)
            );
            let _ = write_response(stream, 400, "Bad Request", "application/json", err.as_bytes());
            Ok(())
        }
        HttpReadErr::Io(e) => Err(e.into()),
    }
}

fn handle_connection(
    stream: &mut TcpStream,
    meta: &ServerMeta,
    job_tx: &SyncSender<EngineJob>,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let head_deadline = Instant::now() + HEADER_READ_DEADLINE;
    let body_deadline = Instant::now() + REQUEST_READ_DEADLINE;
    let (method, path, content_length, mut reader) = match read_http_head(stream, head_deadline) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => return write_http_read_err(stream, e),
    };
    let clean_path = path.split('?').next().unwrap_or(&path);

    if method == "OPTIONS" {
        write_response(stream, 204, "No Content", "text/plain", b"")?;
        return Ok(());
    }

    match (method.as_str(), clean_path) {
        ("GET", "/health") => {
            let h = meta.health.lock().unwrap().clone();
            let protected_json: String = h
                .address_protected_layers
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let body = format!(
                r#"{{"status":"ok","model":{},"arch":{},"pure_attention":{},"drafter":{},"vision":{},"max_ctx":{},"vram_slots":{},"ram_slots":{},"vram_am_pinned":{},"ram_am_pinned":{},"address_protected_layers":[{}]}}"#,
                json_quote(&cfg.model_name),
                json_quote(h.arch),
                h.pure_attention,
                h.drafter,
                h.vision,
                h.max_ctx,
                h.vram_slots,
                h.ram_slots,
                h.vram_am_pinned,
                h.ram_am_pinned,
                protected_json,
            );
            write_response(stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", "/stats") => {
            let max_ctx = meta.health.lock().map_or(0, |h| h.max_ctx);
            let body = crate::live_stats::json(&cfg.model_name, max_ctx);
            write_response(stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", "/v1/models") => {
            let now = unix_now();
            let body = format!(
                r#"{{"object":"list","data":[{{"id":{},"object":"model","created":{},"owned_by":"m3tis"}}]}}"#,
                json_quote(&cfg.model_name),
                now
            );
            write_response(stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            // Admit generation requests BEFORE reading potentially large bodies or tokenizing
            // so reserved control workers stay immediately available for /health, /v1/models, and 503s.
            let Some(_gen_permit) = GenPermit::try_acquire(&meta.active_gen, MAX_INFLIGHT_GEN) else {
                write_response(
                    stream,
                    503,
                    "Service Unavailable",
                    "application/json",
                    br#"{"error":{"message":"inference queue full","type":"server_error"}}"#,
                )?;
                return Ok(());
            };
            let body = match read_http_body(stream, &mut reader, content_length, body_deadline) {
                Ok(b) => b,
                Err(e) => return write_http_read_err(stream, e),
            };
            if clean_path == "/v1/chat/completions" {
                handle_chat_completions(stream, &body, meta, job_tx, tokenizer, cfg)?;
            } else {
                handle_completions(stream, &body, meta, job_tx, tokenizer, cfg)?;
            }
        }
        _ => {
            let err = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&format!("unknown route {method} {clean_path}"))
            );
            write_response(stream, 404, "Not Found", "application/json", err.as_bytes())?;
        }
    }
    Ok(())
}

fn read_line_bounded(
    stream: &TcpStream,
    reader: &mut BufReader<TcpStream>,
    deadline: Instant,
    max_bytes: usize,
) -> Result<Option<String>, HttpReadErr> {
    let mut line = Vec::new();
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(HttpReadErr::Timeout);
        };
        if rem.is_zero() {
            return Err(HttpReadErr::Timeout);
        }
        let _ = stream.set_read_timeout(Some(rem));
        let buf = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                return Err(HttpReadErr::Timeout);
            }
            Err(e) => return Err(HttpReadErr::Io(e)),
        };
        if buf.is_empty() {
            if line.is_empty() {
                return Ok(None);
            }
            return String::from_utf8(line)
                .map(Some)
                .map_err(|_| HttpReadErr::BadRequest("non-UTF-8 request headers"));
        }
        if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if line.len() + take > max_bytes {
                return Err(HttpReadErr::HeaderTooLarge);
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return String::from_utf8(line)
                .map(Some)
                .map_err(|_| HttpReadErr::BadRequest("non-UTF-8 request headers"));
        }
        let take = buf.len();
        if line.len() + take > max_bytes {
            return Err(HttpReadErr::HeaderTooLarge);
        }
        line.extend_from_slice(buf);
        reader.consume(take);
    }
}

fn read_http_head(
    stream: &mut TcpStream,
    deadline: Instant,
) -> Result<Option<(String, String, usize, BufReader<TcpStream>)>, HttpReadErr> {
    let mut reader = BufReader::new(stream.try_clone().map_err(HttpReadErr::Io)?);
    let mut budget = MAX_HEADER_BYTES;
    let Some(request_line) = read_line_bounded(stream, &mut reader, deadline, budget)? else {
        return Ok(None);
    };
    budget = budget.saturating_sub(request_line.len());
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("/").to_owned();
    if method.is_empty() {
        return Err(HttpReadErr::BadRequest("empty HTTP request line"));
    }

    let mut content_length = 0usize;
    let mut header_count = 0usize;
    loop {
        let Some(line) = read_line_bounded(stream, &mut reader, deadline, budget)? else {
            break;
        };
        budget = budget.saturating_sub(line.len());
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_LINES {
            return Err(HttpReadErr::HeaderTooLarge);
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| HttpReadErr::BadRequest("invalid Content-Length header"))?;
            }
        }
    }
    if content_length > MAX_BODY_BYTES {
        return Err(HttpReadErr::BodyTooLarge);
    }
    Ok(Some((method, path, content_length, reader)))
}

fn read_http_body(
    stream: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    content_length: usize,
    deadline: Instant,
) -> Result<Vec<u8>, HttpReadErr> {
    let mut body = vec![0u8; content_length];
    let mut read_off = 0usize;
    while read_off < content_length {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err(HttpReadErr::Timeout);
        };
        if rem.is_zero() {
            return Err(HttpReadErr::Timeout);
        }
        let _ = stream.set_read_timeout(Some(rem));
        match reader.read(&mut body[read_off..]) {
            Ok(0) => return Err(HttpReadErr::BadRequest("unexpected EOF while reading body")),
            Ok(n) => read_off += n,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                return Err(HttpReadErr::Timeout);
            }
            Err(e) => return Err(HttpReadErr::Io(e)),
        }
    }
    Ok(body)
}

#[cfg(test)]
fn read_http_request(
    stream: &mut TcpStream,
    read_deadline: Duration,
) -> Result<Option<(String, String, Vec<u8>)>, HttpReadErr> {
    let deadline = Instant::now() + read_deadline;
    let Some((method, path, content_length, mut reader)) = read_http_head(stream, deadline)? else {
        return Ok(None);
    };
    let body = read_http_body(stream, &mut reader, content_length, deadline)?;
    Ok(Some((method, path, body)))
}

fn write_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: *\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

/// Resolve thinking toggle across OpenAI (`reasoning_effort`), Z.AI/DeepSeek (`thinking.type`),
/// Qwen (`enable_thinking`), and `chat_template_kwargs.enable_thinking`, validating ALL supplied
/// fields before applying alias precedence.
fn resolve_thinking_mode(
    req: &JsonVal,
    default_thinking: bool,
) -> Result<(bool, Option<String>), String> {
    let effort = match req.get("reasoning_effort") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Str(s)) => {
            if s.trim().is_empty() {
                return Err("invalid reasoning_effort: must be a non-empty string".to_owned());
            }
            Some(s.clone())
        }
        Some(_) => return Err("invalid reasoning_effort: expected string or null".to_owned()),
    };

    let parse_opt_bool = |v: Option<&JsonVal>, field: &str| -> Result<Option<bool>, String> {
        match v {
            None | Some(JsonVal::Null) => Ok(None),
            Some(JsonVal::Bool(b)) => Ok(Some(*b)),
            Some(_) => Err(format!("invalid {field}: expected boolean or null")),
        }
    };

    let top_enable = parse_opt_bool(req.get("enable_thinking"), "enable_thinking")?;
    let kw_enable = match req.get("chat_template_kwargs") {
        None | Some(JsonVal::Null) => None,
        Some(kw @ JsonVal::Obj(_)) => parse_opt_bool(
            kw.get("enable_thinking"),
            "chat_template_kwargs.enable_thinking",
        )?,
        Some(_) => {
            return Err("invalid chat_template_kwargs: expected object or null".to_owned());
        }
    };
    let thinking_field = match req.get("thinking") {
        None | Some(JsonVal::Null) => None,
        Some(JsonVal::Bool(b)) => Some(*b),
        Some(JsonVal::Str(s)) => Some(!matches!(
            s.to_ascii_lowercase().as_str(),
            "off" | "disabled" | "none" | "false"
        )),
        Some(thinking_v @ JsonVal::Obj(_)) => match thinking_v.get("type") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Str(t)) => Some(!matches!(
                t.to_ascii_lowercase().as_str(),
                "disabled" | "off" | "none"
            )),
            Some(_) => return Err("invalid thinking.type: expected string".to_owned()),
        },
        Some(_) => return Err("invalid thinking parameter".to_owned()),
    };

    if let Some(on) = thinking_field {
        return Ok((on, effort));
    }
    if let Some(b) = top_enable {
        return Ok((b, effort));
    }
    if let Some(b) = kw_enable {
        return Ok((b, effort));
    }
    if let Some(ref eff) = effort {
        let low = eff.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "none" | "off" | "disabled") {
            return Ok((false, None));
        }
        return Ok((true, effort));
    }
    Ok((default_thinking, None))
}

fn parse_chat_messages(req: &JsonVal) -> Result<(Vec<RichChatMessage>, Vec<String>), String> {
    let arr = req
        .get("messages")
        .and_then(JsonVal::as_arr)
        .ok_or_else(|| "missing 'messages' array".to_owned())?;
    let mut msgs = Vec::with_capacity(arr.len());
    let mut image_urls = Vec::new();
    for item in arr {
        if item.as_obj().is_none() {
            continue;
        }
        let role = item.get_str("role").unwrap_or("user").to_owned();
        let (content, content_parts) =
            parse_openai_message_content(item.get("content"), &mut image_urls)?;
        let reasoning_content = item
            .get_str("reasoning_content")
            .or_else(|| item.get_str("reasoning"))
            .map(|s| s.to_owned());
        let tool_call_id = item.get_str("tool_call_id").map(|s| s.to_owned());

        let mut tool_calls = Vec::new();
        if let Some(tcs) = item.get("tool_calls").and_then(JsonVal::as_arr) {
            for tc in tcs {
                let id = tc.get_str("id").unwrap_or("").to_owned();
                let fn_obj = tc.get("function").unwrap_or(tc);
                let Some(name) = fn_obj.get_str("name") else {
                    continue;
                };
                let args_kv = parse_tool_call_args_kv(fn_obj.get("arguments"));
                let arguments_json = match fn_obj.get("arguments") {
                    None | Some(JsonVal::Null) => String::new(),
                    Some(JsonVal::Str(s)) => s.clone(),
                    Some(other) => other.to_json_compact(),
                };
                tool_calls.push(ToolCallMsg {
                    id,
                    name: name.to_owned(),
                    args_kv,
                    arguments_json,
                });
            }
        }
        msgs.push(RichChatMessage {
            role,
            content,
            content_parts,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    Ok((msgs, image_urls))
}

fn format_sse_delta(
    req_id: &str,
    created: u64,
    model: &str,
    choice_idx: usize,
    delta: &StreamDelta,
) -> String {
    match delta {
        StreamDelta::Reasoning(text) => format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{},\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
            json_quote(req_id),
            created,
            json_quote(model),
            choice_idx,
            json_quote(text),
        ),
        StreamDelta::Content(text) => format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{},\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
            json_quote(req_id),
            created,
            json_quote(model),
            choice_idx,
            json_quote(text),
        ),
        StreamDelta::ToolCall(tc) => format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{},\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}},\"finish_reason\":null}}]}}\n\n",
            json_quote(req_id),
            created,
            json_quote(model),
            choice_idx,
            tc.index,
            json_quote(&tc.id),
            json_quote(&tc.name),
            json_quote(&tc.arguments_json),
        ),
    }
}

fn format_tool_calls_json(calls: &[ParsedToolCall]) -> String {
    let mut out = String::from("[");
    for (i, tc) in calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_quote(&tc.id),
            json_quote(&tc.name),
            json_quote(&tc.arguments_json),
        ));
    }
    out.push(']');
    out
}

#[allow(clippy::too_many_arguments)]
fn submit_engine_job(
    stream: &mut TcpStream,
    job_tx: &SyncSender<EngineJob>,
    prompt_tokens: Vec<i32>,
    images: Vec<DecodedImage>,
    image_spans: Vec<PlannedImageSpan>,
    n: usize,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    seed: u64,
    cache_ops: Option<AkvCacheOps>,
    thinking_budget: Option<ThinkingBudget>,
    cfg: &ServerConfig,
) -> Result<
    Option<(
        Vec<Arc<AtomicBool>>,
        mpsc::Receiver<OutputToken>,
        mpsc::Receiver<Result<InferDone, String>>,
    )>,
    Box<dyn Error>,
> {
    let image_fps: Vec<ImageSpanFingerprint> = image_spans
        .iter()
        .map(|sp| ImageSpanFingerprint {
            token_start: sp.token_start,
            token_len: sp.token_len,
            sha256: images[sp.image_idx].content_sha256(),
        })
        .collect();
    let choice_cancels: Vec<Arc<AtomicBool>> =
        (0..n).map(|_| Arc::new(AtomicBool::new(false))).collect();
    let (tok_tx, tok_rx) = mpsc::sync_channel::<OutputToken>(TOKEN_CHANNEL_CAP * n.max(1));
    let (done_tx, done_rx) = mpsc::sync_channel::<Result<InferDone, String>>(1);
    let job = EngineJob {
        prompt_tokens,
        images,
        image_spans,
        image_fps,
        n,
        max_tokens,
        max_drafts: cfg.max_drafts,
        conf_threshold: cfg.draft_conf,
        temperature,
        top_p,
        min_p,
        seed,
        fwd_opts: cfg.fwd_opts,
        cache_ops,
        thinking_budget,
        choice_cancels: choice_cancels.clone(),
        tok_tx: Some(tok_tx),
        done_tx: Some(done_tx),
    };
    match job_tx.try_send(job) {
        Ok(()) => Ok(Some((choice_cancels, tok_rx, done_rx))),
        Err(TrySendError::Full(_)) => {
            write_response(
                stream,
                503,
                "Service Unavailable",
                "application/json",
                br#"{"error":{"message":"inference queue full","type":"server_error"}}"#,
            )?;
            Ok(None)
        }
        Err(TrySendError::Disconnected(_)) => Err("engine worker stopped".into()),
    }
}

fn write_infer_error(stream: &mut TcpStream, msg: &str) {
    if msg.contains("cache_ops") {
        let body = format!(
            r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
            json_quote(msg)
        );
        let _ = write_response(stream, 400, "Bad Request", "application/json", body.as_bytes());
    } else {
        write_server_error(stream, msg);
    }
}

fn write_server_error(stream: &mut TcpStream, msg: &str) {
    let body = format!(
        r#"{{"error":{{"message":{},"type":"server_error"}}}}"#,
        json_quote(msg)
    );
    let _ = write_response(
        stream,
        500,
        "Internal Server Error",
        "application/json",
        body.as_bytes(),
    );
}

fn cancel_all(flags: &[Arc<AtomicBool>]) {
    for f in flags {
        f.store(true, Ordering::Release);
    }
}

/// Dedicated control token IDs driving the Qwen4 and ERNIE-5.5 reasoning/tool-call parsers.
/// Ordinary BPE tokens spelling `<think>`/`<tool_call>` stay literal data.
#[derive(Debug, Clone, Copy)]
struct ControlIds {
    tags: [(Option<i32>, ControlTag, &'static str); 4],
    /// Tokens that end the assistant turn even if the engine streams them.
    turn_ends: [Option<i32>; 3],
}

impl ControlIds {
    fn for_template(template: ChatTemplateKind, tokenizer: &BpeTokenizer) -> Option<Self> {
        let (marker, turn_ends): (fn(ControlTag) -> &'static str, _) = match template {
            ChatTemplateKind::ChatMlQwen4 => (ControlTag::as_str, [None; 3]),
            ChatTemplateKind::NemotronH => (
                ControlTag::as_str,
                [
                    tokenizer.token_id("<|im_end|>").or(Some(11)),
                    tokenizer.token_id("</s>").or(Some(2)),
                    None,
                ],
            ),
            ChatTemplateKind::Ernie55 => (
                Ernie55StreamParser::marker,
                [ernie55::END, ernie55::MASK, ernie55::START].map(|m| tokenizer.token_id(m)),
            ),
            _ => return None,
        };
        let tags = [
            ControlTag::ThinkOpen,
            ControlTag::ThinkClose,
            ControlTag::ToolCallOpen,
            ControlTag::ToolCallClose,
        ]
        .map(|tag| (tokenizer.token_id(marker(tag)), tag, marker(tag)));
        Some(Self { tags, turn_ends })
    }

    fn classify(&self, tid: i32) -> Option<(ControlTag, &'static str)> {
        self.tags
            .iter()
            .find(|(id, _, _)| *id == Some(tid))
            .map(|&(_, tag, marker)| (tag, marker))
    }
}

/// Dedicated Tekken v15 control token IDs driving [`Mistral5StreamParser`].
#[derive(Debug, Clone, Copy)]
struct Mistral5ControlIds {
    tags: [(Option<i32>, Mistral5ControlTag); 5],
    turn_end: Option<i32>,
}

impl Mistral5ControlIds {
    fn from_tokenizer(tokenizer: &BpeTokenizer) -> Self {
        let tags = [
            Mistral5ControlTag::ThinkOpen,
            Mistral5ControlTag::ThinkClose,
            Mistral5ControlTag::ToolCalls,
            Mistral5ControlTag::CallId,
            Mistral5ControlTag::Args,
        ]
        .map(|tag| (tokenizer.token_id(tag.as_str()), tag));
        Self {
            tags,
            turn_end: tokenizer.token_id("</s>").or(Some(2)),
        }
    }

    fn classify(&self, tid: i32) -> Option<Mistral5ControlTag> {
        self.tags
            .iter()
            .find(|(id, _)| *id == Some(tid))
            .map(|&(_, tag)| tag)
    }
}

/// Dedicated Muse-Glimmer structural token IDs driving [`MuseGlimmerStreamParser`].
#[derive(Debug, Clone, Copy)]
struct MuseGlimmerControlIds {
    tags: [(Option<i32>, MuseGlimmerControlTag); 3],
    turn_ends: [Option<i32>; 2],
}

impl MuseGlimmerControlIds {
    fn from_tokenizer(tokenizer: &BpeTokenizer) -> Self {
        let tags = [
            MuseGlimmerControlTag::Start,
            MuseGlimmerControlTag::Message,
            MuseGlimmerControlTag::Eom,
        ]
        .map(|tag| (tokenizer.token_id(tag.as_str()), tag));
        Self {
            tags,
            turn_ends: [
                tokenizer.token_id("<|eot|>").or(Some(200_008)),
                tokenizer.token_id("<|end_of_text|>").or(Some(200_001)),
            ],
        }
    }

    fn classify(&self, tid: i32) -> Option<MuseGlimmerControlTag> {
        self.tags
            .iter()
            .find(|(id, _)| *id == Some(tid))
            .map(|&(_, tag)| tag)
    }
}

// Escape only the literal channel, then reverse it on the parser's output (including tool fields).
fn decode_literals(mut deltas: Vec<StreamDelta>) -> Vec<StreamDelta> {
    let decode = |x: &mut String| {
        *x = x
            .replace("&lt;", "<")
            .replace("&bar;", "｜")
            .replace("&amp;", "&")
    };
    for delta in &mut deltas {
        match delta {
            StreamDelta::Reasoning(s) | StreamDelta::Content(s) => decode(s),
            StreamDelta::ToolCall(call) => {
                decode(&mut call.name);
                decode(&mut call.arguments_json);
            }
        }
    }
    deltas
}

/// Per-choice token decoder + stop matcher + reasoning/tool parser shared by both SSE and JSON paths.
struct ChoiceDecoder {
    dec: StreamDecoder,
    budget_tags: Option<[i32; 2]>,
    matcher: StopMatcher,
    glm_parser: Option<Glm53StreamParser>,
    ink_parser: Option<Inkling2StreamParser>,
    ds: Option<DeepseekV41StreamParser>,
    intellect: Option<Intellect4StreamParser>,
    ernie_parser: Option<Ernie55StreamParser>,
    mistral_parser: Option<Mistral5StreamParser>,
    mistral_controls: Option<Mistral5ControlIds>,
    muse_parser: Option<MuseGlimmerStreamParser>,
    muse_controls: Option<MuseGlimmerControlIds>,
    controls: Option<ControlIds>,
    skip_special_decode: bool,
    consumed_toks: usize,
    stopped: bool,
    turn_ended: bool,
}

impl ChoiceDecoder {
    fn new(
        chat_template: ChatTemplateKind,
        tokenizer: &BpeTokenizer,
        enable_thinking: bool,
        tools: &[ToolSpec],
        stop_seqs: Vec<String>,
        call_prefix: &str,
    ) -> Self {
        let is_inkling2 = chat_template == ChatTemplateKind::Inkling2;
        let is_ernie55 = chat_template == ChatTemplateKind::Ernie55;
        let is_mistral5 = chat_template == ChatTemplateKind::Mistral5;
        let is_muse = chat_template == ChatTemplateKind::MuseGlimmer;
        let is_nemotron_h = chat_template == ChatTemplateKind::NemotronH;
        Self {
            dec: StreamDecoder::new(),
            budget_tags: None,
            matcher: StopMatcher::new(stop_seqs),
            ds: (chat_template == ChatTemplateKind::DeepseekV41).then(|| DeepseekV41StreamParser::new(enable_thinking, call_prefix)),
            intellect: (chat_template == ChatTemplateKind::Intellect4).then(|| Intellect4StreamParser::new(tools, call_prefix)),
            glm_parser: (!matches!(chat_template, ChatTemplateKind::DeepseekV41 | ChatTemplateKind::Intellect4 | ChatTemplateKind::DeepseekV4Unsupported) && !is_inkling2 && !is_ernie55 && !is_mistral5 && !is_muse).then(|| {
                if is_nemotron_h {
                    Glm53StreamParser::new_nemotron_h(enable_thinking, tools, call_prefix)
                } else {
                    Glm53StreamParser::new(enable_thinking, tools, call_prefix)
                }
            }),
            ink_parser: is_inkling2.then(|| Inkling2StreamParser::new(call_prefix)),
            ernie_parser: is_ernie55
                .then(|| Ernie55StreamParser::new(enable_thinking, tools, call_prefix)),
            mistral_parser: is_mistral5.then(|| Mistral5StreamParser::new(call_prefix)),
            mistral_controls: is_mistral5.then(|| Mistral5ControlIds::from_tokenizer(tokenizer)),
            muse_parser: is_muse.then(|| MuseGlimmerStreamParser::new(tools, call_prefix)),
            muse_controls: is_muse.then(|| MuseGlimmerControlIds::from_tokenizer(tokenizer)),
            controls: ControlIds::for_template(chat_template, tokenizer),
            skip_special_decode: !is_inkling2,
            consumed_toks: 0,
            stopped: false,
            turn_ended: false,
        }
    }

    fn feed_text(&mut self, text: &str, out: &mut Vec<StreamDelta>) {
        if text.is_empty() {
            return;
        }
        if let Some(p) = &mut self.intellect {
            // Keep ordinary BPE text out of the structural tag grammar, even across token boundaries.
            let literal = text.replace('&', "&amp;").replace('<', "&lt;");
            out.extend(decode_literals(p.push(&literal)));
        } else if let Some(p) = &mut self.ds {
            let mut literal = text.replace('&', "&amp;").replace('｜', "&bar;");
            if p.in_reasoning() {
                literal = literal.replace('<', "&lt;");
            }
            out.extend(decode_literals(p.push(&literal)));
        } else if let Some(ref mut p) = self.ink_parser {
            out.extend(p.push(text));
        } else if let Some(ref mut p) = self.mistral_parser {
            out.extend(p.push_literal(text));
        } else if let Some(ref mut p) = self.muse_parser {
            out.extend(p.push_literal(text));
        } else {
            out.extend(self.glm_parser.as_mut().unwrap().push(text));
        }
    }

    fn feed_stop_items(&mut self, items: Vec<StopItem>, out: &mut Vec<StreamDelta>) {
        if let Some(ref mut parser) = self.ernie_parser {
            for item in items {
                match item {
                    StopItem::Literal(s) => out.extend(parser.push_literal(&s)),
                    StopItem::Control(tag, _) => out.extend(parser.push_control_tag(tag)),
                    StopItem::ControlPrefix(..) => {}
                }
            }
            return;
        }
        let parser = self.glm_parser.as_mut().unwrap();
        for item in items {
            match item {
                StopItem::Literal(s) => out.extend(parser.push_literal(&s)),
                StopItem::Control(tag, _) => out.extend(parser.push_control_tag(tag)),
                StopItem::ControlPrefix(tag, prefix) => {
                    if parser.renders_control_as_data(tag) {
                        out.extend(parser.push_literal(&prefix));
                    }
                }
            }
        }
    }

    fn push_output(&mut self, tokenizer: &BpeTokenizer, token: OutputToken) -> (Vec<StreamDelta>, bool) {
        // Control parsers flush their decoder; drop any unfinished UTF-8 from the cut reasoning
        // rather than emitting U+FFFD or bleeding trailing bytes into the answer.
        if token.forced {
            self.dec = StreamDecoder::new();
        }
        self.push_token(tokenizer, token.id)
    }

    fn push_token(&mut self, tokenizer: &BpeTokenizer, tok_id: i32) -> (Vec<StreamDelta>, bool) {
        if self.ds.is_some() || self.intellect.is_some() {
            let control = if tok_id == 1 {
                Some(deepseek_v41::EOS)
            } else if self.intellect.is_some() {
                tok_id
                    .checked_sub(128000)
                    .and_then(|i| intellect4::TAGS.get(i as usize))
                    .copied()
            } else {
                [
                    deepseek_v41::DSML,
                    deepseek_v41::THINK_START,
                    deepseek_v41::THINK_END,
                ]
                .into_iter()
                .find(|s| tokenizer.token_id(s) == Some(tok_id))
            };
            if let Some(tag) = control {
                let mut out = Vec::new();
                let (ready, hit) = self.matcher.push(&self.dec.flush());
                self.feed_text(&ready, &mut out);
                if hit {
                    self.stopped = true;
                    return (out, true);
                }
                let tail = self.matcher.finish();
                self.feed_text(&tail, &mut out);
                let stopped = if let Some(p) = &mut self.intellect {
                    out.extend(decode_literals(p.push(tag)));
                    p.is_stopped()
                } else {
                    let p = self.ds.as_mut().unwrap();
                    out.extend(decode_literals(p.push(tag)));
                    p.is_stopped()
                };
                self.stopped = stopped || tok_id == 1 || tag == intellect4::RETURN;
                self.turn_ended = self.stopped;
                self.consumed_toks += usize::from(!self.stopped);
                return (out, self.stopped);
            }
        }
        if let Some(mc) = self.muse_controls {
            if mc.turn_ends.contains(&Some(tok_id)) {
                self.turn_ended = true;
                self.stopped = true;
                return (Vec::new(), true);
            }
            self.consumed_toks += 1;
            let mut deltas = Vec::new();
            if let Some(tag) = mc.classify(tok_id) {
                let tail = self.dec.flush();
                let in_hdr = self.muse_parser.as_ref().unwrap().is_in_hidden_header();
                if in_hdr {
                    if !tail.is_empty() {
                        deltas.extend(self.muse_parser.as_mut().unwrap().push_literal(&tail));
                    }
                } else {
                    if !tail.is_empty() && !self.matcher.matched() {
                        let (ready, hit_stop) = self.matcher.push(&tail);
                        self.feed_text(&ready, &mut deltas);
                        if hit_stop {
                            self.stopped = true;
                            return (deltas, true);
                        }
                    }
                    let pending = self.matcher.finish();
                    self.feed_text(&pending, &mut deltas);
                }
                deltas.extend(self.muse_parser.as_mut().unwrap().push_control_tag(tag));
                return (deltas, false);
            }
            let piece = self.dec.push(tokenizer, tok_id, true);
            if piece.is_empty() {
                return (deltas, false);
            }
            if self.muse_parser.as_ref().unwrap().is_in_hidden_header() {
                deltas.extend(self.muse_parser.as_mut().unwrap().push_literal(&piece));
                return (deltas, false);
            }
            let (ready, hit_stop) = self.matcher.push(&piece);
            self.feed_text(&ready, &mut deltas);
            if hit_stop {
                self.stopped = true;
            }
            return (deltas, hit_stop);
        }
        if let Some(mc) = self.mistral_controls {
            if mc.turn_end == Some(tok_id) {
                self.turn_ended = true;
                self.stopped = true;
                return (Vec::new(), true);
            }
            self.consumed_toks += 1;
            let mut deltas = Vec::new();
            if let Some(tag) = mc.classify(tok_id) {
                let tail = self.dec.flush();
                if !tail.is_empty() && !self.matcher.matched() {
                    let (ready, hit_stop) = self.matcher.push(&tail);
                    self.feed_text(&ready, &mut deltas);
                    if hit_stop {
                        self.stopped = true;
                        return (deltas, true);
                    }
                }
                let pending = self.matcher.finish();
                self.feed_text(&pending, &mut deltas);
                deltas.extend(self.mistral_parser.as_mut().unwrap().push_control_tag(tag));
                return (deltas, false);
            }
            let piece = self.dec.push(tokenizer, tok_id, true);
            if piece.is_empty() {
                return (deltas, false);
            }
            let (ready, hit_stop) = self.matcher.push(&piece);
            self.feed_text(&ready, &mut deltas);
            if hit_stop {
                self.stopped = true;
            }
            return (deltas, hit_stop);
        }
        if self.controls.is_some_and(|c| c.turn_ends.contains(&Some(tok_id))) {
            self.turn_ended = true;
            self.stopped = true;
            return (Vec::new(), true);
        }
        self.consumed_toks += 1;
        let mut deltas = Vec::new();
        if let Some(ctrl) = self.controls {
            if let Some((tag, marker)) = ctrl.classify(tok_id) {
                let tail = self.dec.flush();
                if !tail.is_empty() && !self.matcher.matched() {
                    let (items, hit_stop) = self.matcher.push_item(StopItem::Literal(tail));
                    self.feed_stop_items(items, &mut deltas);
                    if hit_stop {
                        self.stopped = true;
                        return (deltas, true);
                    }
                }
                let (items, hit_stop) = self.matcher.push_item(StopItem::Control(tag, marker));
                self.feed_stop_items(items, &mut deltas);
                if hit_stop {
                    self.stopped = true;
                }
                return (deltas, hit_stop);
            }
            let piece = self.dec.push(tokenizer, tok_id, true);
            if piece.is_empty() {
                return (deltas, false);
            }
            let (items, hit_stop) = self.matcher.push_item(StopItem::Literal(piece));
            self.feed_stop_items(items, &mut deltas);
            if hit_stop {
                self.stopped = true;
            }
            return (deltas, hit_stop);
        }

        // Text-based parsers need the budget's tags even when marked special in the tokenizer.
        let skip_special = self.skip_special_decode
            && !self.budget_tags.is_some_and(|tags| tags.contains(&tok_id));
        let piece = self.dec.push(tokenizer, tok_id, skip_special);
        if piece.is_empty() {
            return (deltas, false);
        }
        let (ready, hit_stop) = self.matcher.push(&piece);
        self.feed_text(&ready, &mut deltas);
        if hit_stop {
            self.stopped = true;
        }
        (deltas, hit_stop)
    }

    fn finish(&mut self) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        if self.controls.is_some() {
            let tail_piece = self.dec.flush();
            if !tail_piece.is_empty() && !self.matcher.matched() {
                let (items, _) = self.matcher.push_item(StopItem::Literal(tail_piece));
                self.feed_stop_items(items, &mut deltas);
            }
            let tail_items = self.matcher.finish_items();
            self.feed_stop_items(tail_items, &mut deltas);
            if let Some(ref mut p) = self.ernie_parser {
                p.finish();
            } else {
                deltas.extend(self.glm_parser.as_mut().unwrap().finish_literal());
            }
            return deltas;
        }
        let tail_piece = self.dec.flush();
        let muse_in_hdr = self
            .muse_parser
            .as_ref()
            .is_some_and(MuseGlimmerStreamParser::is_in_hidden_header);
        if muse_in_hdr {
            if !tail_piece.is_empty() {
                deltas.extend(self.muse_parser.as_mut().unwrap().push_literal(&tail_piece));
            }
        } else {
            if !tail_piece.is_empty() && !self.matcher.matched() {
                let (ready, _) = self.matcher.push(&tail_piece);
                self.feed_text(&ready, &mut deltas);
            }
            let tail = self.matcher.finish();
            self.feed_text(&tail, &mut deltas);
        }
        if let Some(p) = &mut self.ds {
            deltas.extend(decode_literals(p.finish()));
        } else if let Some(p) = &mut self.intellect {
            deltas.extend(decode_literals(p.finish()));
        } else if let Some(ref mut p) = self.ink_parser {
            deltas.extend(p.finish());
        } else if let Some(ref mut p) = self.mistral_parser {
            deltas.extend(p.finish());
        } else if let Some(ref mut p) = self.muse_parser {
            deltas.extend(p.finish());
        } else {
            deltas.extend(self.glm_parser.as_mut().unwrap().finish());
        }
        deltas
    }

    fn tool_call_count(&self) -> usize {
        if let Some(p) = &self.ds {
            p.tool_call_count()
        } else if let Some(p) = &self.intellect {
            p.tool_call_count()
        } else if let Some(ref p) = self.ink_parser {
            p.tool_call_count()
        } else if let Some(ref p) = self.ernie_parser {
            p.tool_call_count()
        } else if let Some(ref p) = self.mistral_parser {
            p.tool_call_count()
        } else if let Some(ref p) = self.muse_parser {
            p.tool_call_count()
        } else {
            self.glm_parser.as_ref().unwrap().tool_call_count()
        }
    }

    fn has_truncated_tool_call(&self) -> bool {
        if let Some(p) = &self.ds {
            return p.has_truncated_tool_call();
        }
        if let Some(p) = &self.intellect {
            return p.has_truncated_tool_call();
        }
        if let Some(ref p) = self.ernie_parser {
            return p.has_truncated_tool_call();
        }
        if let Some(ref p) = self.mistral_parser {
            return p.has_truncated_tool_call();
        }
        if let Some(ref p) = self.muse_parser {
            return p.has_truncated_tool_call();
        }
        self.glm_parser
            .as_ref()
            .is_some_and(Glm53StreamParser::has_truncated_tool_call)
    }

    fn finish_reason<'a>(&self, eng_fr: &'a str) -> &'a str {
        let stopped = self.matcher.matched() || self.turn_ended;
        if self.has_truncated_tool_call() {
            if stopped {
                "stop"
            } else {
                eng_fr
            }
        } else if self.tool_call_count() > 0 {
            "tool_calls"
        } else if stopped {
            "stop"
        } else {
            eng_fr
        }
    }
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    meta: &ServerMeta,
    job_tx: &SyncSender<EngineJob>,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let req = match parse_json(body) {
        Ok(v @ JsonVal::Obj(_)) => v,
        Ok(_) => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"JSON body must be an object","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&format!("invalid JSON: {e}"))
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };

    let req_model = req.get_str("model").unwrap_or(&cfg.model_name).to_owned();
    let n_choices = match parse_n_param(&req) {
        Ok(n) => n,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };
    let max_cap = meta.max_ctx.min(32768) as i64;
    let max_tokens = req
        .get_i64("max_completion_tokens")
        .or_else(|| req.get_i64("max_tokens"))
        .unwrap_or(2048)
        .clamp(1, max_cap) as usize;
    let temperature = req.get_f64("temperature").unwrap_or(0.0) as f32;
    let default_top_p = if meta.chat_template == ChatTemplateKind::Mistral5 {
        1.0
    } else {
        0.95
    };
    let top_p = req.get_f64("top_p").unwrap_or(default_top_p) as f32;
    let default_min_p = if meta.chat_template == ChatTemplateKind::Mistral5 && temperature > 0.0 {
        0.005
    } else {
        0.0
    };
    let min_p = req
        .get_f64("min_p")
        .unwrap_or(default_min_p)
        .clamp(0.0, 1.0) as f32;
    let do_stream = req.get_bool("stream").unwrap_or(false);
    let thinking = resolve_thinking_mode(&req, cfg.default_thinking).and_then(|(enabled, effort)| {
        let budget = req
            .get("thinking_budget")
            .map(|v| parse_exact_usize(v, "thinking_budget"))
            .transpose()?
            .or(cfg.default_thinking_budget)
            .filter(|&n| enabled && n > 0);
        Ok((enabled, effort, budget))
    });
    let (enable_thinking, reasoning_effort, budget) = match thinking {
        Ok(v) => v,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };
    let seed = req.get_i64("seed").map(|v| v as u64).unwrap_or_else(unix_now);
    let stop_seqs = extract_stops(&req);
    let tools = if meta.chat_template == ChatTemplateKind::Ernie55 {
        parse_ernie55_tools(body).unwrap_or_else(|| parse_openai_tools_ernie55(req.get("tools")))
    } else {
        parse_openai_tools(req.get("tools"))
    };

    let (messages, image_urls) = match parse_chat_messages(&req) {
        Ok(m) => m,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };

    // Decode & plan images on the HTTP worker thread (never stalling the GPU worker or /health).
    let (decoded_images, image_layouts, image_token_id) = if !image_urls.is_empty() {
        let Some(ref vspec) = meta.vision_spec else {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"this model does not have a vision encoder","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        };
        let (imgs, lays) = match decode_and_plan_request_images(
            &image_urls,
            vspec,
            meta.max_ctx,
            MAX_REQUEST_DECODED_IMAGE_BYTES,
        ) {
            Ok(v) => v,
            Err(e) => {
                let msg = format!(
                    r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                    json_quote(&e)
                );
                write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
                return Ok(());
            }
        };
        (imgs, lays, vspec.image_token_id())
    } else {
        (Vec::new(), Vec::new(), 0i32)
    };

    let raw_cache_ops = match parse_cache_ops_param(&req, true) {
        Ok(c) => c,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };
    let parallel_tool_calls = req.get_bool("parallel_tool_calls").unwrap_or(true);
    let (segments, payload_spans) = match render_chat_segments_with_spans(
        meta.chat_template,
        &messages,
        &tools,
        enable_thinking,
        reasoning_effort.as_deref(),
        parallel_tool_calls,
        !decoded_images.is_empty(),
    ) {
        Ok(s) => s,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };

    let need_offsets = raw_cache_ops
        .as_ref()
        .is_some_and(|o| !o.drop_message_indices.is_empty());
    let (prompt_tokens, image_spans, seg_offsets) = if need_offsets {
        tokenize_prompt_segments_with_offsets_for_vision(
            tokenizer,
            &segments,
            &image_layouts,
            image_token_id,
            meta.vision_spec.as_ref(),
        )
    } else {
        let (toks, spans) = tokenize_prompt_segments_for_vision(
            tokenizer,
            &segments,
            &image_layouts,
            image_token_id,
            meta.vision_spec.as_ref(),
        );
        (toks, spans, Vec::new())
    };

    let (cache_ops, effective_prompt_len) = if let Some(raw_ops) = raw_cache_ops {
        let h = meta.health.lock().unwrap().clone();
        let bad_req = |stream: &mut TcpStream, msg: &str| -> Result<(), Box<dyn Error>> {
            let body = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(msg)
            );
            write_response(stream, 400, "Bad Request", "application/json", body.as_bytes())?;
            Ok(())
        };
        if !h.pure_attention && !raw_ops.allow_hybrid_approx {
            bad_req(
                stream,
                &format!(
                    "cache_ops requires a pure-attention engine (arch='{}' has pure_attention=false); \
                     set cache_ops.allow_hybrid_approx=true to opt into approximate token excision",
                    h.arch
                ),
            )?;
            return Ok(());
        }
        if !decoded_images.is_empty() || !image_spans.is_empty() {
            bad_req(stream, "cache_ops is not supported on requests containing images")?;
            return Ok(());
        }
        if n_choices > 1 {
            bad_req(stream, "cache_ops currently requires n == 1")?;
            return Ok(());
        }
        if !raw_ops.drop_message_indices.is_empty() {
            let raw_msg_count = req
                .get("messages")
                .and_then(JsonVal::as_arr)
                .map_or(0, <[JsonVal]>::len);
            if raw_msg_count != messages.len() {
                bad_req(
                    stream,
                    "cache_ops.drop_message_indices cannot be used with non-object entries in messages",
                )?;
                return Ok(());
            }
        }
        let msg_ranges = match resolve_payload_spans_to_token_ranges(
            messages.len(),
            &payload_spans,
            &seg_offsets,
            &raw_ops.drop_message_indices,
        ) {
            Ok(r) => r,
            Err(e) => {
                bad_req(stream, &e)?;
                return Ok(());
            }
        };
        let mut combined = raw_ops.drop_ranges;
        combined.extend(msg_ranges);
        let normalized = match AkvCacheOps::normalize(
            &combined,
            raw_ops.repos,
            raw_ops.allow_hybrid_approx,
        ) {
            Ok(o) => o,
            Err(e) => {
                bad_req(stream, &e)?;
                return Ok(());
            }
        };
        if normalized.is_empty() {
            (None, prompt_tokens.len())
        } else {
            let eff = match normalized.validate_for_prompt(prompt_tokens.len()) {
                Ok(n) => n,
                Err(e) => {
                    bad_req(stream, &e)?;
                    return Ok(());
                }
            };
            (Some(normalized), eff)
        }
    } else {
        (None, prompt_tokens.len())
    };

    let prompt_len = effective_prompt_len;
    if prompt_len == 0 || prompt_len >= meta.max_ctx {
        let msg = format!(
            r#"{{"error":{{"message":"prompt {} tokens out of range 1..{}","type":"invalid_request_error"}}}}"#,
            prompt_len,
            meta.max_ctx
        );
        write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
        return Ok(());
    }

    let thinking_budget = budget.and_then(|limit| {
        let effective = cache_ops.as_ref().map(|ops| ops.apply_to_tokens(&prompt_tokens));
        let prompt = effective.as_deref().unwrap_or(&prompt_tokens);
        ThinkingBudget::new(limit, meta.chat_template, tokenizer, prompt)
    });
    if thinking_budget.is_some() && n_choices > 1 {
        write_response(
            stream,
            400,
            "Bad Request",
            "application/json",
            br#"{"error":{"message":"thinking_budget requires n == 1","type":"invalid_request_error"}}"#,
        )?;
        return Ok(());
    }
    let prompt_thinking = thinking_budget.as_ref().map(|b| b.in_think);
    let budget_tags = thinking_budget.as_ref().and_then(|b| b.open.map(|open| [open, b.close]));
    let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-m3tis-{req_seq}");
    let call_prefix = format!("call_m3tis_{req_seq}");
    let created = unix_now();

    let Some((choice_cancels, tok_rx, done_rx)) = submit_engine_job(
        stream,
        job_tx,
        prompt_tokens,
        decoded_images,
        image_spans,
        n_choices,
        max_tokens,
        temperature,
        top_p,
        min_p,
        seed,
        cache_ops,
        thinking_budget,
        cfg,
    )?
    else {
        return Ok(());
    };

    let make_decoder = |c| {
        let cp = if n_choices == 1 {
            call_prefix.clone()
        } else {
            format!("{call_prefix}_{c}")
        };
        let mut decoder = ChoiceDecoder::new(
            meta.chat_template,
            tokenizer,
            prompt_thinking.unwrap_or(enable_thinking),
            &tools,
            stop_seqs.clone(),
            &cp,
        );
        decoder.budget_tags = budget_tags;
        if prompt_thinking == Some(true) {
            if let Some(parser) = &mut decoder.mistral_parser {
                parser.push_control_tag(Mistral5ControlTag::ThinkOpen);
            }
            if let Some(parser) = &mut decoder.ink_parser {
                parser.push("<|content_thinking|>");
            }
        }
        decoder
    };
    if do_stream {
        let _live = crate::live_stats::begin(prompt_len);
        if write_sse_headers(stream).is_err() {
            cancel_all(&choice_cancels);
            drop(tok_rx);
            return Ok(());
        }
        for c in 0..n_choices {
            let init_chunk = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{},\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                json_quote(&req_id),
                created,
                json_quote(&req_model),
                c,
            );
            if stream.write_all(init_chunk.as_bytes()).is_err() || stream.flush().is_err() {
                cancel_all(&choice_cancels);
                drop(tok_rx);
                return Ok(());
            }
        }

        let mut states: Vec<ChoiceDecoder> = (0..n_choices).map(make_decoder).collect();
        let mut write_failed = false;

        let mut active_choices = n_choices;
        for token in &tok_rx {
            let c = token.choice;
            if c >= n_choices || states[c].stopped {
                continue;
            }
            crate::live_stats::token();
            let (deltas, hit_stop) = states[c].push_output(tokenizer, token);
            for delta in deltas {
                let chunk = format_sse_delta(&req_id, created, &req_model, c, &delta);
                if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    break;
                }
            }
            if write_failed {
                cancel_all(&choice_cancels);
                break;
            }
            if hit_stop {
                choice_cancels[c].store(true, Ordering::Release);
                active_choices = active_choices.saturating_sub(1);
                if active_choices == 0 {
                    break;
                }
            }
        }
        drop(tok_rx);

        let done = match done_rx.recv() {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                if !write_failed {
                    let err_type = if e.contains("cache_ops") {
                        "invalid_request_error"
                    } else {
                        "server_error"
                    };
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":{},\"type\":\"{err_type}\"}}}}\n\n",
                        json_quote(&e)
                    );
                    let _ = stream.write_all(err_chunk.as_bytes());
                    let _ = stream.flush();
                }
                return Err(e.into());
            }
            Err(_) => return Err("engine worker disconnected".into()),
        };

        if !write_failed {
            let mut fin_choices_json = String::from("[");
            let mut total_comp_toks = 0usize;
            for (c, st) in states.iter_mut().enumerate() {
                for delta in st.finish() {
                    let chunk = format_sse_delta(&req_id, created, &req_model, c, &delta);
                    let _ = stream.write_all(chunk.as_bytes());
                }
                let eng_fr = done
                    .choices
                    .get(c)
                    .map(|ch| ch.finish_reason)
                    .unwrap_or("stop");
                let finish_reason = st.finish_reason(eng_fr);
                total_comp_toks += st.consumed_toks;
                if c > 0 {
                    fin_choices_json.push(',');
                }
                fin_choices_json.push_str(&format!(
                    "{{\"index\":{c},\"delta\":{{}},\"finish_reason\":{}}}",
                    json_quote(finish_reason)
                ));
            }
            fin_choices_json.push(']');
            let done_chunk = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":{},\"usage\":{{\"prompt_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                json_quote(&req_id),
                created,
                json_quote(&req_model),
                fin_choices_json,
                done.prompt_tokens,
                done.prefix_cached_tokens,
                total_comp_toks,
                done.prompt_tokens + total_comp_toks
            );
            let _ = stream.write_all(done_chunk.as_bytes());
            let _ = stream.flush();
        }
        log_request_stats(&req_id, true, &done);
    } else {
        struct JsonChoiceAccum {
            decoder: ChoiceDecoder,
            reasoning: String,
            content: String,
            tool_calls: Vec<ParsedToolCall>,
        }
        let mut accs: Vec<JsonChoiceAccum> = (0..n_choices)
            .map(|c| JsonChoiceAccum {
                decoder: make_decoder(c),
                reasoning: String::new(),
                content: String::new(),
                tool_calls: Vec::new(),
            })
            .collect();
        let mut active_choices = n_choices;
        for token in &tok_rx {
            let c = token.choice;
            if c >= n_choices || accs[c].decoder.stopped {
                continue;
            }
            let (deltas, hit_stop) = accs[c].decoder.push_output(tokenizer, token);
            for delta in deltas {
                match delta {
                    StreamDelta::Reasoning(s) => accs[c].reasoning.push_str(&s),
                    StreamDelta::Content(s) => accs[c].content.push_str(&s),
                    StreamDelta::ToolCall(tc) => accs[c].tool_calls.push(tc),
                }
            }
            if hit_stop {
                choice_cancels[c].store(true, Ordering::Release);
                active_choices = active_choices.saturating_sub(1);
                if active_choices == 0 {
                    break;
                }
            }
        }
        drop(tok_rx);

        let done = match done_rx.recv() {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                write_infer_error(stream, &e);
                return Ok(());
            }
            Err(_) => {
                write_server_error(stream, "engine worker disconnected");
                return Ok(());
            }
        };

        let mut choices_json = String::from("[");
        let mut total_comp_toks = 0usize;
        for (c, acc) in accs.iter_mut().enumerate() {
            for delta in acc.decoder.finish() {
                match delta {
                    StreamDelta::Reasoning(s) => acc.reasoning.push_str(&s),
                    StreamDelta::Content(s) => acc.content.push_str(&s),
                    StreamDelta::ToolCall(tc) => acc.tool_calls.push(tc),
                }
            }

            let reasoning_trimmed = acc.reasoning.trim();
            let reasoning_field = if !reasoning_trimmed.is_empty() {
                format!(",\"reasoning_content\":{}", json_quote(reasoning_trimmed))
            } else {
                String::new()
            };
            let content_json = if acc.content.is_empty() && !acc.tool_calls.is_empty() {
                "null".to_owned()
            } else {
                json_quote(&acc.content)
            };
            let tool_calls_field = if !acc.tool_calls.is_empty() {
                format!(",\"tool_calls\":{}", format_tool_calls_json(&acc.tool_calls))
            } else {
                String::new()
            };
            let eng_fr = done
                .choices
                .get(c)
                .map(|ch| ch.finish_reason)
                .unwrap_or("stop");
            let finish_reason = acc.decoder.finish_reason(eng_fr);
            total_comp_toks += acc.decoder.consumed_toks;
            if c > 0 {
                choices_json.push(',');
            }
            choices_json.push_str(&format!(
                "{{\"index\":{c},\"message\":{{\"role\":\"assistant\",\"content\":{}{}{}}},\"finish_reason\":{}}}",
                content_json,
                reasoning_field,
                tool_calls_field,
                json_quote(finish_reason),
            ));
        }
        choices_json.push(']');

        let dec_toks = decoded_gen_tokens(&done.choices);
        let pf_tps = if done.prefill_secs > 0.0 {
            done.prefill_tokens as f64 / done.prefill_secs
        } else {
            0.0
        };
        let dec_tps = if done.decode_secs > 0.0 {
            dec_toks as f64 / done.decode_secs
        } else {
            0.0
        };
        let vhit_pct = done.vram_hit_pct();
        let tok_rd = if done.spec_stats.rounds > 0 {
            (done.spec_stats.rounds + done.spec_stats.total_accepted) as f64
                / done.spec_stats.rounds as f64
        } else {
            1.0
        };

        let resp = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":{},\"usage\":{{\"prompt_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens\":{},\"total_tokens\":{}}},\"m3tis_stats\":{{\"prefill_secs\":{:.3},\"prefill_tps\":{:.2},\"decode_tps\":{:.2},\"vram_hit_pct\":{:.1},\"htod_mb\":{},\"tok_per_round\":{:.2},\"prefix_cached_tokens\":{},\"prefix_from_disk\":{},\"batch_size\":{},\"native_batched\":{}}}}}",
            json_quote(&req_id),
            created,
            json_quote(&req_model),
            choices_json,
            done.prompt_tokens,
            done.prefix_cached_tokens,
            total_comp_toks,
            done.prompt_tokens + total_comp_toks,
            done.prefill_secs,
            pf_tps,
            dec_tps,
            vhit_pct,
            done.htod_mb(),
            tok_rd,
            done.prefix_cached_tokens,
            done.prefix_from_disk,
            done.batch_size,
            done.native_batched,
        );
        write_response(stream, 200, "OK", "application/json", resp.as_bytes())?;
        log_request_stats(&req_id, false, &done);
    }
    Ok(())
}

fn handle_completions(
    stream: &mut TcpStream,
    body: &[u8],
    meta: &ServerMeta,
    job_tx: &SyncSender<EngineJob>,
    tokenizer: &BpeTokenizer,
    cfg: &ServerConfig,
) -> Result<(), Box<dyn Error>> {
    let req = match parse_json(body) {
        Ok(v @ JsonVal::Obj(_)) => v,
        _ => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"invalid JSON object","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
    };
    let prompt = match req.get_str("prompt") {
        Some(p) => p,
        None => {
            write_response(
                stream,
                400,
                "Bad Request",
                "application/json",
                br#"{"error":{"message":"missing 'prompt' string","type":"invalid_request_error"}}"#,
            )?;
            return Ok(());
        }
    };
    let n_choices = match parse_n_param(&req) {
        Ok(n) => n,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };
    let req_model = req.get_str("model").unwrap_or(&cfg.model_name).to_owned();
    let max_tokens = req
        .get_i64("max_tokens")
        .unwrap_or(128)
        .clamp(1, meta.max_ctx.min(32768) as i64) as usize;
    let temperature = req.get_f64("temperature").unwrap_or(0.0) as f32;
    let top_p = req.get_f64("top_p").unwrap_or(0.95) as f32;
    let min_p = req.get_f64("min_p").unwrap_or(0.0).clamp(0.0, 1.0) as f32;
    let seed = req.get_i64("seed").map(|v| v as u64).unwrap_or_else(unix_now);
    let stop_seqs = extract_stops(&req);
    let do_stream = req.get_bool("stream").unwrap_or(false);
    let raw_cache_ops = match parse_cache_ops_param(&req, false) {
        Ok(c) => c,
        Err(e) => {
            let msg = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(&e)
            );
            write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
            return Ok(());
        }
    };
    let prompt_tokens = tokenizer.encode(prompt);
    let (cache_ops, prompt_len) = if let Some(raw_ops) = raw_cache_ops {
        let h = meta.health.lock().unwrap().clone();
        let bad_req = |stream: &mut TcpStream, msg: &str| -> Result<(), Box<dyn Error>> {
            let body = format!(
                r#"{{"error":{{"message":{},"type":"invalid_request_error"}}}}"#,
                json_quote(msg)
            );
            write_response(stream, 400, "Bad Request", "application/json", body.as_bytes())?;
            Ok(())
        };
        if !h.pure_attention && !raw_ops.allow_hybrid_approx {
            bad_req(
                stream,
                &format!(
                    "cache_ops requires a pure-attention engine (arch='{}' has pure_attention=false); \
                     set cache_ops.allow_hybrid_approx=true to opt into approximate token excision",
                    h.arch
                ),
            )?;
            return Ok(());
        }
        if n_choices > 1 {
            bad_req(stream, "cache_ops currently requires n == 1")?;
            return Ok(());
        }
        let normalized = match AkvCacheOps::normalize(
            &raw_ops.drop_ranges,
            raw_ops.repos,
            raw_ops.allow_hybrid_approx,
        ) {
            Ok(o) => o,
            Err(e) => {
                bad_req(stream, &e)?;
                return Ok(());
            }
        };
        let eff = match normalized.validate_for_prompt(prompt_tokens.len()) {
            Ok(n) => n,
            Err(e) => {
                bad_req(stream, &e)?;
                return Ok(());
            }
        };
        (Some(normalized), eff)
    } else {
        (None, prompt_tokens.len())
    };
    if prompt_len == 0 || prompt_len >= meta.max_ctx {
        let msg = format!(
            r#"{{"error":{{"message":"prompt {} tokens out of range 1..{}","type":"invalid_request_error"}}}}"#,
            prompt_len,
            meta.max_ctx
        );
        write_response(stream, 400, "Bad Request", "application/json", msg.as_bytes())?;
        return Ok(());
    }
    let req_id = format!("cmpl-m3tis-{}", REQ_COUNTER.fetch_add(1, Ordering::Relaxed));

    let Some((choice_cancels, tok_rx, done_rx)) = submit_engine_job(
        stream,
        job_tx,
        prompt_tokens,
        Vec::new(),
        Vec::new(),
        n_choices,
        max_tokens,
        temperature,
        top_p,
        min_p,
        seed,
        cache_ops,
        None,
        cfg,
    )?
    else {
        return Ok(());
    };

    struct CmplChoiceAccum {
        dec: StreamDecoder,
        matcher: StopMatcher,
        text: String,
        consumed_toks: usize,
        stopped: bool,
    }
    let mut accs: Vec<CmplChoiceAccum> = (0..n_choices)
        .map(|_| CmplChoiceAccum {
            dec: StreamDecoder::new(),
            matcher: StopMatcher::new(stop_seqs.clone()),
            text: String::new(),
            consumed_toks: 0,
            stopped: false,
        })
        .collect();
    let created = unix_now();
    // One SSE chunk in the OpenAI `text_completion` stream shape.
    let cmpl_chunk = |c: usize, text: &str| -> String {
        format!(
            "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{c},\"text\":{},\"finish_reason\":null}}]}}\n\n",
            json_quote(&req_id),
            created,
            json_quote(&req_model),
            json_quote(text),
        )
    };

    if do_stream {
        let _live = crate::live_stats::begin(prompt_len);
        if write_sse_headers(stream).is_err() {
            cancel_all(&choice_cancels);
            drop(tok_rx);
            return Ok(());
        }
        let mut write_failed = false;
        let mut active_choices = n_choices;
        for OutputToken { choice: c, id: tok_id, .. } in &tok_rx {
            if c >= n_choices || accs[c].stopped {
                continue;
            }
            accs[c].consumed_toks += 1;
            crate::live_stats::token();
            let piece = accs[c].dec.push(tokenizer, tok_id, true);
            if piece.is_empty() {
                continue;
            }
            let (ready, hit_stop) = accs[c].matcher.push(&piece);
            if !ready.is_empty() {
                let chunk = cmpl_chunk(c, &ready);
                if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    write_failed = true;
                    cancel_all(&choice_cancels);
                    break;
                }
            }
            if hit_stop {
                accs[c].stopped = true;
                choice_cancels[c].store(true, Ordering::Release);
                active_choices = active_choices.saturating_sub(1);
                if active_choices == 0 {
                    break;
                }
            }
        }
        drop(tok_rx);

        let done = match done_rx.recv() {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                if !write_failed {
                    let err_type = if e.contains("cache_ops") {
                        "invalid_request_error"
                    } else {
                        "server_error"
                    };
                    let err_chunk = format!(
                        "data: {{\"error\":{{\"message\":{},\"type\":\"{err_type}\"}}}}\n\n",
                        json_quote(&e)
                    );
                    let _ = stream.write_all(err_chunk.as_bytes());
                    let _ = stream.flush();
                }
                return Err(e.into());
            }
            Err(_) => return Err("engine worker disconnected".into()),
        };

        if !write_failed {
            let mut out = String::new();
            let mut fin_choices_json = String::from("[");
            let mut total_comp_toks = 0usize;
            for (c, acc) in accs.iter_mut().enumerate() {
                let mut tail = String::new();
                let tail_piece = acc.dec.flush();
                if !tail_piece.is_empty() && !acc.matcher.matched() {
                    let (ready, _) = acc.matcher.push(&tail_piece);
                    tail.push_str(&ready);
                }
                tail.push_str(&acc.matcher.finish());
                if !tail.is_empty() {
                    out.push_str(&cmpl_chunk(c, &tail));
                }
                let eng_fr = done
                    .choices
                    .get(c)
                    .map(|ch| ch.finish_reason)
                    .unwrap_or("stop");
                let finish_reason = if acc.matcher.matched() {
                    "stop"
                } else {
                    eng_fr
                };
                total_comp_toks += acc.consumed_toks;
                if c > 0 {
                    fin_choices_json.push(',');
                }
                fin_choices_json.push_str(&format!(
                    "{{\"index\":{c},\"text\":\"\",\"finish_reason\":{}}}",
                    json_quote(finish_reason)
                ));
            }
            fin_choices_json.push(']');
            // Same final-chunk layout as chat: every choice's finish_reason plus usage.
            out.push_str(&format!(
                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":{},\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                json_quote(&req_id),
                created,
                json_quote(&req_model),
                fin_choices_json,
                done.prompt_tokens,
                total_comp_toks,
                done.prompt_tokens + total_comp_toks
            ));
            let _ = stream.write_all(out.as_bytes());
            let _ = stream.flush();
        }
        log_request_stats(&req_id, true, &done);
        return Ok(());
    }

    let mut active_choices = n_choices;
    for OutputToken { choice: c, id: tok_id, .. } in &tok_rx {
        if c >= n_choices || accs[c].stopped {
            continue;
        }
        accs[c].consumed_toks += 1;
        let piece = accs[c].dec.push(tokenizer, tok_id, true);
        if piece.is_empty() {
            continue;
        }
        let (ready, hit_stop) = accs[c].matcher.push(&piece);
        accs[c].text.push_str(&ready);
        if hit_stop {
            accs[c].stopped = true;
            choice_cancels[c].store(true, Ordering::Release);
            active_choices = active_choices.saturating_sub(1);
            if active_choices == 0 {
                break;
            }
        }
    }
    drop(tok_rx);

    let done = match done_rx.recv() {
        Ok(Ok(d)) => d,
        Ok(Err(e)) => {
            write_infer_error(stream, &e);
            return Ok(());
        }
        Err(_) => {
            write_server_error(stream, "engine worker disconnected");
            return Ok(());
        }
    };

    let mut choices_json = String::from("[");
    let mut total_comp_toks = 0usize;
    for (c, acc) in accs.iter_mut().enumerate() {
        let tail_piece = acc.dec.flush();
        if !tail_piece.is_empty() && !acc.matcher.matched() {
            let (ready, _) = acc.matcher.push(&tail_piece);
            acc.text.push_str(&ready);
        }
        acc.text.push_str(&acc.matcher.finish());
        let eng_fr = done
            .choices
            .get(c)
            .map(|ch| ch.finish_reason)
            .unwrap_or("stop");
        let finish_reason = if acc.matcher.matched() {
            "stop"
        } else {
            eng_fr
        };
        total_comp_toks += acc.consumed_toks;
        if c > 0 {
            choices_json.push(',');
        }
        choices_json.push_str(&format!(
            "{{\"index\":{c},\"text\":{},\"finish_reason\":{}}}",
            json_quote(&acc.text),
            json_quote(finish_reason),
        ));
    }
    choices_json.push(']');

    let resp = format!(
        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":{},\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_quote(&req_id),
        created,
        json_quote(&req_model),
        choices_json,
        done.prompt_tokens,
        total_comp_toks,
        done.prompt_tokens + total_comp_toks
    );
    write_response(stream, 200, "OK", "application/json", resp.as_bytes())?;
    log_request_stats(&req_id, false, &done);
    Ok(())
}

fn decoded_gen_tokens(choices: &[m3tis_models::engine::BatchSeqResult]) -> usize {
    choices
        .iter()
        .map(|ch| ch.generated_tokens.len().min(ch.executed_steps))
        .sum()
}

fn log_request_stats(req_id: &str, streamed: bool, done: &InferDone) {
    let gen_toks: usize = done.choices.iter().map(|c| c.generated_tokens.len()).sum();
    let dec_toks = decoded_gen_tokens(&done.choices);
    let pf_tps = if done.prefill_secs > 0.0 {
        done.prefill_tokens as f64 / done.prefill_secs
    } else {
        0.0
    };
    let dec_tps = if done.decode_secs > 0.0 {
        dec_toks as f64 / done.decode_secs
    } else {
        0.0
    };
    let dm = done.post_stats.disk_misses - done.pre_stats.disk_misses;
    let vhit_pct = done.vram_hit_pct();
    let dgb = (done.post_stats.disk_bytes - done.pre_stats.disk_bytes) as f64 / 1e9;
    let spec_info = if done.spec_stats.rounds > 0 {
        format!(
            " | spec={:.2} tok/rd ({}/{} = {:.1}% accepted, draft={:.2}ms verify={:.2}ms)",
            (done.spec_stats.rounds + done.spec_stats.total_accepted) as f64
                / done.spec_stats.rounds as f64,
            done.spec_stats.total_accepted,
            done.spec_stats.total_drafted,
            100.0 * done.spec_stats.total_accepted as f64 / done.spec_stats.total_drafted.max(1) as f64,
            done.spec_stats.draft_secs * 1000.,
            done.spec_stats.verify_secs * 1000.,
        )
    } else if done.batch_size > 1 {
        format!(
            " | batch={} (n={}, native={})",
            done.batch_size,
            done.choices.len(),
            done.native_batched
        )
    } else {
        String::new()
    };
    let (tok_per_round, accept_pct) = if done.spec_stats.rounds > 0 {
        (
            (done.spec_stats.rounds + done.spec_stats.total_accepted) as f64
                / done.spec_stats.rounds as f64,
            100.0 * done.spec_stats.total_accepted as f64
                / done.spec_stats.total_drafted.max(1) as f64,
        )
    } else {
        (0.0, 0.0)
    };
    crate::live_stats::record(crate::live_stats::Last {
        prompt_tokens: done.prompt_tokens,
        cached_tokens: done.prefix_cached_tokens,
        from_disk: done.prefix_from_disk,
        prefill_secs: done.prefill_secs,
        prefill_tps: pf_tps,
        gen_tokens: gen_toks,
        decode_secs: done.decode_secs,
        decode_tps: dec_tps,
        tok_per_round,
        accept_pct,
        vram_hit_pct: vhit_pct,
        disk_gb: dgb,
    });
    let ch = done.cpu_hits();
    let cpu_tag = if ch > 0 { format!(" cpu_hits={ch}") } else { String::new() };
    let disk_tag = if done.prefix_from_disk { " disk" } else { "" };
    println!(
        "[serve {req_id} stream={streamed}] prompt={} (cached={}{disk_tag} in {:.3}s, {:.1} tok/s) | gen={} ({:.2} tok/s){spec_info} | vram_hit={:.1}% htod={:.1} MB disk_miss={dm} ({dgb:.2} GB){cpu_tag}",
        done.prompt_tokens,
        done.prefix_cached_tokens,
        done.prefill_secs,
        pf_tps,
        gen_toks,
        dec_tps,
        vhit_pct,
        done.htod_mb(),
    );
}

fn extract_stops(req: &JsonVal) -> Vec<String> {
    match req.get("stop") {
        Some(JsonVal::Str(s)) => vec![s.clone()],
        Some(JsonVal::Arr(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_owned()))
            .collect(),
        _ => Vec::new(),
    }
}

const MAX_REQUEST_DECODED_IMAGE_BYTES: usize = 256 * 1024 * 1024;

fn decode_and_plan_request_images(
    image_urls: &[String],
    vspec: &VisionSpec,
    max_ctx: usize,
    max_total_rgba_bytes: usize,
) -> Result<(Vec<DecodedImage>, Vec<VisionImageLayout>), String> {
    let mut decoded_images = Vec::with_capacity(image_urls.len());
    let mut image_layouts = Vec::with_capacity(image_urls.len());
    let mut remaining_rgba_bytes = max_total_rgba_bytes;
    let mut planned_tokens = 0usize;

    for url in image_urls {
        let img = decode_image_url_with_budget(url, remaining_rgba_bytes)?;
        remaining_rgba_bytes = remaining_rgba_bytes.saturating_sub(img.rgba().len());
        let lay = vspec.plan_image(&img)?;
        planned_tokens = planned_tokens.saturating_add(lay.token_count);
        if planned_tokens >= max_ctx {
            return Err(format!(
                "images require at least {planned_tokens} tokens, exceeding max_ctx {max_ctx}"
            ));
        }
        decoded_images.push(img);
        image_layouts.push(lay);
    }
    Ok((decoded_images, image_layouts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::chat::{
        format_ernie55_messages_segments, format_inkling2_messages_segments,
        format_qwen35_messages_segments, format_qwen38_messages_segments,
        format_qwen4_messages_segments,
    };
    use m3tis_models::{engine::ModelArch, glm53::LoadSummary};

    #[test]
    fn thinking_budget_replays_prefix_and_reports_one_completion() {
        for stream in [false, true] {
            let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[34, 100, 101, 101], &[102]]);
            let response = engine.chat(&format!(r#""stream":{stream},"max_tokens":8"#), Some(2));
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            assert_eq!(engine.requests.len(), 2);
            let (prompt, max, seed) = &engine.requests[0];
            assert_eq!((*max, *seed), (8, 99));
            let mut replay = prompt.clone();
            replay.extend([34, 100, 101, 35]);
            assert_eq!(engine.requests[1], (replay, 4, 103));

            let body = response.split_once("\r\n\r\n").unwrap().1;
            let chunks = if stream {
                assert!(body.ends_with("data: [DONE]\n\n"));
                body.lines()
                    .filter_map(|s| s.strip_prefix("data: "))
                    .take_while(|s| *s != "[DONE]")
                    .map(|s| parse_json(s.as_bytes()).unwrap())
                    .collect::<Vec<_>>()
            } else {
                vec![parse_json(body.as_bytes()).unwrap()]
            };
            let mut reasoning = String::new();
            let mut content = String::new();
            for chunk in &chunks {
                let choice = &chunk.get("choices").unwrap().as_arr().unwrap()[0];
                let delta = choice.get(if stream { "delta" } else { "message" }).unwrap();
                reasoning.push_str(delta.get_str("reasoning_content").unwrap_or(""));
                content.push_str(delta.get_str("content").unwrap_or(""));
            }
            assert_eq!((reasoning.as_str(), content.as_str()), ("planx", "Hi"));
            let last = chunks.last().unwrap();
            let choice = &last.get("choices").unwrap().as_arr().unwrap()[0];
            assert_eq!(choice.get_str("finish_reason"), Some("stop"));
            let usage = last.get("usage").unwrap();
            assert_eq!(usage.get_i64("prompt_tokens"), Some(prompt.len() as i64));
            assert_eq!(usage.get_i64("completion_tokens"), Some(5));
            assert_eq!(usage.get_i64("total_tokens"), Some(prompt.len() as i64 + 5));
            if !stream {
                let stats = last.get("m3tis_stats").unwrap();
                assert_eq!(stats.get_f64("prefill_secs"), Some(3.0));
                assert_eq!(stats.get_f64("decode_tps"), Some(2.0));
                assert_eq!(stats.get_f64("tok_per_round"), Some(2.5));
                assert_eq!(stats.get_f64("htod_mb"), Some(2.5));
                assert_eq!(stats.get_f64("vram_hit_pct"), Some(50.0));
                assert_eq!(stats.get_i64("prefix_cached_tokens"), Some(1));
            }
        }
    }

    #[test]
    fn thinking_budget_natural_close_eos_and_insufficient_space_stay_single_pass() {
        for ids in [&[34, 100, 35, 102][..], &[34, 100, 2], &[100, 101, 102]] {
            let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[ids]);
            let response = engine.chat(r#""max_tokens":12"#, Some(2));
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            assert_eq!(engine.requests.len(), 1);
            if ids.contains(&35) {
                assert!(response.contains(r#""content":"Hi","reasoning_content":"plan""#));
            }
        }
        for max in [4, 5] {
            let mut engine = ScriptedEngine::new(ModelArch::Qwen35Moe, &[&[100, 101, 101, 101, 101]]);
            let response = engine.chat(&format!(r#""max_tokens":{max}"#), Some(1));
            assert!(response.contains(r#""finish_reason":"length""#), "{response}");
            assert!(response.contains(&format!(r#""completion_tokens":{max}"#)));
            assert!(response.contains(&format!(r#""reasoning_content":"plan{}""#, "x".repeat(max - 1))));
            assert_eq!(engine.requests.len(), 1);
        }
        let mut engine = ScriptedEngine::new(ModelArch::Qwen4Exp, &[&[100, 41, 102]]);
        let response = engine.chat(r#""max_tokens":12"#, Some(2));
        assert!(response.contains(r#""content":"Hi","reasoning_content":"plan""#), "{response}");
        assert_eq!(engine.requests.len(), 1);
    }

    #[test]
    fn thinking_budget_drops_incomplete_utf8_before_injected_controls() {
        for stream in [false, true] {
            let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[34, 110], &[102]]);
            let response = engine.chat(&format!(r#""stream":{stream}"#), Some(1));
            assert_eq!(engine.requests.len(), 2);
            assert!(response.contains("Hi"), "{response}");
            assert!(!response.contains(char::REPLACEMENT_CHARACTER), "{response}");
        }
    }

    #[test]
    fn thinking_budget_ernie55_tool_call_closes_reasoning_without_think_end() {
        // ERNIE-5.5 allows `<ernie:tool_call>` to terminate reasoning without `</ernie:think>`.
        // Tokens emitted inside the tool call must not trigger a forced `</ernie:think>`.
        let mut engine = ScriptedEngine::new(
            ModelArch::Ernie55,
            &[&[100, 48, 100, 101, 102, 49]],
        );
        let response = engine.chat(r#""max_tokens":16"#, Some(2));
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert_eq!(engine.requests.len(), 1);
    }

    #[test]
    fn thinking_budget_request_precedence_and_errors() {
        for field in [r#""thinking_budget":0"#, r#""thinking":false"#, r#""reasoning_effort":"none""#] {
            let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[34, 100, 101, 35, 102]]);
            let response = engine.chat(field, Some(1));
            assert_eq!(engine.requests.len(), 1);
            assert!(response.contains(r#""reasoning_content":"planx""#), "{response}");
        }
        for field in ["-1", "1.25", "null", "true", r#""4""#, "9007199254740992"] {
            let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[]);
            let response = engine.chat(&format!(r#""thinking_budget":{field}"#), None);
            assert!(
                response.starts_with("HTTP/1.1 400") && response.contains("thinking_budget"),
                "{response}"
            );
            assert!(engine.requests.is_empty());
        }
        let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[]);
        let response = engine.chat(r#""n":2"#, Some(2));
        assert!(response.starts_with("HTTP/1.1 400") && response.contains("thinking_budget requires n == 1"));
        let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[102], &[102]]);
        let response = engine.chat(r#""n":2,"thinking_budget":0"#, Some(2));
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert_eq!(engine.requests.len(), 2);
    }

    #[test]
    fn thinking_budget_template_controls_and_request_override() {
        for (arch, first, close) in [
            (ModelArch::Qwen35Moe, &[100][..], &[10, 41, 10, 10][..]),
            (ModelArch::Qwen4Exp, &[100], &[41]),
            (ModelArch::Qwen4Moe, &[100], &[41]),
            (ModelArch::Glm5Next, &[100], &[41]),
            (ModelArch::NemotronH, &[100], &[41]),
            (ModelArch::DeepseekV4, &[100], &[41]),
            (ModelArch::Ernie55, &[100], &[43]),
            (ModelArch::Inkling2, &[45, 44, 100], &[46, 45, 47]),
        ] {
            let mut engine = ScriptedEngine::new(arch, &[first, &[102]]);
            let response = engine.chat(r#""thinking_budget":1"#, Some(10));
            assert_eq!(engine.requests.len(), 2, "{arch:?} {response}");
            let suffix = &engine.requests[1].0[engine.requests[0].0.len()..];
            assert_eq!(suffix, [first, close].concat(), "{arch:?}");
            assert!(response.contains(r#""content":"Hi""#), "{arch:?} {response}");
            assert!(response.contains(r#""reasoning_content":"plan""#), "{arch:?} {response}");
        }
    }

    #[test]
    fn thinking_budget_intellect4_starts_in_reasoning_and_respects_tool_and_user() {
        for first in [&[100][..], &[100, 128004, 128010, 102], &[100, 128006, 101]] {
            let mut engine = ScriptedEngine::new(ModelArch::DeepseekV4, &[first, &[102]]);
            engine.template = ChatTemplateKind::Intellect4;
            let forced = first.len() == 1;
            let response = engine.chat(r#""max_tokens":10"#, Some(if forced { 1 } else { 2 }));
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            if forced {
                assert!(engine.requests[1].0.ends_with(&[100, 128004, 128010]));
                assert!(response.contains(r#""content":"Hi""#), "{response}");
            } else {
                assert_eq!(engine.requests.len(), 1);
            }
        }
    }

    fn budget_request(prompt_tokens: &[i32]) -> GenerateRequest<'_> {
        GenerateRequest {
            prompt_tokens,
            vision_spans: &[],
            max_tokens: 16,
            max_drafts: 0,
            conf_threshold: 0.0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: u64::MAX,
            fwd_opts: ForwardOpts::default(),
        }
    }

    #[test]
    fn thinking_budget_open_prompt_context_limit_and_missing_controls() {
        let tok = budget_tokenizer();
        let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[100, 101], &[102]]);
        let req = GenerateRequest { max_tokens: 3, ..budget_request(&[34, 35, 34]) };
        let budget = ThinkingBudget::new(1, engine.template, &tok, req.prompt_tokens);
        let (result, prefill) = generate_single(&mut engine, &req, None, budget, |_| true).unwrap();
        assert_eq!(engine.requests[1], (vec![34, 35, 34, 100, 35], 1, 1));
        assert_eq!(result.generated_tokens, [100, 35, 102]);
        assert_eq!(result.finish_reason, "length");
        assert_eq!((result.prompt_tokens, prefill), (3, 6));

        let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[100, 101]]);
        let mut prompt = vec![101; engine.max_ctx() - 2];
        prompt[0] = 34;
        let req = budget_request(&prompt);
        let budget = ThinkingBudget::new(1, engine.template, &tok, &prompt);
        let (result, _) = generate_single(&mut engine, &req, None, budget, |_| true).unwrap();
        assert_eq!(result.generated_tokens, [100, 101]);
        assert_eq!(engine.requests.len(), 1);

        let plain = BpeTokenizer::from_json_bytes(br#"{"model":{"vocab":{"x":0},"merges":[]}}"#).unwrap();
        assert!(ThinkingBudget::new(1, engine.template, &plain, &[0]).is_none());
        assert!(ThinkingBudget::new(1, ChatTemplateKind::MuseGlimmer, &tok, &[0]).is_none());
    }

    #[test]
    fn thinking_budget_replay_keeps_cache_drops() {
        let mut engine = ScriptedEngine::new(ModelArch::Qwen4Exp, &[&[100], &[102]]);
        let response = engine.chat(r#""cache_ops":{"drop_ranges":[[0,1]]}"#, Some(1));
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        let mut expected = engine.requests[0].0.clone();
        expected.extend([100, 41]);
        assert_eq!(engine.requests[1].0, expected);
    }

    #[test]
    fn thinking_budget_disconnected_consumer_cannot_start_pass_two() {
        let tok = budget_tokenizer();
        let mut engine = ScriptedEngine::new(ModelArch::Mistral5, &[&[34, 100, 101]]);
        let req = budget_request(&[100]);
        let budget = ThinkingBudget::new(2, engine.template, &tok, req.prompt_tokens);
        let (tx, rx) = mpsc::sync_channel(1);
        let cancel = AtomicBool::new(false);
        let mut consumer = Some(rx);
        let mut timed_out = false;
        let (result, _) = generate_single(&mut engine, &req, None, budget, |token| {
            let sent = send_tok_with_backpressure(&tx, &cancel, token, &mut timed_out);
            drop(consumer.take());
            sent
        })
        .unwrap();
        assert!(!timed_out);
        assert_eq!(engine.requests.len(), 1);
        assert_eq!(result.generated_tokens, [34, 100]);
        assert_eq!(result.finish_reason, "cancelled");
    }

    fn budget_tokenizer() -> BpeTokenizer {
        BpeTokenizer::from_json_bytes(
            r#"{
            "model":{"merges":[],"vocab":{"Ċ":10,"plan":100,"x":101,"Hi":102,"Ã":110,"©":111}},
            "added_tokens":[
                {"id":2,"content":"</s>","special":true},
                {"id":34,"content":"[THINK]","special":true},
                {"id":35,"content":"[/THINK]","special":true},
                {"id":40,"content":"<think>","special":true},
                {"id":41,"content":"</think>","special":true},
                {"id":42,"content":"<ernie:think>","special":true},
                {"id":43,"content":"</ernie:think>","special":true},
                {"id":48,"content":"<ernie:tool_call>","special":true},
                {"id":49,"content":"</ernie:tool_call>","special":true},
                {"id":44,"content":"<|content_thinking|>","special":true},
                {"id":45,"content":"<|message_model|>","special":true},
                {"id":46,"content":"<|end_message|>","special":true},
                {"id":47,"content":"<|content_text|>","special":true},
                {"id":128000,"content":"<｜environment｜>","special":true},
                {"id":128001,"content":"</｜environment｜>","special":true},
                {"id":128004,"content":"<｜user｜>","special":true},
                {"id":128006,"content":"<｜tool｜>","special":true},
                {"id":128010,"content":"<｜content｜>","special":true}
            ]
        }"#
            .as_bytes(),
        )
        .unwrap()
    }

    struct ScriptedEngine {
        arch: ModelArch,
        template: ChatTemplateKind,
        passes: VecDeque<Vec<i32>>,
        requests: Vec<(Vec<i32>, usize, u64)>,
    }

    impl ScriptedEngine {
        fn new(arch: ModelArch, passes: &[&[i32]]) -> Self {
            Self {
                arch,
                template: arch.default_chat_template(),
                passes: passes.iter().map(|p| p.to_vec()).collect(),
                requests: Vec::new(),
            }
        }

        fn chat(&mut self, fields: &str, default: Option<usize>) -> String {
            let tok = budget_tokenizer();
            let cfg = ServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                model_name: "test-budget".into(),
                fwd_opts: ForwardOpts::default(),
                max_drafts: 0,
                draft_conf: 0.0,
                default_thinking: true,
                default_thinking_budget: default,
            };
            let meta = ServerMeta {
                chat_template: self.template,
                vision_spec: None,
                max_ctx: self.max_ctx(),
                health: Mutex::new(self.health()),
                active_gen: AtomicUsize::new(0),
            };
            let body = format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"seed":99,{fields}}}"#);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (mut server, _) = listener.accept().unwrap();
            let (tx, rx) = mpsc::sync_channel(1);
            std::thread::scope(|scope| {
                let meta = &meta;
                scope.spawn(move || {
                    handle_chat_completions(&mut server, body.as_bytes(), meta, &tx, &tok, &cfg).unwrap();
                });
                meta.run_engine_jobs(self, rx);
            });
            let mut response = String::new();
            client.read_to_string(&mut response).unwrap();
            response
        }
    }

    impl InferenceEngine for ScriptedEngine {
        fn arch(&self) -> ModelArch {
            self.arch
        }
        fn chat_template(&self) -> ChatTemplateKind {
            self.template
        }
        fn load_summary(&self) -> &LoadSummary {
            unreachable!()
        }
        fn max_ctx(&self) -> usize {
            1024
        }
        fn has_drafter(&self) -> bool {
            false
        }
        fn pool_stats(&self) -> PoolStats {
            PoolStats {
                vram_hits: 10 + 3 * self.requests.len() as u64,
                vram_misses: 2 + self.requests.len() as u64,
                cpu_hits: 1 + 2 * self.requests.len() as u64,
                ram_to_vram_bytes: 10_000_000 + self.requests.len() as u64 * 1_250_000,
                ..PoolStats::default()
            }
        }
        fn expert_hits(&self) -> &[u64] {
            &[]
        }
        fn think_token_ids(&self) -> Option<(i32, i32)> {
            panic!("use tokenizer controls")
        }
        fn health(&self) -> EngineHealth {
            EngineHealth {
                arch: self.arch.as_str(),
                pure_attention: true,
                drafter: false,
                vision: false,
                max_ctx: self.max_ctx(),
                vram_slots: 0,
                ram_slots: 0,
                vram_am_pinned: 0,
                ram_am_pinned: 0,
                address_protected_layers: Vec::new(),
            }
        }
        fn generate_stream(
            &mut self,
            req: &GenerateRequest<'_>,
            on_token: &mut dyn FnMut(i32) -> bool,
        ) -> Result<GenerateResult, Box<dyn Error>> {
            self.requests.push((req.prompt_tokens.to_vec(), req.max_tokens, req.seed));
            let pass = self.requests.len();
            let mut result = GenerateResult {
                prompt_tokens: req.prompt_tokens.len(),
                prefix_cached_tokens: pass,
                prefill_secs: pass as f64,
                decode_secs: 1.0,
                spec_stats: SpecDecodeStats {
                    rounds: 1,
                    total_drafted: 2,
                    total_accepted: pass,
                    ..Default::default()
                },
                finish_reason: "stop",
                ..Default::default()
            };
            for id in self.passes.pop_front().expect("unexpected pass").into_iter().take(req.max_tokens) {
                result.generated_tokens.push(id);
                result.decode_steps += 1;
                if !on_token(id) {
                    result.finish_reason = "cancelled";
                    break;
                }
                if result.generated_tokens.len() == req.max_tokens {
                    result.finish_reason = "length";
                }
            }
            Ok(result)
        }
    }

    #[test]
    fn openai_request_parses_tools_thinking_dialects_and_sse_tool_chunks() {
        let body = br#"{
            "model":"glm-5.3-flash",
            "stream":true,
            "max_tokens":512,
            "thinking":{"type":"enabled"},
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}],
            "messages":[
                {"role":"developer","content":"Be terse."},
                {"role":"user","content":"Check git status"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"git status\"}"}}]},
                {"role":"tool","tool_call_id":"call_1","content":"clean"}
            ]
        }"#;
        let req = parse_json(body).unwrap();
        let (think, effort) = resolve_thinking_mode(&req, false).unwrap();
        assert!(think);
        assert_eq!(effort, None);

        let (msgs, imgs) = parse_chat_messages(&req).unwrap();
        assert!(imgs.is_empty());
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[2].tool_calls[0].name, "bash");
        assert_eq!(msgs[2].tool_calls[0].args_kv, vec![("command".into(), "git status".into())]);
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));

        let tc = ParsedToolCall {
            index: 0,
            id: "call_m3tis_1_1".into(),
            name: "bash".into(),
            arguments_json: r#"{"command":"ls"}"#.into(),
        };
        let sse = format_sse_delta("chatcmpl-1", 100, "glm-5.3-flash", 0, &StreamDelta::ToolCall(tc));
        assert!(sse.starts_with("data: "));
        let json_part = sse.strip_prefix("data: ").unwrap().trim();
        let parsed = parse_json(json_part.as_bytes()).unwrap();
        let delta_tc = &parsed.get("choices").unwrap().as_arr().unwrap()[0]
            .get("delta")
            .unwrap()
            .get("tool_calls")
            .unwrap()
            .as_arr()
            .unwrap()[0];
        assert_eq!(delta_tc.get_str("id"), Some("call_m3tis_1_1"));
        assert_eq!(delta_tc.get("function").unwrap().get_str("name"), Some("bash"));
        assert_eq!(
            delta_tc.get("function").unwrap().get_str("arguments"),
            Some(r#"{"command":"ls"}"#)
        );
    }

    #[test]
    fn thinking_dialect_off_overrides_default() {
        let req1 = parse_json(br#"{"thinking":{"type":"disabled"}}"#).unwrap();
        assert_eq!(resolve_thinking_mode(&req1, true).unwrap(), (false, None));

        let req2 = parse_json(br#"{"reasoning_effort":"none"}"#).unwrap();
        assert_eq!(resolve_thinking_mode(&req2, true).unwrap(), (false, None));

        let req3 = parse_json(br#"{"chat_template_kwargs":{"enable_thinking":true}}"#).unwrap();
        assert_eq!(resolve_thinking_mode(&req3, false).unwrap(), (true, None));

        let bad_empty = parse_json(br#"{"reasoning_effort":""}"#).unwrap();
        assert!(resolve_thinking_mode(&bad_empty, true).is_err());

        let bad_num = parse_json(br#"{"reasoning_effort":42}"#).unwrap();
        assert!(resolve_thinking_mode(&bad_num, true).is_err());

        let bad_think_type = parse_json(br#"{"enable_thinking":42}"#).unwrap();
        assert!(resolve_thinking_mode(&bad_think_type, true).is_err());

        // Precedence must never bypass validation of another supplied invalid boolean field.
        let bad_paired1 = parse_json(br#"{"thinking":false,"enable_thinking":42}"#).unwrap();
        assert!(resolve_thinking_mode(&bad_paired1, true).is_err());

        let bad_paired2 =
            parse_json(br#"{"enable_thinking":true,"chat_template_kwargs":{"enable_thinking":42}}"#)
                .unwrap();
        assert!(resolve_thinking_mode(&bad_paired2, true).is_err());
    }

    #[test]
    fn stop_matcher_handles_mid_piece_cross_piece_and_eof() {
        // 1. Mid-piece stop ("ell" inside "hello")
        let mut m = StopMatcher::new(vec!["ell".into()]);
        let (out, hit) = m.push("hello");
        assert!(hit);
        assert_eq!(out, "h");
        assert_eq!(m.finish(), "");

        // 2. Piece-ending stop preserves prefix text before stop
        let mut m2 = StopMatcher::new(vec!["END".into()]);
        let (out, hit) = m2.push("fooEND");
        assert!(hit);
        assert_eq!(out, "foo");

        // 3. Multi-piece stop holds back suffix so no fragment leaks
        let mut m3 = StopMatcher::new(vec!["\n\nHuman:".into()]);
        let mut emitted = String::new();
        for (piece, expect_hit) in [("hi ", false), ("\n\n", false), ("Human", false), (":", true)] {
            let (s, hit) = m3.push(piece);
            emitted.push_str(&s);
            assert_eq!(hit, expect_hit);
        }
        assert_eq!(emitted, "hi ");
        assert_eq!(m3.finish(), "");

        // 4. False alarm flushes held suffix cleanly on next piece or EOF
        let mut m4 = StopMatcher::new(vec!["\n\nHuman:".into()]);
        let (s1, h1) = m4.push("ok\n\nHu");
        assert!(!h1);
        assert_eq!(s1, "ok");
        assert_eq!(m4.finish(), "\n\nHu");
    }

    #[test]
    fn read_http_request_enforces_deadline_and_header_limit() {
        // 1. Stalled peer hits read deadline cleanly instead of hanging forever
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let _client = TcpStream::connect(addr).unwrap();
        let (mut srv, _) = listener.accept().unwrap();
        let res = read_http_request(&mut srv, Duration::from_millis(80));
        assert!(matches!(res, Err(HttpReadErr::Timeout)));

        // 2. Oversized header line rejected with HeaderTooLarge
        let mut c2 = TcpStream::connect(addr).unwrap();
        let (mut srv2, _) = listener.accept().unwrap();
        let big = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(MAX_HEADER_BYTES + 128));
        let h = std::thread::spawn(move || {
            let _ = c2.write_all(big.as_bytes());
        });
        let res2 = read_http_request(&mut srv2, Duration::from_secs(2));
        let _ = h.join();
        assert!(matches!(res2, Err(HttpReadErr::HeaderTooLarge)));
    }

    #[test]
    fn parse_chat_messages_extracts_multimodal_images_and_orders_spans() {
        let req = parse_json(
            br#"{
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "text", "text": "Compare with:"},
                        {"type": "image_url", "image_url": "data:image/jpeg;base64,BBBB"}
                    ]}
                ]
            }"#,
        )
        .unwrap();
        let (msgs, urls) = parse_chat_messages(&req).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(urls.len(), 2);
        assert_eq!(urls[0], "data:image/png;base64,AAAA");
        assert_eq!(urls[1], "data:image/jpeg;base64,BBBB");
        assert!(!msgs[0].has_images());
        assert!(msgs[1].has_images());

        let qwen_segs = format_qwen35_messages_segments(&msgs, &[], false).unwrap();
        let placeholders: Vec<usize> = qwen_segs
            .iter()
            .filter_map(|s| match s {
                PromptSegment::ImagePlaceholder { image_idx } => Some(*image_idx),
                _ => None,
            })
            .collect();
        assert_eq!(placeholders, vec![0, 1]);

        let ink_segs = format_inkling2_messages_segments(&msgs, &[], true, None).unwrap();
        let ink_ph: Vec<usize> = ink_segs
            .iter()
            .filter_map(|s| match s {
                PromptSegment::ImagePlaceholder { image_idx } => Some(*image_idx),
                _ => None,
            })
            .collect();
        assert_eq!(ink_ph, vec![0, 1]);

        // Image in system role is rejected by both Qwen and Inkling templates
        let bad_req = parse_json(
            br#"{"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}"#,
        )
        .unwrap();
        let (bad_msgs, _) = parse_chat_messages(&bad_req).unwrap();
        assert!(format_qwen35_messages_segments(&bad_msgs, &[], false).is_err());
        assert!(format_inkling2_messages_segments(&bad_msgs, &[], true, None).is_err());
    }

    #[test]
    fn decode_and_plan_enforces_cumulative_byte_budget_and_early_ctx_stop() {
        use m3tis_models::vision::inkling2_vision::Inkling2VisionConfig;
        let vspec = VisionSpec::Inkling2(Inkling2VisionConfig {
            num_hidden_layers: 1,
            hidden_size: 64,
            intermediate_size: 128,
            num_attention_heads: 1,
            head_dim: 64,
            patch_size: 20,
            merge_size: 2,
            cell_height: 40,
            cell_width: 40,
            posemb_grid_size: 8,
            projection_hidden_dim: 64,
            text_hidden_size: 64,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_token_id: 200_054,
        });
        // Valid 80x40 grayscale PGM (`P5\n80 40\n255\n` + 3200 bytes) -> 12,800 RGBA bytes, 2 tokens
        let mut pgm = b"P5\n80 40\n255\n".to_vec();
        pgm.resize(pgm.len() + 80 * 40, 128);
        let b64_encode = |data: &[u8]| -> String {
            const TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in data.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TAB[((n >> 18) & 63) as usize] as char);
                out.push(TAB[((n >> 12) & 63) as usize] as char);
                out.push(if chunk.len() > 1 { TAB[((n >> 6) & 63) as usize] as char } else { '=' });
                out.push(if chunk.len() > 2 { TAB[(n & 63) as usize] as char } else { '=' });
            }
            out
        };
        let uri = format!("data:image/x-portable-graymap;base64,{}", b64_encode(&pgm));

        // 1. Cumulative decoded RGBA byte budget stops before allocating the 3rd image
        let err_budget = decode_and_plan_request_images(
            &[uri.clone(), uri.clone(), uri.clone()],
            &vspec,
            1024,
            25_600,
        )
        .unwrap_err();
        assert!(err_budget.contains("budget"), "unexpected error: {err_budget}");

        // 2. Early context-limit rejection stops BEFORE attempting to decode invalid trailing URL
        let err_ctx = decode_and_plan_request_images(
            &[uri.clone(), uri, "https://should-never-be-reached.invalid/x.png".to_owned()],
            &vspec,
            4,
            1024 * 1024,
        )
        .unwrap_err();
        assert!(err_ctx.contains("max_ctx"), "unexpected error: {err_ctx}");
    }

    #[test]
    fn parse_n_param_and_multi_choice_sse_index() {
        assert_eq!(parse_n_param(&parse_json(br#"{}"#).unwrap()).unwrap(), 1);
        assert_eq!(parse_n_param(&parse_json(br#"{"n":null}"#).unwrap()).unwrap(), 1);
        assert_eq!(parse_n_param(&parse_json(br#"{"n":1}"#).unwrap()).unwrap(), 1);
        assert_eq!(parse_n_param(&parse_json(br#"{"n":8}"#).unwrap()).unwrap(), 8);
        assert!(parse_n_param(&parse_json(br#"{"n":0}"#).unwrap()).is_err());
        assert!(parse_n_param(&parse_json(br#"{"n":9}"#).unwrap()).is_err());
        assert!(parse_n_param(&parse_json(br#"{"n":2.5}"#).unwrap()).is_err());
        assert!(parse_n_param(&parse_json(br#"{"n":"4"}"#).unwrap()).is_err());

        let sse = format_sse_delta(
            "chatcmpl-9",
            123,
            "test-model",
            3,
            &StreamDelta::Content("hello".into()),
        );
        let parsed = parse_json(sse.strip_prefix("data: ").unwrap().trim().as_bytes()).unwrap();
        let ch0 = &parsed.get("choices").unwrap().as_arr().unwrap()[0];
        assert_eq!(ch0.get_i64("index"), Some(3));
        assert_eq!(ch0.get("delta").unwrap().get_str("content"), Some("hello"));
    }

    #[test]
    fn coalesce_batch_jobs_handles_identical_divergent_images_and_fifo() {
        #[derive(Debug, Clone)]
        struct FakeJob {
            id: usize,
            tokens: Vec<i32>,
            n: usize,
            fps: Vec<ImageSpanFingerprint>,
        }
        impl CoalesceCandidate for FakeJob {
            fn prompt_tokens(&self) -> &[i32] {
                &self.tokens
            }
            fn seq_count(&self) -> usize {
                self.n
            }
            fn image_fingerprints(&self) -> &[ImageSpanFingerprint] {
                &self.fps
            }
        }

        // 1. Short identical prompts coalesce even when len < 16
        let f1 = FakeJob { id: 0, tokens: vec![1, 2, 3], n: 2, fps: vec![] };
        let mut q = VecDeque::from(vec![
            FakeJob { id: 1, tokens: vec![1, 2, 3], n: 3, fps: vec![] },
            FakeJob { id: 2, tokens: vec![9, 9, 9], n: 1, fps: vec![] },
            FakeJob { id: 3, tokens: vec![1, 2, 3], n: 4, fps: vec![] }, // 2+3+4=9 > 8, must stay queued!
        ]);
        let b = coalesce_batch_jobs(f1, &mut q, 8);
        assert_eq!(b.jobs.iter().map(|j| j.id).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(b.shared_prefix_len, 3);
        assert_eq!(b.total_seqs, 5);
        // Non-matching & overflow jobs preserve strict FIFO order!
        assert_eq!(q.iter().map(|j| j.id).collect::<Vec<_>>(), vec![2, 3]);

        // 2. Shared prefix (>=16) + short divergent suffixes (<=64) coalesce, while long suffix (>64) does not
        let pfx: Vec<i32> = (0..24).collect();
        let mut t0 = pfx.clone();
        t0.extend_from_slice(&[100, 101]);
        let mut t1 = pfx.clone();
        t1.extend_from_slice(&[200, 201, 202]);
        let mut t_long = pfx.clone();
        t_long.extend((0..70).map(|x| 500 + x));
        let mut t_short_lcp: Vec<i32> = (0..10).collect();
        t_short_lcp.extend_from_slice(&[999, 998]);

        let mut q2 = VecDeque::from(vec![
            FakeJob { id: 10, tokens: t1, n: 1, fps: vec![] },
            FakeJob { id: 11, tokens: t_long, n: 1, fps: vec![] },
            FakeJob { id: 12, tokens: t_short_lcp, n: 1, fps: vec![] },
        ]);
        let b2 = coalesce_batch_jobs(FakeJob { id: 9, tokens: t0, n: 1, fps: vec![] }, &mut q2, 8);
        assert_eq!(b2.jobs.iter().map(|j| j.id).collect::<Vec<_>>(), vec![9, 10]);
        assert_eq!(b2.shared_prefix_len, 24);
        assert_eq!(q2.iter().map(|j| j.id).collect::<Vec<_>>(), vec![11, 12]);

        // 3. Multimodal images: matching SHA-256 inside shared prefix coalesces; mismatched SHA-256 or split span rejects!
        let fp_a = ImageSpanFingerprint { token_start: 4, token_len: 10, sha256: [1u8; 32] };
        let fp_b = ImageSpanFingerprint { token_start: 4, token_len: 10, sha256: [2u8; 32] };
        let mut im0: Vec<i32> = (0..20).collect();
        im0.push(777);
        let mut im_same = (0..20).collect::<Vec<_>>();
        im_same.push(888);
        let mut im_split: Vec<i32> = (0..10).collect(); // diverges inside image span 4..14!
        im_split.extend_from_slice(&[999; 11]);

        let mut q3 = VecDeque::from(vec![
            FakeJob { id: 21, tokens: im_same.clone(), n: 1, fps: vec![fp_a] },
            FakeJob { id: 22, tokens: im_same, n: 1, fps: vec![fp_b] },
            FakeJob { id: 23, tokens: im_split, n: 1, fps: vec![fp_a] },
        ]);
        let b3 = coalesce_batch_jobs(FakeJob { id: 20, tokens: im0, n: 1, fps: vec![fp_a] }, &mut q3, 8);
        assert_eq!(b3.jobs.iter().map(|j| j.id).collect::<Vec<_>>(), vec![20, 21]);
        assert_eq!(b3.shared_prefix_len, 20);
        assert_eq!(q3.iter().map(|j| j.id).collect::<Vec<_>>(), vec![22, 23]);
    }

    #[test]
    fn coalesced_early_completion_error_isolation_and_per_job_cached_tokens() {
        let (tok_tx0, tok_rx0) = mpsc::sync_channel(8);
        let (done_tx0, done_rx0) = mpsc::sync_channel(1);
        let (tok_tx1, tok_rx1) = mpsc::sync_channel(8);
        let (done_tx1, done_rx1) = mpsc::sync_channel(1);

        let mut disp = CoalescedBatchDispatcher {
            sinks: vec![
                BatchJobSink {
                    prompt_tokens: 20,
                    n: 1,
                    choice_cancels: vec![Arc::new(AtomicBool::new(false))],
                    tok_tx: Some(tok_tx0),
                    done_tx: Some(done_tx0),
                    choices: vec![None],
                    remaining: 1,
                    timed_out: false,
                },
                BatchJobSink {
                    prompt_tokens: 30,
                    n: 1,
                    choice_cancels: vec![Arc::new(AtomicBool::new(false))],
                    tok_tx: Some(tok_tx1),
                    done_tx: Some(done_tx1),
                    choices: vec![None],
                    remaining: 1,
                    timed_out: false,
                },
            ],
            seq_owner: vec![(0, 0), (1, 0)],
            total_seqs: 2,
        };

        assert!(disp.on_event(BatchEvent::Token { seq_idx: 0, token: 111 }));
        assert!(disp.on_event(BatchEvent::Token { seq_idx: 1, token: 222 }));
        let mut pstart0 = PoolStats::default();
        pstart0.vram_hits = 100;
        let mut pstats0 = PoolStats::default();
        pstats0.vram_hits = 177;
        let res0 = BatchSeqResult {
            generated_tokens: vec![111],
            finish_reason: "length",
            prompt_tokens: 20,
            prefix_cached_tokens: 15,
            prefix_from_disk: false,
            executed_steps: 0,
            shared_prefill_tokens: 0,
            shared_prefill_secs: 0.0,
            shared_prefill_cached_tokens: None,
            shared_prefill_pool_delta: PoolStats::default(),
            wave_prefill_tokens: 0,
            wave_prefill_secs: 0.0,
            scalar_prefill_tokens: 20,
            scalar_prefill_secs: 0.01,
            decode_secs: 0.042,
            spec_stats: SpecDecodeStats::default(),
            wave_id: 1,
            pool_stats_start: pstart0,
            pool_stats: pstats0,
            native_batched: false,
        };
        assert!(disp.on_event(BatchEvent::BranchDone {
            seq_idx: 0,
            result: &res0,
        }));

        // Job 0 finishes IMMEDIATELY before Job 1 completes or fails, with wave-isolated pool delta & decode_secs!
        assert_eq!(tok_rx0.iter().collect::<Vec<_>>(), vec![OutputToken::generated(0, 111)]);
        let done0 = done_rx0
            .try_recv()
            .expect("job 0 must complete before job 1")
            .expect("job 0 must succeed");
        assert_eq!(done0.prefix_cached_tokens, 15);
        assert_eq!(done0.post_stats.vram_hits - done0.pre_stats.vram_hits, 77);
        assert!((done0.decode_secs - 0.042).abs() < 1e-9);
        assert_eq!(done0.choices[0].generated_tokens, vec![111]);
        assert!(done_rx1.try_recv().is_err(), "job 1 should still be running");

        // A later error in the batch fails ONLY Job 1, never the already-completed Job 0!
        disp.finish_err("simulated batch failure".to_owned());
        assert_eq!(tok_rx1.iter().collect::<Vec<_>>(), vec![OutputToken::generated(0, 222)]);
        let err1 = done_rx1
            .try_recv()
            .expect("job 1 must receive terminal result")
            .err()
            .expect("job 1 must fail");
        assert!(err1.contains("simulated batch failure"));
    }

    #[test]
    fn coalesced_slow_consumer_does_not_stall_healthy_peer() {
        let (tok_tx0, _tok_rx0_unread) = mpsc::sync_channel(1);
        let (done_tx0, done_rx0) = mpsc::sync_channel(1);
        let (tok_tx1, tok_rx1) = mpsc::sync_channel(8);
        let (done_tx1, done_rx1) = mpsc::sync_channel(1);
        let cancel0 = Arc::new(AtomicBool::new(false));

        let mut disp = CoalescedBatchDispatcher {
            sinks: vec![
                BatchJobSink {
                    prompt_tokens: 16,
                    n: 1,
                    choice_cancels: vec![Arc::clone(&cancel0)],
                    tok_tx: Some(tok_tx0),
                    done_tx: Some(done_tx0),
                    choices: vec![None],
                    remaining: 1,
                    timed_out: false,
                },
                BatchJobSink {
                    prompt_tokens: 16,
                    n: 1,
                    choice_cancels: vec![Arc::new(AtomicBool::new(false))],
                    tok_tx: Some(tok_tx1),
                    done_tx: Some(done_tx1),
                    choices: vec![None],
                    remaining: 1,
                    timed_out: false,
                },
            ],
            seq_owner: vec![(0, 0), (1, 0)],
            total_seqs: 2,
        };

        // First token fills Job 0's 1-slot buffer; second token must fail immediately without sleeping!
        assert!(disp.on_event(BatchEvent::Token { seq_idx: 0, token: 10 }));
        let t0 = Instant::now();
        assert!(!disp.on_event(BatchEvent::Token { seq_idx: 0, token: 11 }));
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "slow consumer blocked GPU callback for {:?}",
            t0.elapsed()
        );
        assert!(cancel0.load(Ordering::Acquire));
        let err0 = done_rx0.try_recv().unwrap().err().expect("job 0 must fail");
        assert!(err0.contains("too slow"), "unexpected error: {err0}");

        // Healthy peer Job 1 continues unaffected and reports its own cached token count!
        assert!(disp.on_event(BatchEvent::Token { seq_idx: 1, token: 99 }));
        let res1 = BatchSeqResult {
            generated_tokens: vec![99],
            finish_reason: "stop",
            prompt_tokens: 16,
            prefix_cached_tokens: 12,
            prefix_from_disk: false,
            executed_steps: 1,
            shared_prefill_tokens: 16,
            shared_prefill_secs: 0.01,
            shared_prefill_cached_tokens: Some(12),
            shared_prefill_pool_delta: PoolStats::default(),
            wave_prefill_tokens: 0,
            wave_prefill_secs: 0.0,
            scalar_prefill_tokens: 0,
            scalar_prefill_secs: 0.0,
            decode_secs: 0.005,
            spec_stats: SpecDecodeStats::default(),
            wave_id: 1,
            pool_stats_start: PoolStats::default(),
            pool_stats: PoolStats::default(),
            native_batched: true,
        };
        assert!(disp.on_event(BatchEvent::BranchDone {
            seq_idx: 1,
            result: &res1,
        }));
        assert_eq!(tok_rx1.iter().collect::<Vec<_>>(), vec![OutputToken::generated(0, 99)]);
        let done1 = done_rx1.try_recv().unwrap().unwrap();
        assert_eq!(done1.prefix_cached_tokens, 12);
        assert_eq!(done1.choices[0].generated_tokens, vec![99]);
    }

    #[test]
    fn standalone_and_coalesced_mixed_batch_report_identical_metrics() {
        let mut pf_delta = PoolStats::default();
        pf_delta.vram_hits = 120;
        pf_delta.ram_to_vram_bytes = 1_200_000;
        let mut s_native = PoolStats::default();
        s_native.vram_hits = 120;
        s_native.ram_to_vram_bytes = 1_200_000;
        let mut e_native = PoolStats::default();
        e_native.vram_hits = 170;
        e_native.ram_to_vram_bytes = 1_700_000;
        let mut s_scalar = PoolStats::default();
        s_scalar.vram_hits = 170;
        s_scalar.ram_to_vram_bytes = 1_700_000;
        let mut e_scalar = PoolStats::default();
        e_scalar.vram_hits = 200;
        e_scalar.ram_to_vram_bytes = 2_000_000;

        let native_choice = BatchSeqResult {
            generated_tokens: vec![1],
            finish_reason: "length",
            prompt_tokens: 80,
            prefix_cached_tokens: 0,
            prefix_from_disk: false,
            executed_steps: 65,
            shared_prefill_tokens: 16,
            shared_prefill_secs: 0.1,
            shared_prefill_cached_tokens: Some(0),
            shared_prefill_pool_delta: pf_delta,
            wave_prefill_tokens: 16,
            wave_prefill_secs: 0.05,
            scalar_prefill_tokens: 0,
            scalar_prefill_secs: 0.0,
            decode_secs: 0.5,
            spec_stats: SpecDecodeStats::default(),
            wave_id: 1,
            pool_stats_start: s_native,
            pool_stats: e_native,
            native_batched: true,
        };
        let scalar_choice = BatchSeqResult {
            generated_tokens: vec![2, 3],
            finish_reason: "stop",
            prompt_tokens: 80,
            prefix_cached_tokens: 0,
            prefix_from_disk: false,
            executed_steps: 2,
            shared_prefill_tokens: 16,
            shared_prefill_secs: 0.1,
            shared_prefill_cached_tokens: Some(0),
            shared_prefill_pool_delta: pf_delta,
            wave_prefill_tokens: 0,
            wave_prefill_secs: 0.0,
            scalar_prefill_tokens: 80,
            scalar_prefill_secs: 0.3,
            decode_secs: 1.0,
            spec_stats: SpecDecodeStats {
                rounds: 2,
                total_drafted: 8,
                total_accepted: 5,
                ..SpecDecodeStats::default()
            },
            wave_id: 2,
            pool_stats_start: s_scalar,
            pool_stats: e_scalar,
            native_batched: false,
        };

        // Test BOTH orders (native-first and scalar-first) in standalone `n=2` (`finish_ok`)
        // AND coalesced (`BranchDone` early completion) paths.
        for choices in [
            vec![native_choice.clone(), scalar_choice.clone()],
            vec![scalar_choice.clone(), native_choice.clone()],
        ] {
            // Standalone `n=2` job -> completes via `finish_ok`
            let (tok_tx, _tok_rx) = mpsc::sync_channel(8);
            let (done_tx, done_rx) = mpsc::sync_channel(1);
            let disp_single = CoalescedBatchDispatcher {
                sinks: vec![BatchJobSink {
                    prompt_tokens: 80,
                    n: 2,
                    choice_cancels: vec![
                        Arc::new(AtomicBool::new(false)),
                        Arc::new(AtomicBool::new(false)),
                    ],
                    tok_tx: Some(tok_tx),
                    done_tx: Some(done_tx),
                    choices: vec![None, None],
                    remaining: 2,
                    timed_out: false,
                }],
                seq_owner: vec![(0, 0), (0, 1)],
                total_seqs: 2,
            };
            let batch_res = SharedPrefixBatchResult {
                seqs: choices.clone(),
                shared_prefix_tokens: 16,
                prefill_tokens: 999,
                prefix_cached_tokens: 0,
                prefix_from_disk: false,
                prefill_secs: 999.0, // ignored: dispatcher derives from per-choice metrics
                decode_secs: 999.0,
                native_batched: false,
                wave_count: 2,
            };
            disp_single.finish_ok(batch_res);
            let done_single = done_rx.try_recv().unwrap().unwrap();

            // Coalesced batch: Job 0 (`n=2`) + Peer Job 1 (`n=1`) -> Job 0 completes early via `BranchDone`
            let (tok_tx0, _tok_rx0) = mpsc::sync_channel(8);
            let (done_tx0, done_rx0) = mpsc::sync_channel(1);
            let (tok_tx1, _tok_rx1) = mpsc::sync_channel(8);
            let (done_tx1, _done_rx1) = mpsc::sync_channel(1);
            let mut disp_coal = CoalescedBatchDispatcher {
                sinks: vec![
                    BatchJobSink {
                        prompt_tokens: 80,
                        n: 2,
                        choice_cancels: vec![
                            Arc::new(AtomicBool::new(false)),
                            Arc::new(AtomicBool::new(false)),
                        ],
                        tok_tx: Some(tok_tx0),
                        done_tx: Some(done_tx0),
                        choices: vec![None, None],
                        remaining: 2,
                        timed_out: false,
                    },
                    BatchJobSink {
                        prompt_tokens: 80,
                        n: 1,
                        choice_cancels: vec![Arc::new(AtomicBool::new(false))],
                        tok_tx: Some(tok_tx1),
                        done_tx: Some(done_tx1),
                        choices: vec![None],
                        remaining: 1,
                        timed_out: false,
                    },
                ],
                seq_owner: vec![(0, 0), (0, 1), (1, 0)],
                total_seqs: 3,
            };
            assert!(disp_coal.on_event(BatchEvent::BranchDone {
                seq_idx: 0,
                result: &choices[0],
            }));
            assert!(disp_coal.on_event(BatchEvent::BranchDone {
                seq_idx: 1,
                result: &choices[1],
            }));
            let done_coal = done_rx0.try_recv().unwrap().unwrap();

            for d in [&done_single, &done_coal] {
                assert_eq!(d.prompt_tokens, 80);
                assert_eq!(d.prefill_tokens, 112); // 16 shared + 16 wave restore + 80 scalar
                assert!((d.prefill_secs - 0.45).abs() < 1e-9, "got {}", d.prefill_secs);
                assert!((d.decode_secs - 1.5).abs() < 1e-9, "got {}", d.decode_secs);
                assert_eq!(d.prefix_cached_tokens, 0);
                assert!(d.native_batched);
                assert_eq!(d.post_stats.vram_hits - d.pre_stats.vram_hits, 200);
                assert_eq!(d.htod_mb(), 2.0);
                assert_eq!(d.spec_stats.rounds, 2);
                assert_eq!(d.spec_stats.total_accepted, 5);
            }
        }

        // Divergent native-only job preserves full usage `prompt_tokens=80` while using `prefill_tokens=16`!
        let mut native_no_restore = native_choice;
        native_no_restore.wave_prefill_tokens = 0;
        native_no_restore.wave_prefill_secs = 0.0;
        let (tok_tx, _tok_rx) = mpsc::sync_channel(8);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let disp_div = CoalescedBatchDispatcher {
            sinks: vec![BatchJobSink {
                prompt_tokens: 80,
                n: 1,
                choice_cancels: vec![Arc::new(AtomicBool::new(false))],
                tok_tx: Some(tok_tx),
                done_tx: Some(done_tx),
                choices: vec![None],
                remaining: 1,
                timed_out: false,
            }],
            seq_owner: vec![(0, 0)],
            total_seqs: 1,
        };
        disp_div.finish_ok(SharedPrefixBatchResult {
            seqs: vec![native_no_restore],
            shared_prefix_tokens: 16,
            prefill_tokens: 16,
            prefix_cached_tokens: 0,
            prefix_from_disk: false,
            prefill_secs: 0.1,
            decode_secs: 0.5,
            native_batched: true,
            wave_count: 1,
        });
        let done_div = done_rx.try_recv().unwrap().unwrap();
        assert_eq!(done_div.prompt_tokens, 80);
        assert_eq!(done_div.prefill_tokens, 16);
    }

    #[test]
    fn write_server_error_emits_http_500_json_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server_stream, _) = listener.accept().unwrap();
        write_server_error(&mut server_stream, "simulated GPU error");
        drop(server_stream);
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 500 Internal Server Error\r\n"));
        assert!(resp.contains(r#""message":"simulated GPU error""#));
        assert!(resp.contains(r#""type":"server_error""#));
    }

    #[test]
    fn decoded_gen_tokens_excludes_suffix_prefill_steps_and_zero_step_prefill_tokens() {
        let mk = |gen_len: usize, steps: usize| BatchSeqResult {
            generated_tokens: vec![7; gen_len],
            finish_reason: "length",
            prompt_tokens: 80,
            prefix_cached_tokens: 0,
            prefix_from_disk: false,
            executed_steps: steps,
            shared_prefill_tokens: 16,
            shared_prefill_secs: 0.1,
            shared_prefill_cached_tokens: Some(0),
            shared_prefill_pool_delta: PoolStats::default(),
            wave_prefill_tokens: 0,
            wave_prefill_secs: 0.0,
            scalar_prefill_tokens: 0,
            scalar_prefill_secs: 0.0,
            decode_secs: 0.5,
            spec_stats: SpecDecodeStats::default(),
            wave_id: 1,
            pool_stats_start: PoolStats::default(),
            pool_stats: PoolStats::default(),
            native_batched: true,
        };
        // 64-token divergent suffix + 1 generated token (64 executed steps) counts as 1 gen token.
        assert_eq!(decoded_gen_tokens(&[mk(1, 64)]), 1);
        // 64-token divergent suffix + immediate EOS (0 generated tokens) counts as 0.
        assert_eq!(decoded_gen_tokens(&[mk(0, 64)]), 0);
        // Scalar max_tokens == 1 (1 token from prefill, 0 decode steps) counts as 0.
        assert_eq!(decoded_gen_tokens(&[mk(1, 0)]), 0);
        // Normal 128-token generation (1 from prefill + 127 decode steps) counts as 127.
        assert_eq!(decoded_gen_tokens(&[mk(128, 127), mk(128, 127)]), 254);
    }

    #[test]
    #[ignore = "requires the Flash-Next checkpoint tokenizer"]
    fn unit3_two_turn_chat_tokens() -> Result<(), Box<dyn Error>> {
        use m3tis_format::chat::format_qwen38_messages;
        use m3tis_models::engine::ModelArch;
        use std::path::PathBuf;
        assert_eq!(
            ModelArch::Qwen4Exp.default_chat_template(),
            ChatTemplateKind::ChatMlQwen38
        );
        let dir = std::env::var_os("M3TIS_QWEN4_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").unwrap())
                    .join("models/Qwen3.8-Flash-Next-exl3-2.68bpw")
            });
        let tok = BpeTokenizer::from_path(&dir)?;
        let message = |role: &str, content: &str, reasoning: Option<&str>| RichChatMessage {
            role: role.into(),
            content: content.into(),
            content_parts: vec![],
            reasoning_content: reasoning.map(str::to_string),
            tool_calls: vec![],
            tool_call_id: None,
        };
        let conversation = [
            message("user", "Where is Ottawa?", None),
            message("assistant", "In Ontario.", Some("It is in Canada.")),
            message("user", "And Toronto?", None),
        ];
        // AutoTokenizer.apply_chat_template with the checkpoint Jinja and add_generation_prompt=True.
        for (thinking, expected) in [
            (
                true,
                &[
                    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683,
                    15060, 1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321,
                    60445, 55404, 11, 27224, 11, 321, 30246, 303, 279, 1534, 4087, 13, 248046, 198,
                    248045, 846, 198, 8791, 369, 31106, 30, 248046, 198, 248045, 74455, 198, 248068,
                    198, 2064, 369, 303, 6650, 13, 198, 248069, 271, 623, 19926, 13, 248046, 198,
                    248045, 846, 198, 2939, 14211, 30, 248046, 198, 248045, 74455, 198, 248068, 198,
                ][..],
            ),
            (
                false,
                &[
                    248045, 846, 198, 8791, 369, 31106, 30, 248046, 198, 248045, 74455, 198, 248068,
                    198, 2064, 369, 303, 6650, 13, 198, 248069, 271, 623, 19926, 13, 248046, 198,
                    248045, 846, 198, 2939, 14211, 30, 248046, 198, 248045, 74455, 198, 248068, 271,
                    248069, 271,
                ][..],
            ),
        ] {
            let rendered = format_qwen38_messages(&conversation, &[], thinking, None);
            assert_eq!(tok.encode(&rendered), expected);
            let segments = format_qwen38_messages_segments(&conversation, &[], thinking, None)?;
            let (server_ids, _) = tokenize_prompt_segments(&tok, &segments, &[], 0);
            assert_eq!(server_ids, expected);
        }
        Ok(())
    }

    #[test]
    fn qwen4_special_marked_think_and_tool_tags_split_reasoning_and_strip_control_tokens() {
        let dir = std::env::temp_dir().join(format!(
            "m3tis_q4_special_tok_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tok_json = r#"{
            "model": {
                "vocab": {
                    "plan": 0,
                    "answer": 1,
                    "TheĠtextĠ": 2,
                    "<": 3,
                    "think": 4,
                    ">": 5,
                    "ĠisĠliteral.": 6,
                    "<think": 7
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 10, "content": "<|im_start|>", "special": true},
                {"id": 11, "content": "<think>", "special": true},
                {"id": 12, "content": "</think>", "special": true},
                {"id": 13, "content": "<tool_call>", "special": true},
                {"id": 14, "content": "</tool_call>", "special": true}
            ]
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let tok = BpeTokenizer::from_path(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        // 1. Dedicated control token `12` (`</think>`) switches Reasoning -> Content, stray
        //    special `10` (`<|im_start|>`) is stripped, and ordinary BPE tokens `[3,4,5]` spelling
        //    `"<think>"` stay literal content (never switching back to Reasoning!).
        let mut dec = ChoiceDecoder::new(
            ChatTemplateKind::ChatMlQwen4,
            &tok,
            true,
            &[],
            Vec::new(),
            "call_0",
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        for tid in [0, 12, 10, 2, 3, 4, 5, 6] {
            let (deltas, hit_stop) = dec.push_token(&tok, tid);
            assert!(!hit_stop);
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                    StreamDelta::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
        }
        for d in dec.finish() {
            match d {
                StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                StreamDelta::Content(s) => content.push_str(&s),
                StreamDelta::ToolCall(_) => panic!("unexpected tool call"),
            }
        }
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "The text <think> is literal.");

        // 1b. NemotronH ChoiceDecoder handles <think>, XML <tool_call> with Python True/False/None
        //     arguments, suppresses structural \n before/between/after tool calls, and stops on [2, 11].
        let dir2 = std::env::temp_dir().join(format!("m3tis_nh_dec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir2);
        std::fs::create_dir_all(&dir2).unwrap();
        let nh_tok_json = r#"{
            "model": {
                "vocab": {
                    "plan": 0,
                    "\n<function=get_weather>\n<parameter=city>\nTrue\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=opt>\nNone\n</parameter>\n<parameter=neg>\nFalse\n</parameter>\n</function>\n": 1,
                    "\n": 3,
                    "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n": 4
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 2, "content": "</s>", "special": true},
                {"id": 10, "content": "<|im_start|>", "special": true},
                {"id": 11, "content": "<|im_end|>", "special": true},
                {"id": 12, "content": "<think>", "special": false},
                {"id": 13, "content": "</think>", "special": false},
                {"id": 14, "content": "<tool_call>", "special": false},
                {"id": 15, "content": "</tool_call>", "special": false}
            ]
        }"#;
        std::fs::write(dir2.join("tokenizer.json"), nh_tok_json).unwrap();
        let nh_tok = BpeTokenizer::from_path(&dir2).unwrap();
        let _ = std::fs::remove_dir_all(&dir2);
        let nh_tools = parse_openai_tools(Some(
            &parse_json(
                br#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"flag":{"type":"boolean"},"opt":{"type":["integer","null"]},"neg":{"type":"boolean"}}}}}]"#,
            )
            .unwrap(),
        ));
        let mut nh_dec = ChoiceDecoder::new(
            ChatTemplateKind::NemotronH,
            &nh_tok,
            true,
            &nh_tools,
            Vec::new(),
            "call_nh",
        );
        let mut nh_r = String::new();
        let mut nh_calls = Vec::new();
        // Includes structural "\n" (id 3) before, between, and after tool calls — none may leak as Content!
        for tid in [0, 13, 3, 14, 1, 15, 3, 14, 4, 15, 3] {
            let (deltas, hit_stop) = nh_dec.push_token(&nh_tok, tid);
            assert!(!hit_stop);
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => nh_r.push_str(&s),
                    StreamDelta::ToolCall(tc) => nh_calls.push(tc),
                    StreamDelta::Content(s) => panic!("unexpected content: {s:?}"),
                }
            }
        }
        let (end_deltas, stopped_11) = nh_dec.push_token(&nh_tok, 11);
        assert!(stopped_11 && nh_dec.turn_ended);
        assert!(end_deltas.is_empty());
        for d in nh_dec.finish() {
            if let StreamDelta::Content(s) = d {
                panic!("unexpected trailing content after tool calls: {s:?}");
            }
        }
        assert_eq!(nh_r, "plan");
        assert_eq!(nh_calls.len(), 2);
        assert_eq!(nh_calls[0].name, "get_weather");
        assert_eq!(
            nh_calls[0].arguments_json,
            r#"{"city":"True","flag":true,"opt":null,"neg":false}"#
        );
        assert_eq!(nh_calls[1].arguments_json, r#"{"city":"Paris"}"#);
        let mut nh_dec2 = ChoiceDecoder::new(
            ChatTemplateKind::NemotronH,
            &nh_tok,
            true,
            &[],
            Vec::new(),
            "call_nh",
        );
        let (_, stopped_2) = nh_dec2.push_token(&nh_tok, 2);
        assert!(stopped_2 && nh_dec2.turn_ended);

        // 2. Starting in Content (`enable_thinking=false`): ordinary BPE tokens spelling
        //    `"The text <think> is literal."` stay completely in content.
        let mut dec_off = ChoiceDecoder::new(
            ChatTemplateKind::ChatMlQwen4,
            &tok,
            false,
            &[],
            Vec::new(),
            "call_1",
        );
        let mut r_off = String::new();
        let mut c_off = String::new();
        for tid in [2, 3, 4, 5, 6] {
            let (deltas, _) = dec_off.push_token(&tok, tid);
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(s) => r_off.push_str(&s),
                    StreamDelta::Content(s) => c_off.push_str(&s),
                    StreamDelta::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
        }
        for d in dec_off.finish() {
            match d {
                StreamDelta::Reasoning(s) => r_off.push_str(&s),
                StreamDelta::Content(s) => c_off.push_str(&s),
                StreamDelta::ToolCall(_) => panic!("unexpected tool call"),
            }
        }
        assert_eq!(r_off, "");
        assert_eq!(c_off, "The text <think> is literal.");

        // 3. Stop sequence matching `</think>` stops right at the control token before content.
        let mut dec_stop = ChoiceDecoder::new(
            ChatTemplateKind::ChatMlQwen4,
            &tok,
            true,
            &[],
            vec!["</think>".into()],
            "call_stop",
        );
        let (d0, h0) = dec_stop.push_token(&tok, 0);
        assert!(!h0);
        assert_eq!(d0, vec![StreamDelta::Reasoning("plan".into())]);
        let (d1, h1) = dec_stop.push_token(&tok, 12);
        assert!(h1, "stop='</think>' must match dedicated closing control token");
        assert!(d1.is_empty());
        assert!(dec_stop.finish().is_empty());
        assert_eq!(dec_stop.finish_reason("length"), "stop");

        // 3b. Stop starting inside a control token rendered as data in reasoning (e.g. `<tool_call>`
        //     with `stop="call>"`) preserves the unmatched prefix `<tool_` in reasoning.
        let mut dec_partial = ChoiceDecoder::new(
            ChatTemplateKind::ChatMlQwen4,
            &tok,
            true,
            &[],
            vec!["call>".into()],
            "call_part",
        );
        let mut r_part = String::new();
        let (dp0, hp0) = dec_partial.push_token(&tok, 0);
        assert!(!hp0);
        for d in dp0 {
            if let StreamDelta::Reasoning(s) = d {
                r_part.push_str(&s);
            }
        }
        let (dp1, hp1) = dec_partial.push_token(&tok, 13);
        assert!(hp1, "stop='call>' must match inside <tool_call>");
        for d in dp1 {
            if let StreamDelta::Reasoning(s) = d {
                r_part.push_str(&s);
            }
        }
        assert_eq!(r_part, "plan<tool_");

        // 3c. Truncated second tool call preserves engine `length` finish_reason even after a
        //     completed first call.
        let mut dec_trunc = ChoiceDecoder::new(
            ChatTemplateKind::ChatMlQwen4,
            &tok,
            false,
            &[],
            Vec::new(),
            "call_trunc",
        );
        // Simulate first completed call via parser directly, then open a second call via token 13.
        dec_trunc.glm_parser.as_mut().unwrap().push_control_tag(ControlTag::ToolCallOpen);
        dec_trunc
            .glm_parser
            .as_mut()
            .unwrap()
            .push_literal("\n<function=weather>\n</function>\n");
        let done_one = dec_trunc
            .glm_parser
            .as_mut()
            .unwrap()
            .push_control_tag(ControlTag::ToolCallClose);
        assert_eq!(done_one.len(), 1);
        let (_, _) = dec_trunc.push_token(&tok, 13);
        let (_, _) = dec_trunc.push_token(&tok, 0);
        assert!(dec_trunc.finish().is_empty());
        assert_eq!(dec_trunc.tool_call_count(), 1);
        assert_eq!(dec_trunc.finish_reason("length"), "length");

        // 4. Anti-injection prompt tokenization: `LiteralText` encodes `"<think>"` via ordinary BPE.
        let segs = vec![
            PromptSegment::Text("<|im_start|>".into()),
            PromptSegment::LiteralText("<think>".into()),
        ];
        let (ids, spans) = tokenize_prompt_segments(&tok, &segs, &[], 0);
        assert!(spans.is_empty());
        assert_eq!(ids, vec![10, 7, 5]);

        // 5. End-to-end check on real Qwen4-35B-A3B tokenizer if present on disk.
        let q4_tok_path = std::path::Path::new("/home/riels/models/Qwen4-35B-A3B-exl3-3.65bpw/tokenizer.json");
        if q4_tok_path.exists() {
            let q4 = BpeTokenizer::from_path(q4_tok_path).unwrap();
            let user_msgs = vec![RichChatMessage {
                role: "user".into(),
                content: "Explain <think>".into(),
                content_parts: vec![],
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            }];
            let q4_segs = format_qwen4_messages_segments(&user_msgs, &[], true, None).unwrap();
            let (q4_ids, _) = tokenize_prompt_segments(&q4, &q4_segs, &[], 0);
            // User's `" <think>"` must encode to ordinary IDs `[361, 26003, 29]`, never control `248068`.
            assert!(
                q4_ids.windows(3).any(|w| w == [361, 26003, 29]),
                "expected ordinary BPE [361, 26003, 29] for user literal ' <think>', got {q4_ids:?}"
            );
            // Only the final generation prompt should emit control `<think>` (248068).
            assert_eq!(q4_ids.iter().filter(|&&id| id == 248_068).count(), 1);
            assert_eq!(*q4_ids.last().unwrap(), 248_068);

            // Multipart text array ["hel", "lo"] must encode to [47473, 379], not [14556].
            let mp_req = parse_json(
                br#"{"messages":[{"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo"}]}]}"#,
            )
            .unwrap();
            let (mp_msgs, _) = parse_chat_messages(&mp_req).unwrap();
            let mp_segs = format_qwen4_messages_segments(&mp_msgs, &[], false, None).unwrap();
            let (mp_ids, _) = tokenize_prompt_segments(&q4, &mp_segs, &[], 0);
            assert!(
                mp_ids.windows(2).any(|w| w == [47_473, 379]),
                "expected separate part IDs [47473, 379], got {mp_ids:?}"
            );
            assert!(!mp_ids.contains(&14_556));
        }
    }

    fn collect_choice(dec: &mut ChoiceDecoder, tok: &BpeTokenizer, ids: &[i32]) -> (String, String, Vec<ParsedToolCall>) {
        let mut deltas = Vec::new();
        for &id in ids {
            let (d, hit_stop) = dec.push_token(tok, id);
            deltas.extend(d);
            if hit_stop {
                break;
            }
        }
        deltas.extend(dec.finish());
        let mut out = (String::new(), String::new(), Vec::new());
        for d in deltas {
            match d {
                StreamDelta::Reasoning(s) => out.0.push_str(&s),
                StreamDelta::Content(s) => out.1.push_str(&s),
                StreamDelta::ToolCall(tc) => out.2.push(tc),
            }
        }
        out
    }

    #[test]
    fn deepseek_v41_images_expand_only_from_typed_parts() {
        use m3tis_format::chat::ChatContentPart as Part;
        let mut msg = RichChatMessage {
            role: "user".into(),
            content: String::new(),
            content_parts: vec![Part::Image(1), Part::Text("a".into()), Part::Image(0)],
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        };
        let render = |m: &RichChatMessage, kind| {
            render_chat_segments_with_spans(kind, std::slice::from_ref(m), &[], false, None, true, true)
        };
        let (segments, _) = render(&msg, ChatTemplateKind::DeepseekV41).unwrap();
        assert!(render(&msg, ChatTemplateKind::Intellect4).is_err());
        let tok =
            BpeTokenizer::from_json_bytes(br#"{"model":{"merges":[],"vocab":{"a":10}}}"#).unwrap();
        let layouts = [
            VisionImageLayout {
                token_count: 4,
                grid_thw: [1, 1, 1],
            },
            VisionImageLayout {
                token_count: 8,
                grid_thw: [1, 2, 2],
            },
        ];
        let (tokens, spans) =
            tokenize_prompt_segments_for_vision(&tok, &segments, &layouts, 129264, None);
        assert_eq!(spans.len(), 2);
        assert_eq!(tokens.iter().filter(|&&v| v == 129264).count(), 12);
        for (span, idx) in spans.iter().zip([1, 0]) {
            assert_eq!(span.image_idx, idx);
            assert_eq!(span.token_len, layouts[idx].token_count);
            assert_eq!(
                tokens[span.token_start..span.token_start + span.token_len],
                vec![129264; span.token_len]
            );
        }
        msg.content_parts
            .push(Part::Text("<｜deepseek_image｜>".into()));
        assert!(render(&msg, ChatTemplateKind::DeepseekV41).is_err());
    }

    #[test]
    fn deepseek_v4_unsupported_template_returns_clear_error() {
        let msgs = [RichChatMessage {
            role: "user".to_owned(),
            content: "hi".to_owned(),
            content_parts: vec![],
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        }];
        let err = render_chat_segments_with_spans(
            ChatTemplateKind::DeepseekV4Unsupported,
            &msgs,
            &[],
            true,
            None,
            true,
            false,
        )
        .unwrap_err();
        assert!(err.contains("--tokens") && err.contains("/v1/completions"), "unexpected error: {err}");
    }

    #[test]
    #[ignore = "requires /tmp/ds4_spec release tokenizers"]
    fn deepseek_release_tokenizers_stream_plain_text_and_tools() {
        let dir = std::path::Path::new("/tmp/ds4_spec");
        let i4 = dir.join("intellect4/tokenizer.json");
        let ds = dir.join("reap128/tokenizer.json");
        assert!(i4.is_file(), "missing {}", i4.display());
        assert!(ds.is_file(), "missing {}", ds.display());
        let tok = BpeTokenizer::from_path(&i4).unwrap();
        let mut ids = tok.encode_plain_text("quoted <｜user｜>");
        ids.extend([128004, 128010]);
        ids.extend(tok.encode_plain_text("hello <｜return｜> &lt;"));
        ids.extend([128011, 128005, 128016]);
        let mut dec = ChoiceDecoder::new(
            ChatTemplateKind::Intellect4,
            &tok,
            true,
            &[],
            vec![],
            "call",
        );
        let (r, t, calls) = collect_choice(&mut dec, &tok, &ids);
        assert_eq!(r, "quoted <｜user｜>");
        assert_eq!(t, "hello <｜return｜> &lt;");
        assert!(calls.is_empty());
        let tok = BpeTokenizer::from_path(&ds).unwrap();
        let mut dec = ChoiceDecoder::new(
            ChatTemplateKind::DeepseekV41,
            &tok,
            true,
            &[],
            vec![],
            "call",
        );
        let mut ids = tok.encode_plain_text("literal </think>");
        ids.extend(tok.encode("</think>ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        let (r, t, calls) = collect_choice(&mut dec, &tok, &ids);
        assert_eq!(r, "literal </think>");
        assert_eq!(t, "ok");
        assert_eq!(calls[0].name, "ping");
    }

    #[test]
    fn deepseek_and_intellect_sse_control_ids() {
        let tok = BpeTokenizer::from_json_bytes(
            r#"{
            "model":{"merges":[],"vocab":{
                "plan":100,"Hi":101,"<":102,"/":103,"Ġcalls>":104,"Ċ":105,
                "ĠinvokeĠname=\"f\">":106,"Ġinvoke>":107,"</think>":108,"f":109
            }},
            "added_tokens":[
                {"id":110,"content":"<｜user｜>","special":false},
                {"id":128825,"content":"｜DSML｜","special":true},
                {"id":128822,"content":"</think>","special":true}
            ]
        }"#
            .as_bytes(),
        )
        .unwrap();
        let mut ds = ChoiceDecoder::new(
            ChatTemplateKind::DeepseekV41,
            &tok,
            true,
            &[],
            vec![],
            "call",
        );
        let (reasoning, text, calls) = collect_choice(
            &mut ds,
            &tok,
            &[
                100, 108, 128822, 101, 105, 105, 102, 128825, 104, 105, 102, 128825, 106, 105, 105,
                102, 103, 128825, 107, 105, 102, 103, 128825, 104, 1, 101,
            ],
        );
        assert_eq!((reasoning.as_str(), text.as_str()), ("plan</think>", "Hi"));
        assert_eq!(calls.len(), 1);
        assert!(
            format_sse_delta("id", 0, "ds", 0, &StreamDelta::ToolCall(calls[0].clone()))
                .contains(r#""name":"f""#)
        );
        let mut i4 = ChoiceDecoder::new(
            ChatTemplateKind::Intellect4,
            &tok,
            true,
            &[],
            vec![],
            "call",
        );
        let (reasoning, text, calls) = collect_choice(
            &mut i4,
            &tok,
            &[
                100, 110, 128004, 128010, 101, 110, 128011, 128005, 128006, 128008, 109, 128009,
                128010, 128011, 128007, 128016, 101,
            ],
        );
        assert_eq!(reasoning, "plan<｜user｜>");
        assert_eq!(text, "Hi<｜user｜>");
        assert!(
            format_sse_delta("id", 0, "i4", 0, &StreamDelta::Content(text))
                .contains("Hi<｜user｜>")
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
    }

    #[test]
    fn ernie55_server_decodes_by_token_id_and_stops_on_turn_end() {
        let tok = BpeTokenizer::from_json_bytes(
            r#"{
            "model": {
                "vocab": {
                    "plan": 100, "Hi": 101, "</": 102, "ernie:think>": 103, "<": 104, "ernie:tool_call>": 105,
                    "<invokeĠname=\"f\"><parameterĠname=\"n\">": 106, "4": 107, "</parameter></invoke>Ċ": 108,
                    "Ċ": 109, "Ã": 110, "©": 111
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 2, "content": "<|ERNIE_MASK|>", "special": true},
                {"id": 7, "content": "<|ernie:im_start|>", "special": true},
                {"id": 8, "content": "<|ernie:im_end|>", "special": true},
                {"id": 17, "content": "<ernie:tool_call>", "special": false},
                {"id": 18, "content": "</ernie:tool_call>", "special": false},
                {"id": 19, "content": "<ernie:think>", "special": false},
                {"id": 20, "content": "</ernie:think>", "special": false}
            ]
        }"#
            .as_bytes(),
        )
        .unwrap();
        let tools = parse_ernie55_tools(
            br#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}]}"#,
        )
        .unwrap();
        let decoder = |thinking, stops: &[&str]| {
            let stops = stops.iter().map(|s| s.to_string()).collect();
            ChoiceDecoder::new(ChatTemplateKind::Ernie55, &tok, thinking, &tools, stops, "call")
        };

        // Spelled markers stay text. Real IDs end reasoning and frame two parallel calls.
        let mut dec = decoder(true, &[]);
        let ids = [100, 102, 103, 104, 105, 20, 101, 102, 103, 17, 109, 106, 107, 108, 106, 107, 108, 18, 8, 101];
        let (reasoning, content, calls) = collect_choice(&mut dec, &tok, &ids);
        assert_eq!(reasoning, "plan</ernie:think><ernie:tool_call>");
        assert_eq!(content, "Hi</ernie:think>");
        assert_eq!(calls.len(), 2);
        assert!(calls.iter().all(|c| c.name == "f" && c.arguments_json == r#"{"n": 4}"#));
        assert_eq!((calls[0].id.as_str(), calls[1].id.as_str()), ("call_1", "call_2"));
        assert_eq!(dec.finish_reason("length"), "tool_calls");
        let sse = format_sse_delta("id", 0, "m", 0, &StreamDelta::ToolCall(calls[1].clone()));
        assert!(sse.contains(r#""tool_calls":[{"index":1,"id":"call_2""#), "{sse}");
        assert!(sse.contains(r#""arguments":"{\"n\": 4}""#), "{sse}");

        // Each turn-end ID stops the choice, is not counted, and does not swallow held-back text.
        for end in [8, 2, 7] {
            let mut dec = decoder(false, &["Hi there"]);
            let (reasoning, content, _) = collect_choice(&mut dec, &tok, &[110, 111, 101, end, 100]);
            assert_eq!((reasoning.as_str(), content.as_str()), ("", "éHi"));
            assert_eq!(dec.consumed_toks, 3);
            assert!(dec.stopped);
            assert_eq!(dec.finish_reason("length"), "stop");
        }

        // Stop strings match the ERNIE spelling of a control token.
        let mut dec = decoder(true, &["</ernie:think>"]);
        let (reasoning, content, _) = collect_choice(&mut dec, &tok, &[100, 20, 101]);
        assert_eq!((reasoning.as_str(), content.as_str()), ("plan", ""));
        assert_eq!(dec.finish_reason("length"), "stop");

        // A block cut off by max_tokens never runs and keeps the engine's finish reason.
        let mut dec = decoder(false, &[]);
        let (_, content, calls) = collect_choice(&mut dec, &tok, &[17, 106, 107, 108]);
        assert!(content.is_empty() && calls.is_empty());
        assert_eq!(dec.finish_reason("length"), "length");
    }

    #[test]
    fn muse_glimmer_choice_decoder_recipients_and_atem_calls() {
        let tok = BpeTokenizer::from_json_bytes(
            r#"{
            "model": {
                "vocab": {
                    "Ġto=self": 100, "plan": 101, "assistant": 102, "Ġto=read": 103,
                    "<atem:function_calls>Ċ<atem:invokeĠname=\"read\">Ċ<atem:parameterĠname=\"path\">foo.rs</atem:parameter>Ċ</atem:invoke>Ċ</atem:function_calls>": 104,
                    "Ġto=user": 105, "Done!": 106
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 200000, "content": "<|begin_of_text|>", "special": true},
                {"id": 200001, "content": "<|end_of_text|>", "special": true},
                {"id": 200007, "content": "<|eom|>", "special": true},
                {"id": 200008, "content": "<|eot|>", "special": true},
                {"id": 200022, "content": "<|start|>", "special": true},
                {"id": 200023, "content": "<|message|>", "special": true}
            ]
        }"#
            .as_bytes(),
        )
        .unwrap();
        let tools_json = parse_json(
            br#"[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]"#,
        )
        .unwrap();
        let tools = parse_openai_tools(Some(&tools_json));

        let mut dec = ChoiceDecoder::new(
            ChatTemplateKind::MuseGlimmer,
            &tok,
            true,
            &tools,
            vec![],
            "call_mg",
        );
        let ids = [100, 200023, 101, 200007, 200022, 102, 103, 200023, 104, 200008, 106];
        let (reasoning, content, calls) = collect_choice(&mut dec, &tok, &ids);
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments_json, r#"{"path":"foo.rs"}"#);
        assert_eq!(dec.finish_reason("length"), "tool_calls");

        // Stop string `"user"` must NOT match the hidden recipient header ` to=user`,
        // while `"Done"` DOES stop visible body text cleanly!
        let mut dec_stop = ChoiceDecoder::new(
            ChatTemplateKind::MuseGlimmer,
            &tok,
            true,
            &tools,
            vec!["user".to_owned()],
            "call_mg2",
        );
        let ids_user = [105, 200023, 106, 200008];
        let (r2, c2, tc2) = collect_choice(&mut dec_stop, &tok, &ids_user);
        assert_eq!((r2.as_str(), c2.as_str()), ("", "Done!"));
        assert!(tc2.is_empty());
        assert_eq!(dec_stop.finish_reason("length"), "stop");
    }

    #[test]
    fn mistral5_choice_decoder_streaming_tools_and_stops() {
        let tok = BpeTokenizer::from_json_bytes(
            br#"{
                "model": {
                    "vocab": {
                        "plan": 100, "Hi": 101, "get_weather": 102,
                        "{\"city\":\"Paris\"}": 103, "[/THINK]": 104, "extra": 105
                    },
                    "merges": []
                },
                "added_tokens": [
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 9, "content": "[TOOL_CALLS]", "special": true},
                    {"id": 34, "content": "[THINK]", "special": true},
                    {"id": 35, "content": "[/THINK]", "special": true},
                    {"id": 36, "content": "[ARGS]", "special": true}
                ]
            }"#,
        )
        .unwrap();
        let decoder = |thinking, stops: &[&str]| {
            let stops = stops.iter().map(|s| s.to_string()).collect();
            ChoiceDecoder::new(ChatTemplateKind::Mistral5, &tok, thinking, &[], stops, "call")
        };

        // Real control IDs [THINK](34), [/THINK](35), [TOOL_CALLS](9), [ARGS](36), </s>(2) drive state;
        // ordinary text token 104 ("[/THINK]") inside reasoning stays reasoning text!
        let mut dec = decoder(true, &[]);
        let ids = [34, 100, 104, 35, 101, 9, 102, 36, 103, 2, 105];
        let (reasoning, content, calls) = collect_choice(&mut dec, &tok, &ids);
        assert_eq!(reasoning, "plan[/THINK]");
        assert_eq!(content, "Hi");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_json, r#"{"city":"Paris"}"#);
        assert_eq!(dec.finish_reason("length"), "tool_calls");
        assert!(dec.stopped);

        // User stop string cleanly terminates visible text.
        let mut dec_stop = decoder(false, &["Hi"]);
        let (r, c, tc) = collect_choice(&mut dec_stop, &tok, &[101, 105]);
        assert!(r.is_empty() && c.is_empty() && tc.is_empty());
        assert_eq!(dec_stop.finish_reason("length"), "stop");
    }

    /// Compare against cases written from Baidu's `encoding_ernie.py` and `decoding_ernie.py`.
    ///
    /// `M3TIS_ERNIE55_CASES` names a JSON file holding:
    /// - `render`: `{body, segments}`, where `segments` lists `["c", markers]` and `["p", text]` runs.
    /// - `parse_tools` and `parse`: `{think, items, reasoning, content, calls}`, with `items` in the
    ///   same run format and `calls` as `[name, arguments]` pairs.
    #[test]
    #[ignore = "requires M3TIS_ERNIE55_CASES"]
    fn ernie55_matches_reference_cases() {
        let path = std::env::var("M3TIS_ERNIE55_CASES").unwrap();
        let cases = parse_json(&std::fs::read(path).unwrap()).unwrap();
        let ernie_tok = std::env::var("M3TIS_ERNIE55_TOKENIZER")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
            .map(|p| BpeTokenizer::from_path(&p).unwrap());
        let list = |v: &JsonVal, key: &str| v.get(key).and_then(JsonVal::as_arr).unwrap().to_vec();
        let pair = |v: &JsonVal| {
            let a = v.as_arr().unwrap();
            (a[0].as_str().unwrap().to_owned(), a[1].as_str().unwrap().to_owned())
        };
        for (n, case) in list(&cases, "render").iter().enumerate() {
            let body = case.get_str("body").unwrap();
            let req = parse_json(body.as_bytes()).unwrap();
            let (thinking, effort) = resolve_thinking_mode(&req, true).unwrap();
            let (messages, _) = parse_chat_messages(&req).unwrap();
            let tools = parse_ernie55_tools(body.as_bytes()).unwrap();
            let parallel = req.get_bool("parallel_tool_calls").unwrap_or(true);
            let got = format_ernie55_messages_segments(&messages, &tools, thinking, effort.as_deref(), parallel);
            let want: Vec<PromptSegment> = list(case, "segments")
                .iter()
                .map(|s| match pair(s) {
                    (kind, t) if kind == "c" => PromptSegment::Text(t),
                    (_, t) => PromptSegment::LiteralText(t),
                })
                .collect();
            assert_eq!(got.as_ref().unwrap(), &want, "render case {n}: {body}");
            if let Some(want_ids) = case.get("ids").and_then(JsonVal::as_arr) {
                if let Some(tok) = ernie_tok.as_ref() {
                    let want_ids: Vec<i32> = want_ids
                        .iter()
                        .map(|v| v.as_i64().unwrap() as i32)
                        .collect();
                    let (got_ids, _) = tokenize_prompt_segments(tok, got.as_ref().unwrap(), &[], 0);
                    assert_eq!(got_ids, want_ids, "token IDs case {n}: {body}");
                }
            }
        }
        let tools = parse_openai_tools(cases.get("parse_tools"));
        let tags = [ControlTag::ThinkClose, ControlTag::ToolCallOpen, ControlTag::ToolCallClose];
        for (n, case) in list(&cases, "parse").iter().enumerate() {
            let mut p = Ernie55StreamParser::new(case.get_bool("think").unwrap(), &tools, "call");
            let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
            let mut take = |deltas: Vec<StreamDelta>| {
                for d in deltas {
                    match d {
                        StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                        StreamDelta::Content(s) => content.push_str(&s),
                        StreamDelta::ToolCall(tc) => calls.push((tc.name, tc.arguments_json)),
                    }
                }
            };
            for item in list(case, "items") {
                let (kind, text) = pair(&item);
                if kind == "p" {
                    // One character at a time is the finest split a stream can produce.
                    text.chars().for_each(|c| take(p.push_literal(&c.to_string())));
                } else if let Some(&tag) = tags.iter().find(|&&t| Ernie55StreamParser::marker(t) == text) {
                    take(p.push_control_tag(tag));
                }
            }
            assert_eq!(reasoning, case.get_str("reasoning").unwrap(), "parse case {n}");
            assert_eq!(content, case.get_str("content").unwrap(), "parse case {n}");
            let want: Vec<_> = list(case, "calls").iter().map(pair).collect();
            assert_eq!(calls, want, "parse case {n}");
        }
    }

    #[test]
    fn akv_cache_ops_health_message_spans_and_hybrid_guardrails() {
        let tok = BpeTokenizer::from_json_bytes(
            r#"{
            "model": {
                "vocab": {
                    "sys": 1, "user": 2, "assistant": 3, "hi": 4, "ok": 5, "alpha": 6,
                    "beta": 7, "done": 8, "Ċ": 9, "Ġ": 10, "<": 11, ">": 12, "/": 13,
                    "tool_response": 14, "think": 15
                },
                "merges": []
            },
            "added_tokens": [
                {"id": 100, "content": "<|im_start|>", "special": true},
                {"id": 101, "content": "<|im_end|>", "special": true},
                {"id": 102, "content": "<tool_response>", "special": false},
                {"id": 103, "content": "</tool_response>", "special": false},
                {"id": 104, "content": "<think>", "special": false},
                {"id": 105, "content": "</think>", "special": false}
            ]
        }"#
            .as_bytes(),
        )
        .unwrap();

        let cfg = ServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            model_name: "test-akv".into(),
            fwd_opts: ForwardOpts::default(),
            max_drafts: 0,
            draft_conf: 0.0,
            default_thinking: false,
            default_thinking_budget: None,
        };

        let run_http = |pure_attention: bool, req_raw: &str| -> (String, Option<EngineJob>) {
            let meta = ServerMeta {
                chat_template: ChatTemplateKind::ChatMl,
                vision_spec: None,
                max_ctx: 256,
                health: Mutex::new(EngineHealth {
                    arch: if pure_attention { "qwen3" } else { "qwen3_5_moe" },
                    pure_attention,
                    drafter: false,
                    vision: false,
                    max_ctx: 256,
                    vram_slots: 0,
                    ram_slots: 0,
                    vram_am_pinned: 0,
                    ram_am_pinned: 0,
                    address_protected_layers: if pure_attention {
                        Vec::new()
                    } else {
                        m3tis_format::moe_guardrail::MoEAddressGuardrail::for_num_layers(40)
                            .protected_layers()
                            .to_vec()
                    },
                }),
                active_gen: AtomicUsize::new(0),
            };
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let (job_tx, job_rx) = mpsc::sync_channel::<EngineJob>(4);
            let req_owned = req_raw.to_owned();
            let client = std::thread::spawn(move || {
                let mut c = TcpStream::connect(addr).unwrap();
                c.write_all(req_owned.as_bytes()).unwrap();
                let mut resp = String::new();
                let _ = c.read_to_string(&mut resp);
                resp
            });
            let (mut srv, _) = listener.accept().unwrap();
            let worker = std::thread::spawn(move || {
                if let Ok(mut job) = job_rx.recv_timeout(Duration::from_millis(250)) {
                    if let Some(tx) = job.tok_tx.take() {
                        let _ = tx.send(OutputToken::generated(0, 8));
                        drop(tx);
                    }
                    if let Some(dtx) = job.done_tx.take() {
                        let eff_len = job
                            .cache_ops
                            .as_ref()
                            .map_or(job.prompt_tokens.len(), |o| {
                                o.apply_to_tokens(&job.prompt_tokens).len()
                            });
                        let _ = dtx.send(Ok(InferDone {
                            choices: vec![BatchSeqResult {
                                generated_tokens: vec![8],
                                finish_reason: "stop",
                                prompt_tokens: eff_len,
                                prefix_cached_tokens: 0,
                                prefix_from_disk: false,
                                executed_steps: 1,
                                shared_prefill_tokens: 0,
                                shared_prefill_secs: 0.0,
                                shared_prefill_cached_tokens: None,
                                shared_prefill_pool_delta: PoolStats::default(),
                                wave_prefill_tokens: 0,
                                wave_prefill_secs: 0.0,
                                scalar_prefill_tokens: eff_len,
                                scalar_prefill_secs: 0.01,
                                decode_secs: 0.01,
                                spec_stats: SpecDecodeStats::default(),
                                wave_id: 1,
                                pool_stats_start: PoolStats::default(),
                                pool_stats: PoolStats::default(),
                                native_batched: false,
                            }],
                            prompt_tokens: eff_len,
                            prefill_tokens: eff_len,
                            prefix_cached_tokens: 0,
                            prefix_from_disk: false,
                            prefill_secs: 0.01,
                            decode_secs: 0.01,
                            spec_stats: SpecDecodeStats::default(),
                            native_batched: false,
                            batch_size: 1,
                            pre_stats: PoolStats::default(),
                            post_stats: PoolStats::default(),
                        }));
                    }
                    Some(job)
                } else {
                    None
                }
            });
            handle_connection(&mut srv, &meta, &job_tx, &tok, &cfg).unwrap();
            drop(srv);
            drop(job_tx);
            let resp = client.join().unwrap();
            let job = worker.join().unwrap();
            (resp, job)
        };

        // 1. GET /health exposes pure_attention and address_protected_layers accurately.
        let (h_pure, _) = run_http(true, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(h_pure.contains("\"pure_attention\":true"), "{h_pure}");
        assert!(h_pure.contains("\"address_protected_layers\":[]"), "{h_pure}");
        let (h_hyb, _) = run_http(false, "GET /health HTTP/1.1\r\nHost: x\r\n\r\n");
        assert!(h_hyb.contains("\"pure_attention\":false"), "{h_hyb}");
        assert!(
            h_hyb.contains("\"address_protected_layers\":[0,24,25,26,27,28,29,30,31,32,33,34]"),
            "{h_hyb}"
        );

        // 2. Two identical consecutive tool messages resolve to distinct monotonic ranges!
        let chat_body = r#"{
            "messages":[
                {"role":"system","content":"sys"},
                {"role":"user","content":"hi"},
                {"role":"assistant","content":"alpha"},
                {"role":"tool","content":"ok"},
                {"role":"tool","content":"ok"},
                {"role":"assistant","content":"beta"}
            ],
            "cache_ops":{"drop_message_indices":[3,4],"repos":true}
        }"#;
        let http_post = |body: &str| {
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
        };
        let (r_pure, job_pure) = run_http(true, &http_post(chat_body));
        assert!(r_pure.starts_with("HTTP/1.1 200 OK"), "{r_pure}");
        let job = job_pure.expect("pure-attention request must submit job");
        let ops = job.cache_ops.expect("cache_ops must be populated");
        assert!(ops.repos);
        assert!(!ops.allow_hybrid_approx);
        // Dropping indices 3 and 4 separately must remove BOTH occurrences of token 5 ("ok").
        assert_eq!(ops.drop_ranges.len(), 2, "two distinct non-overlapping ranges: {ops:?}");
        assert!(ops.drop_ranges[0].1 < ops.drop_ranges[1].0);
        let kept = ops.apply_to_tokens(&job.prompt_tokens);
        assert!(!kept.contains(&5), "both 'ok' tool payloads must be excised: {kept:?}");
        assert!(kept.contains(&6) && kept.contains(&7), "assistant turns must remain");

        // 3. Hybrid model rejects cache_ops by default with 400 Bad Request!
        let (r_hyb_reject, job_hyb_reject) = run_http(false, &http_post(chat_body));
        assert!(r_hyb_reject.starts_with("HTTP/1.1 400 Bad Request"), "{r_hyb_reject}");
        assert!(r_hyb_reject.contains("pure_attention=false"), "{r_hyb_reject}");
        assert!(job_hyb_reject.is_none());

        // 4. Hybrid model accepts cache_ops when allow_hybrid_approx=true is explicitly passed.
        let opt_in_body = r#"{
            "messages":[
                {"role":"user","content":"hi"},
                {"role":"tool","content":"ok"}
            ],
            "cache_ops":{"drop_message_indices":[1],"allow_hybrid_approx":true}
        }"#;
        let (r_opt_in, job_opt_in) = run_http(false, &http_post(opt_in_body));
        assert!(r_opt_in.starts_with("HTTP/1.1 200 OK"), "{r_opt_in}");
        let ops_opt = job_opt_in.unwrap().cache_ops.unwrap();
        assert!(ops_opt.allow_hybrid_approx);

        // 5. Out-of-bounds drop_ranges, out-of-bounds message index, unknown field, and n>1 fail with 400.
        for bad_body in [
            r#"{"messages":[{"role":"user","content":"hi"}],"cache_ops":{"drop_ranges":[[0,9999]]}}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"cache_ops":{"drop_message_indices":[5]}}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"cache_ops":{"bogus":true}}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"n":2,"cache_ops":{"drop_ranges":[[0,1]]}}"#,
        ] {
            let (r_bad, job_bad) = run_http(true, &http_post(bad_body));
            assert!(
                r_bad.starts_with("HTTP/1.1 400 Bad Request"),
                "expected 400 for {bad_body}, got {r_bad}"
            );
            assert!(job_bad.is_none());
        }

        // 6. S2 regression: two identical leading `system: "alpha"` messages resolve to distinct
        //    non-aliasing spans, and dropping an assistant message with BOTH reasoning and answer
        //    preserves `<think>` and `</think>` framing delimiters intact!
        let s2_body = r#"{
            "messages":[
                {"role":"system","content":"alpha"},
                {"role":"system","content":"alpha"},
                {"role":"user","content":"hi"},
                {"role":"assistant","reasoning_content":"beta","content":"done"}
            ],
            "cache_ops":{"drop_message_indices":[0,1,3],"repos":true}
        }"#;
        let (r_s2, job_s2) = run_http(true, &http_post(s2_body));
        assert!(r_s2.starts_with("HTTP/1.1 200 OK"), "{r_s2}");
        let job_s2 = job_s2.unwrap();
        let ops_s2 = job_s2.cache_ops.unwrap();
        // Expect 4 distinct spans: sys[0] "alpha", sys[1] "alpha", asst[3] reasoning "beta", asst[3] answer "done".
        assert_eq!(ops_s2.drop_ranges.len(), 4, "expected 4 distinct spans: {ops_s2:?}");
        let kept_s2 = ops_s2.apply_to_tokens(&job_s2.prompt_tokens);
        assert!(!kept_s2.contains(&6), "both leading 'alpha' system payloads must be dropped: {kept_s2:?}");
        assert!(!kept_s2.contains(&7), "assistant reasoning 'beta' must be dropped: {kept_s2:?}");
        assert!(!kept_s2.contains(&8), "assistant answer 'done' must be dropped: {kept_s2:?}");
        // Framing delimiters <think> (104) and </think> (105) must stay balanced!
        let n_think_open = kept_s2.iter().filter(|&&id| id == 104).count();
        let n_think_close = kept_s2.iter().filter(|&&id| id == 105).count();
        assert_eq!(n_think_open, n_think_close, "<think>/<\\/think> delimiters must stay balanced: {kept_s2:?}");
        assert!(n_think_open >= 2, "expected both assistant turn and generation prompt <think> delimiters");

        // 7. S2 boundary-straddle rejection: a tokenizer that merges framing '\n' with payload text
        //    must reject `drop_message_indices` cleanly with 400 instead of damaging framing.
        let tok_merge = BpeTokenizer::from_json_bytes(
            r#"{
            "model": {
                "vocab": {
                    "user": 1, "Ċ": 2, "alpha": 3, "Ċalpha": 4, "assistant": 5, "think": 6
                },
                "merges": ["Ċ alpha"]
            },
            "added_tokens": [
                {"id": 100, "content": "<|im_start|>", "special": true},
                {"id": 101, "content": "<|im_end|>", "special": true},
                {"id": 104, "content": "<think>", "special": false},
                {"id": 105, "content": "</think>", "special": false}
            ]
        }"#
            .as_bytes(),
        )
        .unwrap();
        let merge_msgs = vec![RichChatMessage {
            role: "user".into(),
            content: "alpha".into(),
            content_parts: vec![],
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        }];
        let (m_segs, m_spans) =
            format_qwen35_messages_segments_with_spans(&merge_msgs, &[], false).unwrap();
        let (_, _, m_offs) = tokenize_prompt_segments_with_offsets(&tok_merge, &m_segs, &[], 0);
        // Verify that even if tokenizer merges across a boundary (e.g. if a payload span starts
        // mid-token), resolve_payload_spans_to_token_ranges rejects it explicitly!
        let synthetic_straddle = vec![MessagePayloadSpan {
            msg_idx: 0,
            seg_idx: 0,
            byte_start: m_spans[0].byte_start + 1,
            byte_end: m_spans[0].byte_end,
        }];
        let err_straddle = resolve_payload_spans_to_token_ranges(
            1,
            &synthetic_straddle,
            &m_offs,
            &[0],
        )
        .unwrap_err();
        assert!(err_straddle.contains("crosses a BPE token boundary"), "{err_straddle}");

        // 8. Real Qwen3.8 tokenizer S2 verification if present on disk:
        //    identical leading system messages never alias, and dropping an assistant turn with
        //    reasoning + answer preserves `<think>`/`</think>` delimiters verbatim.
        let q38_tok_path =
            std::path::Path::new("/mnt/models/m3tis/Qwen3.8-27B-M3TiS-v2/tokenizer.json");
        if q38_tok_path.exists() {
            let q38 = BpeTokenizer::from_path(q38_tok_path).unwrap();
            let msgs = vec![
                RichChatMessage {
                    role: "system".into(),
                    content: "alpha".into(),
                    content_parts: vec![],
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                RichChatMessage {
                    role: "system".into(),
                    content: "alpha".into(),
                    content_parts: vec![],
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                RichChatMessage {
                    role: "user".into(),
                    content: "question".into(),
                    content_parts: vec![],
                    reasoning_content: None,
                    tool_calls: vec![],
                    tool_call_id: None,
                },
                RichChatMessage {
                    role: "assistant".into(),
                    content: "final answer".into(),
                    content_parts: vec![],
                    reasoning_content: Some("private thoughts".into()),
                    tool_calls: vec![],
                    tool_call_id: None,
                },
            ];
            let (segs, spans) =
                format_qwen38_messages_segments_with_spans(&msgs, &[], false, None).unwrap();
            let (ids_plain, _) = tokenize_prompt_segments(&q38, &segs, &[], 0);
            let (ids_off, _, offs) = tokenize_prompt_segments_with_offsets(&q38, &segs, &[], 0);
            assert_eq!(ids_off, ids_plain, "encode_with_offsets must be bit-identical to encode");

            let r0 = resolve_payload_spans_to_token_ranges(msgs.len(), &spans, &offs, &[0]).unwrap();
            let r1 = resolve_payload_spans_to_token_ranges(msgs.len(), &spans, &offs, &[1]).unwrap();
            assert_eq!(r0.len(), 1);
            assert_eq!(r1.len(), 1);
            assert!(r0[0].1 < r1[0].0, "identical leading system messages must not alias: {r0:?} vs {r1:?}");

            let r_all =
                resolve_payload_spans_to_token_ranges(msgs.len(), &spans, &offs, &[0, 1, 3]).unwrap();
            let ops = AkvCacheOps::normalize(&r_all, true, false).unwrap();
            let kept = ops.apply_to_tokens(&ids_off);
            let decoded = q38.decode(&kept, false);
            assert!(!decoded.contains("alpha"), "both 'alpha' messages must be removed: {decoded}");
            assert!(!decoded.contains("private thoughts"), "reasoning must be removed: {decoded}");
            assert!(!decoded.contains("final answer"), "answer must be removed: {decoded}");
            assert_eq!(
                decoded.matches("<think>").count(),
                decoded.matches("</think>").count(),
                "<think>/<\\/think> must stay balanced: {decoded}"
            );
        }
    }

    #[test]
    fn encoded_vision_cache_hits_dedups_and_evicts_lru_by_bytes_and_count() {
        use m3tis_models::vision::encoded_vision_sha256;
        let mk_img = |tag: u8| {
            DecodedImage::from_rgba(4, 4, vec![tag; 4 * 4 * 4], false).unwrap()
        };
        // Return the derived `encoded_vision_sha256` (like Qwen3-VL / Inkling-2) rather than the
        // raw `DecodedImage::content_sha256` so the cache must not require raw-hash equality.
        let mk_enc = |img: &DecodedImage, elems: usize, fill: u16| {
            let embeds_bf16 = vec![fill; elems];
            let grid_thw = [1, 2, 2];
            let content_sha256 = encoded_vision_sha256(&img.content_sha256(), grid_thw, &embeds_bf16);
            EncodedImage {
                grid_thw,
                token_count: 1,
                hidden_size: elems,
                embeds_bf16,
                content_sha256,
            }
        };

        // 1. Intra-request dedup + cross-turn zero-reencode cache hit + partial hit
        let mut cache = EncodedVisionCache::new(64, 4); // 64 bytes = 32 u16 elements max
        let a = mk_img(1);
        let b = mk_img(2);
        let c = mk_img(3);
        let mut calls = 0usize;

        let (r1, h1, e1) = cache
            .encode_or_get_with(&[a.clone(), a.clone(), b.clone()], |batch| {
                calls += 1;
                assert_eq!(batch.len(), 2, "duplicate A in one request must be deduped");
                Ok(batch
                    .iter()
                    .enumerate()
                    .map(|(idx, img)| mk_enc(img, 10, (idx + 1) as u16))
                    .collect())
            })
            .unwrap();
        assert_eq!((calls, h1, e1), (1, 0, 2));
        assert!(Arc::ptr_eq(&r1[0], &r1[1]), "deduped slots must share the same Arc");
        assert_eq!(cache.used_bytes, 40); // 2 * (10 * 2B)

        // Full hit on [b, a]: encoder must NOT be invoked, and `b` becomes MRU while `a` is MRU after it
        let (r2, h2, e2) = cache
            .encode_or_get_with(&[b.clone(), a.clone()], |_| {
                panic!("full cache hit must not invoke vision encoder");
            })
            .unwrap();
        assert_eq!((h2, e2), (2, 0));
        assert!(Arc::ptr_eq(&r2[0], &r1[2]));
        assert!(Arc::ptr_eq(&r2[1], &r1[0]));

        // Touch `b` again so `a` is strictly LRU; then insert `c` (30 bytes) -> 40+30=70 > 64 -> evicts `a`!
        let _ = cache
            .encode_or_get_with(&[b.clone()], |_| panic!("should hit b"))
            .unwrap();
        let (r3, h3, e3) = cache
            .encode_or_get_with(&[b.clone(), c.clone()], |batch| {
                calls += 1;
                assert_eq!(batch.len(), 1);
                assert_eq!(batch[0].content_sha256(), c.content_sha256());
                Ok(vec![mk_enc(&batch[0], 15, 99)])
            })
            .unwrap();
        assert_eq!((calls, h3, e3), (2, 1, 1));
        assert!(Arc::ptr_eq(&r3[0], &r1[2]));
        assert_eq!(cache.used_bytes, 50); // b (20B) + c (30B)
        assert!(!cache.entries.contains_key(&a.content_sha256()));
        assert!(cache.entries.contains_key(&b.content_sha256()));
        assert!(cache.entries.contains_key(&c.content_sha256()));

        // Oversized image (> max_bytes) passes through without wiping existing cache entries!
        let huge = mk_img(9);
        let (r4, h4, e4) = cache
            .encode_or_get_with(&[huge.clone()], |batch| Ok(vec![mk_enc(&batch[0], 50, 7)]))
            .unwrap();
        assert_eq!((h4, e4), (0, 1));
        assert_eq!(r4[0].embeds_bf16.len(), 50);
        assert_eq!(cache.used_bytes, 50);
        assert!(cache.entries.contains_key(&b.content_sha256()));
        assert!(cache.entries.contains_key(&c.content_sha256()));

        // Entry-count cap eviction (max_entries = 2)
        let mut small_cnt = EncodedVisionCache::new(1024, 2);
        let _ = small_cnt
            .encode_or_get_with(&[a.clone(), b.clone(), c.clone()], |batch| {
                Ok(batch.iter().map(|img| mk_enc(img, 4, 1)).collect())
            })
            .unwrap();
        assert_eq!(small_cnt.entries.len(), 2);
        assert!(!small_cnt.entries.contains_key(&a.content_sha256()));
    }
}
