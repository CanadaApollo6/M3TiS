//! Zero-dependency DeepSeek-V4.1 Engram subsystem:
//! - Deterministic `EngramLayout` (prime bucket allocation & cumulative offsets)
//! - NumPy-exact `SeedSequence` + `PCG64` + Lemire64 `compute_hash_multipliers`
//! - Compressed token map loader (`dsv41_token_map.json`) and pure-Rust `tokenizer.json` builder
//! - Streaming `NgramHashState` with image/mask `DEAD` barriers and tail snapshot/restore
//! - Bounded 4-way LRU `io_uring` `O_DIRECT` (+ aligned `pread` fallback) sparse FP8+E8M0 row store

use super::engram_unicode;
use m3tis_format::json::{JsonVal, parse_json};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_io::{DirectFile, IoRing, IoStats, ReadOp};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::os::raw::{c_int, c_void};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Sentinel stored in `NgramHashState` for masked tokens (e.g., image spans).
pub const DEAD_TOKEN: i32 = -1;

/// FP8 E8M0 block size along `head_dim` (`scale` has shape `[num_embeddings, head_dim / 32]`).
pub const ENGRAM_SCALE_BLOCK: usize = 32;

const PAGE: usize = 4096;
const IO_BATCH: usize = 256;
const ROWS_PER_IO_BATCH: usize = IO_BATCH / 2;
const _: () = assert!(IO_BATCH <= m3tis_io::MAX_BATCH_SQES);
const _: () = assert!(IO_BATCH % 2 == 0);
const PARALLEL_MIN_MISSES: usize = 64;
const DEFAULT_CACHE_MB: usize = 512;
const MAX_IO_THREADS: usize = 8;
const WAYS: usize = 4;
const EMPTY_TAG: u64 = u64::MAX;
const EMPTY_POS: u32 = u32::MAX;
const ENGRAM_RNG_LAYER_STRIDE: u64 = 10_007;

unsafe extern "C" {
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
}

#[repr(align(4096))]
#[derive(Clone)]
struct Buffer([u8; 2 * PAGE]);

// ---------------------------------------------------------------------------
// Primality & Layout
// ---------------------------------------------------------------------------

#[inline]
fn mod_pow(mut base: u128, mut exp: u64, modulus: u128) -> u128 {
    let mut acc = 1u128;
    base %= modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * base) % modulus;
        }
        base = (base * base) % modulus;
        exp >>= 1;
    }
    acc
}

/// Exact deterministic primality test for all `u64` values (Miller-Rabin bases for 64-bit integers).
pub fn is_prime(n: u64) -> bool {
    const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    const WITNESSES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];

    if n < 2 {
        return false;
    }
    for &p in &SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }

    let d0 = n - 1;
    let s = d0.trailing_zeros();
    let d = d0 >> s;
    let mod_n = n as u128;

    for &a in &WITNESSES {
        let a_mod = a % n;
        if a_mod == 0 {
            continue;
        }
        let mut x = mod_pow(a_mod as u128, d, mod_n);
        if x == 1 || x == mod_n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = (x * x) % mod_n;
            if x == mod_n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Smallest prime strictly greater than `start` that is not in `seen_primes`.
pub fn find_next_prime(start: u64, seen_primes: &HashSet<u64>) -> Result<u64> {
    let mut candidate = start
        .checked_add(1)
        .ok_or("engram prime search overflowed u64")?;
    loop {
        if is_prime(candidate) && !seen_primes.contains(&candidate) {
            return Ok(candidate);
        }
        candidate = candidate
            .checked_add(1)
            .ok_or("engram prime search overflowed u64")?;
    }
}

/// Disjoint prime-sized bucket layout for all DeepSeek-V4.1 Engram layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramLayout {
    pub max_ngram_size: usize,
    pub layer_ids: Vec<usize>,
    pub num_embeddings: Vec<usize>,
    pub vocab_size: u64,
    /// Bucket moduli shaped `[layer][ngram_idx][head]`, `ngram_idx` in `0..max_ngram_size - 1`.
    pub primes: Vec<Vec<Vec<u64>>>,
    /// Flattened bucket moduli shaped `[layer][col]`, `col = ngram_idx * n_heads + head`.
    pub flat_primes: Vec<Vec<u64>>,
    /// Flattened cumulative table row offsets shaped `[layer][col]`.
    pub offsets: Vec<Vec<u64>>,
    pub n_heads: usize,
    pub head_dim: usize,
    pub pad_id: usize,
    pub compressed_vocab_size: usize,
}

impl EngramLayout {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_ids: Vec<usize>,
        num_embeddings: Vec<usize>,
        max_ngram_size: usize,
        vocab_size: u64,
        n_heads: usize,
        head_dim: usize,
        pad_id: usize,
        compressed_vocab_size: usize,
    ) -> Result<Self> {
        if layer_ids.is_empty() {
            return Err("engram layer_ids must be non-empty".into());
        }
        if layer_ids.len() != num_embeddings.len() {
            return Err(format!(
                "engram layer_ids len {} != num_embeddings len {}",
                layer_ids.len(),
                num_embeddings.len()
            )
            .into());
        }
        let mut unique_layers = HashSet::with_capacity(layer_ids.len());
        for &lid in &layer_ids {
            if !unique_layers.insert(lid) {
                return Err(format!("duplicate engram layer_id {lid}").into());
            }
        }
        if max_ngram_size < 2 {
            return Err(format!("engram max_ngram_size must be >= 2, got {max_ngram_size}").into());
        }
        if n_heads == 0 {
            return Err("engram n_heads must be >= 1".into());
        }
        if vocab_size < 2 {
            return Err(format!("engram vocab_size must be >= 2, got {vocab_size}").into());
        }
        if head_dim == 0 || head_dim % ENGRAM_SCALE_BLOCK != 0 || head_dim > PAGE {
            return Err(format!(
                "engram head_dim must be in 1..={PAGE} and divisible by {ENGRAM_SCALE_BLOCK}, got {head_dim}"
            )
            .into());
        }
        if compressed_vocab_size == 0 || compressed_vocab_size > i32::MAX as usize {
            return Err(format!(
                "engram compressed_vocab_size out of range: {compressed_vocab_size}"
            )
            .into());
        }

        let n_ngrams = max_ngram_size - 1;
        let n_hash_cols = n_ngrams
            .checked_mul(n_heads)
            .ok_or("engram hash column count overflow")?;
        let mut seen = HashSet::with_capacity(layer_ids.len().saturating_mul(n_hash_cols));
        let mut primes = Vec::with_capacity(layer_ids.len());
        let mut flat_primes = Vec::with_capacity(layer_ids.len());
        let mut offsets = Vec::with_capacity(layer_ids.len());

        for (layer_idx, &n_emb) in num_embeddings.iter().enumerate() {
            if n_emb == 0 || n_emb >= u32::MAX as usize {
                return Err(format!(
                    "engram layer {} num_embeddings out of u32 range: {n_emb}",
                    layer_ids[layer_idx]
                )
                .into());
            }
            let mut per_ngram = Vec::with_capacity(n_ngrams);
            let mut flat = Vec::with_capacity(n_hash_cols);
            let mut layer_offsets = Vec::with_capacity(n_hash_cols);
            let mut acc = 0u64;

            for _ in 0..n_ngrams {
                let mut sizes = Vec::with_capacity(n_heads);
                let mut current = vocab_size - 1;
                for _ in 0..n_heads {
                    current = find_next_prime(current, &seen)?;
                    if current > i64::MAX as u64 {
                        return Err(format!("engram prime exceeds i64::MAX: {current}").into());
                    }
                    seen.insert(current);
                    sizes.push(current);
                    flat.push(current);
                    layer_offsets.push(acc);
                    acc = acc
                        .checked_add(current)
                        .ok_or("engram table offset sum overflow")?;
                }
                per_ngram.push(sizes);
            }

            if acc > n_emb as u64 {
                return Err(format!(
                    "engram layer {} prime bucket sum {acc} exceeds num_embeddings {n_emb}",
                    layer_ids[layer_idx]
                )
                .into());
            }
            primes.push(per_ngram);
            flat_primes.push(flat);
            offsets.push(layer_offsets);
        }

        Ok(Self {
            max_ngram_size,
            layer_ids,
            num_embeddings,
            vocab_size,
            primes,
            flat_primes,
            offsets,
            n_heads,
            head_dim,
            pad_id,
            compressed_vocab_size,
        })
    }

    /// Parse Engram layout from a DeepSeek-V4.1 `config.json` (HF `text_config` or flat inference config).
    /// Returns `Ok(None)` when `engram_layer_ids` is absent or empty.
    pub fn from_config_json(root: &JsonVal) -> Result<Option<Self>> {
        let cfg = root.get("text_config").unwrap_or(root);
        let Some(layer_arr) = cfg.get("engram_layer_ids").and_then(JsonVal::as_arr) else {
            return Ok(None);
        };
        if layer_arr.is_empty() {
            return Ok(None);
        }
        let parse_usize = |name: &str, v: &JsonVal| -> Result<usize> {
            let n = v
                .as_f64()
                .ok_or_else(|| format!("expected integer for {name}"))?;
            if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > usize::MAX as f64 {
                return Err(format!("invalid integer for {name}: {n}").into());
            }
            Ok(n as usize)
        };
        let req_usize = |name: &str| -> Result<usize> {
            let v = cfg
                .get(name)
                .ok_or_else(|| format!("missing config key {name}"))?;
            parse_usize(name, v)
        };
        let layer_ids = layer_arr
            .iter()
            .map(|v| parse_usize("engram_layer_ids", v))
            .collect::<Result<Vec<_>>>()?;
        let num_embeddings = cfg
            .get("engram_num_embeddings")
            .and_then(JsonVal::as_arr)
            .ok_or("missing config key engram_num_embeddings")?
            .iter()
            .map(|v| parse_usize("engram_num_embeddings", v))
            .collect::<Result<Vec<_>>>()?;
        let max_ngram_size = req_usize("engram_max_ngram_size")?;
        let vocab_size = req_usize("engram_vocab_size")? as u64;
        let n_heads = req_usize("engram_n_heads")?;
        let head_dim = req_usize("engram_head_dim")?;
        let pad_val = cfg
            .get("engram_pad_token_id")
            .or_else(|| cfg.get("engram_pad_id"))
            .ok_or("missing config key engram_pad_token_id / engram_pad_id")?;
        let pad_id = parse_usize("engram_pad_token_id", pad_val)?;
        let compressed_vocab_size = req_usize("engram_compressed_vocab_size")?;

        Self::new(
            layer_ids,
            num_embeddings,
            max_ngram_size,
            vocab_size,
            n_heads,
            head_dim,
            pad_id,
            compressed_vocab_size,
        )
        .map(Some)
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.layer_ids.len()
    }

    #[inline]
    pub fn n_hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    #[inline]
    pub fn layer_hash_index(&self, layer_id: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&id| id == layer_id)
    }

    #[inline]
    pub fn scale_dim(&self) -> usize {
        self.head_dim / ENGRAM_SCALE_BLOCK
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.head_dim + self.scale_dim()
    }
}

// ---------------------------------------------------------------------------
// NumPy-exact SeedSequence + PCG64 + Lemire64 hash multipliers
// ---------------------------------------------------------------------------

struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    const MULT: u128 = (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;

    fn seed_sequence_u64(seed: u64) -> [u64; 4] {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_MULT_L: u32 = 0xca01_f9dd;
        const MIX_MULT_R: u32 = 0x4973_f715;
        const XSHIFT: u32 = 16;

        let hashmix = |mut value: u32, hc: &mut u32| -> u32 {
            value ^= *hc;
            *hc = hc.wrapping_mul(MULT_A);
            value = value.wrapping_mul(*hc);
            value ^ (value >> XSHIFT)
        };
        let mix = |x: u32, y: u32| -> u32 {
            let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
            r ^ (r >> XSHIFT)
        };

        let mut ent = [0u32; 4];
        ent[0] = seed as u32;
        ent[1] = (seed >> 32) as u32;

        let mut pool = [0u32; 4];
        let mut hc = INIT_A;
        for i in 0..4 {
            pool[i] = hashmix(ent[i], &mut hc);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    let mixed = hashmix(pool[i_src], &mut hc);
                    pool[i_dst] = mix(pool[i_dst], mixed);
                }
            }
        }

        let mut hc_b = INIT_B;
        let mut words32 = [0u32; 8];
        for (i, slot) in words32.iter_mut().enumerate() {
            let mut v = pool[i % 4] ^ hc_b;
            hc_b = hc_b.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hc_b);
            *slot = v ^ (v >> XSHIFT);
        }

        std::array::from_fn(|i| (words32[2 * i] as u64) | ((words32[2 * i + 1] as u64) << 32))
    }

    fn from_seed(seed: u64) -> Self {
        let words = Self::seed_sequence_u64(seed);
        let initstate = ((words[0] as u128) << 64) | (words[1] as u128);
        let initseq = ((words[2] as u128) << 64) | (words[3] as u128);
        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(Self::MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let rot = (s >> 122) as u32;
        let x = ((s >> 64) ^ s) as u64;
        x.rotate_right(rot)
    }

    /// Exact match to NumPy's `bounded_lemire_uint64` (inclusive `0..=rng`).
    #[inline]
    fn bounded_lemire_u64(&mut self, rng: u64) -> u64 {
        let rng_excl = (rng as u128) + 1;
        let mut m = (self.next_u64() as u128) * rng_excl;
        let mut leftover = m as u64;
        if (leftover as u128) < rng_excl {
            let n = rng.wrapping_add(1);
            let threshold = n.wrapping_neg() % n;
            while leftover < threshold {
                m = (self.next_u64() as u128) * rng_excl;
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Compute odd per-`(layer, lookback)` hash multipliers matching `np.random.default_rng(10007 * layer_id)`.
pub fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Result<Vec<Vec<i64>>> {
    if compressed_vocab_size == 0 {
        return Err("compressed_vocab_size must be >= 1".into());
    }
    if max_ngram_size == 0 {
        return Err("max_ngram_size must be >= 1".into());
    }
    let multiplier_bound = ((i64::MAX as u64) / (compressed_vocab_size as u64) / 2).max(1);
    let rng_inclusive = multiplier_bound - 1;
    if rng_inclusive > 0 && rng_inclusive <= u32::MAX as u64 {
        return Err(format!(
            "unsupported compressed_vocab_size={compressed_vocab_size}: multiplier bound {multiplier_bound} falls into NumPy 32-bit buffered Lemire path"
        )
        .into());
    }

    let mut rows = Vec::with_capacity(layer_ids.len());
    for &layer_id in layer_ids {
        let seed = (layer_id as u64)
            .checked_mul(ENGRAM_RNG_LAYER_STRIDE)
            .ok_or("engram layer seed overflowed u64")?;
        let mut rng = NumpyPcg64::from_seed(seed);
        let mut row = Vec::with_capacity(max_ngram_size);
        for _ in 0..max_ngram_size {
            let val = if rng_inclusive == 0 {
                0
            } else if rng_inclusive == u64::MAX {
                rng.next_u64()
            } else {
                rng.bounded_lemire_u64(rng_inclusive)
            };
            row.push((val * 2 + 1) as i64);
        }
        rows.push(row);
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Compressed token map (dsv41_token_map.json fast path + pure-Rust tokenizer.json builder)
// ---------------------------------------------------------------------------

fn build_byte_level_char_to_byte() -> HashMap<char, u8> {
    let mut direct = [false; 256];
    for b in 33usize..=126 {
        direct[b] = true;
    }
    for b in 161usize..=172 {
        direct[b] = true;
    }
    for b in 174usize..=255 {
        direct[b] = true;
    }
    let mut c2b = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0usize..256 {
        let ch = if direct[b] {
            char::from_u32(b as u32).expect("valid byte char")
        } else {
            let c = char::from_u32(256 + extra).expect("valid GPT-2 extra char");
            extra += 1;
            c
        };
        c2b.insert(ch, b as u8);
    }
    c2b
}

/// Normalize text with the exact DeepSeek-V4.1 Engram rule:
/// `NFKC -> NFD -> strip {Mn, Mc, Me} -> lowercase -> collapse [ \t\r\n]+ to " " -> (if == " " keep " " else trim)`.
pub fn normalize_engram_text(text: &str) -> String {
    let mut stripped = String::with_capacity(text.len());
    engram_unicode::push_nfkc_nfd_strip_marks(text, &mut stripped);
    let lower = stripped.to_lowercase();

    let mut collapsed = String::with_capacity(lower.len());
    let mut in_ws = false;
    for ch in lower.chars() {
        if matches!(ch, ' ' | '\t' | '\r' | '\n') {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            collapsed.push(ch);
            in_ws = false;
        }
    }
    if collapsed == " " {
        collapsed
    } else {
        let trimmed = collapsed.trim();
        if trimmed.len() == collapsed.len() {
            collapsed
        } else {
            trimmed.to_owned()
        }
    }
}

fn decode_byte_level_token(raw: &str, c2b: &HashMap<char, u8>, buf: &mut Vec<u8>) -> Option<String> {
    buf.clear();
    buf.reserve(raw.len());
    let mut utf8_tmp = [0u8; 4];
    for ch in raw.chars() {
        if let Some(&b) = c2b.get(&ch) {
            buf.push(b);
        } else {
            buf.extend_from_slice(ch.encode_utf8(&mut utf8_tmp).as_bytes());
        }
    }
    // Invalid UTF-8 bytes would decode with U+FFFD replacement characters.
    let s = std::str::from_utf8(buf).ok()?;
    if s.contains('\u{FFFD}') {
        None
    } else {
        Some(s.to_owned())
    }
}

/// Build the compressed token map directly from HuggingFace `tokenizer.json` bytes.
pub fn build_compressed_token_map_from_json(raw_json: &[u8]) -> Result<(Vec<i32>, usize)> {
    let root = parse_json(raw_json).map_err(|e| format!("failed to parse tokenizer.json: {e}"))?;
    if let Some(decoder_type) = root.get("decoder").and_then(|d| d.get_str("type")) {
        if decoder_type != "ByteLevel" {
            return Err(format!(
                "unsupported tokenizer decoder.type={decoder_type:?}; expected \"ByteLevel\""
            )
            .into());
        }
    }

    let vocab_obj = root
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(JsonVal::as_obj)
        .ok_or("tokenizer.json missing model.vocab object")?;

    let added_arr = root
        .get("added_tokens")
        .and_then(JsonVal::as_arr)
        .unwrap_or(&[]);

    let parse_id = |v: &JsonVal, ctx: &str| -> Result<usize> {
        let f = v
            .as_f64()
            .ok_or_else(|| format!("tokenizer.json non-numeric token id in {ctx}"))?;
        if !f.is_finite() || f.fract() != 0.0 || f < 0.0 || f > i32::MAX as f64 {
            return Err(format!("tokenizer.json invalid token id {f} in {ctx}").into());
        }
        Ok(f as usize)
    };

    let mut max_id = 0usize;
    let mut any_token = false;
    for (_, v) in vocab_obj {
        let id = parse_id(v, "model.vocab")?;
        if !any_token || id > max_id {
            max_id = id;
            any_token = true;
        }
    }
    for entry in added_arr {
        let id = entry
            .get("id")
            .ok_or("tokenizer.json added_tokens entry missing id")?;
        let id = parse_id(id, "added_tokens")?;
        if !any_token || id > max_id {
            max_id = id;
            any_token = true;
        }
    }
    if !any_token {
        return Err("tokenizer.json contains empty vocab".into());
    }
    let vocab_size = max_id + 1;

    let mut raw_tokens: Vec<Option<&str>> = vec![None; vocab_size];
    let mut is_added = vec![false; vocab_size];
    for (tok_str, v) in vocab_obj {
        let id = parse_id(v, "model.vocab")?;
        raw_tokens[id] = Some(tok_str.as_str());
    }
    // `added_tokens` override `model.vocab` entries with literal content (no ByteLevel decoding).
    for entry in added_arr {
        let id = parse_id(
            entry
                .get("id")
                .ok_or("tokenizer.json added_tokens entry missing id")?,
            "added_tokens",
        )?;
        let content = entry
            .get_str("content")
            .ok_or("tokenizer.json added_tokens entry missing content")?;
        raw_tokens[id] = Some(content);
        is_added[id] = true;
    }

    let c2b = build_byte_level_char_to_byte();
    let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(vocab_size);
    let mut lookup = Vec::with_capacity(vocab_size);
    let mut byte_buf = Vec::with_capacity(64);

    for token_id in 0..vocab_size {
        let raw = raw_tokens[token_id]
            .ok_or_else(|| format!("tokenizer.json missing token id {token_id}"))?;
        let decoded = if is_added[token_id] {
            if raw.contains('\u{FFFD}') {
                None
            } else {
                Some(raw.to_owned())
            }
        } else {
            decode_byte_level_token(raw, &c2b, &mut byte_buf)
        };
        let key = match decoded {
            None => raw.to_owned(),
            Some(text) => {
                let norm = normalize_engram_text(&text);
                if norm.is_empty() { text } else { norm }
            }
        };
        let next_id = key_to_new.len() as i32;
        let cid = *key_to_new.entry(key).or_insert(next_id);
        lookup.push(cid);
    }

    let compressed_vocab_size = key_to_new.len();
    Ok((lookup, compressed_vocab_size))
}

/// Build the compressed token map directly from a `tokenizer.json` file on disk.
pub fn build_compressed_token_map(tokenizer_json_path: &Path) -> Result<(Vec<i32>, usize)> {
    let raw = std::fs::read(tokenizer_json_path)?;
    build_compressed_token_map_from_json(&raw)
}

/// Load and validate a precomputed `dsv41_token_map.json` array.
pub fn load_compressed_token_map_json(
    path: &Path,
    expected_vocab_size: Option<usize>,
    expected_compressed_vocab_size: usize,
) -> Result<(Vec<i32>, usize)> {
    if expected_compressed_vocab_size == 0 || expected_compressed_vocab_size > i32::MAX as usize {
        return Err(format!(
            "invalid expected_compressed_vocab_size {expected_compressed_vocab_size}"
        )
        .into());
    }
    let raw = std::fs::read(path)?;
    let root = parse_json(&raw).map_err(|e| format!("failed to parse {}: {e}", path.display()))?;
    let arr = root
        .as_arr()
        .ok_or_else(|| format!("{} must contain a JSON array", path.display()))?;
    if arr.is_empty() {
        return Err(format!("{} is empty", path.display()).into());
    }
    if let Some(want_vocab) = expected_vocab_size {
        if arr.len() != want_vocab {
            return Err(format!(
                "{} length {} != expected vocab_size {want_vocab}",
                path.display(),
                arr.len()
            )
            .into());
        }
    }
    let mut map = Vec::with_capacity(arr.len());
    let mut max_id = 0i32;
    for (idx, val) in arr.iter().enumerate() {
        let f = val
            .as_f64()
            .ok_or_else(|| format!("{}[{idx}] is not a number", path.display()))?;
        if !f.is_finite()
            || f.fract() != 0.0
            || f < 0.0
            || f >= expected_compressed_vocab_size as f64
        {
            return Err(format!(
                "{}[{idx}]={f} out of range 0..{expected_compressed_vocab_size}",
                path.display()
            )
            .into());
        }
        let cid = f as i32;
        if cid > max_id {
            max_id = cid;
        }
        map.push(cid);
    }
    let compressed_vocab_size = (max_id as usize) + 1;
    if compressed_vocab_size != expected_compressed_vocab_size {
        return Err(format!(
            "{} compressed vocab size {compressed_vocab_size} != expected {expected_compressed_vocab_size}",
            path.display()
        )
        .into());
    }
    Ok((map, compressed_vocab_size))
}

/// Fast path: load & validate `checkpoint_dir/dsv41_token_map.json` when present.
/// General path: reconstruct directly from `checkpoint_dir/tokenizer.json`.
pub fn load_or_build_compressed_token_map(
    checkpoint_dir: &Path,
    expected_vocab_size: Option<usize>,
    expected_compressed_vocab_size: usize,
) -> Result<(Vec<i32>, usize)> {
    let precomputed = checkpoint_dir.join("dsv41_token_map.json");
    if precomputed.is_file() {
        return load_compressed_token_map_json(
            &precomputed,
            expected_vocab_size,
            expected_compressed_vocab_size,
        );
    }
    let tok_path = checkpoint_dir.join("tokenizer.json");
    let (map, compressed_vocab_size) = build_compressed_token_map(&tok_path)?;
    if let Some(want_vocab) = expected_vocab_size {
        if map.len() != want_vocab {
            return Err(format!(
                "{} vocab size {} != expected {want_vocab}",
                tok_path.display(),
                map.len()
            )
            .into());
        }
    }
    if compressed_vocab_size != expected_compressed_vocab_size {
        return Err(format!(
            "{} compressed vocab size {compressed_vocab_size} != expected {expected_compressed_vocab_size}",
            tok_path.display()
        )
        .into());
    }
    Ok((map, compressed_vocab_size))
}

// ---------------------------------------------------------------------------
// Immutable hash tables + per-sequence streaming NgramHashState
// ---------------------------------------------------------------------------

/// Immutable, `Send + Sync` tables shared across per-sequence [`NgramHashState`] instances.
#[derive(Debug, Clone)]
pub struct EngramHashTables {
    pub layout: EngramLayout,
    pub token_map: Vec<i32>,
    /// Odd multipliers shaped `[n_layers][max_ngram_size]`.
    pub multipliers: Vec<Vec<i64>>,
    /// Compressed ID of `layout.pad_id`.
    pub pad_compressed_id: i32,
}

impl EngramHashTables {
    pub fn from_parts(layout: EngramLayout, token_map: Vec<i32>) -> Result<Self> {
        if layout.pad_id >= token_map.len() {
            return Err(format!(
                "engram pad_id {} out of range for token_map len {}",
                layout.pad_id,
                token_map.len()
            )
            .into());
        }
        let max_valid = layout.compressed_vocab_size as i32;
        for (idx, &cid) in token_map.iter().enumerate() {
            if cid < 0 || cid >= max_valid {
                return Err(format!(
                    "token_map[{idx}]={cid} out of range 0..{}",
                    layout.compressed_vocab_size
                )
                .into());
            }
        }
        let multipliers = compute_hash_multipliers(
            &layout.layer_ids,
            layout.max_ngram_size,
            layout.compressed_vocab_size,
        )?;
        let pad_compressed_id = token_map[layout.pad_id];
        Ok(Self {
            layout,
            token_map,
            multipliers,
            pad_compressed_id,
        })
    }

    pub fn from_checkpoint(
        layout: EngramLayout,
        checkpoint_dir: &Path,
        expected_vocab_size: Option<usize>,
    ) -> Result<Self> {
        let (token_map, _) = load_or_build_compressed_token_map(
            checkpoint_dir,
            expected_vocab_size,
            layout.compressed_vocab_size,
        )?;
        Self::from_parts(layout, token_map)
    }
}

/// Compact prefix-cache snapshot for resuming [`NgramHashState`] at any position.
/// Only the last `max_ngram_size - 1` compressed token IDs (or `DEAD_TOKEN`) plus `pos` are needed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramHashSnapshot {
    pub pos: usize,
    pub tail: Vec<i32>,
}

/// Streaming per-sequence n-gram hasher matching DeepSeek-V4.1 `NgramHashState` bit-for-bit.
#[derive(Debug, Clone)]
pub struct NgramHashState {
    tables: Arc<EngramHashTables>,
    pos: usize,
    tail: Vec<i32>,
    scratch_tokens: Vec<i64>,
}

impl NgramHashState {
    pub fn new(tables: Arc<EngramHashTables>) -> Self {
        let max_ngram = tables.layout.max_ngram_size;
        Self {
            tables,
            pos: 0,
            tail: Vec::with_capacity(max_ngram - 1),
            scratch_tokens: vec![0i64; max_ngram],
        }
    }

    #[inline]
    pub fn tables(&self) -> &Arc<EngramHashTables> {
        &self.tables
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.tail.clear();
    }

    /// Capture `(pos, tail)` so hashing resumes identically after a prefix-cache restore.
    pub fn snapshot_tail(&self) -> NgramHashSnapshot {
        NgramHashSnapshot {
            pos: self.pos,
            tail: self.tail.clone(),
        }
    }

    /// Restore a previously captured `(pos, tail)` snapshot with full bounds validation.
    pub fn restore_tail(&mut self, snapshot: &NgramHashSnapshot) -> Result<()> {
        let max_tail = self.tables.layout.max_ngram_size - 1;
        let expected_len = snapshot.pos.min(max_tail);
        if snapshot.tail.len() != expected_len {
            return Err(format!(
                "invalid engram tail len {} for pos {} (expected {expected_len})",
                snapshot.tail.len(),
                snapshot.pos
            )
            .into());
        }
        let max_valid = self.tables.layout.compressed_vocab_size as i32;
        for (i, &cid) in snapshot.tail.iter().enumerate() {
            if cid != DEAD_TOKEN && (cid < 0 || cid >= max_valid) {
                return Err(format!(
                    "invalid engram tail[{i}]={cid} (expected DEAD_TOKEN or 0..{max_valid})"
                )
                .into());
            }
        }
        self.pos = snapshot.pos;
        self.tail.clear();
        self.tail.extend_from_slice(&snapshot.tail);
        Ok(())
    }

    /// Hash a slice of tokens starting at `self.pos` and return flat `[seq_len, n_layers, n_hash_cols]` row IDs.
    pub fn push(&mut self, input_ids: &[i32], token_mask: Option<&[bool]>) -> Result<Vec<u32>> {
        let stride = self.tables.layout.n_layers() * self.tables.layout.n_hash_cols();
        let total = input_ids
            .len()
            .checked_mul(stride)
            .ok_or("engram hash output size overflow")?;
        let mut out = vec![0u32; total];
        self.push_into(input_ids, token_mask, &mut out)?;
        Ok(out)
    }

    /// Hash a slice of tokens starting at `start_pos` (must equal `self.pos`).
    #[cfg(test)]
    pub fn push_at(
        &mut self,
        start_pos: usize,
        input_ids: &[i32],
        token_mask: Option<&[bool]>,
        out: &mut [u32],
    ) -> Result<()> {
        if start_pos != self.pos {
            return Err(format!(
                "engram hash start_pos {start_pos} != state pos {}",
                self.pos
            )
            .into());
        }
        self.push_into(input_ids, token_mask, out)
    }

    /// Zero-allocation hash step writing flat `[seq_len, n_layers, n_hash_cols]` row IDs into `out`.
    pub fn push_into(
        &mut self,
        input_ids: &[i32],
        token_mask: Option<&[bool]>,
        out: &mut [u32],
    ) -> Result<()> {
        let tables = Arc::clone(&self.tables);
        let layout = &tables.layout;
        let n_layers = layout.n_layers();
        let n_heads = layout.n_heads;
        let max_ngram = layout.max_ngram_size;
        let n_hash_cols = layout.n_hash_cols();
        let token_stride = n_layers * n_hash_cols;

        if let Some(mask) = token_mask {
            if mask.len() != input_ids.len() {
                return Err(format!(
                    "engram token_mask len {} != input_ids len {}",
                    mask.len(),
                    input_ids.len()
                )
                .into());
            }
        }
        let expected_out = input_ids
            .len()
            .checked_mul(token_stride)
            .ok_or("engram hash output size overflow")?;
        if out.len() != expected_out {
            return Err(format!(
                "engram hash output len {} != expected {expected_out}",
                out.len()
            )
            .into());
        }

        // Validate all active token IDs up front so errors leave state untouched.
        let vocab_len = self.tables.token_map.len();
        for (i, &tid) in input_ids.iter().enumerate() {
            let active = token_mask.is_none_or(|m| m[i]);
            if active && (tid < 0 || tid as usize >= vocab_len) {
                return Err(format!(
                    "engram input_ids[{i}]={tid} out of range 0..{vocab_len}"
                )
                .into());
            }
        }

        let pad_id = self.tables.pad_compressed_id as i64;
        for (i, &tid) in input_ids.iter().enumerate() {
            let active = token_mask.is_none_or(|m| m[i]);
            let compressed = if active {
                self.tables.token_map[tid as usize]
            } else {
                DEAD_TOKEN
            };

            let mut blocked = compressed == DEAD_TOKEN;
            self.scratch_tokens[0] = if blocked { pad_id } else { compressed as i64 };
            let tail_len = self.tail.len();
            for shift in 1..max_ngram {
                if shift > tail_len {
                    blocked = true;
                } else {
                    let prev = self.tail[tail_len - shift];
                    if prev == DEAD_TOKEN {
                        blocked = true;
                    } else if !blocked {
                        self.scratch_tokens[shift] = prev as i64;
                        continue;
                    }
                }
                self.scratch_tokens[shift] = pad_id;
            }

            let tok_base = i * token_stride;
            for layer_idx in 0..n_layers {
                let mult = &self.tables.multipliers[layer_idx];
                let primes = &layout.flat_primes[layer_idx];
                let offsets = &layout.offsets[layer_idx];
                let layer_base = tok_base + layer_idx * n_hash_cols;

                let mut rolling = self.scratch_tokens[0].wrapping_mul(mult[0]);
                for k in 1..max_ngram {
                    rolling ^= self.scratch_tokens[k].wrapping_mul(mult[k]);
                    let col_base = (k - 1) * n_heads;
                    for h in 0..n_heads {
                        let col = col_base + h;
                        let bucket = rolling.rem_euclid(primes[col] as i64) as u64;
                        out[layer_base + col] = (offsets[col] + bucket) as u32;
                    }
                }
            }

            self.shift(compressed);
        }
        Ok(())
    }

    fn shift(&mut self, compressed: i32) {
        if self.tail.len() == self.tables.layout.max_ngram_size - 1 {
            self.tail.remove(0);
        }
        self.tail.push(compressed);
        self.pos += 1;
    }

    /// Move past text tokens that were hashed before a rollback, without hashing them again.
    pub(super) fn advance(&mut self, input_ids: &[i32]) {
        for &tid in input_ids {
            self.shift(self.tables.token_map[tid as usize]);
        }
    }

    /// Single-token convenience helper writing `[n_layers, n_hash_cols]` row IDs into `out`.
    #[cfg(test)]
    pub fn step_one(&mut self, token_id: i32, active: bool, out: &mut [u32]) -> Result<()> {
        let mask = [active];
        self.push_into(&[token_id], Some(&mask), out)
    }
}

// ---------------------------------------------------------------------------
// Bounded 4-way LRU sparse FP8+E8M0 row store (`io_uring` `O_DIRECT` + `pread` fallback)
// ---------------------------------------------------------------------------

/// Runtime configuration for [`EngramTableStore`].
#[derive(Debug, Clone, Copy)]
pub struct EngramStoreConfig {
    pub cache_bytes: usize,
    pub io_threads: usize,
    pub stats_enabled: bool,
}

impl Default for EngramStoreConfig {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(1);
        Self {
            cache_bytes: DEFAULT_CACHE_MB * 1024 * 1024,
            io_threads: default_threads,
            stats_enabled: false,
        }
    }
}

impl EngramStoreConfig {
    pub fn from_env() -> Self {
        let defaults = Self::default();
        let cache_mb = std::env::var("M3TIS_ENGRAM_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_CACHE_MB as u64);
        let cache_bytes =
            usize::try_from(cache_mb.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX);
        let io_threads = std::env::var("M3TIS_ENGRAM_IO_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_IO_THREADS))
            .unwrap_or(defaults.io_threads);
        let stats_enabled = parse_env_bool("M3TIS_ENGRAM_STATS", false);
        Self {
            cache_bytes,
            io_threads,
            stats_enabled,
        }
    }
}

fn parse_env_bool(name: &str, default: bool) -> bool {
    let Ok(raw) = std::env::var(name) else {
        return default;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => false,
        "1" | "true" | "on" | "yes" => true,
        _ => default,
    }
}

/// Returned FP8 weight bytes (`F8_E4M3`) and E8M0 scale bytes (`F8_E8M0`) for one Engram layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramRows {
    /// Contiguous `[num_rows, head_dim]` bytes (`F8_E4M3`).
    pub weights: Vec<u8>,
    /// Contiguous `[num_rows, head_dim / 32]` bytes (`F8_E8M0`).
    pub scales: Vec<u8>,
    pub num_rows: usize,
    pub head_dim: usize,
    pub scale_dim: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngramCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub io_bytes: u64,
    pub cache_capacity_rows: usize,
}

/// Flat pre-allocated 4-way set-associative RAM row cache with exact per-set LRU.
/// Key packs `(layer_hash_idx << 32) | row_id` so one bounded slab is shared across all layers.
struct RowCache {
    num_sets: usize,
    row_bytes: usize,
    head_dim: usize,
    scale_dim: usize,
    tags: Vec<u64>,
    ranks: Vec<u8>,
    data: Vec<u8>,
}

impl RowCache {
    fn try_new(budget_bytes: usize, head_dim: usize, scale_dim: usize) -> Result<Self> {
        let row_bytes = head_dim
            .checked_add(scale_dim)
            .ok_or("engram cache row size overflow")?;
        let slot_bytes = row_bytes
            .checked_add(std::mem::size_of::<u64>() + std::mem::size_of::<u8>())
            .ok_or("engram cache slot size overflow")?;
        let set_bytes = slot_bytes
            .checked_mul(WAYS)
            .ok_or("engram cache set size overflow")?;
        let num_sets = if row_bytes == 0 || set_bytes == 0 {
            0
        } else {
            budget_bytes / set_bytes
        };
        if num_sets == 0 {
            return Ok(Self {
                num_sets: 0,
                row_bytes,
                head_dim,
                scale_dim,
                tags: Vec::new(),
                ranks: Vec::new(),
                data: Vec::new(),
            });
        }
        let slots = num_sets
            .checked_mul(WAYS)
            .ok_or("engram cache slot count overflow")?;
        let data_bytes = slots
            .checked_mul(row_bytes)
            .ok_or("engram cache data size overflow")?;

        let mut tags = Vec::new();
        tags.try_reserve_exact(slots)
            .map_err(|_| "failed to allocate engram cache tag table")?;
        tags.resize(slots, EMPTY_TAG);

        let mut ranks = Vec::new();
        ranks
            .try_reserve_exact(slots)
            .map_err(|_| "failed to allocate engram cache rank table")?;
        for _ in 0..num_sets {
            for w in 0..WAYS {
                ranks.push(w as u8);
            }
        }

        let mut data = Vec::new();
        data.try_reserve_exact(data_bytes)
            .map_err(|_| "failed to allocate engram cache data slab")?;
        data.resize(data_bytes, 0);

        Ok(Self {
            num_sets,
            row_bytes,
            head_dim,
            scale_dim,
            tags,
            ranks,
            data,
        })
    }

    #[inline]
    fn pack_key(layer_hash_idx: usize, row_id: u32) -> u64 {
        ((layer_hash_idx as u64) << 32) | (row_id as u64)
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.num_sets * WAYS
    }

    #[inline]
    fn set_index(&self, key: u64) -> usize {
        let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z as u128) * (self.num_sets as u128)) >> 64) as usize
    }

    #[inline]
    fn touch(&mut self, base: usize, hit_way: usize) {
        let old_rank = self.ranks[base + hit_way];
        if old_rank == 0 {
            return;
        }
        for w in 0..WAYS {
            let r = &mut self.ranks[base + w];
            if *r < old_rank {
                *r += 1;
            }
        }
        self.ranks[base + hit_way] = 0;
    }

    #[inline]
    fn get_split_into(&mut self, key: u64, dst_w: &mut [u8], dst_s: &mut [u8]) -> bool {
        if self.num_sets == 0 {
            return false;
        }
        let base = self.set_index(key) * WAYS;
        for w in 0..WAYS {
            if self.tags[base + w] == key {
                let off = (base + w) * self.row_bytes;
                let row = &self.data[off..off + self.row_bytes];
                dst_w.copy_from_slice(&row[..self.head_dim]);
                dst_s.copy_from_slice(&row[self.head_dim..self.head_dim + self.scale_dim]);
                self.touch(base, w);
                return true;
            }
        }
        false
    }

    #[inline]
    fn insert_split(&mut self, key: u64, src_w: &[u8], src_s: &[u8]) {
        if self.num_sets == 0 {
            return;
        }
        debug_assert_ne!(key, EMPTY_TAG);
        debug_assert_eq!(src_w.len(), self.head_dim);
        debug_assert_eq!(src_s.len(), self.scale_dim);
        let base = self.set_index(key) * WAYS;
        let mut empty_way = None;
        let mut lru_way = 0usize;
        let mut max_rank = 0u8;
        for w in 0..WAYS {
            let tag = self.tags[base + w];
            if tag == key {
                let off = (base + w) * self.row_bytes;
                let row = &mut self.data[off..off + self.row_bytes];
                row[..self.head_dim].copy_from_slice(src_w);
                row[self.head_dim..self.head_dim + self.scale_dim].copy_from_slice(src_s);
                self.touch(base, w);
                return;
            }
            if tag == EMPTY_TAG && empty_way.is_none() {
                empty_way = Some(w);
            }
            let r = self.ranks[base + w];
            if r >= max_rank {
                max_rank = r;
                lru_way = w;
            }
        }
        let victim = empty_way.unwrap_or(lru_way);
        self.tags[base + victim] = key;
        let off = (base + victim) * self.row_bytes;
        let row = &mut self.data[off..off + self.row_bytes];
        row[..self.head_dim].copy_from_slice(src_w);
        row[self.head_dim..self.head_dim + self.scale_dim].copy_from_slice(src_s);
        self.touch(base, victim);
    }
}

#[derive(Clone, Copy)]
struct TensorSpan {
    file_idx: usize,
    file_offset: u64,
    row_bytes: usize,
}

impl TensorSpan {
    #[inline]
    fn row_offset(&self, row_id: u32) -> u64 {
        self.file_offset + (row_id as u64) * (self.row_bytes as u64)
    }
}

struct LayerSpan {
    num_embeddings: usize,
    weight: TensorSpan,
    scale: TensorSpan,
}

struct FileMeta {
    file_len: u64,
    tail: Vec<u8>,
}

struct ReadPlan {
    aligned: u64,
    whole: usize,
    start: usize,
    len: usize,
    tail_len: usize,
}

impl ReadPlan {
    #[inline]
    fn build(meta: &FileMeta, off: u64, row_bytes: usize) -> Self {
        let tail_start = meta.file_len - meta.tail.len() as u64;
        let aligned = (off / PAGE as u64) * PAGE as u64;
        let end = (off + row_bytes as u64).div_ceil(PAGE as u64) * PAGE as u64;
        let whole = (end.min(tail_start) - aligned) as usize;
        let start = (off % PAGE as u64) as usize;
        let tail_len = if end > tail_start { meta.tail.len() } else { 0 };
        Self {
            aligned,
            whole,
            start,
            len: row_bytes,
            tail_len,
        }
    }
}

fn pread_exact(fd: c_int, dst: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < dst.len() {
        let rc = unsafe {
            pread(
                fd,
                dst[done..].as_mut_ptr().cast::<c_void>(),
                dst.len() - done,
                offset as i64,
            )
        };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short pread on engram shard",
            ));
        }
        done += rc as usize;
        offset += rc as u64;
    }
    Ok(())
}

struct IoLane {
    // Field order matters: destroy/unregister io_uring before freeing bounce slab or closing fds.
    ring: Option<IoRing>,
    pages: Option<Box<[Buffer]>>,
    fixed_buf_idx: i32,
    files: Vec<DirectFile>,
    ops: Vec<ReadOp>,
    plans: Vec<ReadPlan>,
    retired: bool,
}

impl IoLane {
    fn new(files: Vec<DirectFile>, force_pread: bool) -> std::io::Result<Self> {
        let mut pages = vec![Buffer([0; 2 * PAGE]); IO_BATCH].into_boxed_slice();
        let (ring, fixed_buf_idx) = if force_pread {
            (None, -1)
        } else {
            match IoRing::new(IO_BATCH as u32, false) {
                Ok(mut ring) => {
                    let slab_len = std::mem::size_of_val(pages.as_ref());
                    let fixed = if ring
                        .register_buffers(&[(pages.as_mut_ptr().cast::<u8>(), slab_len)])
                        .is_ok()
                    {
                        0
                    } else {
                        -1
                    };
                    (Some(ring), fixed)
                }
                Err(_) => (None, -1),
            }
        };
        Ok(Self {
            ring,
            pages: Some(pages),
            fixed_buf_idx,
            files,
            ops: Vec::with_capacity(IO_BATCH),
            plans: Vec::with_capacity(IO_BATCH),
            retired: false,
        })
    }

    #[inline]
    fn is_retired(&self) -> bool {
        self.retired
            || self.pages.is_none()
            || self.ring.as_ref().is_some_and(IoRing::is_poisoned)
    }

    #[inline]
    fn uses_uring(&self) -> bool {
        self.ring.is_some()
    }

    fn read_rows(
        &mut self,
        layer: &LayerSpan,
        files_meta: &[FileMeta],
        miss_ids: &[u32],
        out_w: &mut [u8],
        out_s: &mut [u8],
    ) -> Result<u64> {
        if miss_ids.is_empty() {
            return Ok(0);
        }
        if self.is_retired() {
            return Err("engram I/O ring retired".into());
        }
        let hd = layer.weight.row_bytes;
        let sd = layer.scale.row_bytes;
        if out_w.len() != miss_ids.len() * hd || out_s.len() != miss_ids.len() * sd {
            return Err("engram output buffer length mismatch".into());
        }

        let mut total_bytes = 0u64;
        for ((batch, chunk_w), chunk_s) in miss_ids
            .chunks(ROWS_PER_IO_BATCH)
            .zip(out_w.chunks_mut(ROWS_PER_IO_BATCH * hd))
            .zip(out_s.chunks_mut(ROWS_PER_IO_BATCH * sd))
        {
            self.ops.clear();
            self.plans.clear();
            let pages = self.pages.as_mut().ok_or("engram I/O ring retired")?;

            for (i, &id) in batch.iter().enumerate() {
                if (id as usize) >= layer.num_embeddings {
                    return Err("engram row id outside table".into());
                }
                let spans = [
                    (layer.weight, 2 * i),
                    (layer.scale, 2 * i + 1),
                ];
                for (span, slot) in spans {
                    let meta = &files_meta[span.file_idx];
                    let off = span.row_offset(id);
                    let plan = ReadPlan::build(meta, off, span.row_bytes);
                    if plan.whole > 0 {
                        let fd = self.files[span.file_idx].fd();
                        if self.ring.is_some() {
                            self.ops.push(ReadOp {
                                fd,
                                offset: plan.aligned,
                                len: plan.whole,
                                dst: pages[slot].0.as_mut_ptr(),
                                fixed_buf_idx: self.fixed_buf_idx,
                                user_data: slot as u64,
                            });
                        } else {
                            pread_exact(fd, &mut pages[slot].0[..plan.whole], plan.aligned)?;
                            total_bytes += plan.whole as u64;
                        }
                    }
                    if plan.tail_len > 0 {
                        pages[slot].0[plan.whole..plan.whole + plan.tail_len]
                            .copy_from_slice(&meta.tail);
                    }
                    self.plans.push(plan);
                }
            }

            if !self.ops.is_empty() {
                if let Some(ring) = self.ring.as_mut() {
                    let mut stats = IoStats::default();
                    if let Err((err, drained)) = ring.read_batch_sync_checked(&self.ops, &mut stats)
                    {
                        if !drained && !ring.cancel_and_drain() {
                            self.retired = true;
                            if let Some(leaked) = self.pages.take() {
                                std::mem::forget(leaked);
                            }
                        }
                        return Err(err.into());
                    }
                    total_bytes += stats.bytes;
                }
            }

            let pages = self.pages.as_ref().ok_or("engram I/O ring retired")?;
            for i in 0..batch.len() {
                let pw = &self.plans[2 * i];
                let ps = &self.plans[2 * i + 1];
                chunk_w[i * hd..(i + 1) * hd]
                    .copy_from_slice(&pages[2 * i].0[pw.start..pw.start + pw.len]);
                chunk_s[i * sd..(i + 1) * sd]
                    .copy_from_slice(&pages[2 * i + 1].0[ps.start..ps.start + ps.len]);
            }
        }
        Ok(total_bytes)
    }
}

struct IoJob {
    layer_idx: usize,
    ids_ptr: *const u32,
    ids_len: usize,
    out_w_ptr: *mut u8,
    out_w_len: usize,
    out_s_ptr: *mut u8,
    out_s_len: usize,
}

// SAFETY: `IoPool::read_rows` gives every helper disjoint slices of `miss_ids`, `out_w`, and
// `out_s`, and drains all dispatched helpers (including on unwind via `DrainHelpers`) before
// any slice can be observed, modified, or freed.
unsafe impl Send for IoJob {}

struct IoHelper {
    req_tx: Option<mpsc::SyncSender<IoJob>>,
    done_rx: mpsc::Receiver<std::result::Result<u64, (String, bool)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for IoHelper {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct DrainHelpers<'a> {
    helpers: &'a [IoHelper],
    dispatched: usize,
}

impl Drop for DrainHelpers<'_> {
    fn drop(&mut self) {
        while self.dispatched > 0 {
            self.dispatched -= 1;
            let _ = self.helpers[self.dispatched].done_rx.recv();
        }
    }
}

struct IoPool {
    local: IoLane,
    helpers: Vec<IoHelper>,
    retired: bool,
}

impl IoPool {
    fn new(
        files: Vec<DirectFile>,
        layers: Arc<Vec<LayerSpan>>,
        files_meta: Arc<Vec<FileMeta>>,
        io_threads: usize,
        force_pread: bool,
    ) -> Result<Self> {
        let num_lanes = io_threads.clamp(1, MAX_IO_THREADS);
        let mut helpers = Vec::with_capacity(num_lanes.saturating_sub(1));
        for w in 1..num_lanes {
            let helper_files = files
                .iter()
                .map(DirectFile::try_clone)
                .collect::<std::io::Result<Vec<_>>>()?;
            let helper_layers = Arc::clone(&layers);
            let helper_meta = Arc::clone(&files_meta);
            let (req_tx, req_rx) = mpsc::sync_channel::<IoJob>(1);
            let (done_tx, done_rx) =
                mpsc::sync_channel::<std::result::Result<u64, (String, bool)>>(1);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<std::io::Result<()>>(1);
            let thread = std::thread::Builder::new()
                .name(format!("m3tis-engram-io-{w}"))
                .spawn(move || {
                    let mut lane = match IoLane::new(helper_files, force_pread) {
                        Ok(lane) => lane,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                    if ready_tx.send(Ok(())).is_err() {
                        return;
                    }
                    for job in req_rx {
                        // SAFETY: Coordinator keeps slices valid & disjoint until `done_tx.send`.
                        let ids = unsafe { std::slice::from_raw_parts(job.ids_ptr, job.ids_len) };
                        let out_w =
                            unsafe { std::slice::from_raw_parts_mut(job.out_w_ptr, job.out_w_len) };
                        let out_s =
                            unsafe { std::slice::from_raw_parts_mut(job.out_s_ptr, job.out_s_len) };
                        let res = lane
                            .read_rows(&helper_layers[job.layer_idx], &helper_meta, ids, out_w, out_s)
                            .map_err(|e| (e.to_string(), lane.is_retired()));
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                })?;
            ready_rx.recv()??;
            helpers.push(IoHelper {
                req_tx: Some(req_tx),
                done_rx,
                thread: Some(thread),
            });
        }
        let local = IoLane::new(files, force_pread)?;
        Ok(Self {
            local,
            helpers,
            retired: false,
        })
    }

    #[inline]
    fn num_lanes(&self) -> usize {
        1 + self.helpers.len()
    }

    #[inline]
    fn is_retired(&self) -> bool {
        self.retired || self.local.is_retired()
    }

    #[inline]
    fn uses_uring(&self) -> bool {
        self.local.uses_uring()
    }

    fn read_rows(
        &mut self,
        layer_idx: usize,
        layer: &LayerSpan,
        files_meta: &[FileMeta],
        miss_ids: &[u32],
        out_w: &mut [u8],
        out_s: &mut [u8],
    ) -> Result<u64> {
        if miss_ids.is_empty() {
            return Ok(0);
        }
        if self.is_retired() {
            return Err("engram I/O ring retired".into());
        }
        let hd = layer.weight.row_bytes;
        let sd = layer.scale.row_bytes;
        let n_lanes = self.num_lanes();
        if n_lanes == 1 || miss_ids.len() < PARALLEL_MIN_MISSES {
            let res = self.local.read_rows(layer, files_meta, miss_ids, out_w, out_s);
            if self.local.is_retired() {
                self.retired = true;
            }
            return res;
        }

        let active_lanes = n_lanes.min(miss_ids.len());
        let base_chunk = miss_ids.len() / active_lanes;
        let extra = miss_ids.len() % active_lanes;
        let local_len = base_chunk + usize::from(extra > 0);
        let (local_ids, mut rem_ids) = miss_ids.split_at(local_len);
        let (local_w, mut rem_w) = out_w.split_at_mut(local_len * hd);
        let (local_s, mut rem_s) = out_s.split_at_mut(local_len * sd);

        let mut guard = DrainHelpers {
            helpers: &self.helpers,
            dispatched: 0,
        };
        let mut first_err: Option<String> = None;
        for lane in 1..active_lanes {
            let len = base_chunk + usize::from(lane < extra);
            let (chunk_ids, next_ids) = rem_ids.split_at(len);
            let (chunk_w, next_w) = rem_w.split_at_mut(len * hd);
            let (chunk_s, next_s) = rem_s.split_at_mut(len * sd);
            rem_ids = next_ids;
            rem_w = next_w;
            rem_s = next_s;
            let job = IoJob {
                layer_idx,
                ids_ptr: chunk_ids.as_ptr(),
                ids_len: chunk_ids.len(),
                out_w_ptr: chunk_w.as_mut_ptr(),
                out_w_len: chunk_w.len(),
                out_s_ptr: chunk_s.as_mut_ptr(),
                out_s_len: chunk_s.len(),
            };
            let helper = &self.helpers[lane - 1];
            match helper.req_tx.as_ref().expect("live engram io helper").send(job) {
                Ok(()) => guard.dispatched += 1,
                Err(_) => {
                    self.retired = true;
                    first_err.get_or_insert_with(|| "engram I/O helper exited".to_string());
                    break;
                }
            }
        }

        let mut total_bytes = 0u64;
        if first_err.is_none() {
            match self
                .local
                .read_rows(layer, files_meta, local_ids, local_w, local_s)
            {
                Ok(b) => total_bytes += b,
                Err(e) => {
                    if self.local.is_retired() {
                        self.retired = true;
                    }
                    first_err = Some(e.to_string());
                }
            }
        }

        while guard.dispatched > 0 {
            let idx = guard.dispatched - 1;
            let res = self.helpers[idx].done_rx.recv();
            guard.dispatched = idx;
            match res {
                Ok(Ok(b)) => total_bytes += b,
                Ok(Err((e, lane_retired))) => {
                    if lane_retired {
                        self.retired = true;
                    }
                    first_err.get_or_insert(e);
                }
                Err(_) => {
                    self.retired = true;
                    first_err.get_or_insert_with(|| "engram I/O helper exited".to_string());
                }
            }
        }

        if let Some(err) = first_err {
            Err(err.into())
        } else {
            Ok(total_bytes)
        }
    }
}

#[derive(Clone, Copy)]
struct MissEntry {
    sort_key: (usize, u64),
    id: u32,
    head: u32,
}

struct GatherScratch {
    next_pos: Vec<u32>,
    miss_entries: Vec<MissEntry>,
    miss_ids: Vec<u32>,
    miss_map: HashMap<u32, u32>,
    fetched_w: Vec<u8>,
    fetched_s: Vec<u8>,
}

impl GatherScratch {
    fn new() -> Self {
        Self {
            next_pos: Vec::new(),
            miss_entries: Vec::new(),
            miss_ids: Vec::new(),
            miss_map: HashMap::new(),
            fetched_w: Vec::new(),
            fetched_s: Vec::new(),
        }
    }
}

struct DiskIoReq {
    layer_idx: usize,
    miss_ids: Vec<u32>,
    out_w: Vec<u8>,
    out_s: Vec<u8>,
    reply: mpsc::SyncSender<DiskIoResp>,
}

struct DiskIoResp {
    miss_ids: Vec<u32>,
    out_w: Vec<u8>,
    out_s: Vec<u8>,
    result: std::result::Result<u64, (String, bool)>,
}

struct DiskIoClient {
    tx: Option<mpsc::SyncSender<DiskIoReq>>,
    worker: Option<std::thread::JoinHandle<()>>,
    num_lanes: usize,
    uses_uring: bool,
    retired: bool,
}

impl Drop for DiskIoClient {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl DiskIoClient {
    fn spawn(
        files: Vec<DirectFile>,
        layers: Arc<Vec<LayerSpan>>,
        files_meta: Arc<Vec<FileMeta>>,
        io_threads: usize,
        force_pread: bool,
    ) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<DiskIoReq>(1);
        let (ready_tx, ready_rx) =
            mpsc::sync_channel::<std::result::Result<(usize, bool), String>>(1);
        let worker = std::thread::Builder::new()
            .name("m3tis-engram-io".into())
            .spawn(move || {
                let mut pool = match IoPool::new(files, Arc::clone(&layers), Arc::clone(&files_meta), io_threads, force_pread) {
                    Ok(pool) => pool,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                if ready_tx.send(Ok((pool.num_lanes(), pool.uses_uring()))).is_err() {
                    return;
                }
                for mut req in rx {
                    let n = req.miss_ids.len();
                    let layer = &layers[req.layer_idx];
                    let need_w = n * layer.weight.row_bytes;
                    let need_s = n * layer.scale.row_bytes;
                    let res = pool
                        .read_rows(
                            req.layer_idx,
                            layer,
                            &files_meta,
                            &req.miss_ids,
                            &mut req.out_w[..need_w],
                            &mut req.out_s[..need_s],
                        )
                        .map_err(|e| (e.to_string(), pool.is_retired()));
                    let _ = req.reply.send(DiskIoResp {
                        miss_ids: req.miss_ids,
                        out_w: req.out_w,
                        out_s: req.out_s,
                        result: res,
                    });
                }
            })?;
        let (num_lanes, uses_uring) = match ready_rx.recv() {
            Ok(Ok(info)) => info,
            Ok(Err(e)) => {
                let _ = worker.join();
                return Err(e.into());
            }
            Err(_) => {
                let _ = worker.join();
                return Err("engram I/O worker failed during startup".into());
            }
        };
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
            num_lanes,
            uses_uring,
            retired: false,
        })
    }

    #[inline]
    fn is_retired(&self) -> bool {
        self.retired
    }

    #[inline]
    fn num_lanes(&self) -> usize {
        self.num_lanes
    }

    #[inline]
    fn uses_uring(&self) -> bool {
        self.uses_uring
    }

    fn read_rows(&mut self, layer_idx: usize, scratch: &mut GatherScratch) -> Result<u64> {
        if self.retired {
            return Err("engram I/O ring retired".into());
        }
        let tx = self.tx.as_ref().ok_or("engram I/O worker closed")?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let req = DiskIoReq {
            layer_idx,
            miss_ids: std::mem::take(&mut scratch.miss_ids),
            out_w: std::mem::take(&mut scratch.fetched_w),
            out_s: std::mem::take(&mut scratch.fetched_s),
            reply: reply_tx,
        };
        if tx.send(req).is_err() {
            self.retired = true;
            return Err("engram I/O worker exited".into());
        }
        let resp = match reply_rx.recv() {
            Ok(resp) => resp,
            Err(_) => {
                self.retired = true;
                return Err("engram I/O worker exited".into());
            }
        };
        scratch.miss_ids = resp.miss_ids;
        scratch.fetched_w = resp.out_w;
        scratch.fetched_s = resp.out_s;
        match resp.result {
            Ok(bytes) => Ok(bytes),
            Err((err, retired)) => {
                if retired {
                    self.retired = true;
                }
                Err(err.into())
            }
        }
    }
}

struct DiskBackend {
    io: DiskIoClient,
    layers: Arc<Vec<LayerSpan>>,
    cache: RowCache,
    scratch: GatherScratch,
}

enum StoreBackend {
    Disk(DiskBackend),
    InMemory {
        weights: Vec<Vec<u8>>,
        scales: Vec<Vec<u8>>,
    },
}

struct StoreInner {
    backend: StoreBackend,
    stats: EngramCacheStats,
}

/// Thread-safe sparse FP8+E8M0 row store for DeepSeek-V4.1 Engram tables.
pub struct EngramTableStore {
    layout: EngramLayout,
    head_dim: usize,
    scale_dim: usize,
    stats_enabled: bool,
    inner: Mutex<StoreInner>,
}

fn write_stats_line(w: &mut dyn Write, msg: std::fmt::Arguments<'_>) {
    let _ = w.write_fmt(msg);
    let _ = w.write_all(b"\n");
}

impl EngramTableStore {
    /// Open Engram embedding tables from `checkpoint_index`, preferring `engram_dir` when supplied.
    #[cfg(test)]
    pub fn open(
        checkpoint_index: &SafetensorsIndex,
        engram_dir: Option<&Path>,
        layout: &EngramLayout,
        cfg: EngramStoreConfig,
    ) -> Result<Self> {
        let external = match engram_dir {
            Some(p) if p.is_file() => Some(SafetensorsIndex::open_file(p)?),
            Some(p) => Some(SafetensorsIndex::open_dir(p)?),
            None => None,
        };
        Self::open_internal(checkpoint_index, external.as_ref(), layout, cfg, false)
    }

    /// Open Engram embedding tables directly from a single `SafetensorsIndex`.
    pub fn open_from_index(
        index: &SafetensorsIndex,
        layout: &EngramLayout,
        cfg: EngramStoreConfig,
    ) -> Result<Self> {
        Self::open_internal(index, None, layout, cfg, false)
    }

    /// Build an in-memory store for synthetic/unit/GPU E2E tests without multi-GiB shards.
    pub fn from_in_memory(
        layout: &EngramLayout,
        weights: Vec<Vec<u8>>,
        scales: Vec<Vec<u8>>,
        _cfg: EngramStoreConfig,
    ) -> Result<Self> {
        let n_layers = layout.n_layers();
        let head_dim = layout.head_dim;
        let scale_dim = layout.scale_dim();
        if weights.len() != n_layers || scales.len() != n_layers {
            return Err(format!(
                "in-memory engram tables must have {n_layers} layers (got weights={}, scales={})",
                weights.len(),
                scales.len()
            )
            .into());
        }
        for (l, &n_emb) in layout.num_embeddings.iter().enumerate() {
            let want_w = n_emb
                .checked_mul(head_dim)
                .ok_or("engram in-memory weight size overflow")?;
            let want_s = n_emb
                .checked_mul(scale_dim)
                .ok_or("engram in-memory scale size overflow")?;
            if weights[l].len() != want_w {
                return Err(format!(
                    "in-memory engram layer {} weight len {} != expected {want_w}",
                    layout.layer_ids[l],
                    weights[l].len()
                )
                .into());
            }
            if scales[l].len() != want_s {
                return Err(format!(
                    "in-memory engram layer {} scale len {} != expected {want_s}",
                    layout.layer_ids[l],
                    scales[l].len()
                )
                .into());
            }
        }
        Ok(Self {
            layout: layout.clone(),
            head_dim,
            scale_dim,
            stats_enabled: false,
            inner: Mutex::new(StoreInner {
                backend: StoreBackend::InMemory { weights, scales },
                stats: EngramCacheStats::default(),
            }),
        })
    }

    fn open_internal(
        checkpoint_index: &SafetensorsIndex,
        external_index: Option<&SafetensorsIndex>,
        layout: &EngramLayout,
        cfg: EngramStoreConfig,
        force_pread: bool,
    ) -> Result<Self> {
        let head_dim = layout.head_dim;
        let scale_dim = layout.scale_dim();

        let mut open_map: HashMap<(bool, usize), usize> = HashMap::new();
        let mut files: Vec<DirectFile> = Vec::new();
        let mut files_meta: Vec<FileMeta> = Vec::new();
        let mut layers: Vec<LayerSpan> = Vec::with_capacity(layout.n_layers());

        let mut register_tensor = |name: &str,
                                   want_dtype: &str,
                                   want_shape: [usize; 2],
                                   row_bytes: usize|
         -> Result<TensorSpan> {
            let (is_ext, idx) = match external_index {
                Some(ext) if ext.tensors.contains_key(name) => (true, ext),
                _ => (false, checkpoint_index),
            };
            let loc = idx.get(name)?;
            if loc.dtype != want_dtype {
                return Err(format!(
                    "engram tensor {name} dtype {} != expected {want_dtype}",
                    loc.dtype
                )
                .into());
            }
            if loc.shape != want_shape {
                return Err(format!(
                    "engram tensor {name} shape {:?} != expected {:?}",
                    loc.shape, want_shape
                )
                .into());
            }
            let file_idx = match open_map.get(&(is_ext, loc.shard_idx)).copied() {
                Some(i) => i,
                None => {
                    let st_file = idx.shard_file(loc.shard_idx)?;
                    let df = DirectFile::open_from_fd(st_file.as_raw_fd())?;
                    let mut tail = vec![0u8; df.len as usize % PAGE];
                    let tail_start = df.len - tail.len() as u64;
                    if !tail.is_empty() {
                        st_file.read_exact_at(&mut tail, tail_start)?;
                    }
                    let i = files.len();
                    files.push(df);
                    files_meta.push(FileMeta {
                        file_len: files[i].len,
                        tail,
                    });
                    open_map.insert((is_ext, loc.shard_idx), i);
                    i
                }
            };
            let expected_bytes = (want_shape[0] as u64)
                .checked_mul(row_bytes as u64)
                .ok_or("engram tensor byte size overflow")?;
            if loc.nbytes as u64 != expected_bytes {
                return Err(format!(
                    "engram tensor {name} nbytes {} != expected {expected_bytes}",
                    loc.nbytes
                )
                .into());
            }
            if loc
                .file_offset
                .checked_add(expected_bytes)
                .is_none_or(|end| end > files_meta[file_idx].file_len)
            {
                return Err(format!("engram tensor {name} exceeds backing shard length").into());
            }
            Ok(TensorSpan {
                file_idx,
                file_offset: loc.file_offset,
                row_bytes,
            })
        };

        for (l, &layer_id) in layout.layer_ids.iter().enumerate() {
            let n_emb = layout.num_embeddings[l];
            let weight = register_tensor(
                &format!("layers.{layer_id}.engram.embed.weight"),
                "F8_E4M3",
                [n_emb, head_dim],
                head_dim,
            )?;
            let scale = register_tensor(
                &format!("layers.{layer_id}.engram.embed.scale"),
                "F8_E8M0",
                [n_emb, scale_dim],
                scale_dim,
            )?;
            layers.push(LayerSpan {
                num_embeddings: n_emb,
                weight,
                scale,
            });
        }

        let cache = RowCache::try_new(cfg.cache_bytes, head_dim, scale_dim)?;
        let cap = cache.capacity();
        let layers = Arc::new(layers);
        let files_meta = Arc::new(files_meta);
        let io = DiskIoClient::spawn(
            files,
            Arc::clone(&layers),
            Arc::clone(&files_meta),
            cfg.io_threads,
            force_pread,
        )?;

        Ok(Self {
            layout: layout.clone(),
            head_dim,
            scale_dim,
            stats_enabled: cfg.stats_enabled,
            inner: Mutex::new(StoreInner {
                backend: StoreBackend::Disk(DiskBackend {
                    io,
                    layers,
                    cache,
                    scratch: GatherScratch::new(),
                }),
                stats: EngramCacheStats {
                    cache_capacity_rows: cap,
                    ..EngramCacheStats::default()
                },
            }),
        })
    }

    #[inline]
    pub fn layout(&self) -> &EngramLayout {
        &self.layout
    }

    pub fn cache_stats(&self) -> EngramCacheStats {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.stats
    }

    pub fn reset_stats(&self) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.stats.hits = 0;
        guard.stats.misses = 0;
        guard.stats.io_bytes = 0;
    }

    pub(super) fn uses_uring(&self) -> bool {
        let guard = self.inner.lock().unwrap();
        match &guard.backend {
            StoreBackend::Disk(disk) => disk.io.uses_uring(),
            StoreBackend::InMemory { .. } => false,
        }
    }

    /// Fetch `row_ids` for Engram layer index `layer_hash_idx` (0..`layout.n_layers()`).
    pub fn fetch_layer(&self, layer_hash_idx: usize, row_ids: &[u32]) -> Result<EngramRows> {
        let n = row_ids.len();
        let mut weights = vec![0u8; n * self.head_dim];
        let mut scales = vec![0u8; n * self.scale_dim];
        self.fetch_layer_into(layer_hash_idx, row_ids, &mut weights, &mut scales)?;
        Ok(EngramRows {
            weights,
            scales,
            num_rows: n,
            head_dim: self.head_dim,
            scale_dim: self.scale_dim,
        })
    }

    /// Zero-allocation fetch into caller-supplied contiguous `[row_ids.len(), head_dim]` and
    /// `[row_ids.len(), scale_dim]` buffers.
    pub fn fetch_layer_into(
        &self,
        layer_hash_idx: usize,
        row_ids: &[u32],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
    ) -> Result<()> {
        if layer_hash_idx >= self.layout.n_layers() {
            return Err(format!(
                "engram layer_hash_idx {layer_hash_idx} out of range 0..{}",
                self.layout.n_layers()
            )
            .into());
        }
        let n_emb = self.layout.num_embeddings[layer_hash_idx];
        let hd = self.head_dim;
        let sd = self.scale_dim;
        let total = row_ids.len();
        if out_weights.len() != total * hd || out_scales.len() != total * sd {
            return Err(format!(
                "engram output buffer mismatch: got ({}, {}), expected ({}, {})",
                out_weights.len(),
                out_scales.len(),
                total * hd,
                total * sd
            )
            .into());
        }
        if total == 0 {
            return Ok(());
        }
        for (i, &id) in row_ids.iter().enumerate() {
            if id as usize >= n_emb {
                return Err(format!(
                    "engram row_ids[{i}]={id} out of range 0..{n_emb} for layer {}",
                    self.layout.layer_ids[layer_hash_idx]
                )
                .into());
            }
        }

        let t0 = self.stats_enabled.then(Instant::now);
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let StoreInner { backend, stats } = &mut *guard;

        match backend {
            StoreBackend::InMemory { weights, scales } => {
                let lw = &weights[layer_hash_idx];
                let ls = &scales[layer_hash_idx];
                for (r, &id) in row_ids.iter().enumerate() {
                    let idx = id as usize;
                    out_weights[r * hd..(r + 1) * hd].copy_from_slice(&lw[idx * hd..(idx + 1) * hd]);
                    out_scales[r * sd..(r + 1) * sd].copy_from_slice(&ls[idx * sd..(idx + 1) * sd]);
                }
                stats.hits += total as u64;
                Ok(())
            }
            StoreBackend::Disk(disk) => {
                if disk.io.is_retired() {
                    return Err("engram I/O ring retired".into());
                }
                if total >= EMPTY_POS as usize {
                    return Err("engram fetch exceeds u32 position capacity".into());
                }

                // Copy all cache hits before inserting misses so misses cannot evict same-batch hits.
                disk.scratch.next_pos.clear();
                disk.scratch.next_pos.resize(total, EMPTY_POS);
                disk.scratch.miss_entries.clear();
                disk.scratch.miss_map.clear();

                let layer_span = &disk.layers[layer_hash_idx];
                let mut hits = 0u64;
                for (r, &id) in row_ids.iter().enumerate() {
                    let key = RowCache::pack_key(layer_hash_idx, id);
                    if disk.cache.get_split_into(
                        key,
                        &mut out_weights[r * hd..(r + 1) * hd],
                        &mut out_scales[r * sd..(r + 1) * sd],
                    ) {
                        hits += 1;
                    } else {
                        let r_u32 = r as u32;
                        if let Some(&miss_idx) = disk.scratch.miss_map.get(&id) {
                            let entry = &mut disk.scratch.miss_entries[miss_idx as usize];
                            disk.scratch.next_pos[r] = entry.head;
                            entry.head = r_u32;
                        } else {
                            let miss_idx = disk.scratch.miss_entries.len() as u32;
                            disk.scratch.miss_map.insert(id, miss_idx);
                            disk.scratch.miss_entries.push(MissEntry {
                                sort_key: (layer_span.weight.file_idx, layer_span.weight.row_offset(id)),
                                id,
                                head: r_u32,
                            });
                        }
                    }
                }

                let unique_misses = disk.scratch.miss_entries.len();
                let mut io_bytes = 0u64;
                if unique_misses > 0 {
                    if unique_misses >= PARALLEL_MIN_MISSES {
                        disk.scratch
                            .miss_entries
                            .sort_unstable_by_key(|e| e.sort_key);
                    }
                    disk.scratch.miss_ids.clear();
                    disk.scratch
                        .miss_ids
                        .extend(disk.scratch.miss_entries.iter().map(|e| e.id));
                    let need_w = unique_misses * hd;
                    let need_s = unique_misses * sd;
                    if disk.scratch.fetched_w.len() < need_w {
                        disk.scratch.fetched_w.resize(need_w, 0);
                    }
                    if disk.scratch.fetched_s.len() < need_s {
                        disk.scratch.fetched_s.resize(need_s, 0);
                    }
                    io_bytes = disk.io.read_rows(layer_hash_idx, &mut disk.scratch)?;

                    for (k, entry) in disk.scratch.miss_entries.iter().enumerate() {
                        let rw = &disk.scratch.fetched_w[k * hd..(k + 1) * hd];
                        let rs = &disk.scratch.fetched_s[k * sd..(k + 1) * sd];
                        let mut pos = entry.head;
                        while pos != EMPTY_POS {
                            let r = pos as usize;
                            out_weights[r * hd..(r + 1) * hd].copy_from_slice(rw);
                            out_scales[r * sd..(r + 1) * sd].copy_from_slice(rs);
                            pos = disk.scratch.next_pos[r];
                        }
                        let key = RowCache::pack_key(layer_hash_idx, entry.id);
                        disk.cache.insert_split(key, rw, rs);
                    }
                }

                stats.hits += hits;
                stats.misses += unique_misses as u64;
                stats.io_bytes += io_bytes;

                if let Some(t0) = t0 {
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    let pct = (hits as f64) * 100.0 / (total as f64);
                    write_stats_line(
                        &mut std::io::stderr(),
                        format_args!(
                            "[engram] layer={} rows={total} hits={hits} ({pct:.1}%) uniq_miss={unique_misses} io={:.2}KiB ms={ms:.2} lanes={}",
                            self.layout.layer_ids[layer_hash_idx],
                            io_bytes as f64 / 1024.0,
                            disk.io.num_lanes(),
                        ),
                    );
                }
                Ok(())
            }
        }
    }

    /// Convenience helper taking the flat `[seq_len, n_layers, n_hash_cols]` output of
    /// [`NgramHashState::push`] and returning one [`EngramRows`] per Engram layer.
    pub fn fetch_all_layers(&self, hash_ids: &[u32], seq_len: usize) -> Result<Vec<EngramRows>> {
        let n_layers = self.layout.n_layers();
        let cols = self.layout.n_hash_cols();
        let expected = seq_len
            .checked_mul(n_layers)
            .and_then(|v| v.checked_mul(cols))
            .ok_or("engram hash_ids length overflow")?;
        if hash_ids.len() != expected {
            return Err(format!(
                "engram hash_ids len {} != expected {expected}",
                hash_ids.len()
            )
            .into());
        }
        let mut layer_ids = Vec::with_capacity(seq_len * cols);
        let mut out = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layer_ids.clear();
            for t in 0..seq_len {
                let start = (t * n_layers + l) * cols;
                layer_ids.extend_from_slice(&hash_ids[start..start + cols]);
            }
            out.push(self.fetch_layer(l, &layer_ids)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
fn _assert_types_send_sync() {
    fn assert_ss<T: Send + Sync>() {}
    assert_ss::<EngramHashTables>();
    assert_ss::<NgramHashState>();
    assert_ss::<EngramTableStore>();
}

// ---------------------------------------------------------------------------
// Unit tests (pure CPU — no GPU)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const SPEC_DIR: &str = "/tmp/ds4_spec/reap128";

    fn parse_i64_vec(v: &JsonVal) -> Vec<i64> {
        v.as_arr()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as i64)
            .collect()
    }

    fn parse_u64_vec(v: &JsonVal) -> Vec<u64> {
        v.as_arr()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as u64)
            .collect()
    }

    fn reap128_layout() -> EngramLayout {
        EngramLayout::new(
            vec![1, 14],
            vec![384_006_168, 384_016_682],
            4,
            16_000_000,
            8,
            256,
            2,
            99_092,
        )
        .unwrap()
    }

    fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut entries = Vec::with_capacity(tensors.len());
        for &(name, dtype, shape, data) in tensors {
            let start = body.len();
            body.extend_from_slice(data);
            let end = body.len();
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let hdr_bytes = header.as_bytes();
        let mut raw = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
        raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(hdr_bytes);
        raw.extend_from_slice(&body);
        std::fs::write(path, &raw).unwrap();
        raw
    }

    fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            out.push(((x >> 33) ^ (i as u64)) as u8);
        }
        out
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir().join(format!(
                "m3tis_engram_test_{}_{}",
                std::process::id(),
                tag
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn primality_layout_offsets_and_multipliers() {
        assert!(!is_prime(0));
        assert!(!is_prime(1));
        assert!(is_prime(2));
        assert!(is_prime(3));
        assert!(!is_prime(4));
        assert!(is_prime(16_000_057));
        assert!(!is_prime(16_000_057 * 16_000_079));
        // Strong pseudoprime edge case for small bases (3,215,031,751 = 151 * 751 * 28351).
        assert!(!is_prime(3_215_031_751));

        // Always verify NumPy PCG64 + SeedSequence deterministically for layers 1, 14, and 7.
        let mults = compute_hash_multipliers(&[1, 14], 4, 99_092).unwrap();
        assert_eq!(
            mults,
            vec![
                vec![
                    76_632_096_046_245,
                    4_839_876_093_313,
                    35_959_672_319_349,
                    73_987_337_458_391,
                ],
                vec![
                    67_716_810_739_261,
                    51_510_806_800_915,
                    30_921_347_202_721,
                    82_619_226_485_591,
                ],
            ]
        );
        // Verify another distinct layer_id produces valid odd, non-overflowing multipliers.
        let extra = compute_hash_multipliers(&[7], 4, 99_092).unwrap();
        let max_mult = ((i64::MAX as u64) / 99_092) as i64;
        assert_eq!(extra.len(), 1);
        assert_eq!(extra[0].len(), 4);
        for &m in &extra[0] {
            assert!(m > 0 && m <= max_mult && m & 1 == 1, "bad multiplier {m}");
        }
        assert_ne!(extra[0], mults[0]);
        assert_ne!(extra[0], mults[1]);
    }

    #[test]
    #[ignore = "requires /tmp/ds4_spec upstream engram.json"]
    fn primality_layout_offsets_and_multipliers_match_engram_json() {
        let layout = reap128_layout();
        let mults = compute_hash_multipliers(&[1, 14], 4, 99_092).unwrap();
        let spec_path = Path::new(SPEC_DIR).join("engram.json");
        assert!(spec_path.is_file(), "missing {}", spec_path.display());
        let ej = parse_json(&std::fs::read(&spec_path).unwrap()).unwrap();
        for (l, p_val) in ej.get("primes").unwrap().as_arr().unwrap().iter().enumerate() {
            assert_eq!(layout.flat_primes[l], parse_u64_vec(p_val));
        }
        for (l, o_val) in ej.get("offsets").unwrap().as_arr().unwrap().iter().enumerate() {
            assert_eq!(layout.offsets[l], parse_u64_vec(o_val));
        }
        for (l, m_val) in ej
            .get("multipliers")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .enumerate()
        {
            assert_eq!(mults[l], parse_i64_vec(m_val));
        }

        // Also validate parsing from config.json.
        let cfg_path = Path::new(SPEC_DIR).join("config.json");
        if cfg_path.is_file() {
            let cfg_json = parse_json(&std::fs::read(&cfg_path).unwrap()).unwrap();
            let parsed = EngramLayout::from_config_json(&cfg_json).unwrap().unwrap();
            assert_eq!(parsed, layout);
        }
    }

    #[test]
    fn normalizer_handles_ascii_accents_bengali_mc_hangul_space_and_fffd() {
        // ASCII + lowercase + whitespace collapse + trim
        assert_eq!(normalize_engram_text("  Hello\t\r\nWORLD  "), "hello world");
        // Single space and multi-space preserved as " "
        assert_eq!(normalize_engram_text(" "), " ");
        assert_eq!(normalize_engram_text("  \t\n  "), " ");
        assert_eq!(normalize_engram_text("\u{00A0}"), " ");
        // Accented Latin (NFKC + NFD + strip Mn)
        assert_eq!(normalize_engram_text("Café"), "cafe");
        assert_eq!(normalize_engram_text("ﬁ"), "fi");
        // Bengali spacing combining mark `Mc` (U+09BE) stripped
        assert_eq!(normalize_engram_text("\u{09BE}\u{09B0}"), "\u{09B0}");
        assert_eq!(normalize_engram_text("\u{09BE}"), "");
        // Enclosing mark `Me` (U+20DD) stripped
        assert_eq!(normalize_engram_text("A\u{20DD}"), "a");
        // Hangul syllable algorithmic decomposition (가 = U+AC00 -> ᄀ U+1100 + ᅡ U+1161)
        assert_eq!(normalize_engram_text("가"), "\u{1100}\u{1161}");
        // 각 = U+AC01 -> ᄀ + ᅡ + ᆨ (U+11A8)
        assert_eq!(normalize_engram_text("각"), "\u{1100}\u{1161}\u{11A8}");

        // Synthetic tokenizer.json covering ByteLevel, added_tokens override, U+FFFD fallback,
        // single space, empty-after-strip fallback, and case/accent collapsing.
        let tok_json = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {
                "vocab": {
                    "old_zero": 0,
                    "ĠThe": 1,
                    "the": 2,
                    "THE": 3,
                    "Ġ": 4,
                    "ĠĠ": 5,
                    "ð": 6,
                    "à¦¾": 7,
                    "à¦°": 8,
                    "à¦¾à¦°": 9
                }
            },
            "added_tokens": [
                {"id": 0, "content": "<|bos|>"}
            ]
        }"#;
        let (map, comp_vocab) = build_compressed_token_map_from_json(tok_json.as_bytes()).unwrap();
        assert_eq!(map.len(), 10);
        // "ĠThe", "the", "THE" all normalize to "the".
        assert_eq!(map[1], map[2]);
        assert_eq!(map[2], map[3]);
        // "Ġ" and "ĠĠ" both normalize to single space " ".
        assert_eq!(map[4], map[5]);
        assert_ne!(map[4], map[1]);
        // Partial UTF-8 byte `ð` (0xF0) decodes with U+FFFD, keyed by raw token string.
        assert_ne!(map[6], map[0]);
        assert_ne!(map[6], map[4]);
        // Bengali "া" (0xE0 0xA6 0xBE) normalizes to "" -> falls back to raw "া", distinct from "র".
        assert_ne!(map[7], map[8]);
        // Bengali "ার" strips Mc -> equals "র".
        assert_eq!(map[9], map[8]);
        // Added token overrides id 0 with literal "<|bos|>".
        assert_eq!(map[0], 0);
        assert_eq!(comp_vocab, 6);
    }

    #[test]
    #[ignore = "requires /tmp/ds4_spec/reap128 tokenizer & dsv41_token_map.json"]
    fn build_compressed_token_map_zero_mismatches_on_reap128() {
        let dir = Path::new(SPEC_DIR);
        let tok_path = dir.join("tokenizer.json");
        let ref_path = dir.join("dsv41_token_map.json");
        assert!(tok_path.is_file(), "missing {}", tok_path.display());
        assert!(ref_path.is_file(), "missing {}", ref_path.display());
        let (got, comp_vocab) = build_compressed_token_map(&tok_path).unwrap();
        let (want, want_vocab) =
            load_compressed_token_map_json(&ref_path, Some(129_280), 99_092).unwrap();
        assert_eq!(comp_vocab, want_vocab);
        assert_eq!(got.len(), want.len());
        let mismatches = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(mismatches, 0, "expected 0/129,280 mismatches");

        // Verify fast-path loader agrees identically.
        let (fast, fast_vocab) =
            load_or_build_compressed_token_map(dir, Some(129_280), 99_092).unwrap();
        assert_eq!(fast_vocab, 99_092);
        assert_eq!(fast, want);
    }

    #[test]
    #[ignore = "requires /tmp/ds4_spec/reap128 engram.json & dsv41_token_map.json"]
    fn all_six_golden_cases_match_bit_for_bit_with_streaming_and_restore() {
        let dir = Path::new(SPEC_DIR);
        let spec_path = dir.join("engram.json");
        let ref_map_path = dir.join("dsv41_token_map.json");
        assert!(spec_path.is_file(), "missing {}", spec_path.display());
        assert!(ref_map_path.is_file(), "missing {}", ref_map_path.display());

        let layout = reap128_layout();
        let tables = Arc::new(
            EngramHashTables::from_checkpoint(layout.clone(), dir, Some(129_280)).unwrap(),
        );
        let ej = parse_json(&std::fs::read(&spec_path).unwrap()).unwrap();
        let cases = ej.get("cases").unwrap().as_arr().unwrap();
        assert_eq!(cases.len(), 6);

        let stride = layout.n_layers() * layout.n_hash_cols();
        let mut total_rows_checked = 0usize;

        for case in cases {
            let name = case.get_str("name").unwrap();
            let raw_ids = parse_i64_vec(case.get("ids").unwrap());
            let start = case.get_i64("start").unwrap() as usize;
            let n = case.get_i64("n").unwrap() as usize;
            let expected: Vec<u32> = case
                .get("rows")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as u32)
                .collect();
            assert_eq!(expected.len(), n * stride, "case {name} rows shape");

            let ids: Vec<i32> = raw_ids.iter().map(|&x| if x < 0 { 0 } else { x as i32 }).collect();
            let mask: Vec<bool> = raw_ids.iter().map(|&x| x >= 0).collect();

            // 1. Full sequence streaming from 0, slicing [start .. start + n].
            let mut full_state = NgramHashState::new(Arc::clone(&tables));
            let all_rows = full_state.push(&ids, Some(&mask)).unwrap();
            assert_eq!(
                &all_rows[start * stride..(start + n) * stride],
                expected.as_slice(),
                "full mismatch on case {name}"
            );

            // 2. Snapshot right before `start`, restore into fresh state, and verify bit-for-bit.
            let mut prefix_state = NgramHashState::new(Arc::clone(&tables));
            if start > 0 {
                let _ = prefix_state.push(&ids[..start], Some(&mask[..start])).unwrap();
            }
            let snap = prefix_state.snapshot_tail();
            assert_eq!(snap.pos, start);
            assert_eq!(snap.tail.len(), start.min(layout.max_ngram_size - 1));

            let mut resumed = NgramHashState::new(Arc::clone(&tables));
            resumed.restore_tail(&snap).unwrap();
            let mut got = vec![0u32; n * stride];
            resumed
                .push_at(start, &ids[start..start + n], Some(&mask[start..start + n]), &mut got)
                .unwrap();
            assert_eq!(got, expected, "snapshot/restore mismatch on case {name}");

            // 3. Single-token decode step-by-step from restored snapshot.
            let mut stepped = NgramHashState::new(Arc::clone(&tables));
            stepped.restore_tail(&snap).unwrap();
            let mut step_out = vec![0u32; n * stride];
            for i in 0..n {
                stepped
                    .step_one(
                        ids[start + i],
                        mask[start + i],
                        &mut step_out[i * stride..(i + 1) * stride],
                    )
                    .unwrap();
            }
            assert_eq!(step_out, expected, "step_one mismatch on case {name}");

            total_rows_checked += expected.len();
        }
        assert_eq!(total_rows_checked, 58_032);
    }

    #[test]
    fn hash_state_rejects_bad_restore_and_preserves_state_on_error() {
        let layout = EngramLayout::new(vec![1], vec![1024], 4, 100, 2, 64, 0, 8).unwrap();
        let tables = Arc::new(EngramHashTables::from_parts(layout, (0..8).collect()).unwrap());
        let mut state = NgramHashState::new(Arc::clone(&tables));
        let _ = state.push(&[1, 2], None).unwrap();
        let snap = state.snapshot_tail();
        assert_eq!(snap.pos, 2);
        assert_eq!(snap.tail, vec![1, 2]);

        // Bad tail length & out-of-range id rejected.
        assert!(state.restore_tail(&NgramHashSnapshot { pos: 2, tail: vec![1] }).is_err());
        assert!(state.restore_tail(&NgramHashSnapshot { pos: 1, tail: vec![99] }).is_err());
        // Out-of-bounds token leaves pos/tail unchanged.
        assert!(state.push(&[3, 99], None).is_err());
        assert_eq!(state.pos(), 2);
        assert_eq!(state.snapshot_tail(), snap);
        // Wrong start_pos rejected.
        let mut out = vec![0u32; 6];
        assert!(state.push_at(0, &[3], None, &mut out).is_err());
        assert_eq!(state.pos(), 2);
    }

    #[test]
    fn row_cache_4way_lru_eviction_and_layer_isolation() {
        let mut disabled = RowCache::try_new(0, 64, 2).unwrap();
        assert_eq!(disabled.capacity(), 0);
        disabled.insert_split(RowCache::pack_key(0, 0), &[1u8; 64], &[2u8; 2]);
        let mut out_w = [0u8; 64];
        let mut out_s = [0u8; 2];
        assert!(!disabled.get_split_into(RowCache::pack_key(0, 0), &mut out_w, &mut out_s));

        // Exactly 1 set of 4 ways: slot = 64 + 2 + 8 + 1 = 75, set = 300 bytes.
        let mut cache = RowCache::try_new(300, 64, 2).unwrap();
        assert_eq!(cache.num_sets, 1);
        assert_eq!(cache.capacity(), 4);

        let keys = [
            RowCache::pack_key(0, 5),
            RowCache::pack_key(1, 5), // same row_id, different layer -> must not collide
            RowCache::pack_key(0, 6),
            RowCache::pack_key(1, 6),
        ];
        for (i, &k) in keys.iter().enumerate() {
            cache.insert_split(k, &[i as u8 + 1; 64], &[i as u8 + 20; 2]);
        }
        // Touch key[0] so key[1] becomes LRU victim.
        assert!(cache.get_split_into(keys[0], &mut out_w, &mut out_s));
        assert_eq!(out_w, [1u8; 64]);
        assert_eq!(out_s, [20u8; 2]);

        let new_key = RowCache::pack_key(0, 99);
        cache.insert_split(new_key, &[99u8; 64], &[88u8; 2]);
        assert!(!cache.get_split_into(keys[1], &mut out_w, &mut out_s));
        assert!(cache.get_split_into(keys[0], &mut out_w, &mut out_s));
        assert!(cache.get_split_into(keys[2], &mut out_w, &mut out_s));
        assert!(cache.get_split_into(keys[3], &mut out_w, &mut out_s));
        assert!(cache.get_split_into(new_key, &mut out_w, &mut out_s));
        assert_eq!(out_w, [99u8; 64]);
        assert_eq!(out_s, [88u8; 2]);
    }

    #[test]
    fn table_store_disk_uring_pread_external_dir_dedup_eviction_and_in_memory() {
        let n_emb = 600usize;
        let layout = EngramLayout::new(vec![1, 14], vec![n_emb, n_emb], 4, 50, 2, 256, 0, 16).unwrap();
        let hd = layout.head_dim;
        let sd = layout.scale_dim();

        let w0 = deterministic_bytes(101, n_emb * hd);
        let s0 = deterministic_bytes(102, n_emb * sd);
        let w1 = deterministic_bytes(201, n_emb * hd);
        let s1 = deterministic_bytes(202, n_emb * sd);

        // Put layer 1 in checkpoint dir and layer 14 in an external engram_dir, with unaligned EOF tails.
        let ckpt_dir = TempDir::new("ckpt");
        let ext_dir = TempDir::new("ext");
        write_safetensors_file(
            &ckpt_dir.0.join("model-00001-of-00002.safetensors"),
            &[
                ("layers.1.engram.embed.weight", "F8_E4M3", &[n_emb, hd], &w0),
                ("layers.1.engram.embed.scale", "F8_E8M0", &[n_emb, sd], &s0),
                ("tail_pad", "U8", &[137], &[0xAB; 137]),
            ],
        );
        // Put layer 14 weight and scale in SEPARATE shards inside external dir!
        write_safetensors_file(
            &ext_dir.0.join("engram-l14-w.safetensors"),
            &[
                ("layers.14.engram.embed.weight", "F8_E4M3", &[n_emb, hd], &w1),
                ("tail_pad_w", "U8", &[73], &[0xCD; 73]),
            ],
        );
        write_safetensors_file(
            &ext_dir.0.join("engram-l14-s.safetensors"),
            &[
                ("layers.14.engram.embed.scale", "F8_E8M0", &[n_emb, sd], &s1),
                ("tail_pad_s", "U8", &[19], &[0xEF; 19]),
            ],
        );

        let ckpt_idx = SafetensorsIndex::open_dir(&ckpt_dir.0).unwrap();
        let ext_idx = SafetensorsIndex::open_dir(&ext_dir.0).unwrap();

        // Mix unique rows, boundary rows (0, 511), and duplicates (> PARALLEL_MIN_MISSES).
        let mut query_ids = Vec::with_capacity(220);
        query_ids.extend_from_slice(&[0, n_emb as u32 - 1, 0, n_emb as u32 - 1, 17, 17, 42]);
        for i in 0..190u32 {
            query_ids.push((i * 7 + 3) % n_emb as u32);
        }
        query_ids.extend_from_slice(&[42, n_emb as u32 - 1, 128, 128]);
        let unique_count = query_ids.iter().copied().collect::<HashSet<_>>().len() as u64;

        let check_exact = |rows: &EngramRows, ref_w: &[u8], ref_s: &[u8], ids: &[u32]| {
            assert_eq!(rows.num_rows, ids.len());
            assert_eq!(rows.head_dim, hd);
            assert_eq!(rows.scale_dim, sd);
            for (r, &id) in ids.iter().enumerate() {
                let i = id as usize;
                assert_eq!(
                    &rows.weights[r * hd..(r + 1) * hd],
                    &ref_w[i * hd..(i + 1) * hd],
                    "weight mismatch at pos={r} row={id}"
                );
                assert_eq!(
                    &rows.scales[r * sd..(r + 1) * sd],
                    &ref_s[i * sd..(i + 1) * sd],
                    "scale mismatch at pos={r} row={id}"
                );
            }
        };

        // Test matrix: io_uring (1 & 4 threads), pread fallback (4 threads), tiny eviction cache, zero cache.
        let configs = [
            (false, 1, 0),
            (false, 4, 4 * 273 * 16), // 16 sets * 4 ways = 64 rows (forces LRU eviction!)
            (false, 4, 4 * 1024 * 1024),
            (true, 4, 4 * 1024 * 1024),
        ];
        for (force_pread, io_threads, cache_bytes) in configs {
            let cfg = EngramStoreConfig {
                cache_bytes,
                io_threads,
                stats_enabled: false,
            };
            let store =
                EngramTableStore::open_internal(&ckpt_idx, Some(&ext_idx), &layout, cfg, force_pread)
                    .unwrap();
            if force_pread {
                assert!(!store.uses_uring());
            }

            // Cold fetch on layer 0 (checkpoint shard) and layer 1 (split external shards).
            let r0 = store.fetch_layer(0, &query_ids).unwrap();
            check_exact(&r0, &w0, &s0, &query_ids);
            let s_after_l0 = store.cache_stats();
            assert_eq!(s_after_l0.misses, unique_count, "dedup must issue 1 miss per unique row");
            assert_eq!(s_after_l0.hits, 0, "cold cache must record 0 hits before insertion");

            let r1 = store.fetch_layer(1, &query_ids).unwrap();
            check_exact(&r1, &w1, &s1, &query_ids);

            // Warm repeat with large cache must yield 100% cache hits and 0 new misses.
            if cache_bytes >= 1024 * 1024 {
                store.reset_stats();
                let r0_warm = store.fetch_layer(0, &query_ids).unwrap();
                let r1_warm = store.fetch_layer(1, &query_ids).unwrap();
                check_exact(&r0_warm, &w0, &s0, &query_ids);
                check_exact(&r1_warm, &w1, &s1, &query_ids);
                let warm_stats = store.cache_stats();
                assert_eq!(warm_stats.misses, 0);
                assert_eq!(warm_stats.hits, (2 * query_ids.len()) as u64);
                assert_eq!(warm_stats.io_bytes, 0);
            } else if cache_bytes > 0 {
                // Tiny 64-row cache cannot retain all unique rows from both layers -> repeat must miss.
                store.reset_stats();
                let r0_again = store.fetch_layer(0, &query_ids).unwrap();
                check_exact(&r0_again, &w0, &s0, &query_ids);
                assert!(store.cache_stats().misses > 0, "tiny cache must evict and re-miss");
            }

            // Single-token 24-row decode fetch (matches DeepSeek-V4.1 n_hash_cols = 24).
            let decode_ids: Vec<u32> = (0..24u32).map(|k| (k * 23 + 5) % n_emb as u32).collect();
            let dec_rows = store.fetch_layer(1, &decode_ids).unwrap();
            check_exact(&dec_rows, &w1, &s1, &decode_ids);
        }

        // Verify public `open` with external engram_dir + `fetch_all_layers`.
        let pub_store = EngramTableStore::open(
            &ckpt_idx,
            Some(&ext_dir.0),
            &layout,
            EngramStoreConfig {
                cache_bytes: 2 * 1024 * 1024,
                io_threads: 2,
                stats_enabled: false,
            },
        )
        .unwrap();
        let cols = layout.n_hash_cols();
        let seq_len = 5usize;
        let hash_ids: Vec<u32> = (0..(seq_len * 2 * cols) as u32)
            .map(|x| (x * 13 + 7) % n_emb as u32)
            .collect();
        let all = pub_store.fetch_all_layers(&hash_ids, seq_len).unwrap();
        assert_eq!(all.len(), 2);
        for l in 0..2 {
            let mut expected_ids = Vec::with_capacity(seq_len * cols);
            for t in 0..seq_len {
                let start = (t * 2 + l) * cols;
                expected_ids.extend_from_slice(&hash_ids[start..start + cols]);
            }
            if l == 0 {
                check_exact(&all[l], &w0, &s0, &expected_ids);
            } else {
                check_exact(&all[l], &w1, &s1, &expected_ids);
            }
        }
        // Out-of-bounds row id rejected cleanly.
        assert!(pub_store.fetch_layer(0, &[n_emb as u32]).is_err());

        // Verify in-memory store matches identically.
        let mem_store = EngramTableStore::from_in_memory(
            &layout,
            vec![w0.clone(), w1.clone()],
            vec![s0.clone(), s1.clone()],
            EngramStoreConfig::default(),
        )
        .unwrap();
        let mem_all = mem_store.fetch_all_layers(&hash_ids, seq_len).unwrap();
        assert_eq!(mem_all, all);
    }
}
