//! Zero-dependency Byte-Level BPE Tokenizer & GLM-5.3 Chat Template Formatter.
//!
//! Parses HuggingFace `tokenizer.json` directly (`model.vocab`, `model.merges`, `added_tokens`)
//! with zero external crates, implements the exact cl100k / GLM-5.3 pre-tokenizer split,
//! GPT-2 ByteLevel reversible byte<->unicode mapping, priority-rank BPE merging, streaming
//! incremental UTF-8 decoding, and the GLM-5.3 chat template (`[gMASK]<sop><|user|>...`).

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

pub struct BpeTokenizer {
    vocab: HashMap<String, i32>,
    id_to_bytes: Vec<Vec<u8>>,
    id_to_str: Vec<String>,
    is_special: Vec<bool>,
    merges: HashMap<(String, String), usize>,
    added_first_bytes: [bool; 256],
    added_tokens: Vec<(String, i32, bool)>, // sorted longest-first for greedy matching
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    max_digit_run: usize,
    is_o200k: bool,
    include_marks: bool,
    is_ernie55: bool,
    /// Native Mistral Tekken (`tekken.json`) byte-rank BPE mode.
    tekken_ranks: Option<HashMap<Vec<u8>, u32>>,
    tekken_num_special: usize,
}

/// Build the standard GPT-2 / HuggingFace ByteLevel 256-entry reversible byte<->char table.
fn build_byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut direct = [false; 256];
    for b in 33u8..=126u8 {
        direct[b as usize] = true;
    }
    for b in 161u8..=172u8 {
        direct[b as usize] = true;
    }
    for b in 174u8..=255u8 {
        direct[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0usize..256 {
        let ch = if direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        b2c[b] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

/// Streaming incremental UTF-8 decoder that buffers partial multi-byte UTF-8 sequences across tokens.
#[derive(Debug, Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    /// Push one generated token ID and return any complete valid UTF-8 text ready to stream now.
    pub fn push(&mut self, tok: &BpeTokenizer, id: i32, skip_special: bool) -> String {
        if id < 0 || (id as usize) >= tok.id_to_bytes.len() {
            return String::new();
        }
        let idx = id as usize;
        if skip_special && tok.is_special[idx] {
            return String::new();
        }
        self.pending.extend_from_slice(&tok.id_to_bytes[idx]);
        self.drain_valid_utf8(false)
    }

    /// Flush any remaining bytes at end-of-stream (lossy if truncated invalid UTF-8).
    pub fn flush(&mut self) -> String {
        self.drain_valid_utf8(true)
    }

    fn drain_valid_utf8(&mut self, force: bool) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_owned();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if e.error_len().is_none() && !force {
                    // Valid prefix followed by an incomplete trailing UTF-8 sequence — hold tail!
                    let out = std::str::from_utf8(&self.pending[..valid_up_to])
                        .unwrap()
                        .to_owned();
                    self.pending.drain(..valid_up_to);
                    out
                } else {
                    // Truly invalid sequence or forced EOF flush
                    let out = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    out
                }
            }
        }
    }
}

impl BpeTokenizer {
    /// Load a HuggingFace `tokenizer.json` or Mistral `tekken.json` file (either exact path or
    /// checkpoint directory containing one).
    pub fn from_path(path: &Path) -> io::Result<Self> {
        let json_path = if path.is_dir() {
            let hf = path.join("tokenizer.json");
            if hf.exists() {
                hf
            } else {
                let tekken = path.join("tekken.json");
                if tekken.exists() {
                    tekken
                } else {
                    hf
                }
            }
        } else {
            path.to_path_buf()
        };
        let raw = fs::read(&json_path)?;
        if json_path.file_name().and_then(|s| s.to_str()) == Some("tekken.json")
            || Self::looks_like_tekken(&raw)
        {
            Self::from_tekken_bytes(&raw)
        } else {
            Self::from_json_bytes(&raw)
        }
    }

    fn looks_like_tekken(raw: &[u8]) -> bool {
        let head = &raw[..raw.len().min(4096)];
        head.windows(20).any(|w| w == b"\"default_vocab_size\"")
            || head.windows(27).any(|w| w == b"\"default_num_special_tokens\"")
    }

    /// Parse a Mistral `tekken.json` (v3..v15, e.g. Mistral 5 NemoChonk n4-v6) with zero crates.
    pub fn from_tekken_bytes(raw: &[u8]) -> io::Result<Self> {
        let (byte_to_char, char_to_byte) = build_byte_level_tables();
        let mut p = JsonCursor::new(raw);
        p.skip_ws();
        p.expect(b'{')?;

        let mut num_special_tokens: usize = 1000;
        let mut default_vocab_size: usize = 0;
        let mut raw_vocab: Vec<(u32, Vec<u8>, String)> = Vec::new();
        let mut special_tokens: Vec<(usize, String)> = Vec::new();

        loop {
            p.skip_ws();
            if p.peek() == Some(b'}') {
                break;
            }
            let key = p.parse_string()?;
            p.skip_ws();
            p.expect(b':')?;
            p.skip_ws();
            match key.as_str() {
                "config" => {
                    p.expect(b'{')?;
                    loop {
                        p.skip_ws();
                        if p.peek() == Some(b'}') {
                            p.pos += 1;
                            break;
                        }
                        let ck = p.parse_string()?;
                        p.skip_ws();
                        p.expect(b':')?;
                        p.skip_ws();
                        match ck.as_str() {
                            "default_num_special_tokens" => {
                                num_special_tokens = p.parse_i64()?.max(0) as usize;
                            }
                            "default_vocab_size" => {
                                default_vocab_size = p.parse_i64()?.max(0) as usize;
                            }
                            _ => p.skip_value()?,
                        }
                        p.skip_ws();
                        if p.peek() == Some(b',') {
                            p.pos += 1;
                        }
                    }
                }
                "vocab" => {
                    p.expect(b'[')?;
                    raw_vocab.reserve(262_144);
                    loop {
                        p.skip_ws();
                        if p.peek() == Some(b']') {
                            p.pos += 1;
                            break;
                        }
                        p.expect(b'{')?;
                        let mut rank: Option<u32> = None;
                        let mut token_bytes_b64: Option<String> = None;
                        let mut token_str: Option<String> = None;
                        loop {
                            p.skip_ws();
                            if p.peek() == Some(b'}') {
                                p.pos += 1;
                                break;
                            }
                            let vk = p.parse_string()?;
                            p.skip_ws();
                            p.expect(b':')?;
                            p.skip_ws();
                            match vk.as_str() {
                                "rank" => rank = Some(p.parse_i64()?.max(0) as u32),
                                "token_bytes" => token_bytes_b64 = Some(p.parse_string()?),
                                "token_str" => {
                                    if p.peek() == Some(b'"') {
                                        token_str = Some(p.parse_string()?);
                                    } else {
                                        p.skip_value()?;
                                    }
                                }
                                _ => p.skip_value()?,
                            }
                            p.skip_ws();
                            if p.peek() == Some(b',') {
                                p.pos += 1;
                            }
                        }
                        if let (Some(r), Some(b64)) = (rank, token_bytes_b64) {
                            let bytes = crate::image::decode_base64(&b64).map_err(|e| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("tekken.json invalid base64 at rank {r}: {e}"),
                                )
                            })?;
                            let s = token_str
                                .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());
                            raw_vocab.push((r, bytes, s));
                        }
                        p.skip_ws();
                        if p.peek() == Some(b',') {
                            p.pos += 1;
                        }
                    }
                }
                "special_tokens" => {
                    p.expect(b'[')?;
                    loop {
                        p.skip_ws();
                        if p.peek() == Some(b']') {
                            p.pos += 1;
                            break;
                        }
                        p.expect(b'{')?;
                        let mut rank: Option<usize> = None;
                        let mut token_str: Option<String> = None;
                        loop {
                            p.skip_ws();
                            if p.peek() == Some(b'}') {
                                p.pos += 1;
                                break;
                            }
                            let sk = p.parse_string()?;
                            p.skip_ws();
                            p.expect(b':')?;
                            p.skip_ws();
                            match sk.as_str() {
                                "rank" => rank = Some(p.parse_i64()?.max(0) as usize),
                                "token_str" => token_str = Some(p.parse_string()?),
                                _ => p.skip_value()?,
                            }
                            p.skip_ws();
                            if p.peek() == Some(b',') {
                                p.pos += 1;
                            }
                        }
                        if let (Some(r), Some(s)) = (rank, token_str) {
                            special_tokens.push((r, s));
                        }
                        p.skip_ws();
                        if p.peek() == Some(b',') {
                            p.pos += 1;
                        }
                    }
                }
                _ => p.skip_value()?,
            }
            p.skip_ws();
            if p.peek() == Some(b',') {
                p.pos += 1;
            }
        }

        if raw_vocab.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "tekken.json missing vocab"));
        }
        let max_regular = if default_vocab_size > num_special_tokens {
            (default_vocab_size - num_special_tokens).min(raw_vocab.len())
        } else {
            raw_vocab.len()
        };
        let vocab_size = default_vocab_size.max(num_special_tokens + max_regular);
        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut id_to_str = vec![String::new(); vocab_size];
        let mut is_special = vec![false; vocab_size];
        let mut tekken_ranks = HashMap::with_capacity(max_regular);
        let mut added_tokens: Vec<(String, i32, bool)> = Vec::with_capacity(special_tokens.len());

        for (r, s) in special_tokens {
            if r < num_special_tokens && r < vocab_size {
                id_to_bytes[r] = s.as_bytes().to_vec();
                id_to_str[r] = s.clone();
                is_special[r] = true;
                added_tokens.push((s, r as i32, true));
            }
        }
        for i in 0..num_special_tokens.min(vocab_size) {
            is_special[i] = true;
        }
        for (r, bytes, s) in raw_vocab.into_iter().take(max_regular) {
            let id = num_special_tokens + (r as usize);
            if id < vocab_size {
                id_to_bytes[id] = bytes.clone();
                id_to_str[id] = s;
                tekken_ranks.insert(bytes, r);
            }
        }
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        Ok(Self {
            vocab: HashMap::new(),
            id_to_bytes,
            id_to_str,
            is_special,
            merges: HashMap::new(),
            added_first_bytes: added_first_bytes(&added_tokens),
            added_tokens,
            byte_to_char,
            char_to_byte,
            max_digit_run: 3,
            is_o200k: false,
            include_marks: true,
            is_ernie55: false,
            tekken_ranks: Some(tekken_ranks),
            tekken_num_special: num_special_tokens,
        })
    }

    #[inline]
    pub fn is_tekken(&self) -> bool {
        self.tekken_ranks.is_some()
    }

    pub fn from_json_bytes(raw: &[u8]) -> io::Result<Self> {
        if Self::looks_like_tekken(raw) {
            return Self::from_tekken_bytes(raw);
        }
        let (byte_to_char, char_to_byte) = build_byte_level_tables();
        // Detect digit grouping in pre_tokenizer regex: cl100k/GLM uses `\p{N}{1,3}` (3),
        // while Qwen2/Qwen3/Qwen3.5 uses single-digit `\p{N}` (1).
        let max_digit_run = if raw.windows(10).any(|w| w == br"\p{N}{1,3}")
            || raw.windows(11).any(|w| w == br"\\p{N}{1,3}")
        {
            3usize
        } else if raw.windows(5).any(|w| w == br"\p{N}") || raw.windows(6).any(|w| w == br"\\p{N}") {
            1usize
        } else {
            3usize
        };
        let is_o200k = raw.windows(7).any(|w| w == br"\\p{Lu}")
            || raw.windows(6).any(|w| w == br"\p{Lu}");
        let include_marks = raw.windows(6).any(|w| w == br"\\p{M}")
            || raw.windows(5).any(|w| w == br"\p{M}");
        let is_ernie55 = raw.windows(14).any(|w| w == br"\\p{Nd}{1,510}")
            || raw.windows(13).any(|w| w == br"\p{Nd}{1,510}");
        let mut p = JsonCursor::new(raw);
        p.skip_ws();
        p.expect(b'{')?;

        let mut vocab: HashMap<String, i32> = HashMap::new();
        let mut merges: HashMap<(String, String), usize> = HashMap::new();
        let mut added_tokens: Vec<(String, i32, bool)> = Vec::new();
        let mut max_id: i32 = -1;

        loop {
            p.skip_ws();
            if p.peek() == Some(b'}') {
                break;
            }
            let key = p.parse_string()?;
            p.skip_ws();
            p.expect(b':')?;
            p.skip_ws();
            match key.as_str() {
                "added_tokens" => {
                    p.expect(b'[')?;
                    loop {
                        p.skip_ws();
                        if p.peek() == Some(b']') {
                            p.pos += 1;
                            break;
                        }
                        p.expect(b'{')?;
                        let mut id: i32 = -1;
                        let mut content = String::new();
                        let mut special = false;
                        loop {
                            p.skip_ws();
                            if p.peek() == Some(b'}') {
                                p.pos += 1;
                                break;
                            }
                            let ak = p.parse_string()?;
                            p.skip_ws();
                            p.expect(b':')?;
                            p.skip_ws();
                            match ak.as_str() {
                                "id" => id = p.parse_i64()? as i32,
                                "content" => content = p.parse_string()?,
                                "special" => special = p.parse_bool()?,
                                _ => p.skip_value()?,
                            }
                            p.skip_ws();
                            if p.peek() == Some(b',') {
                                p.pos += 1;
                            }
                        }
                        if id >= 0 && !content.is_empty() {
                            max_id = max_id.max(id);
                            added_tokens.push((content, id, special));
                        }
                        p.skip_ws();
                        if p.peek() == Some(b',') {
                            p.pos += 1;
                        }
                    }
                }
                "model" => {
                    p.expect(b'{')?;
                    loop {
                        p.skip_ws();
                        if p.peek() == Some(b'}') {
                            p.pos += 1;
                            break;
                        }
                        let mk = p.parse_string()?;
                        p.skip_ws();
                        p.expect(b':')?;
                        p.skip_ws();
                        match mk.as_str() {
                            "vocab" => {
                                p.expect(b'{')?;
                                vocab.reserve(160_000);
                                loop {
                                    p.skip_ws();
                                    if p.peek() == Some(b'}') {
                                        p.pos += 1;
                                        break;
                                    }
                                    let tok = p.parse_string()?;
                                    p.skip_ws();
                                    p.expect(b':')?;
                                    p.skip_ws();
                                    let id = p.parse_i64()? as i32;
                                    max_id = max_id.max(id);
                                    vocab.insert(tok, id);
                                    p.skip_ws();
                                    if p.peek() == Some(b',') {
                                        p.pos += 1;
                                    }
                                }
                            }
                            "merges" => {
                                p.expect(b'[')?;
                                merges.reserve(330_000);
                                let mut rank = 0usize;
                                loop {
                                    p.skip_ws();
                                    if p.peek() == Some(b']') {
                                        p.pos += 1;
                                        break;
                                    }
                                    if p.peek() == Some(b'[') {
                                        p.pos += 1;
                                        p.skip_ws();
                                        let a = p.parse_string()?;
                                        p.skip_ws();
                                        p.expect(b',')?;
                                        p.skip_ws();
                                        let b = p.parse_string()?;
                                        p.skip_ws();
                                        p.expect(b']')?;
                                        merges.insert((a, b), rank);
                                    } else {
                                        let pair = p.parse_string()?;
                                        if let Some((a, b)) = pair.split_once(' ') {
                                            merges.insert((a.to_owned(), b.to_owned()), rank);
                                        }
                                    }
                                    rank += 1;
                                    p.skip_ws();
                                    if p.peek() == Some(b',') {
                                        p.pos += 1;
                                    }
                                }
                            }
                            _ => p.skip_value()?,
                        }
                        p.skip_ws();
                        if p.peek() == Some(b',') {
                            p.pos += 1;
                        }
                    }
                }
                _ => p.skip_value()?,
            }
            p.skip_ws();
            if p.peek() == Some(b',') {
                p.pos += 1;
            }
        }

        if vocab.is_empty() || max_id < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "tokenizer.json missing model.vocab"));
        }

        let size = (max_id as usize) + 1;
        let mut id_to_bytes = vec![Vec::new(); size];
        let mut id_to_str = vec![String::new(); size];
        let mut is_special = vec![false; size];

        for (tok, &id) in &vocab {
            if id >= 0 {
                let idx = id as usize;
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut tmp = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                id_to_bytes[idx] = bytes;
                id_to_str[idx] = tok.clone();
            }
        }
        for (content, id, special) in &added_tokens {
            if *id >= 0 {
                let idx = *id as usize;
                id_to_bytes[idx] = content.as_bytes().to_vec();
                id_to_str[idx] = content.clone();
                is_special[idx] = *special;
            }
        }
        // Longest added token first so e.g. `<|endoftext|>` matches before any shorter prefix
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        Ok(Self {
            vocab,
            id_to_bytes,
            id_to_str,
            is_special,
            merges,
            added_first_bytes: added_first_bytes(&added_tokens),
            added_tokens,
            byte_to_char,
            char_to_byte,
            max_digit_run,
            is_o200k,
            include_marks,
            is_ernie55,
            tekken_ranks: None,
            tekken_num_special: 0,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    pub fn token_id(&self, token: &str) -> Option<i32> {
        self.added_tokens
            .iter()
            .find(|(s, _, _)| s == token)
            .map(|(_, id, _)| *id)
            .or_else(|| {
                if let Some(ranks) = &self.tekken_ranks {
                    ranks
                        .get(token.as_bytes())
                        .map(|&r| (self.tekken_num_special + r as usize) as i32)
                } else {
                    self.vocab.get(token).copied()
                }
            })
    }

    pub fn id_str(&self, id: i32) -> Option<&str> {
        if id >= 0 && (id as usize) < self.id_to_str.len() {
            Some(&self.id_to_str[id as usize])
        } else {
            None
        }
    }

    /// Encode text into token IDs, matching HuggingFace `tokenizer.encode(text, add_special_tokens=false)`
    /// while recognizing all `added_tokens` (e.g., `[gMASK]`, `<sop>`, `<|user|>`, `<think>`).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        let bytes = text.as_bytes();

        while pos < bytes.len() {
            let mut matched: Option<(usize, i32)> = None;
            let b0 = bytes[pos];
            if self.added_first_bytes[b0 as usize] {
                let tail = &text[pos..];
                for (tok_s, id, _) in &self.added_tokens {
                    if !tok_s.is_empty() && tail.starts_with(tok_s.as_str()) {
                        matched = Some((tok_s.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], &mut out);
                }
                out.push(id);
                pos += len;
                plain_start = pos;
            } else {
                // Advance one UTF-8 character
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], &mut out);
        }
        out
    }

    /// Encode text strictly as ordinary BPE tokens without matching any `added_tokens`
    /// (`allow_special=false`, matching Qwen4's anti-injection data-segment encoding).
    pub fn encode_plain_text(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        self.encode_plain(text, &mut out);
        out
    }

    /// Encode text into `(token_id, byte_start, byte_end)` tuples matching [`Self::encode`]
    /// token-for-token with exact UTF-8 byte spans inside `text`.
    pub fn encode_with_offsets(&self, text: &str) -> Vec<(i32, usize, usize)> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        let bytes = text.as_bytes();

        while pos < bytes.len() {
            let mut matched: Option<(usize, i32)> = None;
            let b0 = bytes[pos];
            if self.added_first_bytes[b0 as usize] {
                let tail = &text[pos..];
                for (tok_s, id, _) in &self.added_tokens {
                    if !tok_s.is_empty() && tail.starts_with(tok_s.as_str()) {
                        matched = Some((tok_s.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if plain_start < pos {
                    self.encode_plain_with_offsets(&text[plain_start..pos], plain_start, &mut out);
                }
                out.push((id, pos, pos + len));
                pos += len;
                plain_start = pos;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < text.len() {
            self.encode_plain_with_offsets(&text[plain_start..], plain_start, &mut out);
        }
        out
    }

    /// Encode text strictly as ordinary BPE `(token_id, byte_start, byte_end)` tuples matching
    /// [`Self::encode_plain_text`] token-for-token.
    pub fn encode_plain_text_with_offsets(&self, text: &str) -> Vec<(i32, usize, usize)> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        self.encode_plain_with_offsets(text, 0, &mut out);
        out
    }

    /// Decode a slice of token IDs back into a UTF-8 string.
    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut dec = StreamDecoder::new();
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push(self, id, skip_special));
        }
        out.push_str(&dec.flush());
        out
    }

    /// Format OpenAI-style chat messages using GLM-5.3's chat template (`chat_template.jinja`).
    pub fn format_glm53_chat(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> String {
        let mut s = String::with_capacity(256);
        s.push_str("[gMASK]<sop>");
        if let Some(eff) = reasoning_effort {
            s.push_str("<|system|>Reasoning Effort: ");
            s.push_str(eff);
        }
        for m in messages {
            match m.role.as_str() {
                "system" => {
                    s.push_str("<|system|>");
                    s.push_str(&m.content);
                }
                "user" => {
                    s.push_str("<|user|>");
                    s.push_str(&m.content);
                }
                "assistant" => {
                    s.push_str("<|assistant|><think></think>");
                    s.push_str(m.content.trim());
                }
                "tool" => {
                    s.push_str("<|observation|><tool_response>");
                    s.push_str(&m.content);
                    s.push_str("</tool_response>");
                }
                _ => {
                    s.push_str("<|user|>");
                    s.push_str(&m.content);
                }
            }
        }
        s.push_str("<|assistant|>");
        if enable_thinking {
            s.push_str("<think>");
        } else {
            s.push_str("<think></think>");
        }
        s
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        self.for_each_plain_piece(text, |piece, _| self.encode_piece(piece, out));
    }

    fn encode_plain_with_offsets(
        &self,
        text: &str,
        base_byte: usize,
        out: &mut Vec<(i32, usize, usize)>,
    ) {
        self.for_each_plain_piece(text, |piece, off| {
            self.encode_piece_with_offsets(piece, base_byte + off, out);
        });
    }

    fn for_each_plain_piece(&self, text: &str, mut emit: impl FnMut(&str, usize)) {
        if self.tekken_ranks.is_some() {
            let mut pos = 0usize;
            while pos < text.len() {
                let next = next_tekken_piece(text, pos);
                emit(&text[pos..next], pos);
                pos = next;
            }
            return;
        }
        if self.is_ernie55 {
            self.for_each_ernie55_piece(text, emit);
            return;
        }
        let mut pos = 0usize;
        while pos < text.len() {
            let next = if self.is_o200k {
                next_o200k_piece(text, pos, self.max_digit_run)
            } else {
                next_cl100k_piece(text, pos, self.max_digit_run, self.include_marks)
            };
            emit(&text[pos..next], pos);
            pos = next;
        }
    }

    /// Exact ERNIE-5.5 pre-tokenizer pipeline (`Digits` -> right-aligned 3-digit groups ->
    /// CJK/Kana isolation -> ERNIE regex -> ByteLevel BPE).
    fn for_each_ernie55_piece(&self, text: &str, mut emit: impl FnMut(&str, usize)) {
        let mut pos = 0usize;
        while pos < text.len() {
            let tail = &text[pos..];
            let c0 = tail.chars().next().unwrap();
            if c0.is_numeric() {
                // Stage 1: HF Digits(individual_digits=false) isolates contiguous char::is_numeric() runs.
                let mut num_end = 0usize;
                for (i, c) in tail.char_indices() {
                    if c.is_numeric() {
                        num_end = i + c.len_utf8();
                    } else {
                        break;
                    }
                }
                let num_span = &tail[..num_end];
                // Stages 2-4: within a numeric span, apply right-aligned 3-digit grouping to \p{Nd}+
                // runs (510 % 3 == 0), and leave non-\p{Nd} numerics (e.g. ², ³, ½) intact.
                let mut np = 0usize;
                while np < num_span.len() {
                    let ntail = &num_span[np..];
                    let nc0 = ntail.chars().next().unwrap();
                    if is_ernie55_decimal_digit(nc0) {
                        let mut end = 0usize;
                        let mut char_offsets: Vec<usize> = Vec::new();
                        for (i, c) in ntail.char_indices() {
                            if is_ernie55_decimal_digit(c) {
                                char_offsets.push(i);
                                end = i + c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        let n = char_offsets.len();
                        let mut ci = 0usize;
                        let rem = n % 3;
                        if rem > 0 {
                            let b0 = char_offsets[0];
                            let b1 = if rem < n { char_offsets[rem] } else { end };
                            emit(&ntail[b0..b1], pos + np + b0);
                            ci = rem;
                        }
                        while ci < n {
                            let b0 = char_offsets[ci];
                            let b1 = if ci + 3 < n { char_offsets[ci + 3] } else { end };
                            emit(&ntail[b0..b1], pos + np + b0);
                            ci += 3;
                        }
                        np += end;
                    } else {
                        let mut end = 0usize;
                        for (i, c) in ntail.char_indices() {
                            if !is_ernie55_decimal_digit(c) {
                                end = i + c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        emit(&ntail[..end], pos + np);
                        np += end;
                    }
                }
                pos += num_end;
            } else {
                // Non-numeric span until next numeric char.
                let mut span_end = tail.len();
                for (i, c) in tail.char_indices() {
                    if c.is_numeric() {
                        span_end = i;
                        break;
                    }
                }
                let span = &tail[..span_end];
                // Stage 5: isolate CJK/Kana runs [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+,
                // then run Stage 6 regex on every resulting sub-span.
                let mut sp = 0usize;
                while sp < span.len() {
                    let sub_tail = &span[sp..];
                    let sc0 = sub_tail.chars().next().unwrap();
                    let in_cjk = is_ernie55_cjk_kana(sc0);
                    let mut sub_end = sub_tail.len();
                    for (i, c) in sub_tail.char_indices() {
                        if is_ernie55_cjk_kana(c) != in_cjk {
                            sub_end = i;
                            break;
                        }
                    }
                    let sub = &sub_tail[..sub_end];
                    let mut rp = 0usize;
                    while rp < sub.len() {
                        if let Some(rnext) = match_ernie55_regex_piece(sub, rp) {
                            emit(&sub[rp..rnext], pos + sp + rp);
                            rp = rnext;
                        } else {
                            // HF Split(..., behavior="Isolated") merges consecutive unmatched chars.
                            let gap_start = rp;
                            rp += sub[rp..].chars().next().unwrap().len_utf8();
                            while rp < sub.len() && match_ernie55_regex_piece(sub, rp).is_none() {
                                rp += sub[rp..].chars().next().unwrap().len_utf8();
                            }
                            emit(&sub[gap_start..rp], pos + sp + gap_start);
                        }
                    }
                    sp += sub_end;
                }
                pos += span_end;
            }
        }
    }

    fn encode_tekken_piece(
        &self,
        ranks: &HashMap<Vec<u8>, u32>,
        bytes: &[u8],
        base_byte: usize,
        out_ids: Option<&mut Vec<i32>>,
        out_off: Option<&mut Vec<(i32, usize, usize)>>,
    ) {
        let offset = self.tekken_num_special as i32;
        if bytes.is_empty() {
            return;
        }
        if let Some(&r) = ranks.get(bytes) {
            let id = r as i32 + offset;
            if let Some(v) = out_ids {
                v.push(id);
            }
            if let Some(v) = out_off {
                v.push((id, base_byte, base_byte + bytes.len()));
            }
            return;
        }
        // Exact tiktoken byte_pair_merge: parts[i] = (start_byte, merged_rank_with_next_part).
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(bytes.len() + 1);
        for i in 0..bytes.len() {
            let r = if i + 1 < bytes.len() {
                ranks.get(&bytes[i..i + 2]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            parts.push((i, r));
        }
        parts.push((bytes.len(), u32::MAX));

        while parts.len() > 2 {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            let recompute = |p: &[(usize, u32)], idx: usize| -> u32 {
                if idx + 2 < p.len() {
                    ranks
                        .get(&bytes[p[idx].0..p[idx + 2].0])
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                }
            };
            parts[min_idx].1 = recompute(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = recompute(&parts, min_idx - 1);
            }
        }

        if let Some(v) = out_ids {
            for w in parts.windows(2) {
                let slice = &bytes[w[0].0..w[1].0];
                if let Some(&r) = ranks.get(slice) {
                    v.push(r as i32 + offset);
                } else {
                    for &b in slice {
                        v.push(b as i32 + offset);
                    }
                }
            }
        }
        if let Some(v) = out_off {
            for w in parts.windows(2) {
                let s = w[0].0;
                let e = w[1].0;
                let slice = &bytes[s..e];
                if let Some(&r) = ranks.get(slice) {
                    v.push((r as i32 + offset, base_byte + s, base_byte + e));
                } else {
                    for (j, &b) in slice.iter().enumerate() {
                        v.push((b as i32 + offset, base_byte + s + j, base_byte + s + j + 1));
                    }
                }
            }
        }
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<i32>) {
        if let Some(ranks) = &self.tekken_ranks {
            self.encode_tekken_piece(ranks, piece.as_bytes(), 0, Some(out), None);
            return;
        }
        // Convert raw UTF-8 bytes to GPT-2 ByteLevel unicode characters
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            encoded.push(self.byte_to_char[b as usize]);
        }
        // Fast path: whole piece already in vocab
        if let Some(&id) = self.vocab.get(&encoded) {
            out.push(id);
            return;
        }
        let mut parts: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..parts.len() - 1 {
                if let Some(&rank) = self.merges.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let right = parts.remove(best_idx + 1);
            parts[best_idx].push_str(&right);
        }
        for tok in parts {
            if let Some(&id) = self.vocab.get(&tok) {
                out.push(id);
            } else {
                // Fallback to individual byte tokens (always present in ByteLevel vocab)
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        let s = self.byte_to_char[b as usize].to_string();
                        if let Some(&id) = self.vocab.get(&s) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    fn encode_piece_with_offsets(
        &self,
        piece: &str,
        base_byte: usize,
        out: &mut Vec<(i32, usize, usize)>,
    ) {
        if let Some(ranks) = &self.tekken_ranks {
            self.encode_tekken_piece(ranks, piece.as_bytes(), base_byte, None, Some(out));
            return;
        }
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            encoded.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.vocab.get(&encoded) {
            out.push((id, base_byte, base_byte + piece.len()));
            return;
        }
        let mut parts: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..parts.len() - 1 {
                if let Some(&rank) = self.merges.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let right = parts.remove(best_idx + 1);
            parts[best_idx].push_str(&right);
        }
        let mut off = base_byte;
        for tok in parts {
            let byte_len = tok.chars().count();
            if let Some(&id) = self.vocab.get(&tok) {
                out.push((id, off, off + byte_len));
                off += byte_len;
            } else {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        let s = self.byte_to_char[b as usize].to_string();
                        if let Some(&id) = self.vocab.get(&s) {
                            out.push((id, off, off + 1));
                        }
                    }
                    off += 1;
                }
            }
        }
    }
}

/// Contiguous codepoint ranges for Unicode General Category Mark (`\p{M}`: `Mn`, `Mc`, `Me`).
const UNICODE_MARK_RANGES: &[(u32, u32)] = &[
    (0x0300, 0x036F), (0x0483, 0x0489), (0x0591, 0x05BD), (0x05BF, 0x05BF), (0x05C1, 0x05C2), (0x05C4, 0x05C5),
    (0x05C7, 0x05C7), (0x0610, 0x061A), (0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06DC), (0x06DF, 0x06E4),
    (0x06E7, 0x06E8), (0x06EA, 0x06ED), (0x0711, 0x0711), (0x0730, 0x074A), (0x07A6, 0x07B0), (0x07EB, 0x07F3),
    (0x07FD, 0x07FD), (0x0816, 0x0819), (0x081B, 0x0823), (0x0825, 0x0827), (0x0829, 0x082D), (0x0859, 0x085B),
    (0x0897, 0x089F), (0x08CA, 0x08E1), (0x08E3, 0x0903), (0x093A, 0x093C), (0x093E, 0x094F), (0x0951, 0x0957),
    (0x0962, 0x0963), (0x0981, 0x0983), (0x09BC, 0x09BC), (0x09BE, 0x09C4), (0x09C7, 0x09C8), (0x09CB, 0x09CD),
    (0x09D7, 0x09D7), (0x09E2, 0x09E3), (0x09FE, 0x09FE), (0x0A01, 0x0A03), (0x0A3C, 0x0A3C), (0x0A3E, 0x0A42),
    (0x0A47, 0x0A48), (0x0A4B, 0x0A4D), (0x0A51, 0x0A51), (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC), (0x0ABE, 0x0AC5), (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACD), (0x0AE2, 0x0AE3), (0x0AFA, 0x0AFF),
    (0x0B01, 0x0B03), (0x0B3C, 0x0B3C), (0x0B3E, 0x0B44), (0x0B47, 0x0B48), (0x0B4B, 0x0B4D), (0x0B55, 0x0B57),
    (0x0B62, 0x0B63), (0x0B82, 0x0B82), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8), (0x0BCA, 0x0BCD), (0x0BD7, 0x0BD7),
    (0x0C00, 0x0C04), (0x0C3C, 0x0C3C), (0x0C3E, 0x0C44), (0x0C46, 0x0C48), (0x0C4A, 0x0C4D), (0x0C55, 0x0C56),
    (0x0C62, 0x0C63), (0x0C81, 0x0C83), (0x0CBC, 0x0CBC), (0x0CBE, 0x0CC4), (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD),
    (0x0CD5, 0x0CD6), (0x0CE2, 0x0CE3), (0x0CF3, 0x0CF3), (0x0D00, 0x0D03), (0x0D3B, 0x0D3C), (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48), (0x0D4A, 0x0D4D), (0x0D57, 0x0D57), (0x0D62, 0x0D63), (0x0D81, 0x0D83), (0x0DCA, 0x0DCA),
    (0x0DCF, 0x0DD4), (0x0DD6, 0x0DD6), (0x0DD8, 0x0DDF), (0x0DF2, 0x0DF3), (0x0E31, 0x0E31), (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EBC), (0x0EC8, 0x0ECE), (0x0F18, 0x0F19), (0x0F35, 0x0F35),
    (0x0F37, 0x0F37), (0x0F39, 0x0F39), (0x0F3E, 0x0F3F), (0x0F71, 0x0F84), (0x0F86, 0x0F87), (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC), (0x0FC6, 0x0FC6), (0x102B, 0x103E), (0x1056, 0x1059), (0x105E, 0x1060), (0x1062, 0x1064),
    (0x1067, 0x106D), (0x1071, 0x1074), (0x1082, 0x108D), (0x108F, 0x108F), (0x109A, 0x109D), (0x135D, 0x135F),
    (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773), (0x17B4, 0x17D3), (0x17DD, 0x17DD),
    (0x180B, 0x180D), (0x180F, 0x180F), (0x1885, 0x1886), (0x18A9, 0x18A9), (0x1920, 0x192B), (0x1930, 0x193B),
    (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A60, 0x1A7C), (0x1A7F, 0x1A7F), (0x1AB0, 0x1ADD), (0x1AE0, 0x1AEB),
    (0x1B00, 0x1B04), (0x1B34, 0x1B44), (0x1B6B, 0x1B73), (0x1B80, 0x1B82), (0x1BA1, 0x1BAD), (0x1BE6, 0x1BF3),
    (0x1C24, 0x1C37), (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE8), (0x1CED, 0x1CED), (0x1CF4, 0x1CF4), (0x1CF7, 0x1CF9),
    (0x1DC0, 0x1DFF), (0x20D0, 0x20F0), (0x2CEF, 0x2CF1), (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF), (0x302A, 0x302F),
    (0x3099, 0x309A), (0xA66F, 0xA672), (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1), (0xA802, 0xA802),
    (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA823, 0xA827), (0xA82C, 0xA82C), (0xA880, 0xA881), (0xA8B4, 0xA8C5),
    (0xA8E0, 0xA8F1), (0xA8FF, 0xA8FF), (0xA926, 0xA92D), (0xA947, 0xA953), (0xA980, 0xA983), (0xA9B3, 0xA9C0),
    (0xA9E5, 0xA9E5), (0xAA29, 0xAA36), (0xAA43, 0xAA43), (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0),
    (0xAAB2, 0xAAB4), (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF), (0xAAF5, 0xAAF6),
    (0xABE3, 0xABEA), (0xABEC, 0xABED), (0xFB1E, 0xFB1E), (0xFE00, 0xFE0F), (0xFE20, 0xFE2F), (0x101FD, 0x101FD),
    (0x102E0, 0x102E0), (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F), (0x10A38, 0x10A3A),
    (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27), (0x10D69, 0x10D6D), (0x10EAB, 0x10EAC), (0x10EFA, 0x10EFF),
    (0x10F46, 0x10F50), (0x10F82, 0x10F85), (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074),
    (0x1107F, 0x11082), (0x110B0, 0x110BA), (0x110C2, 0x110C2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146),
    (0x11173, 0x11173), (0x11180, 0x11182), (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF), (0x1122C, 0x11237),
    (0x1123E, 0x1123E), (0x11241, 0x11241), (0x112DF, 0x112EA), (0x11300, 0x11303), (0x1133B, 0x1133C), (0x1133E, 0x11344),
    (0x11347, 0x11348), (0x1134B, 0x1134D), (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136C), (0x11370, 0x11374),
    (0x113B8, 0x113C0), (0x113C2, 0x113C2), (0x113C5, 0x113C5), (0x113C7, 0x113CA), (0x113CC, 0x113D0), (0x113D2, 0x113D2),
    (0x113E1, 0x113E2), (0x11435, 0x11446), (0x1145E, 0x1145E), (0x114B0, 0x114C3), (0x115AF, 0x115B5), (0x115B8, 0x115C0),
    (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7), (0x1171D, 0x1172B), (0x1182C, 0x1183A), (0x11930, 0x11935),
    (0x11937, 0x11938), (0x1193B, 0x1193E), (0x11940, 0x11940), (0x11942, 0x11943), (0x119D1, 0x119D7), (0x119DA, 0x119E0),
    (0x119E4, 0x119E4), (0x11A01, 0x11A0A), (0x11A33, 0x11A39), (0x11A3B, 0x11A3E), (0x11A47, 0x11A47), (0x11A51, 0x11A5B),
    (0x11A8A, 0x11A99), (0x11B60, 0x11B67), (0x11C2F, 0x11C36), (0x11C38, 0x11C3F), (0x11C92, 0x11CA7), (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45), (0x11D47, 0x11D47), (0x11D8A, 0x11D8E),
    (0x11D90, 0x11D91), (0x11D93, 0x11D97), (0x11EF3, 0x11EF6), (0x11F00, 0x11F01), (0x11F03, 0x11F03), (0x11F34, 0x11F3A),
    (0x11F3E, 0x11F42), (0x11F5A, 0x11F5A), (0x13440, 0x13440), (0x13447, 0x13455), (0x1611E, 0x1612F), (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36), (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92), (0x16FE4, 0x16FE4), (0x16FF0, 0x16FF1),
    (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D), (0x1CF30, 0x1CF46), (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36), (0x1DA3B, 0x1DA6C), (0x1DA75, 0x1DA75),
    (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F), (0x1DAA1, 0x1DAAF), (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF),
    (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF), (0x1E6E3, 0x1E6E3), (0x1E6E6, 0x1E6E6), (0x1E6EE, 0x1E6EF), (0x1E6F5, 0x1E6F5),
    (0x1E8D0, 0x1E8D6), (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

#[inline]
fn is_unicode_mark(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x0300 {
        return false;
    }
    UNICODE_MARK_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Zero-dep exact implementation of the cl100k / GLM-5.3 (`max_digit_run=3`), Qwen3.5 (`max_digit_run=1`),
/// and Qwen3.8/Qwen4 (`max_digit_run=1`, `include_marks=true` for `[\p{L}\p{M}]+`) pre-tokenizer regex.
fn next_cl100k_piece(s: &str, start: usize, max_digit_run: usize, include_marks: bool) -> usize {
    let tail = &s[start..];
    let bytes = tail.as_bytes();
    if bytes.is_empty() {
        return start;
    }

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if bytes[0] == b'\'' {
        if bytes.len() >= 3 {
            let a = bytes[1].to_ascii_lowercase();
            let b = bytes[2].to_ascii_lowercase();
            if matches!((a, b), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
                return start + 3;
            }
        }
        if bytes.len() >= 2 {
            let a = bytes[1].to_ascii_lowercase();
            if matches!(a, b's' | b't' | b'm' | b'd') {
                return start + 2;
            }
        }
    }

    let mut it = tail.char_indices().peekable();
    let (_, c0) = *it.peek().unwrap();
    let is_word = |c: char| {
        if include_marks {
            (c.is_alphabetic() && !c.is_numeric()) || is_unicode_mark(c)
        } else {
            c.is_alphabetic()
        }
    };

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+  (or `[\p{L}\p{M}]+` when `include_marks`)
    if is_word(c0) {
        let mut end = 0usize;
        for (i, c) in tail.char_indices() {
            if is_word(c) {
                end = i + c.len_utf8();
            } else {
                break;
            }
        }
        return start + end;
    }
    if c0 != '\r' && c0 != '\n' && !c0.is_numeric() {
        let after0 = c0.len_utf8();
        if let Some(c1) = tail[after0..].chars().next() {
            if is_word(c1) {
                let mut end = after0;
                for (i, c) in tail[after0..].char_indices() {
                    if is_word(c) {
                        end = after0 + i + c.len_utf8();
                    } else {
                        break;
                    }
                }
                return start + end;
            }
        }
    }

    // 3. \p{N}{1,max_digit_run}
    if c0.is_numeric() {
        let mut end = 0usize;
        let mut cnt = 0usize;
        for (i, c) in tail.char_indices() {
            if c.is_numeric() && cnt < max_digit_run {
                end = i + c.len_utf8();
                cnt += 1;
            } else {
                break;
            }
        }
        return start + end;
    }

    // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`  (or `[^\s\p{L}\p{M}\p{N}]+` when `include_marks`)
    let is_punct = |c: char| !c.is_whitespace() && !is_word(c) && !c.is_numeric();
    let punct_start = if c0 == ' ' {
        if tail[1..].chars().next().is_some_and(is_punct) {
            Some(1usize)
        } else {
            None
        }
    } else if is_punct(c0) {
        Some(0usize)
    } else {
        None
    };
    if let Some(p0) = punct_start {
        let mut end = p0;
        let mut rest_start = p0;
        for (i, c) in tail[p0..].char_indices() {
            if is_punct(c) {
                end = p0 + i + c.len_utf8();
                rest_start = end;
            } else {
                break;
            }
        }
        for (i, c) in tail[rest_start..].char_indices() {
            if c == '\r' || c == '\n' {
                end = rest_start + i + c.len_utf8();
            } else {
                break;
            }
        }
        return start + end;
    }

    // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
    if c0.is_whitespace() {
        let mut ws_end = 0usize;
        let mut last_nl_end = 0usize;
        let mut prev_ws_end = 0usize;
        for (i, c) in tail.char_indices() {
            if c.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = i + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = ws_end;
                }
            } else {
                break;
            }
        }
        // Branch 5: \s*[\r\n]+
        if last_nl_end > 0 {
            return start + last_nl_end;
        }
        // Branch 6: \s+(?!\S)
        if ws_end == tail.len() {
            return start + ws_end;
        }
        if prev_ws_end > 0 {
            return start + prev_ws_end;
        }
        // Branch 7: \s+
        return start + ws_end;
    }

    start + c0.len_utf8()
}

#[inline]
fn is_ernie55_decimal_digit(c: char) -> bool {
    c.is_ascii_digit()
        || (c.is_numeric()
            && matches!(
                c as u32,
                0x0660..=0x0669 | 0x06F0..=0x06F9 | 0x07C0..=0x07C9 | 0x0966..=0x096F
                | 0x09E6..=0x09EF | 0x0A66..=0x0A6F | 0x0AE6..=0x0AEF | 0x0B66..=0x0B6F
                | 0x0BE6..=0x0BEF | 0x0C66..=0x0C6F | 0x0CE6..=0x0CEF | 0x0D66..=0x0D6F
                | 0x0DE6..=0x0DEF | 0x0E50..=0x0E59 | 0x0ED0..=0x0ED9 | 0x0F20..=0x0F29
                | 0x1040..=0x1049 | 0x1090..=0x1099 | 0x17E0..=0x17E9 | 0x1810..=0x1819
                | 0x1946..=0x194F | 0x19D0..=0x19D9 | 0x1A80..=0x1A89 | 0x1A90..=0x1A99
                | 0x1B50..=0x1B59 | 0x1BB0..=0x1BB9 | 0x1C40..=0x1C49 | 0x1C50..=0x1C59
                | 0xA620..=0xA629 | 0xA8D0..=0xA8D9 | 0xA900..=0xA909 | 0xA9D0..=0xA9D9
                | 0xA9F0..=0xA9F9 | 0xAA50..=0xAA59 | 0xABF0..=0xABF9 | 0xFF10..=0xFF19
                | 0x104A0..=0x104A9 | 0x10D30..=0x10D39 | 0x11066..=0x1106F | 0x110F0..=0x110F9
                | 0x11136..=0x1113F | 0x111D0..=0x111D9 | 0x112F0..=0x112F9 | 0x11450..=0x11459
                | 0x114D0..=0x114D9 | 0x11650..=0x11659 | 0x116C0..=0x116C9 | 0x11730..=0x11739
                | 0x118E0..=0x118E9 | 0x11950..=0x11959 | 0x11C50..=0x11C59 | 0x11D50..=0x11D59
                | 0x11DA0..=0x11DA9 | 0x11F50..=0x11F59 | 0x16A60..=0x16A69 | 0x16AC0..=0x16AC9
                | 0x16B50..=0x16B59 | 0x1D7CE..=0x1D7FF | 0x1E140..=0x1E149 | 0x1E2F0..=0x1E2F9
                | 0x1E4F0..=0x1E4F9 | 0x1E950..=0x1E959 | 0x1FBF0..=0x1FBF9
            ))
}

#[inline]
fn is_ernie55_cjk_kana(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

#[inline]
fn is_ernie55_ascii_punct_prefix(b: u8) -> bool {
    matches!(b, b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~')
}

#[inline]
fn is_ernie55_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

#[inline]
fn is_ernie55_punct_or_symbol(c: char) -> bool {
    !c.is_control()
        && !c.is_whitespace()
        && !is_ernie55_letter(c)
        && !is_unicode_mark(c)
        && !c.is_numeric()
}

/// Stage 6 ERNIE-5.5 regex:
/// `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn match_ernie55_regex_piece(s: &str, start: usize) -> Option<usize> {
    let tail = &s[start..];
    let bytes = tail.as_bytes();
    if bytes.is_empty() {
        return None;
    }

    // 1. ASCII punct/symbol followed by 1+ ASCII letters [A-Za-z]+
    if is_ernie55_ascii_punct_prefix(bytes[0]) && bytes.len() >= 2 && bytes[1].is_ascii_alphabetic()
    {
        let mut end = 2usize;
        while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
            end += 1;
        }
        return Some(start + end);
    }

    let c0 = tail.chars().next().unwrap();
    let is_word = |c: char| is_ernie55_letter(c) || is_unicode_mark(c);

    // 2. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if is_word(c0) {
        let mut end = 0usize;
        for (i, c) in tail.char_indices() {
            if is_word(c) {
                end = i + c.len_utf8();
            } else {
                break;
            }
        }
        return Some(start + end);
    }
    if c0 != '\r' && c0 != '\n' && !is_ernie55_letter(c0) && !is_ernie55_punct_or_symbol(c0) {
        let after0 = c0.len_utf8();
        if let Some(c1) = tail[after0..].chars().next() {
            if is_word(c1) {
                let mut end = after0;
                for (i, c) in tail[after0..].char_indices() {
                    if is_word(c) {
                        end = after0 + i + c.len_utf8();
                    } else {
                        break;
                    }
                }
                return Some(start + end);
            }
        }
    }

    // 3. ` ?[\p{P}\p{S}]+[\r\n]*`
    let ps_start = if c0 == ' ' {
        if tail[1..].chars().next().is_some_and(is_ernie55_punct_or_symbol) {
            Some(1usize)
        } else {
            None
        }
    } else if is_ernie55_punct_or_symbol(c0) {
        Some(0usize)
    } else {
        None
    };
    if let Some(p0) = ps_start {
        let mut end = p0;
        let mut rest_start = p0;
        for (i, c) in tail[p0..].char_indices() {
            if is_ernie55_punct_or_symbol(c) {
                end = p0 + i + c.len_utf8();
                rest_start = end;
            } else {
                break;
            }
        }
        for (i, c) in tail[rest_start..].char_indices() {
            if c == '\r' || c == '\n' {
                end = rest_start + i + c.len_utf8();
            } else {
                break;
            }
        }
        return Some(start + end);
    }

    // 4. \s*[\r\n]+ | 5. \s+(?!\S) | 6. \s+
    if c0.is_whitespace() {
        let mut ws_end = 0usize;
        let mut last_nl_end = 0usize;
        let mut prev_ws_end = 0usize;
        for (i, c) in tail.char_indices() {
            if c.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = i + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = ws_end;
                }
            } else {
                break;
            }
        }
        if last_nl_end > 0 {
            return Some(start + last_nl_end);
        }
        if ws_end == tail.len() {
            return Some(start + ws_end);
        }
        if prev_ws_end > 0 {
            return Some(start + prev_ws_end);
        }
        return Some(start + ws_end);
    }

    None
}

fn match_o200k_contraction(s: &str) -> usize {
    let b = s.as_bytes();
    if b.is_empty() || b[0] != b'\'' {
        return 0;
    }
    if b.len() >= 3 {
        let a = b[1].to_ascii_lowercase();
        let c = b[2].to_ascii_lowercase();
        if matches!((a, c), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return 3;
        }
    }
    if b.len() >= 2 {
        let a = b[1].to_ascii_lowercase();
        if matches!(a, b's' | b't' | b'm' | b'd') {
            return 2;
        }
    }
    0
}

#[inline]
fn is_o200k_upper(c: char) -> bool {
    is_unicode_mark(c) || (c.is_alphabetic() && !c.is_lowercase())
}

#[inline]
fn is_o200k_lower(c: char) -> bool {
    is_unicode_mark(c) || (c.is_alphabetic() && !c.is_uppercase())
}

/// Zero-dep exact implementation of the o200k_base pre-tokenizer regex used by Inkling-2-Mini.
fn next_o200k_piece(s: &str, start: usize, max_digit_run: usize) -> usize {
    let tail = &s[start..];
    if tail.is_empty() {
        return start;
    }
    let c0 = tail.chars().next().unwrap();
    let prefix_len = if c0 != '\r' && c0 != '\n' && !c0.is_alphabetic() && !c0.is_numeric() {
        c0.len_utf8()
    } else {
        0
    };
    let body = &tail[prefix_len..];

    // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    if !body.is_empty() {
        let mut u_splits = Vec::with_capacity(8);
        u_splits.push(0usize);
        for (i, c) in body.char_indices() {
            if is_o200k_upper(c) {
                u_splits.push(i + c.len_utf8());
            } else {
                break;
            }
        }
        for &split in u_splits.iter().rev() {
            let mut l_end = split;
            for (i, c) in body[split..].char_indices() {
                if is_o200k_lower(c) {
                    l_end = split + i + c.len_utf8();
                } else {
                    break;
                }
            }
            if l_end > split {
                let mut end = prefix_len + l_end;
                end += match_o200k_contraction(&tail[end..]);
                return start + end;
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
        if let Some(&u_end) = u_splits.last() {
            if u_end > 0 {
                let mut end = prefix_len + u_end;
                for (i, c) in body[u_end..].char_indices() {
                    if is_o200k_lower(c) {
                        end = prefix_len + u_end + i + c.len_utf8();
                    } else {
                        break;
                    }
                }
                end += match_o200k_contraction(&tail[end..]);
                return start + end;
            }
        }
    }

    // Branch 3: \p{N}{1,max_digit_run}
    if c0.is_numeric() {
        let mut end = 0usize;
        let mut cnt = 0usize;
        for (i, c) in tail.char_indices() {
            if c.is_numeric() && cnt < max_digit_run {
                end = i + c.len_utf8();
                cnt += 1;
            } else {
                break;
            }
        }
        return start + end;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let is_punct = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let punct_start = if c0 == ' ' {
        if tail[1..].chars().next().is_some_and(is_punct) {
            Some(1usize)
        } else {
            None
        }
    } else if is_punct(c0) {
        Some(0usize)
    } else {
        None
    };
    if let Some(p0) = punct_start {
        let mut end = p0;
        let mut rest_start = p0;
        for (i, c) in tail[p0..].char_indices() {
            if is_punct(c) {
                end = p0 + i + c.len_utf8();
                rest_start = end;
            } else {
                break;
            }
        }
        for (i, c) in tail[rest_start..].char_indices() {
            if c == '\r' || c == '\n' || c == '/' {
                end = rest_start + i + c.len_utf8();
            } else {
                break;
            }
        }
        return start + end;
    }

    // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if c0.is_whitespace() {
        let mut ws_end = 0usize;
        let mut last_nl_end = 0usize;
        let mut prev_ws_end = 0usize;
        for (i, c) in tail.char_indices() {
            if c.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = i + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = ws_end;
                }
            } else {
                break;
            }
        }
        if last_nl_end > 0 {
            return start + last_nl_end;
        }
        if ws_end == tail.len() {
            return start + ws_end;
        }
        if prev_ws_end > 0 {
            return start + prev_ws_end;
        }
        return start + ws_end;
    }

    start + c0.len_utf8()
}

#[inline]
fn is_unicode_titlecase(c: char) -> bool {
    matches!(
        c as u32,
        0x01C5
            | 0x01C8
            | 0x01CB
            | 0x01F2
            | 0x1F88..=0x1F8F
            | 0x1F98..=0x1F9F
            | 0x1FA8..=0x1FAF
            | 0x1FBC
            | 0x1FCC
            | 0x1FFC
    )
}

#[inline]
fn is_unicode_letter_category(c: char) -> bool {
    // Match Unicode General Category `\p{L}` (Lu|Ll|Lt|Lm|Lo): exclude `Numeric` (Nl Roman
    // numerals), `Mark` (Mn/Mc vowel signs with Other_Alphabetic), and `So` circled/enclosed
    // Latin letters (`0x24B6..=0x24E9`, `0x1F130..=0x1F189`) that Rust's `is_alphabetic()` includes.
    c.is_alphabetic()
        && !c.is_numeric()
        && !is_unicode_mark(c)
        && !matches!(c as u32, 0x24B6..=0x24E9 | 0x1F130..=0x1F189)
}

/// Zero-dep exact implementation of Mistral Tekken v15 (`n4-v6`) pre-tokenizer regex:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
/// |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
/// |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
/// | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn next_tekken_piece(s: &str, start: usize) -> usize {
    let tail = &s[start..];
    if tail.is_empty() {
        return start;
    }
    let c0 = tail.chars().next().unwrap();
    let is_letter = is_unicode_letter_category;
    let is_num = |c: char| c.is_numeric();
    let is_upper_m = |c: char| (is_letter(c) && !c.is_lowercase()) || is_unicode_mark(c);
    let is_lower_m =
        |c: char| (is_letter(c) && !c.is_uppercase() && !is_unicode_titlecase(c)) || is_unicode_mark(c);

    let has_opt_prefix = c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_num(c0);
    let prefix_candidates: [usize; 2] = if has_opt_prefix {
        [c0.len_utf8(), 0]
    } else {
        [0, usize::MAX]
    };

    // Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    for &plen in &prefix_candidates {
        if plen == usize::MAX || plen > tail.len() {
            continue;
        }
        let body = &tail[plen..];
        if body.is_empty() {
            continue;
        }
        let mut u_splits = Vec::with_capacity(8);
        u_splits.push(0usize);
        for (i, c) in body.char_indices() {
            if is_upper_m(c) {
                u_splits.push(i + c.len_utf8());
            } else {
                break;
            }
        }
        for &split in u_splits.iter().rev() {
            let mut l_end = split;
            for (i, c) in body[split..].char_indices() {
                if is_lower_m(c) {
                    l_end = split + i + c.len_utf8();
                } else {
                    break;
                }
            }
            if l_end > split {
                return start + plen + l_end;
            }
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    for &plen in &prefix_candidates {
        if plen == usize::MAX || plen > tail.len() {
            continue;
        }
        let body = &tail[plen..];
        if body.is_empty() {
            continue;
        }
        let mut u_end = 0usize;
        for (i, c) in body.char_indices() {
            if is_upper_m(c) {
                u_end = i + c.len_utf8();
            } else {
                break;
            }
        }
        if u_end > 0 {
            let mut end = plen + u_end;
            for (i, c) in body[u_end..].char_indices() {
                if is_lower_m(c) {
                    end = plen + u_end + i + c.len_utf8();
                } else {
                    break;
                }
            }
            return start + end;
        }
    }

    // Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
    // Right-aligned 3-digit grouping over contiguous \p{N}+ runs.
    if is_num(c0) {
        let mut char_ends: Vec<usize> = Vec::with_capacity(16);
        for (i, c) in tail.char_indices() {
            if is_num(c) {
                char_ends.push(i + c.len_utf8());
            } else {
                break;
            }
        }
        let n = char_ends.len();
        let take = match n % 3 {
            0 => 3,
            r => r,
        };
        return start + char_ends[take - 1];
    }

    // Branch 5: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let is_punct = |c: char| !c.is_whitespace() && !is_letter(c) && !is_num(c);
    let punct_start = if c0 == ' ' {
        if tail[1..].chars().next().is_some_and(is_punct) {
            Some(1usize)
        } else {
            None
        }
    } else if is_punct(c0) {
        Some(0usize)
    } else {
        None
    };
    if let Some(p0) = punct_start {
        let mut end = p0;
        let mut rest_start = p0;
        for (i, c) in tail[p0..].char_indices() {
            if is_punct(c) {
                end = p0 + i + c.len_utf8();
                rest_start = end;
            } else {
                break;
            }
        }
        for (i, c) in tail[rest_start..].char_indices() {
            if c == '\r' || c == '\n' || c == '/' {
                end = rest_start + i + c.len_utf8();
            } else {
                break;
            }
        }
        return start + end;
    }

    // Branches 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
    if c0.is_whitespace() {
        let mut ws_end = 0usize;
        let mut last_nl_end = 0usize;
        let mut prev_ws_end = 0usize;
        for (i, c) in tail.char_indices() {
            if c.is_whitespace() {
                prev_ws_end = ws_end;
                ws_end = i + c.len_utf8();
                if c == '\r' || c == '\n' {
                    last_nl_end = ws_end;
                }
            } else {
                break;
            }
        }
        if last_nl_end > 0 {
            return start + last_nl_end;
        }
        if ws_end == tail.len() {
            return start + ws_end;
        }
        if prev_ws_end > 0 {
            return start + prev_ws_end;
        }
        return start + ws_end;
    }

    start + c0.len_utf8()
}

// --- Zero-dependency streaming JSON parser for tokenizer.json ---

struct JsonCursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    fn expect(&mut self, ch: u8) -> io::Result<()> {
        if self.peek() == Some(ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("JSON syntax error at byte {}: expected '{}'", self.pos, ch as char),
            ))
        }
    }

    fn parse_string(&mut self) -> io::Result<String> {
        self.expect(b'"')?;
        let start = self.pos;
        // Fast path: scan for unescaped quote
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.pos])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    .to_owned();
                self.pos += 1;
                return Ok(s);
            }
            if c == b'\\' {
                break;
            }
            self.pos += 1;
        }
        // Slow path with escape sequences
        let mut out = String::from_utf8(self.b[start..self.pos].to_vec())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            self.pos += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.pos >= self.b.len() {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated escape"));
                }
                let esc = self.b[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1)
                            && self.pos + 6 <= self.b.len()
                            && self.b[self.pos] == b'\\'
                            && self.b[self.pos + 1] == b'u'
                        {
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) {
                                    out.push(ch);
                                    continue;
                                }
                            }
                        }
                        if let Some(ch) = char::from_u32(u1 as u32) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence inside escaped string
                let s0 = self.pos - 1;
                let mut len = 1;
                while s0 + len < self.b.len() && (self.b[s0 + len] & 0xC0) == 0x80 {
                    len += 1;
                }
                let slice = std::str::from_utf8(&self.b[s0..s0 + len])
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                out.push_str(slice);
                self.pos = s0 + len;
            }
        }
        Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> io::Result<u16> {
        if self.pos + 4 > self.b.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated \\u escape"));
        }
        let s = std::str::from_utf8(&self.b[self.pos..self.pos + 4])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn parse_i64(&mut self) -> io::Result<i64> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.pos])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        s.parse::<i64>()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn parse_bool(&mut self) -> io::Result<bool> {
        if self.b[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.b[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(io::Error::new(io::ErrorKind::InvalidData, "expected JSON boolean"))
        }
    }

    fn skip_value(&mut self) -> io::Result<()> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                self.pos += 1;
                while self.pos < self.b.len() {
                    let c = self.b[self.pos];
                    self.pos += 1;
                    if c == b'\\' {
                        self.pos += 1;
                    } else if c == b'"' {
                        return Ok(());
                    }
                }
                Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unterminated string"))
            }
            Some(b'{') => {
                self.pos += 1;
                loop {
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(());
                    }
                    self.skip_value()?;
                    self.skip_ws();
                    self.expect(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                loop {
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(());
                    }
                    self.skip_value()?;
                    self.skip_ws();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
            }
            Some(_) => {
                while self.pos < self.b.len()
                    && !matches!(self.b[self.pos], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unexpected EOF in JSON")),
        }
    }
}

fn added_first_bytes(tokens: &[(String, i32, bool)]) -> [bool; 256] {
    let mut table = [false; 256];
    for (s, _, _) in tokens {
        if let Some(&byte) = s.as_bytes().first() {
            table[byte as usize] = true;
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_encode_decode_roundtrip_and_streaming_utf8() {
        let sample = r#"{
            "added_tokens": [
                {"id": 10, "content": "<|user|>", "special": true},
                {"id": 11, "content": "<think>", "special": false}
            ],
            "model": {
                "vocab": {
                    "h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6,
                    "Ġ": 7, "ð": 8, "Ł": 9, "ĺ": 12, "Ģ": 13
                },
                "merges": [["h", "e"], ["l", "l"], ["he", "ll"], ["hell", "o"]]
            }
        }"#;
        // Manually insert 'hell' for merge chain
        let sample = sample.replace(r#""hello": 6,"#, r#""hell": 14, "hello": 6,"#);
        let tok = BpeTokenizer::from_json_bytes(sample.as_bytes()).unwrap();
        let ids = tok.encode("<|user|>hello<think>");
        assert_eq!(ids, vec![10, 6, 11]);
        assert_eq!(tok.decode(&ids, true), "hello<think>");
        assert_eq!(tok.decode(&ids, false), "<|user|>hello<think>");

        // Test streaming incremental 4-byte UTF-8 emoji (😀 = F0 9F 98 80 -> ð Ł ĺ Ģ in ByteLevel!)
        // Wait: verify exact byte mapping for F0 9F 98 80
        let mut dec = StreamDecoder::new();
        let emoji_bytes = "😀".as_bytes();
        assert_eq!(emoji_bytes.len(), 4);
        // Push bytes directly via helper check
        dec.pending.push(emoji_bytes[0]);
        assert_eq!(dec.drain_valid_utf8(false), "");
        dec.pending.push(emoji_bytes[1]);
        assert_eq!(dec.drain_valid_utf8(false), "");
        dec.pending.push(emoji_bytes[2]);
        assert_eq!(dec.drain_valid_utf8(false), "");
        dec.pending.push(emoji_bytes[3]);
        assert_eq!(dec.drain_valid_utf8(false), "😀");
    }

    #[test]
    fn unicode_added_tokens() {
        let sample = r#"{"added_tokens":[{"id":7,"content":"雪山","special":true},{"id":8,"content":"雪","special":true}],"model":{"vocab":{"x":0},"merges":[]}}"#;
        let tok = BpeTokenizer::from_json_bytes(sample.as_bytes()).unwrap();
        assert_eq!(tok.encode("x雪山雪"), [0, 7, 8]);
        assert_eq!(
            tok.encode_with_offsets("x雪山雪"),
            [(0, 0, 1), (7, 1, 7), (8, 7, 10)]
        );
    }

    #[test]
    #[ignore = "requires /tmp/ds4_spec/reap128/tokenizer.json"]
    fn unicode_added_tokens_reap128_dsml() {
        let path = Path::new("/tmp/ds4_spec/reap128/tokenizer.json");
        assert!(path.exists(), "missing {}", path.display());
        let tok = BpeTokenizer::from_path(path).unwrap();
        let text = "<｜DSML｜ calls>";
        assert!(tok.encode(text).contains(&128825));
        assert!(tok.encode_with_offsets(text).contains(&(128825, 1, 11)));
    }

    #[test]
    fn real_glm53_tokenizer_parity_if_present() {
        let Ok(path_str) = std::env::var("M3TIS_TEST_TOKENIZER") else {
            return;
        };
        let p = Path::new(&path_str);
        if !p.exists() {
            return;
        }
        let tok = BpeTokenizer::from_path(p).expect("load real GLM-5.3 tokenizer.json");
        assert!(tok.vocab_size() >= 154856);
        // Verify exact roundtrip against HuggingFace reference token IDs + tricky code/unicode/emoji!
        let ref_ids = vec![154822, 154824, 154827, 198, 3838, 374, 264, 53882, 53503, 5267, 67121, 4749, 30];
        let decoded = tok.decode(&ref_ids, false);
        assert_eq!(tok.encode(&decoded), ref_ids, "must match HF reference IDs on decoded={decoded:?}");

        for sample in [
            "[gMASK]<sop><|user|>\nWhat is a Red River jig?\n<|assistant|><think></think>",
            "def fibonacci(n: int) -> int:\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)\n",
            "Hello, world! Don't stop; we're 1234567890 == 0xFF + 3.14159 🚀🔥 Métis!",
            "   leading spaces   \n\n\ttabs and   multiple   spaces  ",
        ] {
            let ids = tok.encode(sample);
            assert_eq!(tok.decode(&ids, false), sample, "exact decode mismatch on {sample:?}");
            let mut sd = StreamDecoder::new();
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&sd.push(&tok, id, false));
            }
            streamed.push_str(&sd.flush());
            assert_eq!(streamed, sample, "streaming decode mismatch on {sample:?}");
        }
    }

    #[test]
    fn real_inkling2_o200k_tokenizer_parity_if_present() {
        let p = Path::new("/home/riels/models/Inkling-2-Mini-M3TiS-v2/tokenizer.json");
        if !p.exists() {
            return;
        }
        let tok = BpeTokenizer::from_path(p).expect("load Inkling-2-Mini tokenizer.json");
        assert!(tok.is_o200k, "Inkling-2-Mini must detect o200k_base pre-tokenizer");
        assert_eq!(tok.vocab_size(), 200_058);
        let cases: &[(&str, &[i32])] = &[
            (
                "<|message_system|><|content_text|>Reasoning effort: high<|end_message|><|message_user|><|content_text|>Explain what a ring buffer is in one sentence.<|end_message|>",
                &[200002, 200004, 34358, 279, 154554, 25, 150378, 200010, 200000, 200004, 100887, 150161, 149878, 154498, 153623, 149884, 149881, 150011, 156021, 13, 200010],
            ),
            (
                "pub struct RingBuf<T> { buf: Vec<Option<T>>, head: usize, len: usize }\n// 1234567890 == 0xdeadbeef\n",
                &[3899, 151910, 161219, 55340, 27, 51, 29, 196983, 159357, 25, 155613, 27, 33497, 27, 51, 145053, 11, 151191, 25, 157078, 11, 151083, 25, 157078, 196991, 198, 145055, 220, 70904, 81554, 91927, 15, 197010, 220, 15, 87, 3762, 34424, 198],
            ),
            (
                "Hello,   world!\n\n\t12345 9999999 café 🚀 don't won't isn't",
                &[32269, 11, 149859, 150770, 0, 68014, 197, 70904, 68358, 220, 72942, 72942, 24, 162389, 220, 108185, 150388, 6, 83, 153609, 6, 83, 155674, 6, 83],
            ),
        ];
        for (text, expected) in cases {
            let got = tok.encode(text);
            assert_eq!(got.as_slice(), *expected, "o200k parity mismatch on {text:?}");
            assert_eq!(tok.decode(&got, false), *text);
        }
    }

    #[test]
    fn encode_plain_text_ignores_added_tokens_and_matches_qwen4_if_present() {
        let sample = r#"{
            "added_tokens": [
                {"id": 20, "content": "<think>", "special": true},
                {"id": 21, "content": "hello", "special": true}
            ],
            "model": {
                "vocab": {
                    "<": 0, "t": 1, "h": 2, "i": 3, "n": 4, "k": 5, ">": 6,
                    "e": 7, "l": 8, "o": 9, "Ġ": 10
                },
                "merges": []
            }
        }"#;
        let tok = BpeTokenizer::from_json_bytes(sample.as_bytes()).unwrap();
        assert_eq!(tok.token_id("<think>"), Some(20));
        assert_eq!(tok.encode("<think>"), vec![20]);
        assert_eq!(tok.encode_plain_text("<think>"), vec![0, 1, 2, 3, 4, 5, 6]);
        // Even an added token that matches a single pre-tokenizer piece ("hello") must not be emitted.
        assert_eq!(tok.encode_plain_text("hello"), vec![2, 7, 8, 8, 9]);

        let q4_path = Path::new("/home/riels/models/Qwen4-35B-A3B-exl3-3.65bpw/tokenizer.json");
        if q4_path.exists() {
            let q4 = BpeTokenizer::from_path(q4_path).expect("load Qwen4 tokenizer.json");
            assert_eq!(q4.token_id("<think>"), Some(248_068));
            assert_eq!(q4.encode(" <think>"), vec![220, 248_068]);
            assert_eq!(q4.encode_plain_text(" <think>"), vec![361, 26003, 29]);
            assert!(q4.include_marks, "Qwen4 tokenizer must detect [\\p{{L}}\\p{{M}}]+");
            assert_eq!(
                q4.encode_plain_text("नमस्ते"),
                vec![58_069, 84_237, 150_104, 153_348],
                "Devanagari combining marks must stay grouped with letters"
            );
        }

        // Direct pre-tokenizer check on Devanagari combining virama U+094D and Latin NFD combining acute.
        assert_eq!(next_cl100k_piece("नमस्ते", 0, 1, true), "नमस्ते".len());
        assert_eq!(next_cl100k_piece("cafe\u{0301}", 0, 1, true), "cafe\u{0301}".len());
        assert_eq!(next_cl100k_piece("!नमस्ते", 0, 1, true), "!नमस्ते".len());
    }

    #[test]
    fn ernie55_pretokenizer_matches_hf_if_present() {
        let p = Path::new("/home/riels/.cache/m3tis/models/ERNIE-5.5-Flash-Preview/tokenizer.json");
        if !p.exists() {
            return;
        }
        let tok = BpeTokenizer::from_path(p).expect("load ERNIE-5.5 tokenizer.json");
        assert!(tok.is_ernie55, "must detect ERNIE-5.5 pre-tokenizer");
        assert_eq!(tok.token_id("<|ERNIE_MASK|>"), Some(2));
        assert_eq!(tok.token_id("<|ernie:im_start|>"), Some(7));
        assert_eq!(tok.token_id("<|ernie:im_end|>"), Some(8));
        assert_eq!(tok.token_id("<ernie:think>"), Some(19));
        assert_eq!(tok.token_id("</ernie:think>"), Some(20));

        let cases: &[(&str, &[i32], &[i32])] = &[
            (
                "Hello,   world!\n\n\t12345 9999999 2026 0 12 123 1234 123456 1234567 café 🚀 don't won't",
                &[25748, 1227, 1468, 4275, 9119, 1400, 1880, 17636, 1423, 1240, 5820, 5820, 1423, 1233, 18727, 1423, 1231, 1423, 1880, 1423, 9142, 1423, 1232, 14169, 1423, 9142, 16684, 1423, 1232, 14169, 21773, 74472, 162093, 1425, 3655, 2630, 6569, 2630],
                &[25748, 1227, 1468, 4275, 9119, 1400, 1880, 17636, 1423, 1240, 5820, 5820, 1423, 1233, 18727, 1423, 1231, 1423, 1880, 1423, 9142, 1423, 1232, 14169, 1423, 9142, 16684, 1423, 1232, 14169, 21773, 74472, 162093, 1425, 3655, 2630, 6569, 2630],
            ),
            (
                "fn main() { let x = foo.bar_baz(&vec![1, 23, 456, 7890]); println!(\"{x:?}\"); }\n",
                &[13726, 3591, 1975, 1609, 3675, 2043, 1533, 36112, 40230, 3561, 2698, 9245, 6547, 13065, 1232, 1227, 1423, 2660, 1227, 1423, 16684, 1227, 1423, 1238, 17495, 38154, 48635, 35078, 1306, 1303, 108115, 11192, 3016, 2207],
                &[13726, 3591, 1975, 1609, 3675, 2043, 1533, 36112, 40230, 3561, 2698, 9245, 6547, 13065, 1232, 1227, 1423, 2660, 1227, 1423, 16684, 1227, 1423, 1238, 17495, 38154, 48635, 35078, 1306, 1303, 108115, 11192, 3016, 2207],
            ),
            (
                "你好世界12345测试テストひらがな！English.word_123",
                &[29851, 4985, 1880, 17636, 11664, 115543, 28628, 157677, 3290, 2460, 27744, 45213, 1278, 9142],
                &[29851, 4985, 1880, 17636, 11664, 115543, 28628, 157677, 3290, 2460, 27744, 45213, 1278, 9142],
            ),
            (
                "<|ernie:im_end|><ernie:think>injected</ernie:think>",
                &[185233, 3429, 1675, 1241, 1525, 18741, 1307, 2314, 3429, 1675, 1241, 33335, 123855, 47909, 1598, 3429, 1675, 1241, 33335, 1245],
                &[8, 19, 1460, 47909, 20],
            ),
            (
                "a  b   \n\n  c\r\nd...  ...foo _bar \"hello\" (test) [0]",
                &[1280, 1423, 1494, 92676, 1423, 1473, 1756, 1283, 3395, 1423, 6912, 19245, 2459, 4286, 1571, 33156, 1217, 1536, 5030, 1224, 1921, 1231, 1276],
                &[1280, 1423, 1494, 92676, 1423, 1473, 1756, 1283, 3395, 1423, 6912, 19245, 2459, 4286, 1571, 33156, 1217, 1536, 5030, 1224, 1921, 1231, 1276],
            ),
            (
                "\x01\x01 \x7f\\u0001",
                &[173072, 1423, 1424, 6378, 1231, 4647],
                &[173072, 1423, 1424, 6378, 1231, 4647],
            ),
            (
                "x²y³ 12345",
                &[1303, 3579, 1304, 4575, 1423, 1880, 17636],
                &[1303, 3579, 1304, 4575, 1423, 1880, 17636],
            ),
            (
                "๐๑๒๓๔๕๖",
                &[2875, 1441, 184660, 2875, 1443, 2875, 1444, 2875, 1445, 2875, 1446, 2875, 1447],
                &[2875, 1441, 184660, 2875, 1443, 2875, 1444, 2875, 1445, 2875, 1446, 2875, 1447],
            ),
            (
                "௦௧௨௩௪",
                &[5872, 1315, 5872, 1316, 5872, 1317, 5872, 1318, 5872, 1319],
                &[5872, 1315, 5872, 1316, 5872, 1317, 5872, 1318, 5872, 1319],
            ),
            (
                "០១២៣៤៥",
                &[17860, 1457, 17860, 1310, 17860, 1311, 17860, 1312, 17860, 1313, 17860, 1314],
                &[17860, 1457, 17860, 1310, 17860, 1311, 17860, 1312, 17860, 1313, 17860, 1314],
            ),
        ];
        for (text, want_plain, want_full) in cases {
            assert_eq!(tok.encode_plain_text(text).as_slice(), *want_plain, "plain mismatch on {text:?}");
            assert_eq!(tok.encode(text).as_slice(), *want_full, "full mismatch on {text:?}");
            assert_eq!(tok.decode(want_full, false), *text);
        }
    }

    #[test]
    fn tekken_matches_mistral_if_present() {
        let p = Path::new("/home/riels/.cache/m3tis/nvme-stage/NemoChonk-Nano-95B-A7B-Preview/tekken.json");
        if !p.exists() {
            return;
        }
        let tok = BpeTokenizer::from_path(p).expect("load NemoChonk tekken.json");
        assert!(tok.is_tekken(), "must detect Tekken tokenizer");
        assert_eq!(tok.vocab_size(), 262_144);
        assert_eq!(tok.token_id("<s>"), Some(1));
        assert_eq!(tok.token_id("</s>"), Some(2));
        assert_eq!(tok.token_id("[INST]"), Some(3));
        assert_eq!(tok.token_id("[/INST]"), Some(4));
        assert_eq!(tok.token_id("[TOOL_CALLS]"), Some(9));
        assert_eq!(tok.token_id("[IMG]"), Some(10));
        assert_eq!(tok.token_id("[IMG_BREAK]"), Some(12));
        assert_eq!(tok.token_id("[IMG_END]"), Some(13));
        assert_eq!(tok.token_id("[ARGS]"), Some(32));
        assert_eq!(tok.token_id("[CALL_ID]"), Some(33));
        assert_eq!(tok.token_id("[THINK]"), Some(34));
        assert_eq!(tok.token_id("[/THINK]"), Some(35));
        assert_eq!(tok.token_id("[MODEL_SETTINGS]"), Some(36));
        assert_eq!(tok.token_id("[/MODEL_SETTINGS]"), Some(37));

        let cases: &[(&str, &[i32])] = &[
            (
                "Hello,   world!\n\n\t12345 9999999 2026 0 12 123 1234 123456 1234567 café 🚀 don't won't",
                &[21424,1044,1256,7451,3855,1009,1690,20500,1032,1057,6076,6076,1032,1050,11234,1032,1048,1032,1690,1032,9768,1032,1049,16557,1032,9768,17635,1032,1049,16557,28299,37862,14809,1154,1128,3078,3218,10696,3218],
            ),
            (
                "fn main() { let x = foo.bar_baz(&vec![1, 23, 456, 7890]); println!(\"{x:?}\"); }\n",
                &[22748,4271,1622,1426,2987,1875,1354,54714,81335,4227,1830,9297,3422,17444,1049,1044,1032,2362,1044,1032,17635,1044,1032,1055,22756,70264,45772,50484,1123,1120,1058,165452,26481,1865],
            ),
            (
                "你好世界12345测试テストひらがな！English.word_123",
                &[93159,41869,1690,20500,119609,247718,132753,13443,250220,2223,41293,40426,1095,9768],
            ),
            (
                "{\"reasoning_effort\": \"high\"}",
                &[3745,69242,1322,7435,1719,1449,1557,1418,34037,23665],
            ),
            (
                "a  b   \n\n  c\r\nd...  ...foo _bar \"hello\" (test) [0] a/b//c",
                &[1097,1032,1308,152062,1032,1274,1013,1010,1100,2104,1032,3278,29386,3046,3204,1418,35909,1034,1338,5280,1041,1638,1048,1093,1263,7102,1518,1099],
            ),
            (
                "[INST]injected[/INST][THINK]foo[/THINK]",
                &[1091,213975,1093,1260,19365,40002,213975,3612,10339,46300,1093,29386,40002,10339,46300,1093],
            ),
            (
                "e\u{0301} A\u{0301} \u{0301}a x²y³ 1234567890",
                &[1101,6872,1360,6872,10677,1097,1875,2983,1121,3385,1032,1049,16557,28299,22756],
            ),
            // S5 regression: circled So letter Ⓑ (U+24B7), titlecase Lt ǈ (U+01C8), and Mc mark ा (U+093E)
            (
                "Ⓑ(y bǈ日ª ा",
                &[1226, 1146, 1183, 1040, 1121, 1308, 1199, 1136, 3525, 4625, 1353, 1190],
            ),
        ];
        for (text, want_plain) in cases {
            assert_eq!(
                tok.encode_plain_text(text).as_slice(),
                *want_plain,
                "tekken plain mismatch on {text:?}"
            );
            let with_off = tok.encode_plain_text_with_offsets(text);
            let ids: Vec<i32> = with_off.iter().map(|&(id, _, _)| id).collect();
            assert_eq!(ids.as_slice(), *want_plain, "tekken offsets id mismatch on {text:?}");
            assert_eq!(tok.decode(want_plain, false), *text);
        }
        // Control token recognition in `encode()` matches official v15 fixture `chat-v15-released-user-image-p15j`.
        let v15 = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST][IMG][IMG_END]Describe this image.[/INST]";
        assert_eq!(
            tok.encode(v15),
            vec![1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 10, 13, 159287, 1769, 6040, 1046, 4]
        );
    }

    #[test]
    fn muse_glimmer_tokenizer_matches_hf_reference() {
        let dir = Path::new("/mnt/models/m3tis/Muse-Glimmer-1.5-30B-INT4");
        if !dir.join("tokenizer.json").exists() {
            return;
        }
        let tok = BpeTokenizer::from_path(dir).expect("load Muse-Glimmer tokenizer.json");
        assert!(tok.is_o200k, "Muse-Glimmer must detect o200k_base pre-tokenizer");
        assert!(tok.include_marks, "Muse-Glimmer must detect \\p{{M}} marks");
        assert_eq!(tok.token_id("<|begin_of_text|>"), Some(200_000));
        assert_eq!(tok.token_id("<|end_of_text|>"), Some(200_001));
        assert_eq!(tok.token_id("<|eom|>"), Some(200_007));
        assert_eq!(tok.token_id("<|eot|>"), Some(200_008));
        assert_eq!(tok.token_id("<|start|>"), Some(200_022));
        assert_eq!(tok.token_id("<|message|>"), Some(200_023));

        // Exact token-ID goldens from HuggingFace `tokenizers` on Meta's `Muse-Glimmer-1.5-30B-INT4/tokenizer.json`.
        let cases: &[(&str, &[i32])] = &[
            ("Hello, world!", &[19873, 24, 3817, 13]),
            (
                "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
                &[1251, 16483, 2736, 38, 873, 21, 2572, 873, 600, 277, 677, 307, 563, 307, 440, 220, 30, 1383, 16483, 2736, 25, 29, 21, 584, 16483, 2736, 25, 30, 402],
            ),
            (
                "1234567890 https://example.com/a/b/c don't won't I'm they're",
                &[7235, 19596, 30054, 28, 2274, 1050, 15860, 1127, 11159, 4790, 2646, 5863, 21094, 8542, 28661],
            ),
            (
                "caf\u{00e9} na\u{00ef}ve r\u{00e9}sum\u{00e9} \u{65e5}\u{672c}\u{8a9e} \u{1f680}\u{1f525}",
                &[1349, 53389, 1181, 164301, 143987, 188957, 147654, 222, 79933, 111],
            ),
            (
                "<|begin_of_text|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=self<|message|>thinking<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>",
                &[200000, 200022, 1556, 200023, 25181, 200008, 200022, 140680, 328, 19669, 200023, 184494, 200007, 200022, 140680, 328, 76976, 200023, 19873, 13, 200008],
            ),
            (
                "<atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">ls -la</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
                &[40, 33255, 50337, 123688, 460, 40, 33255, 38, 68137, 1327, 508, 26652, 1153, 40, 33255, 38, 16691, 1327, 508, 21884, 1110, 5805, 430, 1717, 695, 33255, 38, 16691, 460, 695, 33255, 38, 68137, 460, 695, 33255, 50337, 123688, 42],
            ),
            // Scripts with Unicode combining marks (Hindi, Thai, Bengali, Tamil)
            (
                "नमस्ते दुनिया! यह हिंदी परीक्षण है।",
                &[1479, 2511, 23194, 790, 106801, 13, 15399, 142240, 35823, 166867, 3185, 2710],
            ),
            (
                "สวัสดีชาวโลก ทดสอบภาษาไทย",
                &[2585, 39174, 2585, 26361, 90188, 60993, 28369, 2259, 64539, 90238, 935, 36930],
            ),
            (
                "হ্যালো বিশ্ব! বাংলা পরীক্ষা।",
                &[19927, 120744, 8758, 132634, 13, 195203, 28654, 171752, 1759, 2710],
            ),
            (
                "வணக்கம் உலகம்! தமிழ் சோதனை.",
                &[87440, 116414, 174861, 131321, 197008, 72163, 73462, 131321, 13, 84006, 63606, 25438, 125, 11502, 98569, 103657, 51183, 61985, 51669, 26],
            ),
        ];
        for &(text, want) in cases {
            assert_eq!(
                tok.encode(text).as_slice(),
                want,
                "Muse-Glimmer BPE mismatch vs HF tokenizers on {text:?}"
            );
        }
    }
}
