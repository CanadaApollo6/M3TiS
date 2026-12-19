//! Zero-dependency insertion-order-preserving JSON DOM, parser, and serializer.
//!
//! Used across M3TiS for OpenAI HTTP request/response handling, GLM-5.3 tool-call
//! formatting, and idempotent Pi `models.json` configuration updates.

use std::collections::HashMap;

/// Minimal JSON value preserving object key order (`Vec<(String, JsonVal)>`).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Num(n) => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(o) => Some(o.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj_mut(&mut self) -> Option<&mut Vec<(String, JsonVal)>> {
        match self {
            JsonVal::Obj(o) => Some(o),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        let entries = self.as_obj()?;
        entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonVal> {
        let entries = self.as_obj_mut()?;
        entries.iter_mut().rev().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Insert or replace `key` in a `JsonVal::Obj` while keeping existing key position if present.
    pub fn set(&mut self, key: impl Into<String>, val: JsonVal) {
        let key = key.into();
        if let JsonVal::Obj(entries) = self {
            if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == &key) {
                *existing = val;
            } else {
                entries.push((key, val));
            }
        }
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(JsonVal::as_str)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(JsonVal::as_bool)
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(JsonVal::as_i64)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(JsonVal::as_f64)
    }

    /// Serialize to compact JSON (no extra whitespace).
    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out, false);
        out
    }

    /// Serialize to Python/Jinja `tojson`-style JSON (`": "` and `", "` separators).
    pub fn to_json_spaced(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out, true);
        out
    }

    /// Serialize to 2-space pretty-printed JSON with trailing newline.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out.push('\n');
        out
    }

    fn write_compact(&self, out: &mut String, spaced: bool) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(true) => out.push_str("true"),
            JsonVal::Bool(false) => out.push_str("false"),
            JsonVal::Num(n) => write_json_num(*n, out),
            JsonVal::Str(s) => out.push_str(&json_quote(s)),
            JsonVal::Arr(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    item.write_compact(out, spaced);
                }
                out.push(']');
            }
            JsonVal::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    out.push_str(&json_quote(k));
                    out.push_str(if spaced { ": " } else { ":" });
                    v.write_compact(out, spaced);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(true) => out.push_str("true"),
            JsonVal::Bool(false) => out.push_str("false"),
            JsonVal::Num(n) => write_json_num(*n, out),
            JsonVal::Str(s) => out.push_str(&json_quote(s)),
            JsonVal::Arr(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                let simple = arr.iter().all(|v| matches!(v, JsonVal::Str(_) | JsonVal::Num(_) | JsonVal::Bool(_) | JsonVal::Null));
                if simple && arr.len() <= 6 {
                    self.write_compact(out, true);
                    return;
                }
                out.push_str("[\n");
                for (i, item) in arr.iter().enumerate() {
                    push_indent(out, indent + 2);
                    item.write_pretty(out, indent + 2);
                    if i + 1 < arr.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push(']');
            }
            JsonVal::Obj(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    push_indent(out, indent + 2);
                    out.push_str(&json_quote(k));
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if i + 1 < entries.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn write_json_num(n: f64, out: &mut String) {
    if !n.is_finite() {
        out.push_str("null");
        return;
    }
    if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
        let i = n as i64;
        if (i as f64) == n {
            out.push_str(&i.to_string());
            return;
        }
    }
    out.push_str(&n.to_string());
}

pub fn json_quote(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len() + 2);
    out.push('"');
    let mut pos = 0usize;
    while pos < bytes.len() {
        let run = crate::zero_kernels::json_scan_escape(&bytes[pos..]);
        if run > 0 {
            out.push_str(&s[pos..pos + run]);
            pos += run;
            if pos >= bytes.len() {
                break;
            }
        }
        let b = bytes[pos];
        pos += 1;
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            c if c < 0x20 => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0x0f) as usize],
                ];
                // SAFETY: `esc` contains only ASCII bytes.
                out.push_str(unsafe { std::str::from_utf8_unchecked(&esc) });
            }
            _ => unreachable!("json_scan_escape only stops at '\"', '\\\\', or < 0x20"),
        }
    }
    out.push('"');
    out
}

const MAX_JSON_DEPTH: usize = 128;
/// Objects with more keys than this check duplicates through a hash map instead of a scan.
const OBJECT_SCAN_LIMIT: usize = 32;

pub fn parse_json(raw: &[u8]) -> Result<JsonVal, String> {
    let mut pos = 0usize;
    let v = parse_val(raw, &mut pos, 0)?;
    skip_ws(raw, &mut pos);
    if pos != raw.len() {
        return Err(format!("trailing bytes at offset {pos}"));
    }
    Ok(v)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\n' | b'\r') {
        *pos += 1;
    }
}

fn parse_val(b: &[u8], pos: &mut usize, depth: usize) -> Result<JsonVal, String> {
    skip_ws(b, pos);
    let c = *b.get(*pos).ok_or_else(|| "unexpected EOF".to_string())?;
    match c {
        b'{' => {
            if depth >= MAX_JSON_DEPTH {
                return Err(format!("JSON nesting depth exceeds {MAX_JSON_DEPTH} at {}", *pos));
            }
            *pos += 1;
            let mut entries: Vec<(String, JsonVal)> = Vec::new();
            // Duplicate keys keep the first position and the last value. Small objects scan;
            // large ones (a 230K-entry safetensors weight_map) switch to a key -> slot map.
            let mut slots: Option<HashMap<String, usize>> = None;
            loop {
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b'}') {
                    *pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                let k = parse_str(b, pos)?;
                skip_ws(b, pos);
                if b.get(*pos) != Some(&b':') {
                    return Err(format!("expected ':' at {}", *pos));
                }
                *pos += 1;
                let v = parse_val(b, pos, depth + 1)?;
                if slots.is_none() && entries.len() >= OBJECT_SCAN_LIMIT {
                    slots = Some(entries.iter().enumerate().map(|(i, (ek, _))| (ek.clone(), i)).collect());
                }
                let existing = match &slots {
                    Some(map) => map.get(&k).copied(),
                    None => entries.iter().position(|(ek, _)| ek == &k),
                };
                match existing {
                    Some(i) => entries[i].1 = v,
                    None => {
                        if let Some(map) = &mut slots {
                            map.insert(k.clone(), entries.len());
                        }
                        entries.push((k, v));
                    }
                }
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b',') {
                    *pos += 1;
                } else if b.get(*pos) != Some(&b'}') {
                    return Err(format!("expected ',' or '}}' at {}", *pos));
                }
            }
        }
        b'[' => {
            if depth >= MAX_JSON_DEPTH {
                return Err(format!("JSON nesting depth exceeds {MAX_JSON_DEPTH} at {}", *pos));
            }
            *pos += 1;
            let mut a = Vec::new();
            loop {
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b']') {
                    *pos += 1;
                    return Ok(JsonVal::Arr(a));
                }
                a.push(parse_val(b, pos, depth + 1)?);
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b',') {
                    *pos += 1;
                } else if b.get(*pos) != Some(&b']') {
                    return Err(format!("expected ',' or ']' at {}", *pos));
                }
            }
        }
        b'"' => Ok(JsonVal::Str(parse_str(b, pos)?)),
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(JsonVal::Bool(true))
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(JsonVal::Bool(false))
        }
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(JsonVal::Null)
        }
        b'-' | b'0'..=b'9' => {
            let s0 = *pos;
            while *pos < b.len()
                && matches!(b[*pos], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E')
            {
                *pos += 1;
            }
            let s = std::str::from_utf8(&b[s0..*pos]).map_err(|e| e.to_string())?;
            let v: f64 = s.parse().map_err(|e: std::num::ParseFloatError| e.to_string())?;
            Ok(JsonVal::Num(v))
        }
        other => Err(format!("unexpected byte '{}' at {}", other as char, *pos)),
    }
}

fn parse_str(b: &[u8], pos: &mut usize) -> Result<String, String> {
    if b.get(*pos) != Some(&b'"') {
        return Err(format!("expected '\"' at {}", *pos));
    }
    *pos += 1;

    // Fast path: plain ASCII string with no escapes or multi-byte UTF-8 (99%+ of JSON strings).
    let first_run = crate::zero_kernels::json_scan_str(&b[*pos..]);
    if *pos + first_run < b.len() && b[*pos + first_run] == b'"' {
        let slice = &b[*pos..*pos + first_run];
        debug_assert!(slice.iter().all(|&x| x < 0x80));
        // SAFETY: `json_scan_str` stops at any byte `>= 0x80`, so `slice` is strictly 7-bit ASCII.
        let s = unsafe { std::str::from_utf8_unchecked(slice) }.to_owned();
        *pos += first_run + 1;
        return Ok(s);
    }

    let mut out = String::with_capacity(first_run + 16);
    if first_run > 0 {
        let slice = &b[*pos..*pos + first_run];
        debug_assert!(slice.iter().all(|&x| x < 0x80));
        // SAFETY: `json_scan_str` stops at any byte `>= 0x80`, so `slice` is strictly 7-bit ASCII.
        out.push_str(unsafe { std::str::from_utf8_unchecked(slice) });
        *pos += first_run;
    }

    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' {
            let esc = *b.get(*pos).ok_or_else(|| "truncated escape".to_string())?;
            *pos += 1;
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
                    if *pos + 4 > b.len() {
                        return Err("truncated \\u".into());
                    }
                    let hex = std::str::from_utf8(&b[*pos..*pos + 4]).map_err(|e| e.to_string())?;
                    let u1 = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    *pos += 4;
                    if (0xD800..=0xDBFF).contains(&u1)
                        && *pos + 6 <= b.len()
                        && b[*pos] == b'\\'
                        && b[*pos + 1] == b'u'
                    {
                        *pos += 2;
                        let hex2 = std::str::from_utf8(&b[*pos..*pos + 4]).map_err(|e| e.to_string())?;
                        let u2 = u16::from_str_radix(hex2, 16).map_err(|e| e.to_string())?;
                        *pos += 4;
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
            let start = *pos - 1;
            let run = if b
                .get(*pos)
                .is_some_and(|&n| n < 0x80 && n != b'"' && n != b'\\')
            {
                1 + crate::zero_kernels::json_scan_str(&b[*pos..])
            } else {
                1
            };
            let slice = &b[start..start + run];
            debug_assert!(slice.iter().all(|&x| x < 0x80));
            // SAFETY: `c < 0x80` and `json_scan_str` stops at any byte `>= 0x80`.
            out.push_str(unsafe { std::str::from_utf8_unchecked(slice) });
            *pos = start + run;
        } else {
            let s0 = *pos - 1;
            let mut len = 1;
            while s0 + len < b.len() && (b[s0 + len] & 0xC0) == 0x80 {
                len += 1;
            }
            let slice = std::str::from_utf8(&b[s0..s0 + len]).map_err(|e| e.to_string())?;
            out.push_str(slice);
            *pos = s0 + len;
        }
    }
    Err("unterminated string".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_preserves_key_order_and_numbers() {
        let src = r#"{"b": 1, "a": [true, null, "hi\n\"x\""], "c": {"z": 0, "y": 2.5}}"#;
        let parsed = parse_json(src.as_bytes()).unwrap();
        assert_eq!(
            parsed.to_json_compact(),
            r#"{"b":1,"a":[true,null,"hi\n\"x\""],"c":{"z":0,"y":2.5}}"#
        );
        let pretty = parsed.to_json_pretty();
        let reparsed = parse_json(pretty.as_bytes()).unwrap();
        assert_eq!(parsed, reparsed);
    }

    #[test]
    fn large_objects_parse_in_linear_time_and_keep_duplicate_semantics() {
        let n = 200_000;
        let mut raw = String::from("{");
        for i in 0..n {
            raw.push_str(&format!("\"model.layers.{i}.mlp.experts.trellis\":\"model-00001-of-00002.safetensors\","));
        }
        // A late duplicate of an early key overwrites the value and keeps the first position.
        raw.push_str("\"model.layers.3.mlp.experts.trellis\":7}");
        let t = std::time::Instant::now();
        let v = parse_json(raw.as_bytes()).unwrap();
        let secs = t.elapsed().as_secs_f64();
        let obj = v.as_obj().unwrap();
        assert_eq!(obj.len(), n);
        assert_eq!(obj[3], ("model.layers.3.mlp.experts.trellis".into(), JsonVal::Num(7.0)));
        // Quadratic duplicate scanning took about a minute here; linear parsing takes well under 1 s
        // even in a debug build. The 5 s bound leaves room for a loaded test machine.
        assert!(secs < 5.0, "parsed {n} keys in {secs:.2} s");
        let small = parse_json(br#"{"a":1,"b":2,"a":3}"#).unwrap();
        assert_eq!(small, JsonVal::Obj(vec![("a".into(), JsonVal::Num(3.0)), ("b".into(), JsonVal::Num(2.0))]));
    }

    #[test]
    fn json_rejects_excessive_nesting_depth() {
        let deep: String = "[".repeat(512) + &"]".repeat(512);
        let err = parse_json(deep.as_bytes()).unwrap_err();
        assert!(err.contains("nesting depth"), "unexpected error: {err}");
        let deep_obj = "{\"a\":".repeat(200) + "0" + &"}".repeat(200);
        assert!(parse_json(deep_obj.as_bytes()).is_err());
    }
}
