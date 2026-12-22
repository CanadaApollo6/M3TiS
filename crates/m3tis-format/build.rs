//! Build-time verification and static `.text` emission of ZeroLang-verified x86-64 leaves.
//!
//! For every bundle under `kernels/zero/<name>/`:
//! 1. Verifies `manifest.json` and `contract.json` schemas, IDs (`m3tis/<name>`), version
//!    parity, and rejects duplicate keys or trailing bytes.
//! 2. Verifies every file listed in `manifest.json` against its SHA-256 digest and
//!    recomputes `manifest.bundle_digest` over sorted `"<path> <digest>\n"` lines.
//! 3. Verifies `x86_64/code.bin` byte length and SHA-256 against `contract.json`.
//! 4. On Linux x86-64 (unless `M3TIS_DISABLE_ZERO_KERNELS=1`), emits verified bytes into
//!    `$OUT_DIR/m3tis_zero_leaves.S` (read-only `.text` via `.pushsection`/`.popsection` and
//!    non-executable `.note.GNU-stack`), included directly via `core::arch::global_asm!`.
//!    Zero third-party crates, zero external binutils dependency, zero runtime RWX pages,
//!    and zero runtime dependency on the `zero` CLI.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

const BUNDLES: &[&str] = &[
    "json_scan_str",
    "json_scan_escape",
    "b64_decode_fast",
    "rgba_to_rgb",
    "hwc_f32_to_norm_chw",
    "rgb_u8_to_norm_chw_f32",
    "u8_madd_i32",
    "i32_rshift_clamp_u8",
    "f32_to_bf16_rne",
    "b64_decode_fast_avx2",
    "json_scan_delimiter_avx2",
    "json_scan_escape_avx2",
    "json_scan_str_avx2",
    "png_sub4_avx2",
    "rgba_to_rgb_avx2",
];

fn main() {
    println!("cargo:rustc-check-cfg=cfg(m3tis_zero_x86_64)");
    println!("cargo:rerun-if-env-changed=M3TIS_DISABLE_ZERO_KERNELS");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let zero_root = manifest_dir.join("../../kernels/zero");
    if !zero_root.is_dir() {
        panic!("ZeroLang kernel directory missing: {}", zero_root.display());
    }

    // Always verify bundle integrity on every platform so tampered/drifted artifacts fail fast.
    println!("cargo:rustc-env=M3TIS_ZERO_BUNDLES={}", BUNDLES.join(","));
    let mut verified_blobs = Vec::with_capacity(BUNDLES.len());
    for &name in BUNDLES {
        let bdir = zero_root.join(name);
        let expected_id = format!("m3tis/{name}");
        let code = verify_bundle(&bdir, &expected_id);
        verified_blobs.push((format!("m3tis_zero_{name}"), code));
    }

    if env::var("M3TIS_DISABLE_ZERO_KERNELS").ok().as_deref() == Some("1") {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os != "linux" || target_arch != "x86_64" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let asm_path = out_dir.join("m3tis_zero_leaves.S");

    let mut asm = String::with_capacity(16 * 1024);
    asm.push_str(".pushsection .text,\"ax\",@progbits\n");
    for (sym, bytes) in &verified_blobs {
        asm.push_str("\n.p2align 4, 0x90\n");
        asm.push_str(&format!(".globl {sym}\n"));
        asm.push_str(&format!(".type {sym}, @function\n"));
        asm.push_str(&format!("{sym}:\n"));
        for chunk in bytes.chunks(16) {
            asm.push_str("    .byte ");
            for (i, byte) in chunk.iter().enumerate() {
                if i > 0 {
                    asm.push_str(", ");
                }
                asm.push_str(&format!("0x{byte:02x}"));
            }
            asm.push('\n');
        }
        asm.push_str(&format!(".size {sym}, . - {sym}\n"));
    }
    asm.push_str(".popsection\n");
    asm.push_str(".pushsection .note.GNU-stack,\"\",@progbits\n");
    asm.push_str(".popsection\n");
    fs::write(&asm_path, asm).expect("write m3tis_zero_leaves.S");

    println!("cargo:rustc-cfg=m3tis_zero_x86_64");
}

fn verify_safe_bundle_file(bdir: &Path, rel: &str, manifest_path: &Path) -> PathBuf {
    if rel.is_empty()
        || rel.contains('\\')
        || rel.split('/').any(|c| matches!(c, "" | "." | ".."))
    {
        panic!(
            "{}: invalid relative bundle path `{rel}`",
            manifest_path.display()
        );
    }
    let rel_path = Path::new(rel);
    let mut cur = bdir.to_path_buf();
    let mut components = rel_path.components().peekable();
    if components.peek().is_none() {
        panic!(
            "{}: empty relative bundle path `{rel}`",
            manifest_path.display()
        );
    }
    while let Some(comp) = components.next() {
        let Component::Normal(part) = comp else {
            panic!(
                "{}: non-normal path component in bundle path `{rel}`",
                manifest_path.display()
            );
        };
        cur.push(part);
        let meta = fs::symlink_metadata(&cur)
            .unwrap_or_else(|e| panic!("failed to stat bundle path {}: {e}", cur.display()));
        if meta.file_type().is_symlink() {
            panic!(
                "{}: symlink not allowed in bundle path {}",
                manifest_path.display(),
                cur.display()
            );
        }
        if components.peek().is_some() {
            if !meta.file_type().is_dir() {
                panic!(
                    "{}: expected directory component at {}",
                    manifest_path.display(),
                    cur.display()
                );
            }
        } else if !meta.file_type().is_file() {
            panic!(
                "{}: expected regular file at {}",
                manifest_path.display(),
                cur.display()
            );
        }
    }
    cur
}

fn verify_bundle(bdir: &Path, expected_id: &str) -> Vec<u8> {
    let manifest_path = bdir.join("manifest.json");
    let contract_path = bdir.join("contract.json");
    let code_path = bdir.join("x86_64/code.bin");

    println!("cargo:rerun-if-changed={}", manifest_path.display());
    println!("cargo:rerun-if-changed={}", contract_path.display());
    println!("cargo:rerun-if-changed={}", code_path.display());

    let manifest_meta = fs::symlink_metadata(&manifest_path)
        .unwrap_or_else(|e| panic!("failed to stat {}: {e}", manifest_path.display()));
    if manifest_meta.file_type().is_symlink() || !manifest_meta.file_type().is_file() {
        panic!("{}: manifest.json must be a regular file", manifest_path.display());
    }
    let manifest_bytes = fs::read(&manifest_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", manifest_path.display()));
    let manifest = parse_json_obj(&manifest_bytes)
        .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", manifest_path.display()));

    let manifest_schema = expect_str(&manifest, "schema", &manifest_path);
    let mut canonical = match manifest_schema {
        "zerolang-manifest-v1" => {
            if manifest.contains_key("kind") {
                panic!(
                    "{}: manifest v1 must not contain `kind`",
                    manifest_path.display()
                );
            }
            String::new()
        }
        "zerolang-manifest-v2" => {
            let kind = expect_str(&manifest, "kind", &manifest_path);
            if kind != "routine" {
                panic!(
                    "{}: unexpected manifest v2 kind `{kind}` (expected `routine`)",
                    manifest_path.display()
                );
            }
            String::from("kind routine\n")
        }
        other => panic!(
            "{}: unexpected manifest schema `{other}`",
            manifest_path.display()
        ),
    };
    let manifest_id = expect_str(&manifest, "id", &manifest_path);
    if manifest_id != expected_id {
        panic!(
            "{}: manifest id `{manifest_id}` does not match expected `{expected_id}`",
            manifest_path.display()
        );
    }
    let manifest_version = expect_str(&manifest, "version", &manifest_path);
    let expected_bundle_digest = expect_str(&manifest, "bundle_digest", &manifest_path);
    let files_map = match manifest.get("files") {
        Some(Val::Obj(m)) if !m.is_empty() => m,
        _ => panic!("{}: missing non-empty `files` map", manifest_path.display()),
    };

    // Recompute every file digest listed in manifest.json and verify canonical bundle_digest.
    let mut code = None;
    let mut contract_bytes = None;
    for (rel, v) in files_map {
        let want = match v {
            Val::Str(s) => s,
            _ => panic!("{}: non-string digest for {rel}", manifest_path.display()),
        };
        let p = verify_safe_bundle_file(bdir, rel, &manifest_path);
        println!("cargo:rerun-if-changed={}", p.display());
        let data = fs::read(&p)
            .unwrap_or_else(|e| panic!("failed to read bundle file {}: {e}", p.display()));
        let got = sha256_prefixed(&data);
        if &got != want {
            panic!(
                "ZeroLang bundle digest mismatch for {}: manifest expects {}, got {}",
                p.display(),
                want,
                got
            );
        }
        if rel == "x86_64/code.bin" {
            code = Some(data);
        } else if rel == "contract.json" {
            contract_bytes = Some(data);
        }
        canonical.push_str(rel);
        canonical.push(' ');
        canonical.push_str(&got);
        canonical.push('\n');
    }
    let (Some(code), Some(contract_bytes)) = (code, contract_bytes) else {
        panic!(
            "{}: manifest.files must cover both contract.json and x86_64/code.bin",
            manifest_path.display()
        );
    };
    let got_bundle_digest = sha256_prefixed(canonical.as_bytes());
    if got_bundle_digest != expected_bundle_digest {
        panic!(
            "ZeroLang bundle_digest mismatch in {}: expected {}, got {}",
            manifest_path.display(),
            expected_bundle_digest,
            got_bundle_digest
        );
    }

    // Verify contract.json identity, schema, and code digest/length against x86_64/code.bin.
    let contract = parse_json_obj(&contract_bytes)
        .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", contract_path.display()));
    let contract_schema = expect_str(&contract, "schema", &contract_path);
    if contract_schema != "zerolang-contract-v1" && contract_schema != "zerolang-contract-v2" {
        panic!(
            "{}: unexpected contract schema `{contract_schema}`",
            contract_path.display()
        );
    }
    let contract_id = expect_str(&contract, "id", &contract_path);
    if contract_id != expected_id {
        panic!(
            "{}: contract id `{contract_id}` does not match expected `{expected_id}`",
            contract_path.display()
        );
    }
    let contract_version = expect_str(&contract, "version", &contract_path);
    if contract_version != manifest_version {
        panic!(
            "{}: contract version `{contract_version}` != manifest version `{manifest_version}`",
            contract_path.display()
        );
    }
    let expected_code_sha = expect_str(&contract, "code_sha256", &contract_path);
    let expected_code_len = expect_u64(&contract, "code_bytes", &contract_path) as usize;
    let verification_mode = expect_str(&contract, "verification_mode", &contract_path);
    if verification_mode != "self_verified" {
        panic!(
            "{}: unexpected verification_mode `{verification_mode}` (expected `self_verified`)",
            contract_path.display()
        );
    }

    if code.len() != expected_code_len {
        panic!(
            "ZeroLang code_bytes mismatch in {}: contract expects {}, got {}",
            code_path.display(),
            expected_code_len,
            code.len()
        );
    }
    let got_code_sha = sha256_prefixed(&code);
    if got_code_sha != expected_code_sha {
        panic!(
            "ZeroLang code_sha256 mismatch in {}: contract expects {}, got {}",
            code_path.display(),
            expected_code_sha,
            got_code_sha
        );
    }
    code
}

// =================================================================================================
// Minimal FIPS 180-4 SHA-256 (zero dependencies)
// =================================================================================================

fn sha256_prefixed(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut out = String::with_capacity(7 + 64);
    out.push_str("sha256:");
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// =================================================================================================
// Minimal strict JSON parser for build.rs bundle verification
// =================================================================================================

enum Val {
    Str(String),
    Num(i64),
    Obj(BTreeMap<String, Val>),
    Other,
}

fn expect_str<'a>(obj: &'a BTreeMap<String, Val>, key: &str, path: &Path) -> &'a str {
    match obj.get(key) {
        Some(Val::Str(s)) => s.as_str(),
        _ => panic!("{}: missing string field `{key}`", path.display()),
    }
}

fn expect_u64(obj: &BTreeMap<String, Val>, key: &str, path: &Path) -> u64 {
    match obj.get(key) {
        Some(Val::Num(n)) if *n >= 0 => *n as u64,
        _ => panic!("{}: missing non-negative integer field `{key}`", path.display()),
    }
}

fn parse_json_obj(raw: &[u8]) -> Result<BTreeMap<String, Val>, String> {
    let mut pos = 0usize;
    let obj = match parse_val(raw, &mut pos)? {
        Val::Obj(m) => m,
        _ => return Err("top-level JSON value must be an object".to_owned()),
    };
    skip_ws(raw, &mut pos);
    if pos != raw.len() {
        return Err(format!("trailing bytes at offset {pos}"));
    }
    Ok(obj)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\n' | b'\r') {
        *pos += 1;
    }
}

fn parse_val(b: &[u8], pos: &mut usize) -> Result<Val, String> {
    skip_ws(b, pos);
    let c = *b.get(*pos).ok_or_else(|| "unexpected EOF".to_owned())?;
    match c {
        b'{' => {
            *pos += 1;
            let mut m = BTreeMap::new();
            loop {
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b'}') {
                    *pos += 1;
                    return Ok(Val::Obj(m));
                }
                let k = parse_str(b, pos)?;
                skip_ws(b, pos);
                if b.get(*pos) != Some(&b':') {
                    return Err(format!("expected ':' at {}", *pos));
                }
                *pos += 1;
                let v = parse_val(b, pos)?;
                if m.insert(k.clone(), v).is_some() {
                    return Err(format!("duplicate JSON key `{k}`"));
                }
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b'}') => {
                        *pos += 1;
                        return Ok(Val::Obj(m));
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", *pos)),
                }
            }
        }
        b'[' => {
            *pos += 1;
            loop {
                skip_ws(b, pos);
                if b.get(*pos) == Some(&b']') {
                    *pos += 1;
                    return Ok(Val::Other);
                }
                let _ = parse_val(b, pos)?;
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b']') => {
                        *pos += 1;
                        return Ok(Val::Other);
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", *pos)),
                }
            }
        }
        b'"' => Ok(Val::Str(parse_str(b, pos)?)),
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(Val::Other)
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(Val::Other)
        }
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(Val::Other)
        }
        b'-' | b'0'..=b'9' => {
            let s0 = *pos;
            while *pos < b.len()
                && matches!(b[*pos], b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E')
            {
                *pos += 1;
            }
            let s = std::str::from_utf8(&b[s0..*pos]).map_err(|e| e.to_string())?;
            if let Ok(i) = s.parse::<i64>() {
                Ok(Val::Num(i))
            } else {
                Ok(Val::Other)
            }
        }
        _ => Err(format!("unexpected byte 0x{c:02x} at {}", *pos)),
    }
}

fn parse_str(b: &[u8], pos: &mut usize) -> Result<String, String> {
    if b.get(*pos) != Some(&b'"') {
        return Err(format!("expected '\"' at {}", *pos));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        match c {
            b'"' => return Ok(out),
            b'\\' => {
                let esc = *b.get(*pos).ok_or_else(|| "truncated escape".to_owned())?;
                *pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            }
            _ => out.push(c as char),
        }
    }
    Err("unterminated string".to_owned())
}
