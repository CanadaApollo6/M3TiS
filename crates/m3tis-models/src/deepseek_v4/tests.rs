use super::*;
use config::ExpertKind;
use std::{fs, path::PathBuf, process::Command};

fn spec() -> PathBuf {
    std::env::var_os("M3TIS_DS4_SPEC")
        .map(PathBuf::from)
        .unwrap_or_else(|| "/tmp/ds4_spec".into())
}

#[test]
fn embedded_geometry() {
    let mut v4 = DeepseekV4Config::parse(include_bytes!("fixture_v4.json")).unwrap();
    assert_eq!(v4.ratios, [0, 4, 128]);
    assert_eq!(v4.hash_layers, 1);
    assert_eq!(
        v4.chat_template(Path::new("/nonexistent/v4-plain"))
            .unwrap(),
        ChatTemplateKind::DeepseekV4Unsupported
    );
    for class in ["DeepseekV41ForCausalLM", "DeepseekV4ForCausalLM"] {
        assert_eq!(
            crate::engine::detect_model_arch_from_json(&format!(
                r#"{{"architectures":["{class}"]}}"#
            ))
            .unwrap(),
            ModelArch::DeepseekV4
        );
    }
    let raw = include_str!("fixture.json");
    let cfg = DeepseekV4Config::parse(raw.as_bytes()).unwrap();
    assert_eq!(cfg.kv_owner, [0, 1, 2, 2, 4, 4]);
    assert_eq!(cfg.index_source, [false, false, true, false, true, true]);
    assert_eq!(cfg.candidate, Some(4));
    assert_eq!(cfg.engram.unwrap().layer_ids, [1]);
    for invalid in [
        raw.replace("\"hidden_size\": 128", "\"hidden_size\": 127"),
        raw.replace(
            "\"candidate_source_layer_id\": 4",
            "\"candidate_source_layer_id\": 3",
        ),
        raw.replace("\"num_experts_per_tok\": 2", "\"num_experts_per_tok\": 4"),
    ] {
        assert!(DeepseekV4Config::parse(invalid.as_bytes()).is_err());
    }
}
#[test]
#[ignore = "requires /tmp/ds4_spec upstream configs"]
fn release_configs() -> Result<()> {
    for (name, kind, block) in [
        ("v41", ExpertKind::Mxfp4, [32, 32]),
        ("reap128", ExpertKind::Exl3, [32, 32]),
        ("intellect4", ExpertKind::Mxfp8, [1, 32]),
        ("v4flash", ExpertKind::Mxfp4, [128, 128]),
    ] {
        let dir = spec().join(name);
        assert!(
            dir.join("config.json").exists(),
            "missing {}",
            dir.join("config.json").display()
        );
        let mut cfg = DeepseekV4Config::parse(&fs::read(dir.join("config.json"))?)?;
        assert_eq!(
            crate::engine::detect_model_arch(&dir)?,
            ModelArch::DeepseekV4
        );
        validate_release_geometry(&cfg, &dir)?;
        assert_eq!(cfg.kind, kind);
        assert_eq!(cfg.block, block);
        let template = cfg.chat_template(&dir)?;
        if name == "intellect4" {
            assert_eq!(cfg.eos_tokens, [1, 128016]);
            assert_eq!(template, ChatTemplateKind::Intellect4);
        } else if name == "v4flash" {
            assert_eq!(template, ChatTemplateKind::DeepseekV4Unsupported);
        } else if cfg.variant == Variant::V41 {
            assert_eq!(cfg.eos_tokens, [1]);
            assert_eq!(template, ChatTemplateKind::DeepseekV41);
            assert!(cfg.engram.is_some());
        }
        eprintln!("parsed {name} {:?} {} layers", cfg.variant, cfg.layers);
    }
    Ok(())
}
fn test_catalog(cfg: &DeepseekV4Config) -> PackCatalog {
    use m3tis_format::{ComponentSpan, ExpertEntry, PackVersion};
    let elems = cfg.h * cfg.inter;
    let (version, k2, len) = match cfg.kind {
        ExpertKind::Mxfp4 => (PackVersion::V4Mxfp4, 8, elems / 32 * 17),
        ExpertKind::Mxfp8 => (PackVersion::V5Mxfp8, 16, elems / 32 * 33),
        ExpertKind::Exl3 => (PackVersion::V2MixedZipf, 6, elems / 16 * 6),
    };
    let aligned_len = len.next_multiple_of(4096);
    let parts = cfg.layers * cfg.experts;
    PackCatalog {
        version,
        layers: cfg.layers,
        experts_per_layer: cfg.experts,
        max_strides: [aligned_len; 3],
        file_bytes: (4096 + parts * (aligned_len * 3 + 64)) as u64,
        entries: (0..parts)
            .map(|key| ExpertEntry {
                key,
                layer: (key / cfg.experts) as u16,
                expert: (key % cfg.experts) as u16,
                zipf_rank: key as u32,
                components: std::array::from_fn(|p| ComponentSpan {
                    offset: (4096 + (key * 3 + p) * aligned_len) as u64,
                    len,
                    aligned_len,
                    k2,
                }),
            })
            .collect(),
        pruned_provenance: None,
    }
}
fn mx_catalog(c: &DeepseekV4Config, widths: &[usize]) -> PackCatalog {
    let mut cat = test_catalog(c);
    assert_eq!(cat.entries.len(), widths.len());
    cat.max_strides = [0; 3];
    for (entry, &width) in cat.entries.iter_mut().zip(widths) {
        for (p, part) in entry.components.iter_mut().enumerate() {
            part.len = part.len / c.inter * width;
            part.aligned_len = m3tis_format::align_4k(part.len);
            cat.max_strides[p] = cat.max_strides[p].max(part.aligned_len);
            if width == 0 {
                part.offset = 0;
                part.k2 = 0;
            }
        }
    }
    cat
}

#[test]
fn ragged_mx_geometry_widths_and_qat() -> Result<()> {
    for raw in [
        include_bytes!("fixture.json").as_slice(),
        include_bytes!("fixture_v4.json"),
    ] {
        let mut c = DeepseekV4Config::parse(raw)?;
        c.layers = 2;
        c.inter = 256;
        let widths = [32, 0, 96, 160, 128, 0];
        let cat = mx_catalog(&c, &widths);
        assert!(cat.max_strides[0] < test_catalog(&c).max_strides[0]);
        c.check_pack(&cat)?;
        assert_eq!(
            validate_mx_pack_geometry(&c, &cat)?,
            widths.map(|w| w as i32)
        );
        c.block = [128, 128];
        assert!(
            c.check_pack(&mx_catalog(&c, &[128, 0, 96, 256, 128, 0]))
                .is_err()
        );
        c.check_pack(&mx_catalog(&c, &[128, 0, 256, 256, 128, 0]))?;
        c.block[1] = 0;
        c.check_pack(&cat)?;
    }
    let flash = include_str!("fixture_v4.json").replace("modelopt", "fp8");
    let c = DeepseekV4Config::parse(flash.as_bytes())?;
    assert_eq!(c.block[1], 128);
    c.check_pack(&test_catalog(&c))?;
    assert!(
        c.check_pack(&mx_catalog(&c, &[0, 96, 128].repeat(c.layers)))
            .is_err()
    );
    Ok(())
}

#[test]
fn ragged_mx_geometry_rejects_malformed_packs() -> Result<()> {
    for raw in [
        include_bytes!("fixture.json").as_slice(),
        include_bytes!("fixture_v4.json"),
    ] {
        let mut c = DeepseekV4Config::parse(raw)?;
        c.layers = 2;
        let cat = mx_catalog(&c, &[0, 32, 96, 64, 96, 128]);
        c.check_pack(&cat)?;
        for p in 0..3 {
            let mut bad = cat.clone();
            bad.entries[1].components[p].len -= 1;
            assert!(c.check_pack(&bad).is_err());
            for stride in [0, 4096, cat.max_strides[p] + 4096] {
                let mut bad = cat.clone();
                bad.max_strides[p] = stride;
                assert!(c.check_pack(&bad).is_err());
            }
        }
        for widths in [
            [0, 32, 96, 0, 0, 128],
            [0, 48, 96, 64, 96, 128],
            [0, 32, 96, 64, 96, 160],
        ] {
            assert!(c.check_pack(&mx_catalog(&c, &widths)).is_err());
        }
        let mut bad = cat.clone();
        bad.entries[0].components[2] = cat.entries[1].components[2];
        assert!(c.check_pack(&bad).is_err());
        bad = cat.clone();
        bad.version = m3tis_format::PackVersion::V2MixedZipf;
        assert!(c.check_pack(&bad).is_err());
    }
    Ok(())
}

// Tiny V4.1 checkpoint with no external model or Python dependency. The two
// active experts switch widths between layers. The drafter has its own IDs.
fn ragged_fixture(fp4: bool, padded: bool) -> Result<Fixture> {
    ragged_fixture_widths(fp4, padded, &[0, 32, 96, 0, 96, 32])
}

fn ragged_fixture_widths(fp4: bool, padded: bool, trunk: &[usize]) -> Result<Fixture> {
    let experts = trunk.len() / 2;
    let dir = std::env::temp_dir().join(format!(
        "ds4-ragged-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&dir)?;
    let tmp = Fixture(dir.clone());
    let quant = if fp4 {
        r#""quant_method":"fp8""#
    } else {
        r#""quant_method":"modelopt","quant_algo":"MXFP8""#
    };
    let config = r#"{
        "model_type":"deepseek_v41","quantization_config":{QUANT},"text_config":{
        "hidden_size":128,"vocab_size":128,"moe_intermediate_size":128,"num_hidden_layers":2,
        "n_routed_experts":EXPERTS,"num_experts_per_tok":2,"n_shared_experts":1,"num_attention_heads":2,
        "q_lora_rank":128,"o_groups":2,"o_lora_rank":128,"num_key_value_heads":1,"head_dim":512,
        "qk_rope_head_dim":64,"sliding_window":8,"compress_ratios":[0,0],"index_n_heads":32,
        "index_head_dim":128,"index_topk":6,"hc_mult":4,"hc_sinkhorn_iters":2,"hc_eps":1e-6,
        "rms_norm_eps":1e-6,"scoring_func":"sqrtsoftplus","routed_scaling_factor":1.5,
        "swiglu_limit":10,"max_position_embeddings":32,"rope_theta":10000,"compress_rope_theta":160000,
        "kv_source_layer_ids":[],"index_source_layer_ids":[],"num_nextn_predict_layers":1,
        "dspark_block_size":2,"dspark_noise_token_id":125,"dspark_target_layer_ids":[0],
        "dspark_markov_rank":64,"dspark_n_routed_experts":4,"dspark_num_experts_per_tok":2
    }}"#.replace("QUANT", quant).replace("EXPERTS", &experts.to_string());
    fs::write(dir.join("config.json"), config)?;
    let mut data = Vec::new();
    let mut headers = Vec::new();
    let mut tensor = |name: &str, dims: &[usize]| {
        let start = data.len();
        for i in 0..dims.iter().product::<usize>() {
            let value: f32 = match name {
                "embed.weight" => {
                    if (i / 128 + i % 128) % 3 == 0 {
                        -1.
                    } else {
                        1.
                    }
                }
                "head.weight" | "mtp.0.main_proj.weight" if i / 128 == i % 128 => 1.,
                // At layer zero the input before QAT has magnitude 1.03125, after QAT 1.
                "layers.0.ffn_norm.weight" => 1.03125,
                _ if name.ends_with("norm.weight") => 1.,
                _ if name.ends_with("gate.bias") => i as f32,
                _ => 0.,
            };
            data.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        headers.push(format!(
            r#""{name}":{{"dtype":"BF16","shape":{dims:?},"data_offsets":[{start},{}]}}"#,
            data.len()
        ));
    };
    tensor("embed.weight", &[128, 128]);
    tensor("head.weight", &[128, 128]);
    tensor("norm.weight", &[128]);
    tensor("mtp.0.main_proj.weight", &[128, 128]);
    tensor("mtp.0.main_norm.weight", &[128]);
    tensor("mtp.0.norm.weight", &[128]);
    tensor("mtp.0.markov_head.embed.weight", &[128, 64]);
    tensor("mtp.0.markov_head.head.weight", &[128, 64]);
    tensor("mtp.0.confidence_head.proj.weight", &[1, 192]);
    for (base, experts) in [("layers.0", experts), ("layers.1", experts), ("mtp.0", 4)] {
        for tag in ["attn", "ffn"] {
            tensor(&format!("{base}.hc_{tag}_fn"), &[24, 512]);
            tensor(&format!("{base}.hc_{tag}_base"), &[24]);
            tensor(&format!("{base}.hc_{tag}_scale"), &[3]);
            tensor(&format!("{base}.{tag}_norm.weight"), &[128]);
        }
        for (name, n, k) in [
            ("wq_a", 128, 128),
            ("wq_b", 1024, 128),
            ("wkv", 512, 128),
            ("wo_a", 256, 512),
            ("wo_b", 128, 256),
        ] {
            tensor(&format!("{base}.attn.{name}.weight"), &[n, k]);
        }
        tensor(&format!("{base}.attn.q_norm.weight"), &[128]);
        tensor(&format!("{base}.attn.kv_norm.weight"), &[512]);
        tensor(&format!("{base}.attn.attn_sink"), &[2]);
        tensor(&format!("{base}.ffn.gate.weight"), &[experts, 128]);
        tensor(&format!("{base}.ffn.gate.bias"), &[experts]);
        for p in 1..=3 {
            tensor(
                &format!("{base}.ffn.shared_experts.w{p}.weight"),
                &[128, 128],
            );
        }
    }
    let header = format!("{{{}}}", headers.join(","));
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend(header.as_bytes());
    st.extend(data);
    fs::write(dir.join("model.safetensors"), st)?;
    let pack = |name: &str, experts: usize, widths: &[usize]| {
        let stored = |&live: &usize| if padded && live > 0 { 128 } else { live };
        let stored: Vec<_> = widths.iter().map(stored).collect();
        write_mx_pack(
            &dir.join(name),
            fp4,
            experts,
            128,
            &stored,
            |key, weights, k| {
                for row in 0..widths[key] {
                    let i = row * k + row;
                    if fp4 {
                        weights[i / 2] |= 2 << (4 * (i % 2));
                    } else {
                        weights[i] = 0x38;
                    }
                }
            },
        )
    };
    pack("experts.m3tis", experts, trunk)?;
    pack(weights::DSPARK_PACK_NAME, 4, &[0, 0, 32, 96])?;
    Ok(tmp)
}

/// Random safetensors entries at production dtypes.
struct RandomTensors {
    rng: u64,
    headers: Vec<String>,
    data: Vec<u8>,
}
impl RandomTensors {
    fn next(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng >> 16
    }
    /// E4M3 magnitudes from 0.25 to 1.9.
    fn e4m3(&mut self) -> u8 {
        let r = self.next();
        (r as u8 & 0x80) | (0x28 + (r >> 8) as u8 % 0x18)
    }
    /// Power-of-two scale close to 2^-`shift`.
    fn e8m0(&mut self, shift: u8) -> u8 {
        126 - shift + self.next() as u8 % 3
    }
    fn put(&mut self, name: &str, dtype: &str, dims: &[usize], bytes: Vec<u8>) {
        let start = self.data.len();
        self.data.extend(bytes);
        self.headers.push(format!(
            r#""{name}":{{"dtype":"{dtype}","shape":{dims:?},"data_offsets":[{start},{}]}}"#,
            self.data.len()
        ));
    }
    fn bf16(&mut self, name: &str, dims: &[usize], center: f32, spread: f32) {
        let bytes = (0..dims.iter().product())
            .flat_map(|_| {
                let unit = (self.next() & 0xffff) as f32 / 32768. - 1.;
                (((center + spread * unit).to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        self.put(name, "BF16", dims, bytes);
    }
    fn fp8(&mut self, name: &str, n: usize, k: usize, [bn, bk]: [usize; 2]) {
        let w = (0..n * k).map(|_| self.e4m3()).collect();
        self.put(&format!("{name}.weight"), "F8_E4M3", &[n, k], w);
        let dims = [n / bn, k / bk];
        let scales = (0..dims[0] * dims[1]).map(|_| self.e8m0(5)).collect();
        self.put(&format!("{name}.weight_scale"), "F8_E8M0", &dims, scales);
    }
}

/// Nonzero FP8 dense weights, wide enough for the batched-load kernels, over ragged MX experts.
/// V4 uses the INTELLECT-4 layout, where `wo_a`, compressors and indexers are BF16. V4.1 stores
/// them as FP8 and adds DSpark. `compressed` adds layers of every ratio, and Engram to V4.1.
fn dense_fixture(v41: bool, fp4: bool, compressed: bool) -> Result<Fixture> {
    const H: usize = 1024;
    // From 1024 outputs on, linear_bf16 rounds a multi-row batch differently from one row.
    const VOCAB: usize = 2048;
    const EXPERTS: usize = 28;
    let dir = std::env::temp_dir().join(format!(
        "ds4-dense-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&dir)?;
    let tmp = Fixture(dir.clone());
    let (model, quant, block) = if v41 {
        let quant = if fp4 {
            r#""quant_method":"fp8""#
        } else {
            r#""quant_method":"modelopt","quant_algo":"MXFP8""#
        };
        ("deepseek_v41", quant, [32, 32])
    } else {
        // An MXFP4 pack also serves the MXFP8 checkpoint.
        let quant = r#""quant_method":"modelopt","quant_algo":"MXFP8""#;
        ("deepseek_v4", quant, [1, 32])
    };
    let config = r#"{
        "model_type":"MODEL","quantization_config":{QUANT},
        "hidden_size":1024,"vocab_size":2048,"moe_intermediate_size":1024,"num_hidden_layers":2,
        "n_routed_experts":28,"num_experts_per_tok":6,"n_shared_experts":1,"num_attention_heads":2,
        "q_lora_rank":1024,"o_groups":2,"o_lora_rank":512,"num_key_value_heads":1,"head_dim":512,
        "qk_rope_head_dim":64,"sliding_window":8,"compress_ratios":[0,0],"index_n_heads":32,
        "index_head_dim":128,"index_topk":6,"hc_mult":4,"hc_sinkhorn_iters":4,"hc_eps":1e-6,
        "rms_norm_eps":1e-6,"scoring_func":"sqrtsoftplus","routed_scaling_factor":1.5,
        "swiglu_limit":10,"max_position_embeddings":128,"rope_theta":10000,
        "compress_rope_theta":160000,"num_hash_layers":0,
        "kv_source_layer_ids":[],"index_source_layer_ids":[],"num_nextn_predict_layers":1,
        "dspark_block_size":4,"dspark_noise_token_id":125,"dspark_target_layer_ids":[0],
        "dspark_markov_rank":64,"dspark_n_routed_experts":28,"dspark_num_experts_per_tok":6
    }"#
    .replace("MODEL", model)
    .replace("QUANT", quant);
    let ratios: &[usize] = match (compressed, v41) {
        (false, _) => &[0, 0],
        (true, false) => &[0, 4, 128],
        (true, true) => &[0, 2, 2, 1, 1],
    };
    let taps = if compressed { 2 } else { 1 };
    let config = if compressed {
        let sources = r#""kv_source_layer_ids":[1,3],"index_source_layer_ids":[1,3,4],
            "candidate_source_layer_id":3,"candidate_topk_blocks":2,"candidate_block_size":8,
            "engram_layer_ids":[1],"engram_num_embeddings":[64],"engram_max_ngram_size":4,
            "engram_vocab_size":17,"engram_n_heads":1,"engram_head_dim":256,
            "engram_compressed_vocab_size":128,"engram_pad_token_id":2"#;
        let config = config
            .replace(
                "\"num_hidden_layers\":2",
                &format!("\"num_hidden_layers\":{}", ratios.len()),
            )
            .replace("\"sliding_window\":8", "\"sliding_window\":16")
            .replace(
                "\"compress_ratios\":[0,0]",
                &format!("\"compress_ratios\":{ratios:?}"),
            )
            .replace(
                "\"max_position_embeddings\":128",
                "\"max_position_embeddings\":192",
            )
            .replace(
                "\"dspark_target_layer_ids\":[0]",
                "\"dspark_target_layer_ids\":[2,4]",
            );
        if v41 {
            config.replace(
                r#""kv_source_layer_ids":[],"index_source_layer_ids":[]"#,
                sources,
            )
        } else {
            config
        }
    } else {
        config
    };
    fs::write(dir.join("config.json"), config)?;

    let mut t = RandomTensors {
        rng: 0x9e37_79b9_7f4a_7c15,
        headers: vec![],
        data: vec![],
    };
    let unit = (3. / H as f32).sqrt();
    t.bf16("embed.weight", &[VOCAB, H], 0., 1.);
    t.bf16("head.weight", &[VOCAB, H], 0., unit);
    t.bf16("norm.weight", &[H], 1., 0.25);
    let mut layers: Vec<_> = (0..ratios.len()).map(|l| format!("layers.{l}")).collect();
    if v41 {
        t.fp8("mtp.0.main_proj", H, taps * H, block);
        t.bf16("mtp.0.main_norm.weight", &[H], 1., 0.25);
        t.bf16("mtp.0.norm.weight", &[H], 1., 0.25);
        t.bf16("mtp.0.markov_head.embed.weight", &[VOCAB, 64], 0., 0.1);
        t.bf16("mtp.0.markov_head.head.weight", &[VOCAB, 64], 0., 0.1);
        t.bf16("mtp.0.confidence_head.proj.weight", &[1, H + 64], 0., unit);
        layers.push("mtp.0".into());
    } else {
        t.bf16("hc_head_fn", &[4, 4 * H], 0., 0.01);
        t.bf16("hc_head_base", &[4], 0., 0.5);
        t.bf16("hc_head_scale", &[1], 1., 0.);
    }
    for base in layers {
        for tag in ["attn", "ffn"] {
            t.bf16(&format!("{base}.hc_{tag}_fn"), &[24, 4 * H], 0., 0.01);
            t.bf16(&format!("{base}.hc_{tag}_base"), &[24], 0., 0.5);
            t.bf16(&format!("{base}.hc_{tag}_scale"), &[3], 1., 0.);
            t.bf16(&format!("{base}.{tag}_norm.weight"), &[H], 1., 0.25);
        }
        for (name, n, k) in [
            ("attn.wq_a", 1024, H),
            ("attn.wq_b", 1024, 1024),
            ("attn.wkv", 512, H),
            ("attn.wo_a", 1024, 512),
            ("attn.wo_b", H, 1024),
            ("ffn.shared_experts.w1", 1024, H),
            ("ffn.shared_experts.w2", H, 1024),
            ("ffn.shared_experts.w3", 1024, H),
        ] {
            let name = format!("{base}.{name}");
            if !v41 && name.ends_with("wo_a") {
                t.bf16(&format!("{name}.weight"), &[n, k], 0., unit);
            } else {
                t.fp8(&name, n, k, block);
            }
        }
        t.bf16(&format!("{base}.attn.q_norm.weight"), &[1024], 1., 0.25);
        t.bf16(&format!("{base}.attn.kv_norm.weight"), &[512], 1., 0.25);
        t.bf16(&format!("{base}.attn.attn_sink"), &[2], 0., 1.);
        t.bf16(&format!("{base}.ffn.gate.weight"), &[EXPERTS, H], 0., unit);
        t.bf16(&format!("{base}.ffn.gate.bias"), &[EXPERTS], 0., 0.1);
    }
    // V4 compresses every sparse layer. V4.1 shares the caches of layers 1 and 3.
    for (l, &r) in ratios.iter().enumerate().filter(|(_, r)| **r > 0) {
        let dense = |t: &mut RandomTensors, name: &str, n: usize, k: usize| {
            if v41 {
                t.fp8(name, n, k, block);
            } else {
                t.bf16(&format!("{name}.weight"), &[n, k], 0., unit);
            }
        };
        let compressor = |t: &mut RandomTensors, name: &str, d: usize| {
            let n = if r == 4 { 2 * d } else { d };
            dense(t, &format!("{name}.wkv"), n, H);
            if r > 1 {
                dense(t, &format!("{name}.wgate"), n, H);
            }
            if !v41 {
                t.bf16(&format!("{name}.ape"), &[r, n], 0., 0.5);
            }
            t.bf16(&format!("{name}.norm.weight"), &[d], 1., 0.25);
        };
        let attn = format!("layers.{l}.attn");
        let owner = !v41 || l % 2 == 1;
        if owner {
            compressor(&mut t, &format!("{attn}.compressor"), 512);
        }
        if r == 4 || (v41 && (owner || l == 4)) {
            dense(&mut t, &format!("{attn}.indexer.wq_b"), 128 * 32, 1024);
            dense(&mut t, &format!("{attn}.indexer.weights_proj"), 32, H);
        }
        if r == 4 {
            compressor(&mut t, &format!("{attn}.indexer.compressor"), 128);
        } else if v41 && owner {
            dense(&mut t, &format!("{attn}.indexer.wk"), 128, 512);
            t.bf16(&format!("{attn}.indexer.k_norm.weight"), &[128], 1., 0.25);
        }
    }
    if v41 && compressed {
        t.fp8("layers.1.engram.wkv", 5 * H, 3 * 256, block);
        t.bf16("layers.1.engram.q_weight", &[4, H], 1., 0.25);
        t.bf16("layers.1.engram.k_weight", &[4, H], 1., 0.25);
        let rows = (0..64 * 256).map(|_| t.e4m3()).collect();
        t.put("layers.1.engram.embed.weight", "F8_E4M3", &[64, 256], rows);
        let scales = (0..64 * 8).map(|_| t.e8m0(1)).collect();
        t.put("layers.1.engram.embed.scale", "F8_E8M0", &[64, 8], scales);
        let map: Vec<_> = (0..VOCAB).map(|id| id % 128).collect();
        fs::write(dir.join("dsv41_token_map.json"), format!("{map:?}"))?;
    }
    let header = format!("{{{}}}", t.headers.join(","));
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend(header.as_bytes());
    st.extend(&t.data);
    fs::write(dir.join("model.safetensors"), st)?;

    let mut pack = |name: &str, experts: usize, widths: &[usize]| {
        write_mx_pack(&dir.join(name), fp4, experts, H, widths, |_, weights, _| {
            for w in weights {
                *w = if fp4 { t.next() as u8 } else { t.e4m3() };
            }
        })?;
        // One scale per 32 weights follows each component. Vary the exponent.
        let path = dir.join(name);
        let mut bytes = fs::read(&path)?;
        for entry in PackCatalog::open(&path)?.entries {
            for p in entry.components.iter().filter(|p| p.len > 0) {
                let scales = p.len / if fp4 { 17 } else { 33 };
                let end = p.offset as usize + p.len;
                for s in &mut bytes[end - scales..end] {
                    *s = t.e8m0(6);
                }
            }
        }
        fs::write(path, bytes)?;
        Ok::<_, Box<dyn std::error::Error>>(())
    };
    let ragged: Vec<_> = (0..ratios.len() * EXPERTS)
        .map(|i| [32, 64, 96, 128][i % 4])
        .collect();
    pack("experts.m3tis", EXPERTS, &ragged)?;
    if v41 {
        pack(weights::DSPARK_PACK_NAME, EXPERTS, &[64; EXPERTS])?;
    }
    Ok(tmp)
}

fn write_mx_pack(
    path: &Path,
    fp4: bool,
    experts: usize,
    h: usize,
    widths: &[usize],
    mut fill: impl FnMut(usize, &mut [u8], usize),
) -> Result<()> {
    let mut bytes = vec![0; 4096];
    let mut toc = vec![0; 64 * widths.len()];
    let mut stride = 0;
    for (key, &width) in widths.iter().enumerate() {
        if width == 0 {
            continue;
        }
        let rec = &mut toc[key * 64..][..64];
        rec[48..52].copy_from_slice(&(key as u32).to_le_bytes());
        for p in 0..3 {
            let k = if p == 2 { width } else { h };
            let start = bytes.len();
            let packed = width * h / if fp4 { 2 } else { 1 };
            let len = packed + width * h / 32;
            let aligned = m3tis_format::align_4k(len);
            stride = stride.max(aligned);
            bytes.resize(start + aligned, 0);
            bytes[start + packed..start + len].fill(126);
            fill(key, &mut bytes[start..start + packed], k);
            rec[8 * p..8 * p + 8].copy_from_slice(&(start as u64).to_le_bytes());
            rec[24 + 4 * p..28 + 4 * p].copy_from_slice(&(len as u32).to_le_bytes());
            rec[36 + 4 * p..40 + 4 * p].copy_from_slice(&(aligned as u32).to_le_bytes());
            rec[52 + p] = if fp4 { 8 } else { 16 };
        }
    }
    bytes[..8].copy_from_slice(if fp4 {
        m3tis_format::MAGIC_V4
    } else {
        m3tis_format::MAGIC_V5
    });
    bytes[8..12].copy_from_slice(&((widths.len() / experts) as u32).to_le_bytes());
    bytes[12..16].copy_from_slice(&(experts as u32).to_le_bytes());
    for (i, n) in [bytes.len(), toc.len(), stride, stride, stride]
        .into_iter()
        .enumerate()
    {
        bytes[16 + 8 * i..24 + 8 * i].copy_from_slice(&(n as u64).to_le_bytes());
    }
    bytes[56..60].copy_from_slice(&m3tis_format::PACK_FLAG_HAS_PRUNED.to_le_bytes());
    bytes.extend(toc);
    fs::write(path, bytes)?;
    Ok(())
}

fn ragged_options() -> LoadOptions {
    LoadOptions {
        max_ctx: 16,
        max_chunk_rows: 3,
        prefill_batch: 3,
        prefix_cache_slots: 1,
        pack_dense_q4: false,
        pack_head_q4: false,
        disable_drafter: false,
        vram_gib: Some(0.02),
        ram_gib: 0.02,
        prewarm_vram: true,
        prewarm_cold: true,
        ..Default::default()
    }
}

#[test]
fn ragged_mx_geometry_v41_pack_and_dspark_preflight() -> Result<()> {
    for fp4 in [true, false] {
        for padded in [false, true] {
            let tmp = ragged_fixture(fp4, padded)?;
            let dir = &tmp.0;
            let pack = dir.join("experts.m3tis");
            let c = DeepseekV4Config::parse(&fs::read(dir.join("config.json"))?)?;
            let st = SafetensorsIndex::open_dir(dir)?;
            let opts = ragged_options();
            DeepseekV4Engine::preflight_cpu(dir, &pack, &opts, &st)?;
            let draft = weights::draft_geometry(&c, &opts, dir, &st)?.unwrap();
            let cat = PackCatalog::open(&dir.join(weights::DSPARK_PACK_NAME))?;
            let (a, b) = if padded { (128, 128) } else { (32, 96) };
            assert_eq!(validate_mx_pack_geometry(&draft, &cat)?, [0, 0, a, b]);
            assert_eq!(
                validate_mx_pack_geometry(&c, &PackCatalog::open(&pack)?)?,
                [0, a, b, 0, b, a]
            );
            assert!(c.check_pack(&cat).is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_ragged_mx_v41_resident_streamed_trace() -> Result<()> {
    use m3tis_format::reap::ReapTrace;
    let ctx = CudaContext::new(0)?;
    let tokens = [3, 4, 5, 7, 9, 11, 12];
    let req = GenerateRequest {
        prompt_tokens: &tokens,
        vision_spans: &[],
        max_tokens: 0,
        max_drafts: 2,
        conf_threshold: 0.,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        seed: 0,
        fwd_opts: Default::default(),
    };
    for fp4 in [true, false] {
        let compact = ragged_fixture(fp4, false)?;
        let padded = ragged_fixture(fp4, true)?;
        let load = |f: &Fixture, prewarm| {
            let opts = LoadOptions {
                prewarm_vram: prewarm,
                ..ragged_options()
            };
            DeepseekV4Engine::load(&ctx, &f.0, &f.0.join("experts.m3tis"), &opts)
        };
        let mut reference = load(&padded, true)?;
        let want = reference.forward_logits(&tokens)?;
        let draft = reference.draft_trace(8)?;
        reference.set_reap_calibration(true)?;
        assert_eq!(reference.forward_logits(&tokens)?, want);
        let profile = reference.take_reap_profile().unwrap();
        assert!(
            profile.stats[1].ean_sum > 0. && profile.stats[2].ean_sum > profile.stats[1].ean_sum
        );
        drop(reference);

        let mut cold = load(&compact, false)?;
        assert!(!cold.all_resident);
        assert_eq!(cold.forward_logits(&tokens)?, want);
        assert!(cold.pool.stats.disk_bytes > 0);
        cold.dspark.as_mut().unwrap().resident = false;
        assert_eq!(cold.draft_trace(8)?, draft);
        drop(cold);

        let mut engine = load(&compact, true)?;
        assert!(engine.all_resident && engine.dspark.as_ref().unwrap().resident);
        assert!(engine.pool.vram_hot_cold_slots().1 > 0);
        assert_eq!(engine.forward_logits(&tokens)?, want);
        assert_eq!(engine.draft_trace(8)?, draft);
        engine.state.reset(&engine.stream)?;
        for token in tokens {
            engine.ingest(&[token])?;
        }
        assert_eq!(engine.last_logits_host()?, want);
        assert_eq!(engine.prepare(&tokens)?.tokens, tokens.len());
        let mut baseline = Vec::new();
        for calibrate in [false, true] {
            let traces = compact.0.join(if calibrate { "both" } else { "trace" });
            engine.set_reap_trace_dir(Some(&traces))?;
            engine.set_reap_calibration(calibrate)?;
            let result = engine.generate_stream(&req, &mut |_| panic!("unexpected decode"))?;
            assert_eq!(result.prefix_cached_tokens, 0);
            assert_eq!(engine.last_logits_host()?, want);
            // Even an explicit draft while recording must not append trunk frames.
            assert_eq!(engine.draft_trace(8)?, draft);
            engine.set_reap_trace_dir(None)?;
            if calibrate {
                let actual = engine.take_reap_profile().unwrap();
                assert_eq!(actual.total_tokens, tokens.len() as u64);
                assert_eq!(actual.stats, profile.stats);
            } else {
                assert!(engine.take_reap_profile().is_none());
            }
            assert_eq!(fs::read_dir(&traces)?.count(), 2);
            for l in 0..2 {
                let bytes = fs::read(traces.join(format!("layer_{l:02}.bin")))?;
                assert_eq!(bytes.len(), 3 * 16 + tokens.len() * (128 * 2 + 2 * 8));
                let trace = ReapTrace::read(&bytes, l)?;
                assert_eq!((trace.lat, trace.topk), (128, 2));
                assert_eq!(trace.tags, [2, 1].repeat(tokens.len()));
                assert_eq!(trace.weights, vec![0.75; tokens.len() * 2]);
                if l == 0 {
                    for (&token, row) in tokens.iter().zip(trace.latent_in.chunks_exact(128)) {
                        for (i, &x) in row.iter().enumerate() {
                            assert_eq!(
                                x,
                                if (token as usize + i) % 3 == 0 {
                                    0xbf80
                                } else {
                                    0x3f80
                                }
                            );
                        }
                    }
                }
                if calibrate {
                    assert_eq!(trace, baseline[l]);
                } else {
                    baseline.push(trace);
                }
            }
        }
    }
    Ok(())
}

fn validate_release_geometry(cfg: &DeepseekV4Config, dir: &Path) -> Result<()> {
    let mut cat = test_catalog(cfg);
    let opts = LoadOptions {
        max_ctx: 8192,
        ..Default::default()
    };
    DeepseekV4Engine::validate(cfg, &cat, &opts)?;
    cat.entries[0].components[1].len -= 1;
    assert!(DeepseekV4Engine::validate(cfg, &cat, &opts).is_err());
    let path = dir.join("model.safetensors.index.json");
    if path.exists() {
        let root = m3tis_format::json::parse_json(&fs::read(path)?)?;
        let map = root.get("weight_map").unwrap();
        for l in 0..cfg.layers {
            let has = |key: &str| map.get(&format!("layers.{l}.{key}")).is_some();
            let matrix = |p: &str| has(&format!("{p}.weight")) || has(&format!("{p}.trellis"));
            assert!(matrix("attn.wq_b"));
            assert!(matrix("attn.wo_a") || matrix("attn.wo_a.slice.0"));
            assert_eq!(
                matrix("attn.compressor.wkv"),
                cfg.ratios[l] > 0 && cfg.kv_owner[l] == l
            );
            assert_eq!(matrix("attn.indexer.wq_b"), cfg.index_source[l]);
            assert_eq!(has("ffn.gate.tid2eid"), l < cfg.hash_layers);
            assert_eq!(has("ffn.gate.bias"), l >= cfg.hash_layers);
            assert!(matrix("ffn.experts.0.w1"));
        }
    }
    Ok(())
}

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixture(mode: &str) -> Result<Fixture> {
    let prebuilt = std::env::var_os("M3TIS_DS4_FIXTURES").map(PathBuf::from);
    if prebuilt.is_none() && !spec().join("v41/inference/model.py").exists() {
        return Err(format!(
            "missing upstream oracle sources at {} (set M3TIS_DS4_SPEC or M3TIS_DS4_FIXTURES)",
            spec().display()
        )
        .into());
    }
    let dir = std::env::temp_dir().join(format!(
        "ds4-{mode}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&dir)?;
    let tmp = Fixture(dir.clone());
    if let Some(root) = prebuilt {
        let src = root.join(mode);
        for name in [
            "config.json",
            "dsv41_token_map.json",
            "model.safetensors",
            "experts.m3tis",
            "reference.bin",
        ] {
            fs::copy(src.join(name), dir.join(name))?;
        }
        if mode == "vl" {
            fs::copy(src.join("image.bin"), dir.join("image.bin"))?;
        }
        if matches!(mode, "vl" | "draft_exl") {
            for name in [
                "dspark_experts.m3tis",
                "draft.bin",
                "draft_ids.bin",
                "confidence.bin",
            ] {
                fs::copy(src.join(name), dir.join(name))?;
            }
        }
        if matches!(mode, "exl" | "draft_exl") {
            fs::create_dir(dir.join("external"))?;
            fs::copy(
                src.join("external/engram.safetensors"),
                dir.join("external/engram.safetensors"),
            )?;
        }
    } else {
        let py = std::env::var_os("M3TIS_TEST_PYTHON")
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|home| PathBuf::from(home).join(".venvs/exl3/bin/python"))
                    .filter(|p| p.is_file())
                    .map(PathBuf::into_os_string)
            })
            .unwrap_or_else(|| "python3".into());
        let status = Command::new(py)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .args([
                "-B",
                concat!(env!("CARGO_MANIFEST_DIR"), "/src/deepseek_v4/reference.py"),
            ])
            .arg(spec())
            .arg(&dir)
            .args([mode, "267"])
            .status()?;
        assert!(status.success());
    }
    Ok(tmp)
}
fn compare(label: &str, a: &[f32], b: &[f32], tolerance: f32) {
    compare_cosine(label, a, b, tolerance, 0.9999)
}
fn compare_cosine(label: &str, a: &[f32], b: &[f32], tolerance: f32, min_cosine: f64) {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&u, &v)| f64::from(u) * f64::from(v))
            .sum::<f64>()
    };
    let cosine = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
    let err = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "{label} max_abs={err:.8} cosine={cosine:.10} first={:?} vs {:?}",
        &a[..4],
        &b[..4]
    );
    assert!(err <= tolerance && cosine > min_cosine);
}
fn gpu(mode: &str) -> Result<()> {
    let tmp = fixture(mode)?;
    let dir = &tmp.0;
    let mut pack = dir.join("experts.m3tis");
    if mode == "mx4" {
        let dst = dir.join("pruned.m3tis");
        PackCatalog::write_pruned_copy(&pack, &dst, &[true, true, false].repeat(6), None)?;
        pack = dst;
    }
    let mut opts = LoadOptions {
        max_ctx: 144,
        max_chunk_rows: 144,
        pack_dense_q4: true,
        pack_head_q4: false,
        vram_gib: Some(0.01),
        ram_gib: 0.02,
        prewarm_vram: true,
        prewarm_ram: true,
        prewarm_cold: true,
        prefix_cache_dir: Some(dir.join("cache")),
        prefix_cache_max_gib: 0.1,
        prefix_cache_slots: 2,
        engram_dir: (mode == "exl").then(|| dir.join("external")),
        ..Default::default()
    };
    let st = SafetensorsIndex::open_dir(dir)?;
    assert_eq!(
        crate::engine::preflight_engine_cpu(dir, &pack, &opts)?,
        ModelArch::DeepseekV4
    );
    let mut bad = SafetensorsIndex::open_dir(dir)?;
    let v4 = matches!(mode, "mx8" | "flash");
    let bad_key = if v4 {
        "layers.1.attn.compressor.ape"
    } else if mode == "exl" {
        "layers.0.attn.wo_a.slice.1.mul1"
    } else {
        "layers.0.attn.wq_a.scale"
    };
    assert!(bad.tensors.remove(bad_key).is_some());
    assert!(DeepseekV4Engine::preflight_cpu(dir, &pack, &opts, &bad).is_err());
    let ctx = CudaContext::new(0)?;
    let mut engine = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    let tokens: Vec<i32> = (0..if v4 { 131 } else { 25 })
        .map(|i| (29 * i + 7) % 128)
        .collect();
    let reference: Vec<_> = fs::read(dir.join("reference.bin"))?
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    assert_eq!(engine.weights.store.is_some(), !v4);
    assert!(engine.all_resident);
    assert_eq!(engine.chunk_rows, 144);
    let mem = engine.load_summary();
    assert!(mem.dense_vram_mib + mem.state_vram_mib + mem.expert_vram_mib < 1024.);
    engine.reset_pool_stats();
    engine.graphs_enabled = false;
    let logits = engine.forward_logits(&tokens)?;
    compare(
        mode,
        &logits,
        &reference,
        match mode {
            "mx4" => 1e-6,
            _ => 0.02,
        },
    );
    assert_eq!(argmax(&logits), argmax(&reference));
    engine.chunk_rows = 3;
    compare("chunked", &engine.forward_logits(&tokens)?, &logits, 0.);
    engine.chunk_rows = 1;
    // Exercise singleton graph capture and replay even for a long prompt.
    engine.prefill_batch = 1;
    compare("eager", &engine.forward_logits(&tokens)?, &logits, 0.);
    engine.graphs_enabled = true;
    compare("graphs", &engine.forward_logits(&tokens)?, &logits, 0.);
    assert!(engine.graphs.iter().all(Option::is_some));
    engine.prefill_batch = opts.prefill_batch.min(opts.max_ctx);
    assert_eq!(engine.pool.stats.disk_bytes, 0);
    engine.chunk_rows = 7;
    let mid = tokens.len() - 4;
    engine.prepare(&tokens[..mid])?;
    let mid_logits = engine.last_logits_host()?;
    engine.prepare(&[2, 3, 4])?;
    let hit = engine.prepare(&tokens[..mid])?;
    assert_eq!(hit.tokens, mid);
    assert!(!hit.disk);
    compare("RAM", &engine.last_logits_host()?, &mid_logits, 0.);
    drop(engine);
    let mut engine = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    let hit = engine.prepare(&tokens)?;
    assert_eq!(hit.tokens, mid);
    assert!(hit.disk);
    compare("disk", &engine.last_logits_host()?, &logits, 0.);
    let anchor = argmax(&logits);
    engine.ingest(&[anchor])?;
    let correct = argmax(&engine.last_logits_host()?);
    let mut verified = tokens.clone();
    verified.extend([anchor, correct]);
    let baseline = engine.forward_logits(&verified)?;
    engine.forward_logits(&tokens)?;
    assert_eq!(engine.verify_lookup(&[anchor, correct])?, 1);
    compare(
        "lookup accepted",
        &engine.last_logits_host()?,
        &baseline,
        0.,
    );
    engine.forward_logits(&tokens)?;
    let wrong = (argmax(&baseline) + 1) % 128;
    assert_eq!(engine.verify_lookup(&[anchor, correct, wrong])?, 1);
    compare(
        "lookup rollback",
        &engine.last_logits_host()?,
        &baseline,
        0.,
    );
    let req = GenerateRequest {
        prompt_tokens: &tokens,
        vision_spans: &[],
        max_tokens: 3,
        max_drafts: 3,
        conf_threshold: 0.,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        seed: 0,
        fwd_opts: Default::default(),
    };
    let mut emitted = vec![];
    let result = engine.generate_stream(&req, &mut |id| {
        emitted.push(id);
        true
    })?;
    assert_eq!(emitted, result.generated_tokens);
    assert_eq!(emitted[0], anchor);
    engine.set_reap_calibration(true)?;
    engine.prepare(&tokens[..4])?;
    let profile = engine.take_reap_profile().unwrap();
    assert_eq!(profile.total_tokens, 4);
    assert_eq!(
        profile.stats.iter().map(|s| s.count).sum::<u64>(),
        (4 * engine.cfg.topk * engine.cfg.layers) as u64
    );
    engine.chunk_rows = 3;
    // Simulate an inconsistent embedding table. Validation succeeds, then the
    // second chunk fails after KV and the n-gram cursor have advanced.
    engine.cfg.vocab += 1;
    let failed = engine.forward_logits(&[2, 3, 4, 128]);
    engine.cfg.vocab -= 1;
    assert!(failed.is_err());
    assert_eq!(engine.state.pos, 0);
    assert!(engine.last_logits_host().is_err());
    compare("recovery", &engine.forward_logits(&tokens)?, &logits, 0.);
    drop(engine);
    opts.prewarm_vram = false;
    let mut cold = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    compare("cold pool", &cold.forward_logits(&tokens)?, &logits, 0.);
    assert!(cold.pool.stats.disk_bytes > 0);
    // The layer-wide constructor reserves at least 16 hot slots, enough for
    // these entire tiny checkpoints. Bound the pool to two VRAM slots to
    // exercise exclusive two-tier decoding with the same loaded weights.
    let bytes = cold.pool.catalog.max_strides.iter().sum::<usize>();
    let vram = (m3tis_cache::PF_STAGE_SLOTS + 2) * bytes;
    cold.pool = TieredExpertPool::open_bounded(
        &ctx,
        &pack,
        vram as f64 / GIB,
        opts.ram_gib,
        opts.ram_policy,
        false,
        1,
    )?;
    let (v, r, _) = cold.pool.prewarm_vram_raw(&cold.stream, true, true)?;
    assert!(v > 0 && r > 0);
    assert_eq!(v + r, cold.pool.catalog.live_experts());
    cold.reset_pool_stats();
    compare("VRAM + RAM", &cold.forward_logits(&tokens)?, &logits, 0.);
    assert!(cold.pool_stats().ram_hits > 0);
    assert_eq!(cold.pool_stats().disk_bytes, 0);
    drop(cold);
    if mode == "exl" {
        opts.engram_dir = Some(dir.join("missing"));
        assert!(DeepseekV4Engine::preflight_cpu(dir, &pack, &opts, &st).is_err());
        opts.engram_dir = None;
    } else {
        let mut data = fs::read(dir.join("model.safetensors"))?;
        let offset = 8 + u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        data[offset] ^= 1;
        fs::write(dir.join("model.safetensors"), data)?;
    }
    let mut cold = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    assert_eq!(cold.prepare(&tokens)?.tokens, 0);
    assert!(cold.pool.stats.disk_bytes > 0);
    if mode == "exl" {
        assert!(cold.weights.store.is_none());
        assert_ne!(cold.last_logits_host()?, logits);
    }

    Ok(())
}
#[test]
#[ignore = "requires /tmp/ds4_spec or M3TIS_DS4_FIXTURES upstream GPU oracle"]
fn gpu_v41_mxfp4() -> Result<()> {
    gpu("mx4")
}
#[test]
#[ignore = "requires /tmp/ds4_spec or M3TIS_DS4_FIXTURES upstream GPU oracle"]
fn gpu_v41_mul1() -> Result<()> {
    gpu("exl")
}
#[test]
#[ignore = "requires /tmp/ds4_spec or M3TIS_DS4_FIXTURES upstream GPU oracle"]
fn gpu_intellect_mxfp8() -> Result<()> {
    gpu("mx8")
}
#[test]
#[ignore = "requires /tmp/ds4_spec or M3TIS_DS4_FIXTURES upstream GPU oracle"]
fn gpu_flash_mxfp4() -> Result<()> {
    gpu("flash")
}

#[test]
#[ignore = "requires CUDA and V4.1 PyTorch sources"]
fn gpu_dspark_mxfp4_vision() -> Result<()> {
    gpu_dspark("vl")
}
#[test]
#[ignore = "requires CUDA and V4.1 PyTorch sources"]
fn gpu_dspark_exl3() -> Result<()> {
    gpu_dspark("draft_exl")
}

fn gpu_dspark(mode: &str) -> Result<()> {
    let tmp = fixture(mode)?;
    let dir = &tmp.0;
    let pack = dir.join("experts.m3tis");
    let vl = mode == "vl";
    let mut opts = LoadOptions {
        max_ctx: 144,
        max_chunk_rows: 3,
        prefill_batch: 3,
        pack_dense_q4: true,
        pack_head_q4: false,
        vram_gib: Some(0.01),
        ram_gib: 0.02,
        prewarm_vram: true,
        prewarm_ram: true,
        prewarm_cold: true,
        prefix_cache_dir: Some(dir.join("cache")),
        prefix_cache_max_gib: 0.1,
        prefix_cache_slots: 2,
        engram_dir: (!vl).then(|| dir.join("external")),
        disable_drafter: false,
        ..Default::default()
    };
    let ctx = CudaContext::new(0)?;
    let before = ctx.mem_info()?.0;
    let mut engine = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    assert!(engine.has_drafter() && engine.dspark.as_ref().unwrap().resident);
    assert_eq!(engine.chunk_rows, 6);
    assert_eq!(engine.health().vision, vl);
    let mut tokens: Vec<i32> = (0..25).map(|i| (i * 29 + 7) % 128).collect();
    let mut spans = vec![];
    let encoded;
    if vl {
        let pixels = (0usize..28 * 20)
            .flat_map(|i| {
                let ch = |j: usize| (j * 13 + j / 37) as u8;
                [ch(3 * i), ch(3 * i + 1), ch(3 * i + 2), 255]
            })
            .collect();
        let img = DecodedImage::from_rgba(28, 20, pixels, false)?;
        let spec = engine.vision_spec().unwrap();
        let layout = spec.plan_image(&img)?;
        encoded = engine.encode_images(&[img])?.remove(0);
        assert_eq!(encoded.token_count, layout.token_count);
        tokens[3..3 + encoded.token_count].fill(spec.image_token_id());
        spans.push(VisionEmbedSpan {
            token_start: 3,
            token_len: encoded.token_count,
            grid_thw: encoded.grid_thw,
            embeds_bf16: &encoded.embeds_bf16,
            content_sha256: encoded.content_sha256,
        });
    }
    let floats = |name: &str| -> Result<Vec<f32>> {
        Ok(fs::read(dir.join(name))?
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    };
    let ids: Vec<_> = fs::read(dir.join("draft_ids.bin"))?
        .chunks_exact(4)
        .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let req = GenerateRequest {
        prompt_tokens: &tokens,
        vision_spans: &spans,
        max_tokens: 14,
        max_drafts: 5,
        conf_threshold: 0.,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        seed: 23,
        fwd_opts: Default::default(),
    };
    let hit = engine.prepare_prompt(&tokens, &spans)?;
    assert_eq!(hit.tokens, 0);
    let logits = engine.last_logits_host()?;
    let expected = floats("reference.bin")?;
    if vl {
        // Independent CPU linear+bias rounding can move the BF16 inputs across
        // quantization bins. Also check the target with identical image rows.
        let image = fs::read(dir.join("image.bin"))?
            .chunks_exact(2)
            .map(|x| u16::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        let rows = |data: &[u16]| {
            data.iter()
                .copied()
                .map(vision::bf16_to_f32)
                .collect::<Vec<_>>()
        };
        compare_cosine(
            "synthetic tower",
            &rows(spans[0].embeds_bf16),
            &rows(&image),
            0.04,
            0.9995,
        );
        let exact = [VisionEmbedSpan {
            embeds_bf16: &image,
            ..spans[0]
        }];
        engine.prepare_prompt(&tokens, &exact)?;
        compare(
            "same image rows",
            &engine.last_logits_host()?,
            &expected,
            1e-6,
        );
        let identical = engine.draft_trace(ids[0])?;
        assert_eq!(identical.0, ids[1..]);
        compare(
            "same rows draft",
            &identical.1,
            &floats("draft.bin")?,
            0.005,
        );
        compare(
            "same rows confidence",
            &identical.2,
            &floats("confidence.bin")?,
            0.0005,
        );
        engine.prepare_prompt(&tokens, &spans)?;
        compare_cosine("multimodal prefill", &logits, &expected, 0.05, 0.9995);
    } else {
        compare("EXL3 prefill", &logits, &expected, 0.02);
    }
    let anchor = argmax(&logits);
    assert_eq!(ids[0], anchor);
    let trace = engine.draft_trace(anchor)?;
    eprintln!("{mode} tokens {:?} vs {:?}", trace.0, &ids[1..]);
    compare(
        &format!("{mode} draft"),
        &trace.1,
        &floats("draft.bin")?,
        0.04,
    );
    compare(
        &format!("{mode} confidence"),
        &trace.2,
        &floats("confidence.bin")?,
        0.005,
    );
    assert_eq!(trace.0, ids[1..]);
    assert_eq!(engine.propose_block(anchor, 5, 1.)?.len(), 1);
    assert!(before.saturating_sub(ctx.mem_info()?.0) < 1 << 30);
    engine.prepare(&[3, 5, 7])?;
    let ram = engine.prepare_prompt(&tokens, &spans)?;
    assert_eq!((ram.tokens, ram.disk), (tokens.len(), false));
    assert_eq!(engine.draft_trace(anchor)?, trace);
    drop(engine);
    let mut engine = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    let disk = engine.prepare_prompt(&tokens, &spans)?;
    assert_eq!((disk.tokens, disk.disk), (25, true));
    assert_eq!(engine.last_logits_host()?, logits);
    assert_eq!(engine.draft_trace(anchor)?, trace);
    if vl {
        let mut changed = spans.clone();
        changed[0].content_sha256 = [0; 32];
        assert_eq!(engine.prepare_prompt(&tokens, &changed)?.tokens, 0);
        assert_eq!(engine.prepare_prompt(&tokens, &[])?.tokens, 0);
        assert_ne!(engine.last_logits_host()?, logits);
    }
    let mut run = |r: &GenerateRequest<'_>| -> Result<Vec<i32>> {
        let mut emitted = vec![];
        let result = engine.generate_stream(r, &mut |id| {
            emitted.push(id);
            true
        })?;
        assert_eq!(result.generated_tokens, emitted);
        eprintln!(
            "{mode} T={} rounds={} accepted={}/{}",
            r.temperature,
            result.spec_stats.rounds,
            result.spec_stats.total_accepted,
            result.spec_stats.total_drafted
        );
        assert!(result.spec_stats.rounds > 0);
        Ok(emitted)
    };
    let greedy = run(&req)?;
    let stochastic = GenerateRequest {
        temperature: 0.83,
        top_p: 0.82,
        min_p: 0.24,
        ..req
    };
    let sampled = run(&stochastic)?;
    assert!(greedy.len() >= 6);
    engine.prepare_prompt(&tokens, &spans)?;
    // Force a fully accepted six-row verification and a mismatch after two matches.
    assert_eq!(engine.verify_lookup(&greedy[..6])?, 5);
    let after = engine.draft_trace(greedy[5])?;
    engine.prepare_prompt(&tokens, &spans)?;
    let mut bad = greedy[..6].to_vec();
    bad[3] = (bad[3] + 1) % 128;
    assert_eq!(engine.verify_lookup(&bad)?, 2);
    engine.ingest(&greedy[3..6])?;
    assert_eq!(engine.draft_trace(greedy[5])?, after);
    assert_eq!(engine.state.draft.as_ref().unwrap().pos, 31);
    // The callback may stop before all accepted rows have been emitted.
    let mut count = 0;
    let stopped = engine.generate_stream(&req, &mut |_| {
        count += 1;
        count < 2
    })?;
    assert_eq!(stopped.generated_tokens, greedy[..2]);
    assert_eq!(stopped.finish_reason, "stop");
    assert_eq!(engine.state.draft.as_ref().unwrap().pos, engine.state.pos);
    assert!(engine.state.pos <= tokens.len() + count);
    let eos = greedy[2];
    engine.cfg.eos_tokens = vec![eos];
    let stopped = engine.generate_stream(&req, &mut |_| true)?;
    assert_eq!(
        stopped.generated_tokens,
        greedy[..greedy.iter().position(|&x| x == eos).unwrap()]
    );
    assert_eq!(stopped.finish_reason, "stop");
    assert_eq!(engine.state.draft.as_ref().unwrap().pos, engine.state.pos);
    drop(engine);

    // Ingest a whole prompt longer than the ring without restoring a cached prefix.
    let mut wide = DeepseekV4Engine::load(
        &ctx,
        dir,
        &pack,
        &LoadOptions {
            max_chunk_rows: tokens.len(),
            prefill_batch: tokens.len(),
            prefix_cache_slots: 0,
            ..opts.clone()
        },
    )?;
    assert_eq!(wide.prepare_prompt(&tokens, &spans)?.tokens, 0);
    assert_eq!(wide.draft_trace(anchor)?, trace);
    drop(wide);
    opts.disable_drafter = true;
    let mut serial = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    assert!(!serial.has_drafter());
    assert_eq!(
        serial
            .generate_stream(
                &GenerateRequest {
                    max_drafts: 0,
                    ..req
                },
                &mut |_| true
            )?
            .generated_tokens,
        greedy
    );
    assert_eq!(
        serial
            .generate_stream(
                &GenerateRequest {
                    max_drafts: 0,
                    ..stochastic
                },
                &mut |_| true
            )?
            .generated_tokens,
        sampled
    );
    drop(serial);
    let path = dir.join(weights::DSPARK_PACK_NAME);
    opts.disable_drafter = false;
    let mut tiny_ram = opts.clone();
    tiny_ram.ram_gib = 0.0;
    assert!(!DeepseekV4Engine::load(&ctx, dir, &pack, &tiny_ram)?.has_drafter());
    let mut tiny_vram = opts.clone();
    tiny_vram.vram_gib = Some(0.0);
    assert!(!DeepseekV4Engine::load(&ctx, dir, &pack, &tiny_vram)?.has_drafter());
    fs::write(&path, b"broken")?;
    assert!(DeepseekV4Engine::load(&ctx, dir, &pack, &opts).is_err());
    fs::remove_file(path)?;
    assert!(!DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?.has_drafter());
    Ok(())
}

#[test]
fn dspark_geometry_and_defaults() {
    let base = include_str!("fixture.json").replace(
        r#""hidden_size": 128"#,
        r#""hidden_size": 128,
        "num_nextn_predict_layers":3, "dspark_block_size":5, "dspark_noise_token_id":125,
        "dspark_markov_rank":64, "dspark_target_layer_ids":[5,1,4]"#,
    );
    let cfg = DeepseekV4Config::parse(base.as_bytes()).unwrap();
    let ds = cfg.dspark.unwrap();
    // Missing dspark_n_routed_experts / dspark_num_experts_per_tok fall back to backbone (3, 2).
    assert_eq!(
        (ds.layers, ds.experts, ds.topk, ds.block_size),
        (3, 3, 2, 5)
    );
    assert_eq!(ds.target_layers, [1, 4, 5]);
    // Explicit 0 also falls back to backbone counts, matching upstream get_moe_config.
    let zero_cfg = DeepseekV4Config::parse(
        base.replace(
            "[5,1,4]",
            r#"[5,1,4], "dspark_n_routed_experts":0, "dspark_num_experts_per_tok":0"#,
        )
        .as_bytes(),
    )
    .unwrap();
    let zds = zero_cfg.dspark.unwrap();
    assert_eq!((zds.experts, zds.topk), (3, 2));
    for invalid in [
        "[]",
        "[6]",
        "[1,1]",
        r#"[2], "dspark_n_routed_experts":513"#,
        r#"[2], "dspark_num_experts_per_tok":33"#,
        r#"[2], "dspark_n_routed_experts":1"#,
    ] {
        assert!(DeepseekV4Config::parse(base.replace("[5,1,4]", invalid).as_bytes()).is_err());
    }
    assert!(DeepseekV4Config::parse(base.replace("125", "128").as_bytes()).is_err());
}

#[test]
#[ignore = "requires stock and REAP128 safetensors headers"]
fn real_dspark_headers() -> Result<()> {
    for suffix in ["", "-REAP128-Coding-EXL3-3.28bpw"] {
        let dir = PathBuf::from(format!(
            "/mnt/models/m3tis/DeepSeek-V4.1-Flash-1214{suffix}"
        ));
        let raw = fs::read(dir.join("config.json"))?;
        let c = DeepseekV4Config::parse(&raw)?;
        let st = SafetensorsIndex::open_dir(&dir)?;
        let vision = vision::detect_vision_spec_from_loaded(&dir, &raw, &st)?;
        assert_eq!(vision.is_some(), suffix.is_empty());
        let ds = c.dspark.as_ref().unwrap();
        assert_eq!(
            (ds.layers, ds.experts, ds.topk, ds.target_layers.len() * c.h),
            (3, 128, 3, 15360)
        );
        // Validate the actual headers without building either multi-GiB expert pack.
        let mut geo = c.clone();
        geo.layers = ds.layers;
        geo.experts = ds.experts;
        let mut cat = test_catalog(&geo);
        if c.kind == ExpertKind::Exl3 {
            for e in &mut cat.entries {
                for (p, w) in [1, 3, 2].iter().enumerate() {
                    let key = format!("mtp.{}.ffn.experts.{}.w{w}.trellis", e.layer, e.expert);
                    let tr = st.get(&key)?;
                    e.components[p].k2 = (tr.shape[2] / 8) as u8;
                    e.components[p].len = tr.nbytes;
                }
            }
        }
        weights::validate_draft_headers(&c, &st, &cat)?;
        eprintln!(
            "validated {:?} MTP headers, vision={}",
            c.kind,
            vision.is_some()
        );
    }
    Ok(())
}

#[test]
fn converted_mx_trunk_preserves_mxfp8_draft_and_qat_cpu() -> Result<()> {
    let original = ragged_fixture(false, false)?;
    let converted = ragged_fixture(true, false)?;
    let dir = &original.0;
    let pack = converted.0.join("experts.m3tis");
    let st = SafetensorsIndex::open_dir(dir)?;
    let opts = ragged_options();
    let cfg = DeepseekV4Config::parse(&fs::read(dir.join("config.json"))?)?;
    let cat = PackCatalog::open(&pack)?;
    cfg.check_pack(&cat)?;
    assert_eq!(cfg.pack_kind(&cat), ExpertKind::Mxfp4);
    DeepseekV4Engine::preflight_cpu(dir, &pack, &opts, &st)?;
    let draft = weights::draft_geometry(&cfg, &opts, dir, &st)?.unwrap();
    assert_eq!(draft.kind, ExpertKind::Mxfp8);
    let fp4 = DeepseekV4Config::parse(&fs::read(converted.0.join("config.json"))?)?;
    assert!(
        fp4.check_pack(&PackCatalog::open(&dir.join("experts.m3tis"))?)
            .is_err()
    );

    let intellect = DeepseekV4Config::parse(include_bytes!("fixture_v4.json"))?;
    let mut target = intellect.clone();
    target.kind = ExpertKind::Mxfp4;
    let widths = [32, 96, 128].repeat(intellect.layers);
    let mx4 = mx_catalog(&target, &widths);
    assert_eq!(intellect.block, [1, 32]);
    assert_eq!(
        validate_mx_pack_geometry(&intellect, &mx4)?,
        widths.into_iter().map(|w| w as i32).collect::<Vec<_>>()
    );
    Ok(())
}

fn compare_prefill_state(a: &DeepseekV4Engine, b: &DeepseekV4Engine) -> Result<()> {
    assert_eq!(a.state.pos, b.state.pos);
    assert_eq!(a.state.prefix_tokens, b.state.prefix_tokens);
    assert_eq!(a.state.vision_spans, b.state.vision_spans);
    assert_eq!(
        a.state.hash.as_ref().map(|h| h.snapshot_tail()),
        b.state.hash.as_ref().map(|h| h.snapshot_tail())
    );
    let logits = a.last_logits_host()?;
    assert!(logits.iter().all(|x| x.is_finite()) && logits.iter().any(|&x| x != 0.));
    assert_eq!(logits, b.last_logits_host()?);
    let regions = |e: &DeepseekV4Engine| -> Result<Vec<Vec<u8>>> {
        let mut regions = e.state.regions(&e.cfg, e.state.pos);
        if let Some(draft) = &e.state.draft {
            assert_eq!(draft.pos, e.state.pos);
            assert_eq!(draft.valid_from, draft.pos.saturating_sub(e.cfg.window));
            regions.extend(draft.rings.iter().map(|r| (r, r.len())));
        }
        regions
            .into_iter()
            .filter(|(_, n)| *n != 0)
            .map(|(buf, n)| download(&e.stream, buf, n))
            .collect()
    };
    let (expected, actual) = (regions(a)?, regions(b)?);
    assert_eq!(expected.len(), actual.len());
    for (i, (left, right)) in expected.iter().zip(&actual).enumerate() {
        assert_eq!(left.len(), right.len());
        assert_eq!(
            left.iter().zip(right).position(|(x, y)| x != y),
            None,
            "first differing byte of live region {i}"
        );
    }
    Ok(())
}

fn compare_calibration(
    dir: &Path,
    a: &mut DeepseekV4Engine,
    b: &mut DeepseekV4Engine,
    tokens: &[i32],
    spans: &[VisionEmbedSpan<'_>],
) -> Result<()> {
    let dirs = [dir.join("chunked"), dir.join("layer_major")];
    for (engine, path) in [&mut *a, &mut *b].into_iter().zip(&dirs) {
        engine.set_reap_calibration(true)?;
        engine.set_reap_trace_dir(Some(path))?;
        assert_eq!(engine.prepare_prompt(tokens, spans)?.tokens, 0);
        engine.set_reap_trace_dir(None)?;
        assert_eq!(engine.state.prefix_tokens, tokens);
    }
    compare_prefill_state(a, b)?;
    let expected = a.take_reap_profile().unwrap();
    assert_eq!(expected.total_tokens, tokens.len() as u64);
    assert_eq!(
        expected.stats.iter().map(|s| s.count).sum::<u64>(),
        (a.cfg.layers * tokens.len() * a.cfg.topk) as u64
    );
    assert_eq!(expected, b.take_reap_profile().unwrap());
    assert_eq!(a.expert_hits(), b.expert_hits());
    assert!(a.layer_major_batches.is_empty());
    assert!(!b.layer_major_batches.is_empty());
    for l in 0..a.cfg.layers {
        let file = format!("layer_{l:02}.bin");
        let left = fs::read(dirs[0].join(&file))?;
        let right = fs::read(dirs[1].join(&file))?;
        assert_eq!(
            left.len(),
            16 * tokens.len().div_ceil(a.chunk_rows)
                + tokens.len() * (a.cfg.h * 2 + a.cfg.topk * 8)
        );
        assert_eq!(left.len(), right.len());
        assert_eq!(
            left.iter().zip(right).position(|(&x, y)| x != y),
            None,
            "first differing byte of {file}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_cpu_mxfp4_kernel_ragged_parity() -> Result<()> {
    use crate::nemotron_h::weights::upload_slice;
    use m3tis_cache::cpu_mxfp4::{Activation, CpuMxfp4Engine, CpuMxfp4ExpertJob};
    use m3tis_cuda::deepseek_v4_ops::{DeepseekV4Ops, ExpertKind as Mx, ExpertMatrix};
    use m3tis_format::exl3_ref::{f32_slice_to_bf16, f32_to_bf16};

    let ctx = CudaContext::new(0)?;
    let s = ctx.stream()?;
    let ops = DeepseekV4Ops::load(&ctx)?;
    let mut cpu = CpuMxfp4Engine::new(4);
    let (h, inter) = (4096usize, 2304usize);
    let widths = [32usize, 256, inter];
    let k = widths.len();
    let stride = h * inter / 32 * 17;
    let mut seed = 37u64;
    let mut byte = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u8
    };
    let host = [(); 3].map(|_| {
        let mut slab = vec![0u8; k * stride];
        for (part, width) in slab.chunks_exact_mut(stride).zip(widths) {
            let n = h * width;
            for v in &mut part[..n / 2] {
                *v = byte();
            }
            for v in &mut part[n / 2..n / 2 + n / 32] {
                *v = 118 + byte() % 4;
            }
        }
        slab
    });
    let slabs = [
        upload_slice(&ctx, &s, &host[0])?,
        upload_slice(&ctx, &s, &host[1])?,
        upload_slice(&ctx, &s, &host[2])?,
    ];
    for rows in [1usize, 8] {
        let routes = rows * k;
        let x: Vec<_> = (0..rows * h)
            .map(|_| f32_to_bf16(byte() as i8 as f32 / 8.))
            .collect();
        let weights: Vec<_> = (0..routes).map(|r| (r + 1) as f32 / 29.).collect();
        let jobs: Vec<_> = widths
            .iter()
            .enumerate()
            .map(|(i, &width)| {
                let [first, second, down] = host.each_ref().map(|slab| slab[i * stride..].as_ptr());
                let mut job = CpuMxfp4ExpertJob {
                    first,
                    second,
                    down,
                    inter: width as u32,
                    num_rows: rows as u32,
                    ..Default::default()
                };
                for r in 0..rows {
                    job.row_idx[r] = r as u32;
                    job.out_slot[r] = (r * k + i) as u32;
                    job.weight[r] = weights[r * k + i];
                }
                job
            })
            .collect();
        let slots = upload_slice(&ctx, &s, &[0i32, 1, 2].repeat(rows))?;
        let inters = upload_slice(&ctx, &s, &widths.map(|w| w as i32).repeat(rows))?;
        let gates = upload_slice(&ctx, &s, &weights)?;
        let matrix = |p: usize, n: usize, cols: usize| {
            ExpertMatrix::ragged(
                Tensor::new(&slabs[p])?,
                Mx::Mxfp4,
                n as u32,
                cols as u32,
                stride,
                Tensor::new(&inters)?,
                None,
            )
        };
        let dx = upload_slice(&ctx, &s, &x)?;
        let mid = ctx.alloc_device(routes * inter * 2)?;
        let out = ctx.alloc_device(routes * h * 2)?;
        for block in [0, 32] {
            if block != 0 {
                ops.act_quant_fp8_inplace(
                    &s,
                    Tensor::new(&dx)?,
                    rows as u32,
                    h as u32,
                    h as u32,
                    block,
                )?;
            }
            let input = download::<u16>(&s, &dx, rows * h)?;
            ops.mxfp4_moe_gate_up_swiglu(
                &s,
                Tensor::new(&dx)?,
                matrix(0, inter, h)?,
                matrix(1, inter, h)?,
                Tensor::new(&slots)?,
                Some(Tensor::new(&gates)?),
                Tensor::new(&mid)?,
                rows as u32,
                k as u32,
                10.,
            )?;
            if block != 0 {
                ops.act_quant_fp8_inplace(
                    &s,
                    Tensor::new(&mid)?,
                    routes as u32,
                    inter as u32,
                    inter as u32,
                    block,
                )?;
            }
            ops.mxfp4_moe_down_reduce(
                &s,
                Tensor::new(&mid)?,
                matrix(2, h, inter)?,
                Tensor::new(&slots)?,
                None,
                Tensor::new(&out)?,
                routes as u32,
                1,
            )?;
            let gpu = download::<u16>(&s, &out, routes * h)?;
            let mut dots = vec![f32::NAN; routes * h];
            let mode = Activation::SwiGlu {
                limit: 10.,
                qat_fp8_block: block as usize,
            };
            unsafe { cpu.submit_async(&input, h, mode, &jobs, &mut dots) }.wait_async();
            let mut bf16 = vec![0; dots.len()];
            f32_slice_to_bf16(&dots, &mut bf16);
            let expand = |v: &[u16]| {
                v.iter()
                    .copied()
                    .map(vision::bf16_to_f32)
                    .collect::<Vec<_>>()
            };
            for (r, (actual, expected)) in bf16.chunks_exact(h).zip(gpu.chunks_exact(h)).enumerate()
            {
                let expected = expand(expected);
                let peak = expected.iter().map(|v| v.abs()).fold(0f32, f32::max);
                compare_cosine(
                    &format!("rows={rows} block={block} route={r}"),
                    &expand(actual),
                    &expected,
                    peak / 64.,
                    0.99999,
                );
            }
        }
    }
    Ok(())
}

fn bounded_ragged_pool(
    ctx: &Arc<CudaContext>,
    path: &Path,
    opts: &LoadOptions,
    cold: usize,
) -> Result<TieredExpertPool> {
    let cat = PackCatalog::open(path)?;
    let hot = cat.max_strides.iter().sum::<usize>();
    let budget = (m3tis_cache::PF_STAGE_SLOTS + 1) * hot + cold;
    Ok(TieredExpertPool::open_bounded(
        ctx,
        path,
        budget as f64 / GIB,
        opts.ram_gib,
        opts.ram_policy,
        false,
        1,
    )?)
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_deepseek_packed_vram_parity() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    // Router bias picks the last two experts. One wide resident and one narrow
    // RAM expert per layer exercise both the grouped and the staging addresses.
    let widths: Vec<_> = (0..128).map(|i| match i % 64 {
        0 => 0,
        62 => 128,
        63 => 32,
        j => [32, 64, 96][j % 3],
    }).collect();
    for fp4 in [true, false] {
        let tmp = ragged_fixture_widths(fp4, false, &widths)?;
        let dir = &tmp.0;
        let pack = dir.join("experts.m3tis");
        let cat = PackCatalog::open(&pack)?;
        let draft = PackCatalog::open(&dir.join(weights::DSPARK_PACK_NAME))?;
        let stage = m3tis_cache::PF_STAGE_SLOTS;
        let draft_bytes = (stage + draft.live_experts()) * draft.max_strides.iter().sum::<usize>();
        for mixed in [false, true] {
            let budget = draft_bytes + (stage + 32) * cat.max_strides.iter().sum::<usize>();
            let opts = LoadOptions {
                max_chunk_rows: 4, prefill_batch: 8,
                vram_gib: Some(if mixed { budget as f64 / GIB } else { 0.02 }),
                ..ragged_options()
            };
            let run = |packed: bool, cpu: bool| -> Result<(Vec<i32>, Vec<u32>)> {
                let mut engine = DeepseekV4Engine::load_with_settings(&ctx, dir, &pack, &opts, |k| {
                    match k {
                        "M3TIS_PACKED_VRAM" => Some(u8::from(packed).to_string()),
                        "M3TIS_CPU_MXFP4" => Some(u8::from(cpu).to_string()),
                        "M3TIS_CPU_MXFP4_MAX_ROWS" => Some("4".into()),
                        _ => None,
                    }
                })?;
                assert_eq!(engine.pool.vram_is_packed(), packed);
                assert_eq!(engine.all_resident, !mixed);
                assert!(engine.pool.all_experts_resident());
                assert!(!engine.dspark.as_ref().unwrap().pool.vram_is_packed());
                assert_eq!(engine.wave.as_ref().unwrap().cpu_route.is_some(), fp4 && cpu);
                engine.cfg.eos_tokens.clear();
                engine.reset_pool_stats();
                let mut logits = Vec::new();
                let mut record = |row: Vec<f32>| {
                    assert!(row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != 0.));
                    let token = argmax(&row);
                    logits.extend(row.into_iter().map(f32::to_bits));
                    token
                };
                let mut tokens = vec![record(engine.forward_logits(&[3, 4, 5, 6, 7, 8, 9, 10])?)];
                assert_eq!(engine.layer_major_batches, [8]);
                let mut batch = vec![record(engine.forward_logits(&[3])?)];
                for i in 0..3 {
                    engine.ingest(&batch[i..])?;
                    batch.push(record(engine.last_logits_host()?));
                }
                tokens.extend_from_slice(&batch);
                engine.forward_logits(&[3])?;
                assert_eq!(engine.verify_lookup(&batch)?, 3);
                tokens.push(record(engine.last_logits_host()?));
                let (draft, draft_logits, _) = engine.draft_trace(8)?;
                tokens.extend(draft);
                logits.extend(draft_logits.into_iter().map(f32::to_bits));
                let stats = engine.pool_stats();
                assert_eq!((stats.disk_misses, stats.disk_bytes), (0, 0));
                assert!(stats.vram_hits > 0);
                assert_eq!(stats.ram_hits > 0, mixed);
                assert_eq!(stats.cpu_hits > 0, fp4 && cpu);
                eprintln!("DeepSeek fp4={fp4} mixed={mixed} packed={packed} cpu={cpu} cpu_hits={} logits={} tokens={tokens:?}",
                    stats.cpu_hits, logits.len());
                Ok((tokens, logits))
            };
            let (tokens, gpu) = run(false, false)?;
            let (packed_tokens, packed) = run(true, false)?;
            assert_eq!(tokens, packed_tokens);
            assert_eq!(gpu, packed);
            if mixed {
                // The CPU route handles MXFP4 only. MXFP8 must remain on the GPU.
                let (hybrid_tokens, hybrid) = run(true, true)?;
                assert_eq!(tokens, hybrid_tokens);
                if fp4 {
                    let floats = |v: &[u32]| v.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
                    compare_cosine("packed hybrid", &floats(&gpu), &floats(&hybrid), 0.01, 0.99999);
                } else {
                    assert_eq!(gpu, hybrid);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_cpu_mxfp4_exclusive_wave_greedy_parity() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let tmp = ragged_fixture(true, false)?;
    let dir = &tmp.0;
    let pack = dir.join("experts.m3tis");
    let draft = dir.join(weights::DSPARK_PACK_NAME);
    fs::copy(
        ragged_fixture(true, true)?
            .0
            .join(weights::DSPARK_PACK_NAME),
        &draft,
    )?;
    let opts = LoadOptions {
        max_chunk_rows: 9,
        prefill_batch: 9,
        ..ragged_options()
    };
    let run = |flag: &str| -> Result<(Vec<i32>, PoolStats)> {
        let mut engine = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
        let small = engine.pool.catalog.entries[1].total_disk_bytes();
        engine.pool = bounded_ragged_pool(&ctx, &pack, &opts, 2 * small)?;
        engine.all_resident = false;
        engine.pool.prewarm_vram_raw(&engine.stream, true, true)?;
        assert!(engine.pool.all_experts_resident());
        assert_eq!(engine.pool.vram_hot_cold_slots(), (1, 2));
        // Use a local environment lookup so CUDA worker threads never see a process-wide change.
        let wave = engine.wave.as_mut().unwrap();
        wave.cpu_route = CpuRoute::new(&ctx, &engine.cfg, |key| match key {
            "M3TIS_CPU_MXFP4" => Some(flag.to_owned()),
            "M3TIS_CPU_MXFP4_MAX_ROWS" => Some("8".into()),
            _ => None,
        })?;
        assert_eq!(wave.cpu_route.is_some(), flag == "1");
        let d = engine.dspark.as_mut().unwrap();
        d.pool = bounded_ragged_pool(&ctx, &draft, &opts, 0)?;
        d.resident = false;
        d.pool.prewarm_vram_raw(&engine.stream, true, true)?;
        assert!(d.pool.all_experts_resident());
        assert!(d.wave.as_ref().unwrap().cpu_route.is_none());
        d.pool.stats = PoolStats::default();

        engine.reset_pool_stats();
        engine.forward_logits(&[3; 9])?;
        assert_eq!(engine.pool_stats().cpu_hits, 0);
        engine.reset_pool_stats();
        let mut tokens = vec![argmax(&engine.forward_logits(&[3, 4, 5, 6, 7, 8, 9, 10])?)];
        assert_eq!(engine.pool_stats().cpu_hits, u64::from(flag == "1"));
        for _ in 0..4 {
            engine.ingest(&[*tokens.last().unwrap()])?;
            tokens.push(argmax(&engine.last_logits_host()?));
        }
        let stats = engine.pool_stats();
        assert_eq!(stats.disk_misses, 0);
        assert_eq!(stats.cpu_hits, if flag == "1" { 5 } else { 0 });
        assert_eq!(stats.ram_hits + stats.cpu_hits, 5);
        assert_eq!(stats.vram_misses, stats.ram_hits);
        tokens.extend(engine.draft_trace(8)?.0);
        let draft_stats = engine.dspark.as_ref().unwrap().pool.stats;
        assert_eq!((draft_stats.cpu_hits, draft_stats.disk_misses), (0, 0));
        assert!(draft_stats.ram_hits > 0);
        Ok((tokens, stats))
    };
    let (gpu, baseline) = run("0")?;
    let (hybrid, stats) = run("1")?;
    assert_eq!(gpu, hybrid);
    assert!(stats.ram_to_vram_bytes < baseline.ram_to_vram_bytes);
    assert_eq!(stats.ram_to_vram_bytes, 0);
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_exclusive_wave_ragged_decode_and_verify() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let opts = LoadOptions {
        max_chunk_rows: 4,
        prefill_batch: 4,
        ..ragged_options()
    };
    let bits = |values: Vec<f32>| {
        assert!(values.iter().all(|x| x.is_finite()) && values.iter().any(|&x| x != 0.));
        values.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    for fp4 in [true, false] {
        let tmp = ragged_fixture(fp4, false)?;
        let dir = &tmp.0;
        let pack = dir.join("experts.m3tis");
        // A uniform draft can be bounded to one slot. Keep the trunk ragged.
        let draft = dir.join(weights::DSPARK_PACK_NAME);
        fs::copy(
            ragged_fixture(fp4, true)?.0.join(weights::DSPARK_PACK_NAME),
            &draft,
        )?;
        let mut resident = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
        assert!(resident.all_resident && resident.dspark.as_ref().unwrap().resident);
        assert_eq!(resident.chunk_rows, 4);
        // Build a fully accepted verification batch, so rollback cannot hide
        // a wrong four-row output behind a serial replay.
        resident.cfg.eos_tokens.clear();
        let serial = bits(resident.forward_logits(&[3])?);
        let mut batch = vec![4];
        for i in 0..3 {
            resident.ingest(&batch[i..])?;
            batch.push(argmax(&resident.last_logits_host()?));
        }
        resident.forward_logits(&[3])?;
        assert_eq!(resident.verify_lookup(&batch)?, 3);
        let verified = bits(resident.last_logits_host()?);
        let draft_logits = bits(resident.draft_trace(8)?.1);
        drop(resident);

        let mut engine = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
        engine.cfg.eos_tokens.clear();
        // Both small experts and one large expert fit. One layer must mix tiers.
        let small = engine.pool.catalog.entries[1].total_disk_bytes();
        engine.pool = bounded_ragged_pool(&ctx, &pack, &opts, 2 * small)?;
        engine.all_resident = false;
        engine.pool.prewarm_vram_raw(&engine.stream, true, true)?;
        assert_eq!(engine.pool.vram_hot_cold_slots(), (1, 2));
        assert!(engine.pool.all_experts_resident());
        let uploaded = engine.pool.catalog.max_strides.iter().sum::<usize>() as u64;
        let d = engine.dspark.as_mut().unwrap();
        d.pool = bounded_ragged_pool(&ctx, &draft, &opts, 0)?;
        d.resident = false;
        d.pool.prewarm_vram_raw(&engine.stream, true, true)?;
        assert!(d.pool.all_experts_resident());

        for exclusive in [true, false] {
            if !exclusive {
                // Same two-tier weights and routes, with the original per-pick staging.
                assert!(engine.wave.take().is_some());
                assert!(engine.dspark.as_mut().unwrap().wave.take().is_some());
            }
            for rows in [1, 4] {
                engine.reset_pool_stats();
                engine.pool.expert_hits.fill(0);
                if rows == 1 {
                    assert_eq!(bits(engine.forward_logits(&[3])?), serial);
                } else {
                    assert_eq!(engine.verify_lookup(&batch)?, 3);
                    assert_eq!(bits(engine.last_logits_host()?), verified);
                }
                assert_eq!(engine.expert_hits(), [0, rows, rows, 0, rows, rows]);
                let stats = engine.pool_stats();
                assert_eq!((stats.disk_misses, stats.disk_bytes), (0, 0));
                let accesses = if exclusive { 1 } else { rows };
                assert_eq!(stats.vram_hits, 3 * accesses);
                assert_eq!(stats.vram_misses, accesses);
                assert_eq!(stats.ram_hits, accesses);
                assert_eq!(stats.htod_bytes, stats.ram_to_vram_bytes);
                assert!(stats.ram_to_vram_bytes > 0);
                if exclusive {
                    assert_eq!(stats.ram_to_vram_bytes, uploaded);
                    assert!(engine.pool.vram_cache.current_keys().is_empty());
                }
            }
            engine.dspark.as_mut().unwrap().pool.stats = PoolStats::default();
            assert_eq!(bits(engine.draft_trace(8)?.1), draft_logits);
            let stats = engine.dspark.as_ref().unwrap().pool.stats;
            assert_eq!((stats.disk_misses, stats.disk_bytes), (0, 0));
            assert_eq!(stats.ram_hits, if exclusive { 1 } else { 2 });
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_layer_major_ragged_cold_reads_and_recovery() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let tokens: Vec<i32> = (0..16).map(|i| (i * 29 + 7) % 128).collect();
    for fp4 in [true, false] {
        let tmp = ragged_fixture(fp4, false)?;
        let dir = &tmp.0;
        let pack = dir.join("experts.m3tis");
        let mut opts = ragged_options();
        let mut a = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
        opts.prefill_batch = 8;
        opts.prewarm_vram = false;
        let mut b = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
        assert!(a.has_drafter() && b.has_drafter());
        assert!(!b.all_resident);
        compare_calibration(dir, &mut a, &mut b, &tokens, &[])?;
        assert_eq!(b.layer_major_batches, [6, 6, 4]);
        // Both experts get every row, requiring multiple launches per lease.
        let bytes: usize = b
            .pool
            .catalog
            .entries
            .iter()
            .map(|e| e.total_disk_bytes())
            .sum();
        assert_eq!(b.pool_stats().disk_misses, 3 * 2 * 2);
        assert_eq!(b.pool_stats().disk_bytes, (3 * bytes) as u64);
        assert_eq!(b.expert_hits(), [0, 16, 16, 0, 16, 16]);
        assert_eq!(a.draft_trace(8)?, b.draft_trace(8)?);

        // Fail after the first layer has filled KV and streamed its experts.
        let bad = dir.join("bad");
        fs::create_dir(&bad)?;
        fs::write(bad.join("layer_01.bin"), [])?;
        b.set_reap_trace_dir(Some(&bad))?;
        b.state.reset(&b.stream)?;
        assert!(b.ingest(&tokens).is_err());
        assert_eq!(b.state.pos, 0);
        assert_eq!(b.state.draft.as_ref().unwrap().pos, 0);
        assert!(b.state.prefix_tokens.is_empty());
        b.set_reap_trace_dir(None)?;
        b.prefill_batch = 16;
        b.forward_logits(&tokens)?;
        assert_eq!(b.layer_major_batches.last(), Some(&16));
        compare_prefill_state(&a, &b)?;
    }
    Ok(())
}

fn layer_major_fixture(mode: &str) -> Result<()> {
    let tmp = fixture(mode)?;
    let dir = &tmp.0;
    let pack = dir.join("experts.m3tis");
    let draft = matches!(mode, "vl" | "draft_exl");
    let ctx = CudaContext::new(0)?;
    let mut opts = LoadOptions {
        max_ctx: 144,
        max_chunk_rows: 11,
        prefill_batch: 11,
        pack_head_q4: false,
        vram_gib: Some(0.01),
        ram_gib: 0.02,
        prewarm_vram: true,
        prewarm_cold: true,
        prefix_cache_slots: 2,
        prefix_cache_dir: Some(dir.join("cache")),
        prefix_cache_max_gib: 0.1,
        engram_dir: (mode == "draft_exl").then(|| dir.join("external")),
        disable_drafter: false,
        ..Default::default()
    };
    let mut a = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    opts.prefill_batch = 35;
    opts.prewarm_vram = false;
    let mut b = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    for engine in [&a, &b] {
        assert_eq!(engine.has_drafter(), draft);
        assert_eq!(engine.weights.store.is_some(), draft);
        assert_eq!(engine.chunk_rows, 11);
        if draft {
            assert_eq!(
                engine.dspark.as_ref().unwrap().config().target_layers,
                [1, 4, 5]
            );
        } else if mode == "mx8" {
            assert_eq!(engine.cfg.kind, ExpertKind::Mxfp8);
            assert_eq!(engine.cfg.ratios, [0, 4, 128]);
        }
    }
    let mut tokens: Vec<i32> = (0..if draft { 65 } else { 131 })
        .map(|i| (i * 29 + 7) % 128)
        .collect();
    let mut spans = vec![];
    let image;
    if mode == "vl" {
        image = fs::read(dir.join("image.bin"))?
            .chunks_exact(2)
            .map(|v| u16::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        let len = image.len() / a.cfg.h;
        let start = 31;
        assert!(len > 2);
        tokens[start..start + len].fill(126);
        spans.push(VisionEmbedSpan {
            token_start: start,
            token_len: len,
            grid_thw: [1, 1, len],
            embeds_bf16: &image,
            content_sha256: [42; 32],
        });
    }
    compare_calibration(dir, &mut a, &mut b, &tokens, &spans)?;
    assert_eq!(
        b.layer_major_batches,
        if draft {
            vec![33, 32]
        } else {
            vec![33, 33, 33, 32]
        }
    );
    assert!(b.pool_stats().disk_misses > 0);
    if draft {
        assert_eq!(a.draft_trace(8)?, b.draft_trace(8)?);
    }
    // Force a mix of resident and pinned RAM slots. Count the distinct
    // routed RAM keys in each batch independently from the trace frames.
    let stride = b.pool.catalog.max_strides.iter().sum::<usize>();
    let vram = (m3tis_cache::PF_STAGE_SLOTS + 2) * stride;
    b.pool = TieredExpertPool::open_bounded(
        &ctx,
        &pack,
        vram as f64 / GIB,
        opts.ram_gib,
        opts.ram_policy,
        false,
        1,
    )?;
    let (v, r, _) = b.pool.prewarm_vram_raw(&b.stream, true, true)?;
    assert!(v > 0 && r > 0);
    assert_eq!(v + r, b.pool.catalog.live_experts());
    let mut expected_ram = 0;
    for l in 0..b.cfg.layers {
        let file = dir.join("chunked").join(format!("layer_{l:02}.bin"));
        let trace = m3tis_format::reap::ReapTrace::read(&fs::read(file)?, l)?;
        for batch in trace.tags.chunks(33 * b.cfg.topk) {
            let routed = batch
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>();
            for id in routed {
                let key = l * b.cfg.experts + id as usize;
                if b.pool.vram_cache.peek(key).is_none() {
                    expected_ram += 1;
                }
            }
        }
    }
    assert!(expected_ram > 0);
    b.reset_pool_stats();
    b.state.reset(&b.stream)?;
    b.ingest_with_vision(&tokens, &spans)?;
    b.state.vision_spans = spans.iter().map(VisionSpanKey::from_span).collect();
    compare_prefill_state(&a, &b)?;
    assert_eq!(b.pool_stats().ram_hits, expected_ram);
    assert_eq!(b.pool_stats().disk_misses, 0);

    // Check a prefix serialized by layer-major ingest in a fresh engine and
    // resume on an odd boundary, without calibration forcing a cache reset.
    b.state.reset(&b.stream)?;
    b.prepare(&tokens[..17])?;
    drop(b);
    opts.prefill_batch = 0;
    let mut b = DeepseekV4Engine::load(&ctx, dir, &pack, &opts)?;
    assert_eq!(b.prefill_batch, opts.max_ctx);
    let hit = b.prepare_prompt(&tokens, &spans)?;
    assert!(hit.disk);
    assert_eq!(hit.tokens, 17);
    assert_eq!(b.layer_major_batches, [tokens.len() - 17]);
    a.state.reset(&a.stream)?;
    a.ingest(&tokens[..17])?;
    a.ingest_with_vision(&tokens[17..], &spans)?;
    a.state.vision_spans = spans.iter().map(VisionSpanKey::from_span).collect();
    compare_prefill_state(&a, &b)?;
    let anchor = argmax(&a.last_logits_host()?);
    a.ingest(&[anchor])?;
    b.ingest(&[anchor])?;
    compare_prefill_state(&a, &b)?;
    assert_eq!(a.verify_lookup(&[3, 4, 5])?, b.verify_lookup(&[3, 4, 5])?);
    compare_prefill_state(&a, &b)
}

#[test]
#[ignore = "requires CUDA and the vl, draft_exl upstream fixtures"]
fn gpu_layer_major_v41_dspark_engram_reap() -> Result<()> {
    layer_major_fixture("vl")?;
    layer_major_fixture("draft_exl")
}

#[test]
#[ignore = "requires CUDA and the mx8, flash upstream fixtures"]
fn gpu_layer_major_intellect_mxfp8_and_flash_reap() -> Result<()> {
    layer_major_fixture("mx8")?;
    layer_major_fixture("flash")
}

/// The load switches only pick a faster path. Compare every output bit between them on
/// nonzero dense weights, with more RAM experts per layer than the two PCIe ring buffers hold.
fn fast_paths_are_bit_identical(v41: bool) -> Result<()> {
    let ctx = CudaContext::new(0)?;
    const ROWS: usize = 11;
    let prompt: Vec<i32> = (0..24).map(|i| 3 + 17 * (i % 9)).collect();
    for fp4 in [true, false] {
        let tmp = dense_fixture(v41, fp4, false)?;
        let dir = &tmp.0;
        let pack = dir.join("experts.m3tis");
        let draft = dir.join(weights::DSPARK_PACK_NAME);
        // BF16 dense weights read the shared expert input before QAT.
        for (native, q4_head) in [(true, false), (true, true), (false, false)] {
            let opts = LoadOptions {
                max_ctx: 96,
                max_chunk_rows: ROWS,
                prefill_batch: 2 * ROWS,
                pack_dense_q4: native,
                pack_head_q4: q4_head,
                vram_gib: Some(0.05),
                ram_gib: 0.1,
                ..ragged_options()
            };
            let run = |off: &[&str], cpu: bool| -> Result<(Vec<i32>, Vec<u32>)> {
                let mut engine =
                    DeepseekV4Engine::load_with_settings(&ctx, dir, &pack, &opts, |k| {
                        off.contains(&k).then(|| "0".into())
                    })?;
                engine.cfg.eos_tokens.clear();
                let fast = !off.contains(&"M3TIS_DS4_FAST_DENSE");
                let x = m3tis_cuda::deepseek_v4_ops::Bf16::new(&engine.state.last_logits)?;
                for w in &engine.weights.layers {
                    assert_eq!(matches!(w.oa, weights::GroupedWoA::Fp8(_)), fast && v41);
                    for d in [&w.qa, &w.qb, &w.kv, &w.ob].into_iter().chain(&w.shared) {
                        // V4.1 stores 32x32 blocks, which stay on the plain kernel.
                        let batched = native.then(|| d.matrix().unwrap().batches_loads(x));
                        assert_eq!(batched, native.then_some(!v41));
                    }
                }
                assert_eq!(engine.kernels.ops.fast_dense, fast);
                let batch_head = fast && !off.contains(&"M3TIS_DS4_BATCH_HEAD");
                assert_eq!(engine.head_batch.is_some(), batch_head);

                let small = engine.pool.catalog.entries[0].total_disk_bytes();
                engine.pool = bounded_ragged_pool(&ctx, &pack, &opts, 8 * small)?;
                engine.all_resident = false;
                engine.pool.prewarm_vram_raw(&engine.stream, true, true)?;
                assert!(engine.pool.all_experts_resident());
                engine.wave.as_mut().unwrap().cpu_route =
                    CpuRoute::new(&ctx, &engine.cfg, |k| match k {
                        "M3TIS_CPU_MXFP4" => Some(u8::from(cpu).to_string()),
                        "M3TIS_CPU_MXFP4_MAX_ROWS" => Some("2".into()),
                        _ => None,
                    })?;
                if let Some(d) = &mut engine.dspark {
                    d.pool = bounded_ragged_pool(&ctx, &draft, &opts, 0)?;
                    d.resident = false;
                    d.pool.prewarm_vram_raw(&engine.stream, true, true)?;
                    assert!(d.pool.all_experts_resident());
                }
                engine.reset_pool_stats();

                let mut tokens = vec![];
                let mut logits = vec![];
                let mut record = |row: Vec<f32>| {
                    assert!(row.iter().all(|x| x.is_finite()) && row.iter().any(|&x| x != 0.));
                    tokens.push(argmax(&row));
                    logits.extend(row.into_iter().map(f32::to_bits));
                    *tokens.last().unwrap()
                };
                // Prefill, then serial greedy decode through the captured graphs.
                let mut serial = vec![record(engine.forward_logits(&prompt)?)];
                assert_eq!(engine.layer_major_batches, [2 * ROWS]);
                for i in 0..ROWS {
                    engine.ingest(&serial[i..])?;
                    serial.push(record(engine.last_logits_host()?));
                }
                let mut verify = |engine: &mut DeepseekV4Engine, batch: &[i32]| -> Result<usize> {
                    engine.forward_logits(&prompt)?;
                    engine.reset_pool_stats();
                    let matched = engine.verify_lookup(batch)?;
                    record(engine.last_logits_host()?);
                    Ok(matched)
                };
                for rows in [2, 8, ROWS] {
                    assert_eq!(verify(&mut engine, &serial[..rows])?, rows - 1);
                }
                // The widest batch skips the CPU route and overwrites a ring buffer in each layer.
                let ring = 2 * m3tis_cache::PF_STAGE_SLOTS as u64;
                assert!(engine.pool_stats().ram_hits > ring);
                let mut wrong = serial[..ROWS].to_vec();
                wrong[9] ^= 1;
                assert_eq!(verify(&mut engine, &wrong)?, 8);
                if v41 {
                    let (draft, rows, _) = engine.draft_trace(8)?;
                    tokens.extend(draft);
                    logits.extend(rows.into_iter().map(f32::to_bits));
                    // Each row picks six draft experts, and one draft expert fits in VRAM.
                    assert!(engine.dspark.as_ref().unwrap().pool.stats.ram_hits >= 5);
                }
                let req = GenerateRequest {
                    prompt_tokens: &prompt,
                    vision_spans: &[],
                    max_tokens: 16,
                    max_drafts: 4,
                    conf_threshold: 0.,
                    temperature: 0.8,
                    top_p: 0.95,
                    min_p: 0.,
                    seed: 7,
                    fwd_opts: Default::default(),
                };
                engine.generate_stream(&req, &mut |token| {
                    tokens.push(token);
                    true
                })?;
                logits.extend(engine.last_logits_host()?.into_iter().map(f32::to_bits));

                let stats = engine.pool_stats();
                assert_eq!((stats.disk_misses, stats.disk_bytes), (0, 0));
                assert!(stats.vram_hits > 0 && stats.ram_hits > 0);
                assert_eq!(stats.cpu_hits > 0, cpu);

                // Without the wave the same graphs must run the shared expert again.
                let first = engine.forward_logits(&prompt[..1])?;
                engine.wave = None;
                assert_eq!(engine.forward_logits(&prompt[..1])?, first);
                Ok((tokens, logits))
            };
            let switches = [
                "M3TIS_DS4_FAST_DENSE",
                "M3TIS_DS4_EARLY_ROUTER",
                "M3TIS_DS4_BATCH_HEAD",
            ];
            let gpu = run(&switches, false)?;
            for cpu in [false, true] {
                if cpu && !fp4 {
                    continue;
                }
                let (tokens, logits) = run(&switches, cpu)?;
                let floats = |v: &[u32]| v.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
                assert_eq!(tokens, gpu.0);
                compare_cosine("hybrid", &floats(&gpu.1), &floats(&logits), 0.05, 0.9999);
                let mut cases = vec![vec![]];
                cases.extend(switches.map(|s| vec![s]));
                for off in cases {
                    let (t, l) = run(&off, cpu)?;
                    assert_eq!(l.len(), logits.len());
                    let diffs = l.iter().zip(&logits).filter(|(a, b)| a != b).count();
                    eprintln!(
                        "v41={v41} fp4={fp4} fp8_dense={native} q4_head={q4_head} cpu={cpu} off={off:?}: \
                         {diffs}/{} logit bit diffs, {} tokens equal={}",
                        l.len(),
                        t.len(),
                        t == tokens
                    );
                    assert_eq!((diffs, &t), (0, &tokens));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_intellect_fast_paths_are_bit_identical() -> Result<()> {
    fast_paths_are_bit_identical(false)
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_v41_fast_paths_are_bit_identical() -> Result<()> {
    fast_paths_are_bit_identical(true)
}

/// Roll back a verify batch in place for every accepted length and compare the whole visible
/// state, bit for bit, with an engine that ran only the accepted rows from the same checkpoint.
/// That engine's compressed suffix is NaN, so a later read past the position cannot go unnoticed.
fn partial_accept_matches_accepted_rows(v41: bool) -> Result<()> {
    // More rows than one FP8, BF16 or head launch takes, and fewer than the window of 16.
    const ROWS: usize = 12;
    // SAFETY: GPU tests run alone with --test-threads=1. The default is 512 MiB per engine.
    unsafe { std::env::set_var("M3TIS_ENGRAM_CACHE_MB", "1") };
    let ctx = CudaContext::new(0)?;
    let prompt: Vec<i32> = (0..128).map(|i| 3 + (7 * i * i + 13 * i) % 2000).collect();
    for (fp4, exclusive) in [(true, true), (false, false)] {
        let tmp = dense_fixture(v41, fp4, true)?;
        let dir = &tmp.0;
        let pack = dir.join("experts.m3tis");
        let opts = LoadOptions {
            max_ctx: 176,
            max_chunk_rows: ROWS,
            prefill_batch: ROWS,
            pack_dense_q4: true,
            prefix_cache_slots: 2,
            prefix_cache_dir: Some(dir.join("cache")),
            prefix_cache_max_gib: 0.1,
            vram_gib: Some(0.1),
            ram_gib: 0.1,
            ..ragged_options()
        };
        let load = |no_replay: &str| -> Result<DeepseekV4Engine> {
            let mut e = DeepseekV4Engine::load_with_settings(&ctx, dir, &pack, &opts, |k| {
                (k == "M3TIS_DS4_NO_REPLAY").then(|| no_replay.into())
            })?;
            e.cfg.eos_tokens.clear();
            assert_eq!(e.has_drafter(), v41);
            assert_eq!(e.state.hash.is_some() && e.weights.store.is_some(), v41);
            assert_eq!(
                matches!(e.weights.layers[0].oa, weights::GroupedWoA::Fp8(_)),
                v41
            );
            assert_eq!(
                e.state.journal_rows,
                if no_replay == "0" { 0 } else { ROWS }
            );
            assert!(e.all_resident && e.graphs_enabled);
            if exclusive {
                let small = e.pool.catalog.entries[0].total_disk_bytes();
                e.pool = bounded_ragged_pool(&ctx, &pack, &opts, 8 * small)?;
                e.all_resident = false;
                e.pool.prewarm_vram_raw(&e.stream, true, true)?;
                assert!(e.pool.all_experts_resident());
            }
            Ok(e)
        };
        let (mut a, mut b, mut legacy) = (load("1")?, load("1")?, load("0")?);
        let layers = a.cfg.layers;
        let journal: usize = a
            .state
            .layers
            .iter()
            .flat_map(|l| l.pool.iter().chain(&l.index_pool))
            .flat_map(|p| p.journal.iter().flatten())
            .map(DeviceBuf::len)
            .sum();
        // Two buffers of FP32 rows per pool: 1024 + 256 wide at ratio 4, 512 at 128 and 2.
        assert_eq!(
            journal,
            2 * 4 * ROWS * if v41 { 512 } else { 1024 + 256 + 512 }
        );

        // The restarts leave old entries behind the position. Poison what the oracle can see of them.
        let poison = |e: &DeepseekV4Engine| -> Result<()> {
            for (l, &r) in e.state.layers.iter().zip(&e.cfg.ratios) {
                for (buf, width) in [(&l.compressed, 1024), (&l.keys, 256)] {
                    if let Some(buf) = buf {
                        let live = e.state.pos / r * width;
                        let words = (buf.len() - live) / 4;
                        e.stream
                            .memset_d32_async(buf.at(live), 0x7fc0_7fc0, words)?;
                    }
                }
            }
            Ok(())
        };
        let same = |a: &mut DeepseekV4Engine, b: &mut DeepseekV4Engine, anchor| -> Result<()> {
            compare_prefill_state(b, a)?;
            if v41 {
                assert_eq!(b.draft_trace(anchor)?, a.draft_trace(anchor)?);
            }
            Ok(())
        };
        let (mut partial, mut states, mut decoded, mut flips) = (0, 0, 0, 0);
        // The ring wraps from 8 on. A batch at 121 or 127 closes the first ratio-128 group.
        for pos in [2, 8, 13, 121, 127] {
            let prefix = &prompt[..pos];
            let mut serial = vec![argmax(&b.forward_logits(prefix)?)];
            for i in 0..45 {
                b.ingest(&serial[i..])?;
                serial.push(argmax(&b.last_logits_host()?));
            }
            for (rows, matched) in [3, ROWS]
                .into_iter()
                .flat_map(|n| (0..n).map(move |m| (n, m)))
            {
                let reject = |from: usize, rows: usize, matched: usize| {
                    let mut batch = serial[from..from + rows].to_vec();
                    if let Some(draft) = batch.get_mut(matched + 1) {
                        *draft ^= 1;
                    }
                    batch
                };
                let batch = reject(0, rows, matched);
                let accepted = &serial[..=matched];
                let next = serial[matched + 1];
                let correction = (matched + 1 < rows).then_some(next);

                a.forward_logits(prefix)?;
                let start = a.layer_dispatches;
                assert_eq!(a.verify_batch(&batch, None)?, (matched, correction));
                assert_eq!(a.layer_dispatches - start, layers, "replayed layers");
                partial += usize::from(correction.is_some());

                // Oracle 1: a fully accepted batch of only these rows.
                b.forward_logits(prefix)?;
                poison(&b)?;
                if matched == 0 {
                    b.ingest(accepted)?;
                } else {
                    assert_eq!(b.verify_lookup(accepted)?, matched);
                }
                same(&mut a, &mut b, next)?;
                // Oracle 2: serial decode of the same rows.
                b.forward_logits(prefix)?;
                poison(&b)?;
                for i in 0..=matched {
                    b.ingest(&accepted[i..=i])?;
                }
                same(&mut a, &mut b, next)?;
                states += 2;

                if matched == 2 {
                    // Restore the rolled-back state from RAM, and from disk in the other engine.
                    let tokens = a.state.prefix_tokens.clone();
                    a.prefix_cache
                        .save(&a.stream, &a.cfg, &a.state, Default::default())?;
                    a.forward_logits(&prompt[40..60])?;
                    poison(&a)?;
                    let hit = a.prepare(&tokens)?;
                    assert_eq!((hit.tokens, hit.disk), (tokens.len(), false));
                    same(&mut a, &mut b, next)?;
                    // A store indexes the files it finds when it opens.
                    b.prefix_cache = PrefixCache::new(
                        &opts,
                        &fs::read(dir.join("config.json"))?,
                        &b.weights,
                        &pack,
                        &fs::metadata(&pack)?,
                        &b.pool,
                        None,
                        b.dspark.as_ref(),
                        dir,
                    );
                    b.forward_logits(&prompt[40..60])?;
                    poison(&b)?;
                    let hit = b.prepare(&tokens)?;
                    assert_eq!((hit.tokens, hit.disk), (tokens.len(), true));
                    same(&mut a, &mut b, next)?;
                    states += 2;
                }

                // Chain 19 more tokens of decode and verify rounds against serial decode.
                let mut at = matched + 1;
                for (rows, matched) in [(1, 0), (5, 2), (8, 0), (1, 0), (12, 9), (3, 1), (1, 0)] {
                    if rows == 1 {
                        a.ingest(&serial[at..=at])?;
                    } else {
                        let start = a.layer_dispatches;
                        assert_eq!(a.verify_lookup(&reject(at, rows, matched))?, matched);
                        assert_eq!(a.layer_dispatches - start, layers, "replayed layers");
                        partial += usize::from(matched + 1 < rows);
                    }
                    for i in at..=at + matched {
                        b.ingest(&serial[i..=i])?;
                    }
                    at += matched + 1;
                    decoded += matched + 1;
                    same(&mut a, &mut b, serial[at])?;
                    states += 1;
                }
                assert_eq!(a.graphs.iter().flatten().count(), layers);

                // The switch brings back the replay, which runs like any other forward.
                legacy.forward_logits(prefix)?;
                let start = legacy.layer_dispatches;
                let (kept, token) = legacy.verify_batch(&batch, None)?;
                let passes = 1 + usize::from(kept + 1 < rows);
                assert_eq!(legacy.layer_dispatches - start, passes * layers);
                b.forward_logits(prefix)?;
                b.ingest(&batch[..=kept])?;
                if v41 {
                    assert_eq!((kept, token), (matched, correction));
                } else if let Some(token) = token {
                    // This path rounds wide BF16 outputs like prefill, which can flip a near-tie
                    // of serial decode. A plain forward of the same rows must flip it too.
                    assert_eq!(token, argmax(&b.last_logits_host()?));
                    flips += usize::from((kept, token) != (matched, next));
                }
                same(&mut legacy, &mut b, next)?;
            }
            // An EOS prediction ends the accepted run even if the draft guessed it.
            a.forward_logits(prefix)?;
            a.cfg.eos_tokens = vec![serial[3]];
            let expected = serial.iter().position(|t| *t == serial[3]).unwrap().max(1) - 1;
            let result = a.verify_batch(&serial[..ROWS], None)?;
            a.cfg.eos_tokens.clear();
            assert_eq!(result, (expected, Some(serial[expected + 1])));
            b.forward_logits(prefix)?;
            for i in 0..=expected {
                b.ingest(&serial[i..=i])?;
            }
            same(&mut a, &mut b, serial[3])?;
            states += 1;
        }
        // Drafting must not change a token of a greedy or a sampled generation.
        for temperature in [0., 0.8] {
            let run = |e: &mut DeepseekV4Engine, max_drafts| -> Result<_> {
                let req = GenerateRequest {
                    prompt_tokens: &prompt[..100],
                    vision_spans: &[],
                    max_tokens: 48,
                    max_drafts,
                    conf_threshold: 0.,
                    temperature,
                    top_p: 0.95,
                    min_p: 0.,
                    seed: 7,
                    fwd_opts: Default::default(),
                };
                let result = e.generate_stream(&req, &mut |_| true)?;
                let stats = &result.spec_stats;
                assert!(!v41 || max_drafts == 0 || stats.total_accepted < stats.total_drafted);
                Ok(result.generated_tokens)
            };
            let plain = run(&mut b, 0)?;
            assert_eq!(plain.len(), 48);
            assert_eq!(run(&mut a, 4)?, plain);
            if v41 {
                // Its BF16 widths round alike for any row count, so a replay matches as well.
                assert_eq!(run(&mut legacy, 4)?, plain);
            }
        }
        eprintln!(
            "v41={v41} fp4={fp4} exclusive={exclusive}: {partial} partial accepts without a replay, \
             {states} bit-equal states, {decoded} chained tokens, journal {journal} bytes, \
             {flips} near-ties flipped by the legacy path"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_intellect_partial_accept_matches_accepted_rows() -> Result<()> {
    partial_accept_matches_accepted_rows(false)
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_v41_partial_accept_matches_accepted_rows() -> Result<()> {
    partial_accept_matches_accepted_rows(true)
}
