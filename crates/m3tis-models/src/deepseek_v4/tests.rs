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
        v4.chat_template(Path::new("/nonexistent/v4-plain")).unwrap(),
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
fn validate_release_geometry(cfg: &DeepseekV4Config, dir: &Path) -> Result<()> {
    use m3tis_format::{ComponentSpan, ExpertEntry, PackVersion};
    let elems = cfg.h * cfg.inter;
    let (version, k2, len) = match cfg.kind {
        ExpertKind::Mxfp4 => (PackVersion::V4Mxfp4, 8, elems / 32 * 17),
        ExpertKind::Mxfp8 => (PackVersion::V5Mxfp8, 16, elems / 32 * 33),
        ExpertKind::Exl3 => (PackVersion::V2MixedZipf, 6, elems / 16 * 6),
    };
    let aligned_len = len.next_multiple_of(4096);
    let parts = cfg.layers * cfg.experts;
    let mut cat = PackCatalog {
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
    };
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
        if mode == "exl" {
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
    assert!(err <= tolerance && cosine > 0.9999);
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
    compare("eager", &engine.forward_logits(&tokens)?, &logits, 0.);
    engine.graphs_enabled = true;
    compare("graphs", &engine.forward_logits(&tokens)?, &logits, 0.);
    assert!(engine.graphs.iter().all(Option::is_some));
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
