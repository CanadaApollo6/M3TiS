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
