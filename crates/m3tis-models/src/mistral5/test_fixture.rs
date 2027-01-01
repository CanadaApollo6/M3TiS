//! Shared by the Mistral 5 engine and REAP++ CLI tests.
use std::{io::Write, path::Path};

pub(crate) struct Lcg(pub(crate) u64);
impl Lcg {
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (self.0 >> 40) as u32;
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16_bytes(&mut self, elems: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(elems * 2);
        for _ in 0..elems {
            let v = self.next_f32() * scale;
            let b = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&b.to_le_bytes());
        }
        out
    }
    fn f32_bytes(&mut self, elems: usize, scale: f32, bias: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(elems * 4);
        for _ in 0..elems {
            let v = self.next_f32() * scale + bias;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }
}

pub(crate) fn write_mistral5_fixture(
    dir: &Path,
    flash_mode: bool,
    num_exp: usize,
    topk: usize,
    exp_lat: usize,
) -> (std::path::PathBuf, std::path::PathBuf) {
    write_mistral5_fixture_with_widths(dir, flash_mode, num_exp, topk, exp_lat, |_| 256)
}

pub(crate) fn write_mistral5_fixture_with_widths(
    dir: &Path,
    flash_mode: bool,
    num_exp: usize,
    topk: usize,
    exp_lat: usize,
    width: impl Fn(usize) -> usize,
) -> (std::path::PathBuf, std::path::PathBuf) {
    write_fixture(dir, flash_mode, num_exp, topk, exp_lat, width, false)
}

pub(crate) fn write_mistral5_reap_fixture(
    dir: &Path,
    flash: bool,
) -> (std::path::PathBuf, std::path::PathBuf) {
    write_fixture(dir, flash, 32, 2, if flash { 1024 } else { 768 }, |_| 256, true)
}

fn write_fixture(
    dir: &Path,
    flash_mode: bool,
    num_exp: usize,
    topk: usize,
    exp_lat: usize,
    width: impl Fn(usize) -> usize,
    extra_moe: bool,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let dim = 256usize;
    let hidden = 512usize;
    let vocab = 256usize;
    let n_heads = 2usize;
    let gdp_h = 2usize;
    let hh = 3usize;
    let dsa_h = 4usize;
    let dsa_hd = 128usize;
    let dsa_topk = 4usize;
    let exp_h = 256usize;

    let lower_bound = if flash_mode { "-20.0" } else { "null" };
    let bias_space = if flash_mode { "logit" } else { "score" };
    let mtp_shortcut = if flash_mode { "false" } else { "true" };

    let pattern = if extra_moe { "M-*EME*E" } else { "M-*EM" };
    let n_layers = pattern.len();
    let params = format!(
        r#"{{
  "dim": {dim},
  "n_layers": {n_layers},
  "head_dim": 256,
  "hidden_dim": {hidden},
  "n_heads": {n_heads},
  "n_kv_heads": 1,
  "norm_eps": 1e-5,
  "vocab_size": {vocab},
  "max_position_embeddings": 1024,
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "hybrid_layer_pattern": "{pattern}",
  "residual": {{
    "wide_residual": {{
      "num_residuals": 3,
      "retention": {{ "max_forget": 0.1 }}
    }}
  }},
  "gdp": {{
    "n_qk_heads": {gdp_h},
    "n_v_heads": {gdp_h},
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "num_householder": {hh},
    "decay": {{ "activation": "softplus", "lower_bound": {lower_bound} }}
  }},
  "dsa": {{
    "topk": {dsa_topk},
    "n_heads": {dsa_h},
    "head_dim": {dsa_hd},
    "norm_eps": 1e-6,
    "fp8_indexer": true,
    "fp8_kv_cache": true
  }},
  "moe": {{
    "num_experts": {num_exp},
    "num_experts_per_tok": {topk},
    "routed_scale": 2.0,
    "expert_hidden_dim": {exp_h},
    "expert_latent_dim": {exp_lat},
    "num_shared_experts": 1,
    "shortcut_moe_pos1": true,
    "router_bias_space": "{bias_space}"
  }},
  "mtp": {{
    "n_layers": 1,
    "depth": 3,
    "is_moe": true,
    "shortcut_moe": {mtp_shortcut},
    "dsa": {{
      "topk": {dsa_topk},
      "n_heads": {dsa_h},
      "head_dim": {dsa_hd},
      "norm_eps": 1e-6,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }}
  }},
  "vision_encoder": {{
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "hidden_size": 256,
    "intermediate_size": 256,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "max_image_size": 56,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": true,
    "projector_gelu_tanh_approximate": true
  }}
}}"#
    );
    std::fs::write(dir.join("params.json"), params).unwrap();

    let mut rng = Lcg(if flash_mode { 0xF1A5_422B } else { 0x95B0_A7B0 });
    type TensorRec = (String, &'static str, Vec<usize>, Vec<u8>);
    let mut tensors: Vec<TensorRec> = Vec::new();
    fn push_bf16(
        tensors: &mut Vec<TensorRec>,
        name: String,
        shape: Vec<usize>,
        scale: f32,
        rng: &mut Lcg,
    ) {
        let n: usize = shape.iter().product();
        tensors.push((name, "BF16", shape, rng.bf16_bytes(n, scale)));
    }
    fn push_f32(
        tensors: &mut Vec<TensorRec>,
        name: String,
        shape: Vec<usize>,
        scale: f32,
        bias: f32,
        rng: &mut Lcg,
    ) {
        let n: usize = shape.iter().product();
        tensors.push((name, "F32", shape, rng.f32_bytes(n, scale, bias)));
    }
    fn add_conn(tensors: &mut Vec<TensorRec>, prefix: &str, rng: &mut Lcg) {
        push_f32(
            tensors,
            format!("{prefix}.reader.read_logit"),
            vec![3],
            0.2,
            0.0,
            rng,
        );
        push_f32(
            tensors,
            format!("{prefix}.writer.write_logit"),
            vec![3],
            0.2,
            -1.0,
            rng,
        );
        push_f32(
            tensors,
            format!("{prefix}.writer.discount.retention_logit"),
            vec![3],
            0.2,
            3.0,
            rng,
        );
    }

    push_bf16(
        &mut tensors,
        "tok_embeddings.weight".into(),
        vec![vocab, dim],
        0.08,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "output.weight".into(),
        vec![vocab, dim],
        0.08,
        &mut rng,
    );
    push_bf16(&mut tensors, "norm.weight".into(), vec![dim], 0.1, &mut rng);
    push_f32(
        &mut tensors,
        "wide_residual_readout.read_logit".into(),
        vec![3],
        0.2,
        0.0,
        &mut rng,
    );

    // Block 0 (slot 0 GDP + slot 1 Dense FFN) and Block 2 (slot 4 GDP only)
    for &mslot in &[0usize, 4usize] {
        let mp = format!("layers.{mslot}");
        push_bf16(
            &mut tensors,
            format!("{mp}.attention_norm.weight"),
            vec![dim],
            0.1,
            &mut rng,
        );
        add_conn(
            &mut tensors,
            &format!("{mp}.attention_connection"),
            &mut rng,
        );
        let q_dim = gdp_h * 128;
        let k_dim = gdp_h * hh * 128;
        let v_dim = gdp_h * hh * 64;
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.wq.weight"),
            vec![q_dim, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.wk.weight"),
            vec![k_dim, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.wv.weight"),
            vec![v_dim, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.wo_gate.weight"),
            vec![gdp_h * 64, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.wo.weight"),
            vec![dim, gdp_h * 64],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.q_conv1d.weight"),
            vec![q_dim, 4],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.k_conv1d.weight"),
            vec![k_dim, 4],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.v_conv1d.weight"),
            vec![v_dim, 4],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.w_decay.weight"),
            vec![gdp_h, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.w_beta.weight"),
            vec![gdp_h * hh, dim],
            0.05,
            &mut rng,
        );
        push_f32(
            &mut tensors,
            format!("{mp}.attention.decay.A_log"),
            vec![gdp_h],
            0.2,
            0.0,
            &mut rng,
        );
        push_f32(
            &mut tensors,
            format!("{mp}.attention.decay.dt_bias"),
            vec![gdp_h],
            0.2,
            -1.0,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{mp}.attention.o_norm.weight"),
            vec![gdp_h * 64],
            0.1,
            &mut rng,
        );
    }
    // Slot 1 dense FFN
    push_bf16(
        &mut tensors,
        "layers.1.ffn_norm.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );
    add_conn(&mut tensors, "layers.1.ffn_connection", &mut rng);
    push_bf16(
        &mut tensors,
        "layers.1.ffn.ffn.w1.weight".into(),
        vec![hidden, dim],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "layers.1.ffn.ffn.w2.weight".into(),
        vec![dim, hidden],
        0.05,
        &mut rng,
    );

    // Block 1 (slot 2 DSA + slot 3 Shortcut MoE stored under layers.2.*)
    push_bf16(
        &mut tensors,
        "layers.2.attention_norm.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );
    add_conn(&mut tensors, "layers.2.attention_connection", &mut rng);
    for pref in ["layers.2", "mtp_layers.0"] {
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.wq.weight"),
            vec![n_heads * 256, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.wk.weight"),
            vec![256, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.wv.weight"),
            vec![256, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.wo.weight"),
            vec![dim, n_heads * 256],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.q_input_norm.weight"),
            vec![dim],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.q_input_norm.bias"),
            vec![dim],
            0.02,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.wq_b.weight"),
            vec![dsa_h * dsa_hd, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.wk.weight"),
            vec![dsa_hd, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.weights_proj.weight"),
            vec![dsa_h, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.k_norm.weight"),
            vec![dsa_hd],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.attention.indexer.k_norm.bias"),
            vec![dsa_hd],
            0.02,
            &mut rng,
        );

        push_bf16(
            &mut tensors,
            format!("{pref}.ffn_norm.weight"),
            vec![dim],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.gate.weight"),
            vec![num_exp, dim],
            0.08,
            &mut rng,
        );
        push_f32(
            &mut tensors,
            format!("{pref}.router_biases"),
            vec![num_exp],
            0.1,
            0.0,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.routed_expert_down_proj.weight"),
            vec![exp_lat, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.routed_expert_norm.weight"),
            vec![exp_lat],
            0.1,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.routed_expert_up_proj.weight"),
            vec![dim, exp_lat],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.shared_experts.w1.weight"),
            vec![exp_h, dim],
            0.05,
            &mut rng,
        );
        push_bf16(
            &mut tensors,
            format!("{pref}.shared_experts.w2.weight"),
            vec![dim, exp_h],
            0.05,
            &mut rng,
        );
    }
    add_conn(&mut tensors, "layers.2.ffn_connection", &mut rng);
    push_f32(
        &mut tensors,
        "layers.2.shortcut_moe_reader.read_logit".into(),
        vec![3],
        0.2,
        0.0,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "layers.2.shortcut_moe_pre_norm.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );

    // A shortcut router reads the residual *before* its mixer. Later routers expose
    // the DSA and second GDP outputs to trace comparisons.
    if extra_moe {
        for i in 0..tensors.len() {
            if let Some(rest) = tensors[i].0.strip_prefix("layers.2.") {
                let mut copy = tensors[i].clone();
                copy.0 = format!("layers.6.{rest}");
                if !rest.starts_with("attention") {
                    let mut ffn = copy.clone();
                    ffn.0 = format!("layers.4.{rest}");
                    tensors.push(ffn);
                }
                tensors.push(copy);
            }
        }
    }

    // MTP outer weights
    push_bf16(
        &mut tensors,
        "mtp_norm_e.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "mtp_norm_h.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "mtp_linear.weight".into(),
        vec![dim, 2 * dim],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "mtp_norm.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "mtp_layers.0.attention_norm.weight".into(),
        vec![dim],
        0.1,
        &mut rng,
    );
    if !flash_mode {
        push_bf16(
            &mut tensors,
            "mtp_layers.0.shortcut_moe_pre_norm.weight".into(),
            vec![dim],
            0.1,
            &mut rng,
        );
    }

    // 1-layer synthetic Pixtral vision encoder + patch merger + GELU(tanh) adapter
    let vd = 256usize;
    let vi = 256usize;
    push_bf16(
        &mut tensors,
        "vision_encoder.patch_conv.weight".into(),
        vec![vd, 3, 14, 14],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.ln_pre.weight".into(),
        vec![vd],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.attention_norm.weight".into(),
        vec![vd],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.attention.wq.weight".into(),
        vec![vd, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.attention.wk.weight".into(),
        vec![vd, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.attention.wv.weight".into(),
        vec![vd, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.attention.wo.weight".into(),
        vec![vd, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.ffn_norm.weight".into(),
        vec![vd],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.feed_forward.w1.weight".into(),
        vec![vi, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.feed_forward.w2.weight".into(),
        vec![vd, vi],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_encoder.transformer.layers.0.feed_forward.w3.weight".into(),
        vec![vi, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "pre_mm_projector_norm.weight".into(),
        vec![vd],
        0.1,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "patch_merger.merging_layer.weight".into(),
        vec![vd, vd * 4],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_language_adapter.w_in.weight".into(),
        vec![dim, vd],
        0.05,
        &mut rng,
    );
    push_bf16(
        &mut tensors,
        "vision_language_adapter.w_out.weight".into(),
        vec![dim, dim],
        0.05,
        &mut rng,
    );

    // Write single consolidated.safetensors
    let mut header_entries = Vec::with_capacity(tensors.len());
    let mut data_offset = 0usize;
    for (name, dtype, shape, bytes) in &tensors {
        let end = data_offset + bytes.len();
        let shape_s: Vec<String> = shape.iter().map(usize::to_string).collect();
        header_entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{data_offset},{end}]}}",
            shape_s.join(",")
        ));
        data_offset = end;
    }
    let header_json = format!("{{{}}}", header_entries.join(","));
    let st_path = dir.join("consolidated.safetensors");
    let mut sf = std::fs::File::create(&st_path).unwrap();
    sf.write_all(&(header_json.len() as u64).to_le_bytes())
        .unwrap();
    sf.write_all(header_json.as_bytes()).unwrap();
    for (_, _, _, bytes) in &tensors {
        sf.write_all(bytes).unwrap();
    }
    sf.flush().unwrap();

    // One pack layer per trunk MoE, plus the MTP layer.
    let pack_path = dir.join("experts.m3tis");
    let layers = pattern.matches('E').count() + 1;
    let align4k = |n: u64| (n + 4095) & !4095;
    let mut max_strides = [0u64; 3];
    let zeros = [0u8; 4096];

    let mut pf = std::fs::File::create(&pack_path).unwrap();
    pf.write_all(&zeros).unwrap();
    let mut written = 4096u64;
    let mut toc = Vec::with_capacity(layers * num_exp * 64);

    for key in 0..(layers * num_exp) {
        let mut rec = [0u8; 64];
        let inter = width(key);
        assert!(inter > 0 && inter <= exp_h && inter % 32 == 0);
        let w2 = exp_lat * inter / 2;
        let w_bytes = [w2 / 2, w2 / 2, w2];
        let s_bytes = w_bytes.map(|w| w / 16);
        let lens = w_bytes.map(|w| (w + w / 16) as u64);
        let strides = lens.map(align4k);
        for p in 0..3 {
            max_strides[p] = max_strides[p].max(strides[p]);
            let mut wb = vec![0u8; w_bytes[p]];
            for b in &mut wb {
                rng.0 = rng.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (rng.0 >> 56) as u8;
            }
            // E8M0 scale = 123 (2^-4 = 0.0625) keeps activations well-scaled
            let sb = vec![123u8; s_bytes[p]];
            pf.write_all(&wb).unwrap();
            pf.write_all(&sb).unwrap();
            let pad = (strides[p] - lens[p]) as usize;
            pf.write_all(&zeros[..pad]).unwrap();
            rec[8 * p..8 * p + 8].copy_from_slice(&written.to_le_bytes());
            rec[24 + 4 * p..28 + 4 * p].copy_from_slice(&(lens[p] as u32).to_le_bytes());
            rec[36 + 4 * p..40 + 4 * p].copy_from_slice(&(strides[p] as u32).to_le_bytes());
            rec[52 + p] = 8; // k2=8 (4 bpw MXFP4)
            written += strides[p];
        }
        rec[48..52].copy_from_slice(&(key as u32).to_le_bytes());
        toc.extend_from_slice(&rec);
    }
    let toc_offset = written;
    pf.write_all(&toc).unwrap();
    let mut header = [0u8; 56];
    header[..8].copy_from_slice(b"M3TISPK4");
    header[8..12].copy_from_slice(&(layers as u32).to_le_bytes());
    header[12..16].copy_from_slice(&(num_exp as u32).to_le_bytes());
    for (i, v) in [toc_offset, toc.len() as u64]
        .iter()
        .chain(&max_strides)
        .enumerate()
    {
        header[16 + 8 * i..24 + 8 * i].copy_from_slice(&v.to_le_bytes());
    }
    use std::io::{Seek, SeekFrom};
    pf.seek(SeekFrom::Start(0)).unwrap();
    pf.write_all(&header).unwrap();
    pf.flush().unwrap();

    (dir.to_path_buf(), pack_path)
}
