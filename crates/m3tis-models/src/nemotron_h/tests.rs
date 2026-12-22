use super::*;
use crate::engine::{
    GenerateRequest, InferenceEngine, LoadOptions, ModelArch, detect_model_arch,
    preflight_engine_cpu,
};
use crate::glm53::ForwardOpts;
use m3tis_cuda::CudaContext;
use m3tis_cuda::nemotron_h_ops::{CONV_DIM, INNER, PROJ_DIM};
use m3tis_format::exl3_ref::{
    Exl3Codebook, bf16_round, f16_to_f32, f32_to_bf16, reference_exl3_matvec_cb,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const REAL_CASCADE3_DIR: &str =
    "/mnt/models/m3tis/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "m3tis_nemotron_h_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&p, fs::Permissions::from_mode(0o700)).unwrap();
        }
        Self(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn uniform(&mut self, amp: f32) -> f32 {
        let v = (self.next_u32() as i32 as f32) / 2147483648.0;
        v * amp
    }

    fn f32s(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(amp)).collect()
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n];
        for ch in out.chunks_mut(4) {
            let w = self.next_u32().to_le_bytes();
            let take = ch.len();
            ch.copy_from_slice(&w[..take]);
        }
        out
    }
}

fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x7F_FFFF;
    if exp > 15 {
        (sign << 15) | 0x7C00
    } else if exp < -24 {
        sign << 15
    } else if exp < -14 {
        let shift = (-14 - exp) as u32;
        let mant = 0x80_0000 | frac;
        let shifted = mant >> (13 + shift);
        let rem = mant & ((1u32 << (13 + shift)) - 1);
        let half = 1u32 << (12 + shift);
        let round_up = rem > half || (rem == half && (shifted & 1) != 0);
        (sign << 15) | ((shifted + u32::from(round_up)) as u16)
    } else {
        let h_exp = ((exp + 15) as u16) << 10;
        let shifted = frac >> 13;
        let rem = frac & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (shifted & 1) != 0);
        let combined = ((h_exp as u32) | shifted) + u32::from(round_up);
        (sign << 15) | (combined as u16)
    }
}

fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

fn write_safetensors(path: &Path, tensors: &BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>) {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (idx, (name, (dtype, shape, data))) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let sh = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let end = offset + data.len();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{sh}],\"data_offsets\":[{offset},{end}]}}"
        ));
        offset = end;
    }
    header.push('}');
    let mut hdr_bytes = header.into_bytes();
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + offset);
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    for (_, _, data) in tensors.values() {
        file_bytes.extend_from_slice(data);
    }
    fs::write(path, file_bytes).unwrap();
}

fn to_le_bytes_u16(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn to_le_bytes_f32(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut aa, mut bb, mut ab) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        aa += xf * xf;
        bb += y * y;
        ab += xf * y;
    }
    ab / (aa * bb).sqrt()
}

fn max_abs_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[derive(Clone)]
enum RefLinear {
    Bf16 { w: Vec<f64>, n: usize, k: usize },
    Exl3Mul1 {
        trellis: Vec<u8>,
        suh: Vec<u16>,
        svh: Vec<u16>,
        n: usize,
        k: usize,
        k2: usize,
    },
}

impl RefLinear {
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Bf16 { w, n, k } => {
                assert_eq!(x.len(), *k);
                let mut y = vec![0.0f64; *n];
                for r in 0..*n {
                    let row = &w[r * *k..(r + 1) * *k];
                    let mut acc = 0.0f64;
                    for c in 0..*k {
                        acc += x[c] * row[c];
                    }
                    y[r] = acc;
                }
                y
            }
            Self::Exl3Mul1 {
                trellis,
                suh,
                svh,
                n,
                k,
                k2,
            } => {
                let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                reference_exl3_matvec_cb(&xf, trellis, *k2, suh, svh, *k, *n, Exl3Codebook::Mul1)
                    .into_iter()
                    .map(|v| v as f64)
                    .collect()
            }
        }
    }
}

enum RefMixer {
    Mamba {
        in_proj: RefLinear,
        out_proj: RefLinear,
        conv_w: Vec<f64>,
        conv_b: Vec<f64>,
        a_log: Vec<f64>,
        d: Vec<f64>,
        dt_bias: Vec<f64>,
        norm_w: Vec<f64>,
    },
    Moe {
        gate_w: Vec<f64>,
        gate_b: Vec<f64>,
        up: Vec<RefLinear>,
        down: Vec<RefLinear>,
        shared_up: RefLinear,
        shared_down: RefLinear,
    },
    Attn {
        q: RefLinear,
        k: RefLinear,
        v: RefLinear,
        o: RefLinear,
    },
}

struct RefModel {
    cfg: NemotronHConfig,
    embed: Vec<f64>, // [vocab, H]
    norms: Vec<Vec<f64>>,
    mixers: Vec<RefMixer>,
    norm_f: Vec<f64>,
    lm_head: RefLinear,
}

fn ref_rmsnorm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ss: f64 = x.iter().map(|&v| v * v).sum();
    let rinv = 1.0 / (ss / (x.len() as f64) + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wf)| bf16_round((wf * (bf16_round((v * rinv) as f32) as f64)) as f32) as f64)
        .collect()
}

fn ref_silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

impl RefModel {
    fn forward(&self, tokens: &[i32]) -> Vec<f64> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.layer_norm_epsilon as f64;
        let t_len = tokens.len();

        let mut hidden: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&tid| {
                let off = (tid as usize) * h;
                self.embed[off..off + h].to_vec()
            })
            .collect();

        for (li, mixer) in self.mixers.iter().enumerate() {
            let nw = &self.norms[li];
            match mixer {
                RefMixer::Mamba {
                    in_proj,
                    out_proj,
                    conv_w,
                    conv_b,
                    a_log,
                    d,
                    dt_bias,
                    norm_w,
                } => {
                    let mut conv_state = vec![0.0f64; 3 * CONV_DIM];
                    let mut ssm_state = vec![0.0f64; INNER * 128];
                    for t in 0..t_len {
                        let xn = ref_rmsnorm(&hidden[t], nw, eps);
                        let proj = in_proj.apply(&xn);
                        let mut xbc = vec![0.0f64; CONV_DIM];
                        for c in 0..CONV_DIM {
                            let x = proj[INNER + c];
                            let a = conv_state[c];
                            let b = conv_state[CONV_DIM + c];
                            let e = conv_state[2 * CONV_DIM + c];
                            let y = conv_b[c]
                                + a * conv_w[c * 4]
                                + b * conv_w[c * 4 + 1]
                                + e * conv_w[c * 4 + 2]
                                + x * conv_w[c * 4 + 3];
                            xbc[c] = ref_silu(y);
                            conv_state[c] = b;
                            conv_state[CONV_DIM + c] = e;
                            conv_state[2 * CONV_DIM + c] = x;
                        }
                        let mut y = vec![0.0f64; INNER];
                        for hd in 0..64 {
                            let u = proj[INNER + CONV_DIM + hd] + dt_bias[hd];
                            let dt = (if u > 20.0 { u } else { u.exp().ln_1p() })
                                .clamp(self.cfg.time_step_limit.0 as f64, self.cfg.time_step_limit.1 as f64);
                            let decay = (-dt * a_log[hd].exp()).exp();
                            let bc = &xbc[INNER + (hd / 8) * 128..];
                            for hp in hd * 64..(hd + 1) * 64 {
                                let x = xbc[hp];
                                let mut acc = d[hd] * x;
                                for n in 0..128 {
                                    let cell = &mut ssm_state[hp * 128 + n];
                                    *cell = decay * *cell + dt * bc[n] * x;
                                    acc += *cell * bc[1024 + n];
                                }
                                y[hp] = acc;
                            }
                        }
                        let mut gated = vec![0.0f64; INNER];
                        for start in (0..INNER).step_by(512) {
                            let mut u = [0.0f64; 512];
                            let mut ss = 0.0f64;
                            for j in 0..512 {
                                let v = y[start + j] * ref_silu(proj[start + j]);
                                u[j] = v;
                                ss += v * v;
                            }
                            let rms = (ss / 512.0 + eps).sqrt();
                            for j in 0..512 {
                                gated[start + j] =
                                    bf16_round((u[j] / rms * norm_w[start + j]) as f32) as f64;
                            }
                        }
                        let out = out_proj.apply(&gated);
                        for j in 0..h {
                            hidden[t][j] =
                                bf16_round((hidden[t][j] + bf16_round(out[j] as f32) as f64) as f32)
                                    as f64;
                        }
                    }
                }
                RefMixer::Attn { q, k, v, o } => {
                    let mut kc = Vec::with_capacity(t_len);
                    let mut vc = Vec::with_capacity(t_len);
                    for t in 0..t_len {
                        let xn = ref_rmsnorm(&hidden[t], nw, eps);
                        let qv: Vec<f64> =
                            q.apply(&xn).into_iter().map(|x| bf16_round(x as f32) as f64).collect();
                        let kv: Vec<f64> =
                            k.apply(&xn).into_iter().map(|x| bf16_round(x as f32) as f64).collect();
                        let vv: Vec<f64> =
                            v.apply(&xn).into_iter().map(|x| bf16_round(x as f32) as f64).collect();
                        kc.push(kv);
                        vc.push(vv);
                        let mut attn = vec![0.0f64; 4096];
                        let scale = 1.0 / 128.0f64.sqrt();
                        for qh in 0..32 {
                            let kvh = qh / 16;
                            let q_slice = &qv[qh * 128..(qh + 1) * 128];
                            let mut scores = vec![0.0f64; t + 1];
                            let mut mx = f64::NEG_INFINITY;
                            for s in 0..=t {
                                let k_slice = &kc[s][kvh * 128..(kvh + 1) * 128];
                                let dot: f64 =
                                    q_slice.iter().zip(k_slice).map(|(&a, &b)| a * b).sum();
                                scores[s] = dot * scale;
                                mx = mx.max(scores[s]);
                            }
                            let mut sum = 0.0f64;
                            for sc in &mut scores {
                                *sc = (*sc - mx).exp();
                                sum += *sc;
                            }
                            for (s, &sc) in scores.iter().enumerate() {
                                let wt = sc / sum;
                                let v_slice = &vc[s][kvh * 128..(kvh + 1) * 128];
                                for j in 0..128 {
                                    attn[qh * 128 + j] += wt * v_slice[j];
                                }
                            }
                        }
                        for x in &mut attn {
                            *x = bf16_round(*x as f32) as f64;
                        }
                        let out = o.apply(&attn);
                        for j in 0..h {
                            hidden[t][j] =
                                bf16_round((hidden[t][j] + bf16_round(out[j] as f32) as f64) as f32)
                                    as f64;
                        }
                    }
                }
                RefMixer::Moe {
                    gate_w,
                    gate_b,
                    up,
                    down,
                    shared_up,
                    shared_down,
                } => {
                    let e_cnt = self.cfg.n_routed_experts;
                    let top_k = self.cfg.num_experts_per_tok;
                    for t in 0..t_len {
                        let xn = ref_rmsnorm(&hidden[t], nw, eps);
                        let probs: Vec<f64> = (0..e_cnt)
                            .map(|e| {
                                let row = &gate_w[e * h..(e + 1) * h];
                                let logit: f64 = row.iter().zip(&xn).map(|(&a, &b)| a * b).sum();
                                1.0 / (1.0 + (-logit).exp())
                            })
                            .collect();
                        let mut order: Vec<usize> = (0..e_cnt).collect();
                        order.sort_by(|&i, &j| {
                            (probs[j] + gate_b[j])
                                .total_cmp(&(probs[i] + gate_b[i]))
                                .then(i.cmp(&j))
                        });
                        let top = &order[..top_k];
                        let psum: f64 = top.iter().map(|&e| probs[e]).sum();
                        let mut routed = vec![0.0f64; h];
                        for &e in top {
                            let wt =
                                (self.cfg.routed_scaling_factor as f64) * probs[e] / (psum + 1e-20);
                            let mut mid = up[e].apply(&xn);
                            for (i, v) in mid.iter_mut().enumerate() {
                                let a = if i < self.cfg.moe_intermediate_size {
                                    (bf16_round(*v as f32) as f64).max(0.0)
                                } else {
                                    0.0
                                };
                                *v = bf16_round((a * a) as f32) as f64;
                            }
                            let dy = down[e].apply(&mid);
                            for j in 0..h {
                                routed[j] += wt * dy[j];
                            }
                        }
                        let mut smid = shared_up.apply(&xn);
                        for (i, v) in smid.iter_mut().enumerate() {
                            let a = if i < self.cfg.moe_shared_expert_intermediate_size {
                                (bf16_round(*v as f32) as f64).max(0.0)
                            } else {
                                0.0
                            };
                            *v = bf16_round((a * a) as f32) as f64;
                        }
                        let s_out = shared_down.apply(&smid);
                        for j in 0..h {
                            let r_bf = bf16_round(routed[j] as f32) as f64;
                            let s_bf = bf16_round(s_out[j] as f32) as f64;
                            hidden[t][j] = bf16_round((hidden[t][j] + r_bf + s_bf) as f32) as f64;
                        }
                    }
                }
            }
        }

        let last_norm = ref_rmsnorm(&hidden[t_len - 1], &self.norm_f, eps);
        self.lm_head.apply(&last_norm)
    }
}

fn build_bf16_linear(
    rng: &mut Rng,
    tensors: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
    name: &str,
    n: usize,
    k: usize,
    amp: f32,
) -> RefLinear {
    let vals: Vec<u16> = rng.f32s(n * k, amp).into_iter().map(f32_to_bf16).collect();
    tensors.insert(name.to_owned(), ("BF16", vec![n, k], to_le_bytes_u16(&vals)));
    RefLinear::Bf16 {
        w: vals.into_iter().map(bf16_to_f64).collect(),
        n,
        k,
    }
}

fn build_exl3_linear(
    rng: &mut Rng,
    tensors: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
    base: &str,
    n: usize,
    k: usize,
    k2: usize,
    suh_amp: f32,
    svh_amp: f32,
) -> RefLinear {
    assert_eq!(k % 128, 0);
    assert_eq!(n % 128, 0);
    let tr = rng.bytes((k / 16) * (n / 16) * 16 * k2);
    let suh: Vec<u16> = rng
        .f32s(k, suh_amp)
        .into_iter()
        .map(f32_to_f16_bits)
        .collect();
    let svh: Vec<u16> = rng
        .f32s(n, svh_amp)
        .into_iter()
        .map(f32_to_f16_bits)
        .collect();
    tensors.insert(
        format!("{base}.mul1"),
        ("I32", vec![], vec![0u8; 4]),
    );
    tensors.insert(
        format!("{base}.trellis"),
        ("I16", vec![k / 16, n / 16, 8 * k2], tr.clone()),
    );
    tensors.insert(
        format!("{base}.suh"),
        ("F16", vec![k], to_le_bytes_u16(&suh)),
    );
    tensors.insert(
        format!("{base}.svh"),
        ("F16", vec![n], to_le_bytes_u16(&svh)),
    );
    RefLinear::Exl3Mul1 {
        trellis: tr,
        suh,
        svh,
        n,
        k,
        k2,
    }
}

fn build_synth_checkpoint(dir: &Path, use_exl3: bool) -> RefModel {
    let mut rng = Rng(if use_exl3 { 0xCAFE_BEEF_1234_5678 } else { 0x1234_5678_9ABC_DEF0 });
    let pattern = if use_exl3 { "MEME*E" } else { "MEM*E" };
    let h = 256usize;
    let vocab = 256usize;
    let n_experts = 8usize;
    let top_k = 2usize;
    let moe_inter = 192usize; // Intentionally non-128-aligned!
    let moe_padded = if use_exl3 { 256usize } else { 192usize };
    let shared_inter = if use_exl3 { 256usize } else { 192usize };
    let in_proj_n = if use_exl3 { 10368usize } else { PROJ_DIM };
    let eps = 1e-5f32;
    let dt_limit = (0.01f32, 0.8f32);

    let cfg_json = format!(
        r#"{{
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "vocab_size": {vocab},
            "hidden_size": {h},
            "intermediate_size": {moe_inter},
            "num_hidden_layers": {},
            "hybrid_override_pattern": "{pattern}",
            "tie_word_embeddings": false,
            "layer_norm_epsilon": {eps},
            "max_position_embeddings": 256,
            "bos_token_id": 1,
            "eos_token_id": 11,
            "pad_token_id": 0,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "n_groups": 8,
            "conv_kernel": 4,
            "use_conv_bias": true,
            "mamba_hidden_act": "silu",
            "time_step_limit": [{}, {}],
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "n_routed_experts": {n_experts},
            "n_shared_experts": 1,
            "num_experts_per_tok": {top_k},
            "moe_intermediate_size": {moe_inter},
            "moe_shared_expert_intermediate_size": {shared_inter},
            "routed_scaling_factor": 2.5,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "mlp_hidden_act": "relu2",
            "use_bias": false,
            "mlp_bias": false,
            "attention_bias": false
        }}"#,
        pattern.len(),
        dt_limit.0,
        dt_limit.1
    );
    let gen_json = r#"{"bos_token_id": 1, "eos_token_id": [2, 11], "pad_token_id": 0}"#;
    fs::write(dir.join("config.json"), &cfg_json).unwrap();
    fs::write(dir.join("generation_config.json"), gen_json).unwrap();
    let cfg = NemotronHConfig::parse_bytes(cfg_json.as_bytes(), gen_json.as_bytes()).unwrap();

    let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let emb_bf16: Vec<u16> = rng.f32s(vocab * h, 0.4).into_iter().map(f32_to_bf16).collect();
    tensors.insert(
        "backbone.embeddings.weight".to_owned(),
        ("BF16", vec![vocab, h], to_le_bytes_u16(&emb_bf16)),
    );
    let embed: Vec<f64> = emb_bf16.into_iter().map(bf16_to_f64).collect();

    let mut norms = Vec::new();
    let mut mixers = Vec::new();
    let moe_k2s = [10usize, 8, 7];
    let mut moe_seen = 0usize;

    for (li, &kind) in cfg.layers.iter().enumerate() {
        let lp = format!("backbone.layers.{li}");
        let nw_bf16: Vec<u16> = rng
            .f32s(h, 0.3)
            .into_iter()
            .map(|x| f32_to_bf16(1.0 + x))
            .collect();
        tensors.insert(
            format!("{lp}.norm.weight"),
            ("BF16", vec![h], to_le_bytes_u16(&nw_bf16)),
        );
        norms.push(nw_bf16.into_iter().map(bf16_to_f64).collect());

        let mp = format!("{lp}.mixer");
        let mixer = match kind {
            BlockKind::Mamba { .. } => {
                let in_proj = if use_exl3 {
                    build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.in_proj"), in_proj_n, h, 16, 0.25, 0.25)
                } else {
                    build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.in_proj.weight"), in_proj_n, h, 0.08)
                };
                let out_proj = if use_exl3 {
                    build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.out_proj"), h, INNER, 16, 0.15, 0.20)
                } else {
                    build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.out_proj.weight"), h, INNER, 0.025)
                };
                let cw: Vec<u16> = rng.f32s(CONV_DIM * 4, 0.25).into_iter().map(f32_to_bf16).collect();
                let cb: Vec<u16> = rng.f32s(CONV_DIM, 0.1).into_iter().map(f32_to_bf16).collect();
                let a_log: Vec<u16> = rng.f32s(64, 0.4).into_iter().map(|x| f32_to_bf16(-1.0 + x)).collect();
                let d_vec: Vec<u16> = rng.f32s(64, 0.3).into_iter().map(|x| f32_to_bf16(0.5 + x)).collect();
                let dt_b: Vec<u16> = rng.f32s(64, 0.5).into_iter().map(|x| f32_to_bf16(-1.5 + x)).collect();
                let mn: Vec<u16> = rng.f32s(INNER, 0.25).into_iter().map(|x| f32_to_bf16(1.0 + x)).collect();
                tensors.insert(format!("{mp}.conv1d.weight"), ("BF16", vec![CONV_DIM, 1, 4], to_le_bytes_u16(&cw)));
                tensors.insert(format!("{mp}.conv1d.bias"), ("BF16", vec![CONV_DIM], to_le_bytes_u16(&cb)));
                tensors.insert(format!("{mp}.A_log"), ("BF16", vec![64], to_le_bytes_u16(&a_log)));
                tensors.insert(format!("{mp}.D"), ("BF16", vec![64], to_le_bytes_u16(&d_vec)));
                tensors.insert(format!("{mp}.dt_bias"), ("BF16", vec![64], to_le_bytes_u16(&dt_b)));
                tensors.insert(format!("{mp}.norm.weight"), ("BF16", vec![INNER], to_le_bytes_u16(&mn)));
                RefMixer::Mamba {
                    in_proj,
                    out_proj,
                    conv_w: cw.into_iter().map(bf16_to_f64).collect(),
                    conv_b: cb.into_iter().map(bf16_to_f64).collect(),
                    a_log: a_log.into_iter().map(bf16_to_f64).collect(),
                    d: d_vec.into_iter().map(bf16_to_f64).collect(),
                    dt_bias: dt_b.into_iter().map(bf16_to_f64).collect(),
                    norm_w: mn.into_iter().map(bf16_to_f64).collect(),
                }
            }
            BlockKind::Attention { .. } => {
                let (q, k, v, o) = if use_exl3 {
                    (
                        build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.q_proj"), 4096, h, 16, 0.25, 0.25),
                        build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.k_proj"), 256, h, 16, 0.25, 0.25),
                        build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.v_proj"), 256, h, 16, 0.25, 0.25),
                        build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.o_proj"), h, 4096, 16, 0.15, 0.20),
                    )
                } else {
                    (
                        build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.q_proj.weight"), 4096, h, 0.08),
                        build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.k_proj.weight"), 256, h, 0.08),
                        build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.v_proj.weight"), 256, h, 0.08),
                        build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.o_proj.weight"), h, 4096, 0.025),
                    )
                };
                RefMixer::Attn { q, k, v, o }
            }
            BlockKind::Moe => {
                let k2 = moe_k2s[moe_seen % moe_k2s.len()];
                moe_seen += 1;
                // Store router gate weight as F16 in EXL3 mode (matching real Cascade 3 checkpoint!).
                let (gw_dtype, gw_bytes, gw_ref): (&'static str, Vec<u8>, Vec<f64>) = if use_exl3 {
                    let f16s: Vec<u16> = rng.f32s(n_experts * h, 0.15).into_iter().map(f32_to_f16_bits).collect();
                    let ref_w = f16s.iter().map(|&u| bf16_round(f16_to_f32(u)) as f64).collect();
                    ("F16", to_le_bytes_u16(&f16s), ref_w)
                } else {
                    let bf16s: Vec<u16> = rng.f32s(n_experts * h, 0.15).into_iter().map(f32_to_bf16).collect();
                    let ref_w = bf16s.iter().map(|&u| bf16_to_f64(u)).collect();
                    ("BF16", to_le_bytes_u16(&bf16s), ref_w)
                };
                tensors.insert(format!("{mp}.gate.weight"), (gw_dtype, vec![n_experts, h], gw_bytes));
                let gb = rng.f32s(n_experts, 0.25);
                tensors.insert(format!("{mp}.gate.e_score_correction_bias"), ("F32", vec![n_experts], to_le_bytes_f32(&gb)));

                let mut up = Vec::with_capacity(n_experts);
                let mut down = Vec::with_capacity(n_experts);
                for e in 0..n_experts {
                    let ub = format!("{mp}.experts.{e}.up_proj");
                    let db = format!("{mp}.experts.{e}.down_proj");
                    if use_exl3 {
                        up.push(build_exl3_linear(&mut rng, &mut tensors, &ub, moe_padded, h, k2, 0.22, 0.22));
                        down.push(build_exl3_linear(&mut rng, &mut tensors, &db, h, moe_padded, k2, 0.20, 0.20));
                    } else {
                        up.push(build_bf16_linear(&mut rng, &mut tensors, &format!("{ub}.weight"), moe_padded, h, 0.08));
                        down.push(build_bf16_linear(&mut rng, &mut tensors, &format!("{db}.weight"), h, moe_padded, 0.06));
                    }
                }
                let (shared_up, shared_down) = if use_exl3 {
                    (
                        build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.shared_experts.up_proj"), shared_inter, h, 16, 0.22, 0.22),
                        build_exl3_linear(&mut rng, &mut tensors, &format!("{mp}.shared_experts.down_proj"), h, shared_inter, 16, 0.20, 0.20),
                    )
                } else {
                    (
                        build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.shared_experts.up_proj.weight"), shared_inter, h, 0.08),
                        build_bf16_linear(&mut rng, &mut tensors, &format!("{mp}.shared_experts.down_proj.weight"), h, shared_inter, 0.06),
                    )
                };
                RefMixer::Moe {
                    gate_w: gw_ref,
                    gate_b: gb.into_iter().map(|v| v as f64).collect(),
                    up,
                    down,
                    shared_up,
                    shared_down,
                }
            }
            BlockKind::Mlp => unreachable!(),
        };
        mixers.push(mixer);
    }

    let nf_bf16: Vec<u16> = rng.f32s(h, 0.25).into_iter().map(|x| f32_to_bf16(1.0 + x)).collect();
    tensors.insert("backbone.norm_f.weight".to_owned(), ("BF16", vec![h], to_le_bytes_u16(&nf_bf16)));
    let lm_head = if use_exl3 {
        build_exl3_linear(&mut rng, &mut tensors, "lm_head", vocab, h, 16, 0.25, 0.25)
    } else {
        build_bf16_linear(&mut rng, &mut tensors, "lm_head.weight", vocab, h, 0.1)
    };
    write_safetensors(&dir.join("model.safetensors"), &tensors);

    RefModel {
        cfg,
        embed,
        norms,
        mixers,
        norm_f: nf_bf16.into_iter().map(bf16_to_f64).collect(),
        lm_head,
    }
}

#[test]
fn real_cascade3_cpu_preflight() {
    let dir = Path::new(REAL_CASCADE3_DIR);
    if !dir.exists() {
        eprintln!("skipping real_cascade3_cpu_preflight: {REAL_CASCADE3_DIR} missing");
        return;
    }
    let arch = detect_model_arch(dir).unwrap();
    assert_eq!(arch, ModelArch::NemotronH);
    assert_eq!(arch.default_chat_template(), ChatTemplateKind::NemotronH);

    let opts = LoadOptions {
        pack_dense_q4: false,
        ..LoadOptions::default()
    };
    let pf = preflight_engine_cpu(dir, Path::new(""), &opts).unwrap();
    assert_eq!(pf, ModelArch::NemotronH);

    let cfg = NemotronHConfig::from_ckpt_dir(dir).unwrap();
    assert_eq!(cfg.num_hidden_layers, 52);
    assert_eq!(cfg.num_mamba_layers, 23);
    assert_eq!(cfg.num_moe_layers, 23);
    assert_eq!(cfg.num_attn_layers, 6);
    assert_eq!(cfg.num_mlp_layers, 0);
    assert_eq!(cfg.hidden_size, 2688);
    assert_eq!(cfg.vocab_size, 131072);
    assert_eq!(cfg.moe_intermediate_size, 1856);
    assert_eq!(cfg.moe_shared_expert_intermediate_size, 3712);
    assert!(cfg.eos_token_ids.contains(&2));
    assert!(cfg.eos_token_ids.contains(&11));
    assert_eq!(cfg.time_step_limit, (0.0, f32::INFINITY));
}

fn verify_synthetic_engine(tag: &str, use_exl3: bool) {
    let tmp = TempDir::new(tag);
    let pfx_dir = TempDir::new(&format!("{tag}_pfx"));
    let ref_model = build_synth_checkpoint(&tmp.0, use_exl3);
    let ctx = CudaContext::new(0).unwrap();

    let opts = LoadOptions {
        max_ctx: 128,
        pack_dense_q4: false,
        prefix_cache_slots: 4,
        prefix_cache_dir: Some(pfx_dir.0.clone()),
        prefix_cache_max_gib: 1.0,
        ..LoadOptions::default()
    };
    let mut eng = NemotronHEngine::load(&ctx, &tmp.0, &opts).unwrap();
    assert_eq!(eng.arch(), ModelArch::NemotronH);
    assert_eq!(eng.chat_template(), ChatTemplateKind::NemotronH);
    assert_eq!(eng.think_token_ids(), Some((12, 13)));

    // 1. FP64 CPU reference parity on a short sequence.
    let short_prompt = vec![5, 19, 42, 7, 128, 255, 3, 91];
    let gpu_logits = eng.forward_logits(&short_prompt).unwrap();
    let ref_logits = ref_model.forward(&short_prompt);
    let cos = cosine(&gpu_logits, &ref_logits);
    println!("[{tag}] FP64 ref parity cos={cos:.8}");
    assert!(cos >= 0.9999, "[{tag}] cos={cos:.8} < 0.9999");

    // 2. Multi-chunk prefill (T = 70 > MAX_PREFILL_CHUNK = 64) vs token-by-token serial decode.
    let long_prompt: Vec<i32> = (0..70).map(|i| ((i * 37 + 13) % 256) as i32).collect();
    let prefill_logits = eng.forward_logits(&long_prompt).unwrap();
    eng.state.reset(&eng.stream).unwrap();
    for (pos, &tok) in long_prompt.iter().enumerate() {
        eng.forward_one_token(tok, pos).unwrap();
    }
    eng.stream.synchronize().unwrap();
    let serial_logits = eng.last_logits_host().unwrap();
    let pf_vs_ser_diff = max_abs_f32(&prefill_logits, &serial_logits);
    let pf_vs_ser_cos = cosine(
        &prefill_logits,
        &serial_logits.iter().map(|&x| x as f64).collect::<Vec<_>>(),
    );
    println!("[{tag}] prefill(T=70) vs serial max_abs={pf_vs_ser_diff:.6e} cos={pf_vs_ser_cos:.8}");
    assert!(pf_vs_ser_cos >= 0.99995, "[{tag}] pf_vs_ser cos={pf_vs_ser_cos}");

    // 3. CUDA Driver Graph vs eager parity (on EXL3 where full-model graph capture is active).
    if use_exl3 {
        let mut graph_toks = Vec::new();
        eng.set_graphs_enabled(true);
        let req = GenerateRequest {
            prompt_tokens: &long_prompt,
            vision_spans: &[],
            max_tokens: 8,
            max_drafts: 0,
            conf_threshold: 0.0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 42,
            fwd_opts: ForwardOpts::default(),
        };
        let g_res = eng
            .generate_stream(&req, &mut |t| {
                graph_toks.push(t);
                true
            })
            .unwrap();
        assert!(eng.has_decode_graph(), "expected EXL3 decode graph to be captured");
        let g_logits = eng.last_logits_host().unwrap();

        let mut eager_eng = NemotronHEngine::load(
            &ctx,
            &tmp.0,
            &LoadOptions {
                prefix_cache_slots: 0,
                prefix_cache_dir: None,
                ..opts.clone()
            },
        )
        .unwrap();
        eager_eng.set_graphs_enabled(false);
        let mut eager_toks = Vec::new();
        let e_res = eager_eng
            .generate_stream(&req, &mut |t| {
                eager_toks.push(t);
                true
            })
            .unwrap();
        assert!(!eager_eng.has_decode_graph());
        let e_logits = eager_eng.last_logits_host().unwrap();
        assert_eq!(g_res.generated_tokens, e_res.generated_tokens);
        assert_eq!(graph_toks, eager_toks);
        assert_eq!(
            g_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            e_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "[{tag}] CUDA Graph logits differ from eager"
        );
        println!("[{tag}] CUDA Graph vs eager bit-exact parity OK ({:?})", graph_toks);
    }

    // 4. RAM prefix snapshot + M3TISPFX v2 disk prefix cache roundtrip.
    let cache_prompt: Vec<i32> = (0..32).map(|i| ((i * 19 + 5) % 256) as i32).collect();
    let cold_req = GenerateRequest {
        prompt_tokens: &cache_prompt,
        vision_spans: &[],
        max_tokens: 6,
        max_drafts: 0,
        conf_threshold: 0.0,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 7,
        fwd_opts: ForwardOpts::default(),
    };
    let cold_res = eng.generate_stream(&cold_req, &mut |_| true).unwrap();
    assert_eq!(cold_res.prefix_cached_tokens, 0);

    // Reload fresh engine pointing at same M3TISPFX v2 directory -> must hit disk bit-exactly!
    drop(eng);
    let mut reloaded = NemotronHEngine::load(&ctx, &tmp.0, &opts).unwrap();
    let warm_res = reloaded.generate_stream(&cold_req, &mut |_| true).unwrap();
    assert_eq!(warm_res.prefix_cached_tokens, cache_prompt.len());
    assert!(warm_res.prefix_from_disk, "[{tag}] expected M3TISPFX v2 disk hit");
    assert_eq!(warm_res.generated_tokens, cold_res.generated_tokens);
    let saved_logits = reloaded.last_logits_host().unwrap();

    // Verify RAM hit + error recovery: over-long and out-of-vocab requests must NOT corrupt cached prefix!
    let over_long = vec![1i32; 129];
    assert!(
        reloaded
            .generate_stream(
                &GenerateRequest {
                    prompt_tokens: &over_long,
                    ..cold_req
                },
                &mut |_| true,
            )
            .is_err()
    );
    assert!(
        reloaded
            .generate_stream(
                &GenerateRequest {
                    prompt_tokens: &[1, 9999],
                    ..cold_req
                },
                &mut |_| true,
            )
            .is_err()
    );
    let after_err = reloaded.generate_stream(&cold_req, &mut |_| true).unwrap();
    assert_eq!(after_err.prefix_cached_tokens, cache_prompt.len());
    assert_eq!(after_err.generated_tokens, cold_res.generated_tokens);
    let after_logits = reloaded.last_logits_host().unwrap();
    assert_eq!(
        saved_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        after_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // 5. S2 regression: an error mid-prefill (second chunk) after partial Mamba/KV mutation must
    //    reset live state and drop the decode graph so the next request never reuses corrupted state.
    //    Use a 10-token prompt (< MIN_TOKENS=16) so only LIVE prefix state exists (no RAM/disk
    //    snapshot can mask stale live state!), then extend it by 68 tokens (> MAX_PREFILL_CHUNK=64)
    //    and inject failure on chunk 1 after chunk 0 has already mutated Mamba/KV GPU state.
    let live_only_prompt: Vec<i32> = (0..10).map(|i| ((i * 23 + 11) % 256) as i32).collect();
    let live_req = GenerateRequest {
        prompt_tokens: &live_only_prompt,
        max_tokens: 1,
        ..cold_req
    };
    let clean_live_res = reloaded.generate_stream(&live_req, &mut |_| true).unwrap();
    let clean_live_logits = reloaded.last_logits_host().unwrap();
    assert_eq!(reloaded.state.pos, live_only_prompt.len());
    let mut mid_fail_prompt: Vec<i32> = (0..78).map(|i| ((i * 29 + 7) % 256) as i32).collect();
    mid_fail_prompt[..live_only_prompt.len()].copy_from_slice(&live_only_prompt);
    reloaded.fail_on_prefill_chunk = Some(1);
    let err_res = reloaded.generate_stream(
        &GenerateRequest {
            prompt_tokens: &mid_fail_prompt,
            ..live_req
        },
        &mut |_| true,
    );
    assert!(err_res.is_err(), "[{tag}] expected injected chunk-1 prefill error");
    assert_eq!(
        reloaded.state.pos, 0,
        "[{tag}] live state.pos must be reset to 0 after mid-request error"
    );
    assert!(
        !reloaded.has_decode_graph(),
        "[{tag}] decode_graph must be cleared after mid-request error"
    );
    let recovered = reloaded.generate_stream(&live_req, &mut |_| true).unwrap();
    assert_eq!(
        recovered.prefix_cached_tokens, 0,
        "[{tag}] must not reuse live prefix after mid-prefill failure"
    );
    assert_eq!(recovered.generated_tokens, clean_live_res.generated_tokens);
    let recovered_logits = reloaded.last_logits_host().unwrap();
    assert_eq!(
        clean_live_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        recovered_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "[{tag}] logits diverged after mid-prefill failure recovery"
    );

    // 6. S1 regression: a second checkpoint with IDENTICAL tensor shapes and IDENTICAL
    //    `backbone.embeddings.weight` but different layer-0 `in_proj` and layer-1 expert `up_proj`
    //    weights must NOT hit checkpoint A's M3TISPFX v2 disk cache.
    let tmp_b = TempDir::new(&format!("{tag}_ckpt_b"));
    fs::copy(tmp.0.join("config.json"), tmp_b.0.join("config.json")).unwrap();
    fs::copy(
        tmp.0.join("generation_config.json"),
        tmp_b.0.join("generation_config.json"),
    )
    .unwrap();
    let orig_st = SafetensorsIndex::open_dir(&tmp.0).unwrap();
    let mut b_bytes = fs::read(tmp.0.join("model.safetensors")).unwrap();
    let mutate_tensors: &[&str] = if use_exl3 {
        &[
            "backbone.layers.0.mixer.in_proj.trellis",
            "backbone.layers.1.mixer.experts.0.up_proj.trellis",
        ]
    } else {
        &[
            "backbone.layers.0.mixer.in_proj.weight",
            "backbone.layers.1.mixer.experts.0.up_proj.weight",
        ]
    };
    for &tname in mutate_tensors {
        let loc = orig_st.get(tname).unwrap();
        let start = loc.file_offset as usize;
        let end = start + loc.nbytes;
        if use_exl3 {
            for byte in &mut b_bytes[start..end] {
                *byte ^= 0x5A;
            }
        } else {
            // Flip BF16 sign bit so checkpoint B stays strictly finite while diverging from A.
            for ch in b_bytes[start..end].chunks_exact_mut(2) {
                ch[1] ^= 0x80;
            }
        }
    }
    fs::write(tmp_b.0.join("model.safetensors"), &b_bytes).unwrap();
    // Compute B's clean cold reference logits without any prefix cache.
    let mut eng_b_cold = NemotronHEngine::load(
        &ctx,
        &tmp_b.0,
        &LoadOptions {
            prefix_cache_slots: 0,
            prefix_cache_dir: None,
            ..opts.clone()
        },
    )
    .unwrap();
    let b_cold_res = eng_b_cold.generate_stream(&cold_req, &mut |_| true).unwrap();
    let b_cold_logits = eng_b_cold.last_logits_host().unwrap();
    drop(eng_b_cold);

    // Now load B pointing at A's populated `pfx_dir`: must miss A's disk cache and match B cold!
    let mut eng_b_shared = NemotronHEngine::load(&ctx, &tmp_b.0, &opts).unwrap();
    let b_shared_res = eng_b_shared.generate_stream(&cold_req, &mut |_| true).unwrap();
    assert!(
        !b_shared_res.prefix_from_disk,
        "[{tag}] checkpoint B erroneously hit checkpoint A's disk prefix cache!"
    );
    assert_eq!(b_shared_res.prefix_cached_tokens, 0);
    assert_eq!(b_shared_res.generated_tokens, b_cold_res.generated_tokens);
    let b_shared_logits = eng_b_shared.last_logits_host().unwrap();
    assert_eq!(
        b_cold_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b_shared_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "[{tag}] checkpoint B logits did not match B's own cold run"
    );
    println!("[{tag}] M3TISPFX v2 disk roundtrip + S1 isolation + S2 error recovery OK");
}

#[test]
fn synth_bf16_end_to_end_gpu() {
    verify_synthetic_engine("bf16", false);
}

#[test]
fn synth_exl3_mul1_end_to_end_gpu() {
    verify_synthetic_engine("exl3_mul1", true);
}
