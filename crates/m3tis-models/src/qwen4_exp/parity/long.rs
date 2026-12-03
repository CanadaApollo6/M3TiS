use super::{Prompt, first_bit_difference, greedy, load_model, metrics, read, route_overlap};
use crate::qwen4_exp::*;
use std::path::PathBuf;

const SAMPLES: [usize; 3] = [2051, 4096, 6143];

// Run ordinary 64-row chunks one layer at a time so a 1.8 GiB pool can retain the layer's experts.
// States, activation precision, chunk boundaries and per-layer CUDA calls match forward_with_routes.
fn prefill_layers(
    model: &mut Qwen4ExpModel,
    state: &mut Qwen4ExpState,
    tokens: &[i32],
    mut observe: impl FnMut(&Device, &Qwen4ExpState, usize, usize, &[i32]) -> Result<()>,
) -> Result<Vec<DeviceBuf>> {
    assert_eq!(state.position, 0);
    let streams = tokens
        .chunks(CHUNK)
        .map(|part| model.expand(&model.embedding(part)?, part.len()))
        .collect::<Result<Vec<_>>>()?;
    for layer in 0..model.layers.len() {
        for (chunk, (part, x)) in tokens.chunks(CHUNK).zip(&streams).enumerate() {
            state.position = chunk * CHUNK;
            if layer == 1 {
                model.apply_ple(x, part, state)?;
            }
            let ids = model.block(x, state, layer, part.len())?;
            observe(&model.dev, state, layer, state.position, &ids)?;
        }
        if layer % 8 == 7 {
            eprintln!("prefilled layer {layer} through {} tokens", tokens.len());
        }
    }
    state.position = tokens.len();
    Ok(streams)
}

// Branch from a completed prefix without recomputing its 48 layers.
fn fork_state(model: &Qwen4ExpModel, state: &Qwen4ExpState) -> Result<Qwen4ExpState> {
    let mut copy = model.new_state(state.max_ctx)?;
    let n = state.position;
    copy.position = n;
    copy.history = state.history;
    let transfer = |src: &DeviceBuf, dst: &DeviceBuf, bytes| {
        model.dev.s.dtod_async(dst.ptr(), src.ptr(), bytes)
    };
    transfer(&state.ple_conv, &copy.ple_conv, state.ple_conv.len())?;
    for (src, dst) in state.mixers.iter().zip(&copy.mixers) {
        match (src, dst) {
            (
                MixerState::Gdn { conv, recurrent },
                MixerState::Gdn {
                    conv: c,
                    recurrent: r,
                },
            ) => {
                transfer(conv, c, conv.len())?;
                transfer(recurrent, r, recurrent.len())?;
            }
            (
                MixerState::Attn {
                    kv,
                    index: Some(idx),
                },
                MixerState::Attn {
                    kv: other,
                    index: Some(j),
                },
            ) => {
                transfer(&kv.hot_k, &other.hot_k, n * 512 * 2)?;
                transfer(&kv.hot_v, &other.hot_v, n * 512 * 2)?;
                transfer(&idx.raw, &j.raw, n * 128 * 2)?;
                transfer(&idx.pooled, &j.pooled, (n / 4) * 128 * 2)?;
            }
            _ => panic!("expected a long-context state"),
        }
    }
    Ok(copy)
}

fn reference_ids(path: &Path, shape: &[usize]) -> Result<Vec<i32>> {
    let array = read(path, "<i4", 4)?;
    assert_eq!(array.shape, shape);
    Ok(array
        .bytes
        .chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
        .collect())
}

struct AgentOracle {
    routes: Vec<i16>,
    block_dir: PathBuf,
    overlap: usize,
    sampled: [[usize; 3]; 12],
}

impl AgentOracle {
    fn observe(
        &mut self,
        device: &Device,
        state: &Qwen4ExpState,
        layer: usize,
        start: usize,
        ids: &[i32],
    ) -> Result<()> {
        let length = self.routes.len() / 480;
        let offset = (layer * length + start) * 10;
        self.overlap += route_overlap(ids, &self.routes[offset..offset + ids.len()]);
        if let MixerState::Attn {
            index: Some(index), ..
        } = &state.mixers[layer]
        {
            for (sample, pos) in SAMPLES.into_iter().enumerate() {
                if !(start..start + ids.len() / 10).contains(&pos) {
                    continue;
                }
                let reference = reference_ids(
                    &self
                        .block_dir
                        .join(format!("blocks_m{:03}_p{pos}.npy", layer + 3)),
                    &[512],
                )?;
                let selected = device.read::<i32>(&index.selected)?;
                let row = &selected[(pos - start) * 512..][..512];
                assert!(row.windows(2).all(|pair| pair[0] < pair[1]));
                self.sampled[layer / 4][sample] = reference
                    .iter()
                    .filter(|id| row.binary_search(id).is_ok())
                    .count();
            }
        }
        Ok(())
    }
}

fn prompt_index() -> Result<usize> {
    let i: usize = std::env::var("M3TIS_QWEN4_PROMPT")?.parse()?;
    assert!(i < 5);
    Ok(i)
}

#[test]
#[ignore = "one 6144-token agent prompt, RTX 3090, checkpoint, pack and supplemental QSA oracle"]
fn unit4_agent_prefill() -> Result<()> {
    let i = prompt_index()?;
    let prompt = Prompt::fixture("agent", i);
    let tokens = prompt.tokens();
    let n = tokens.len();
    assert_eq!(n, 6144);
    let dir = prompt
        .0
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(format!("unit4/run{i}/p0"));
    let frozen = prompt.argmax(n);
    assert_eq!(reference_ids(&dir.join("tokens.npy"), &[n])?, tokens);
    assert_eq!(
        reference_ids(&dir.join("argmax.npy"), &[n])?,
        frozen,
        "the rerun must reproduce the frozen winners to qualify its gaps"
    );
    let top = read(&dir.join("top2_scores.npy"), "<f4", 4)?;
    assert_eq!(top.shape, [n, 2]);
    let gaps: Vec<_> = top
        .bytes
        .chunks_exact(8)
        .map(|v| {
            f32::from_le_bytes(v[..4].try_into().unwrap())
                - f32::from_le_bytes(v[4..].try_into().unwrap())
        })
        .collect();
    let mut oracle = AgentOracle {
        routes: prompt.routes(n),
        block_dir: dir,
        overlap: 0,
        sampled: [[0; 3]; 12],
    };
    let (mut model, _) = load_model(48)?;
    let mut state = model.new_state(n)?;
    let prefix = n - CHUNK;
    let mut streams = prefill_layers(
        &mut model,
        &mut state,
        &tokens[..prefix],
        |d, s, l, p, ids| oracle.observe(d, s, l, p, ids),
    )?;
    let mut decode = fork_state(&model, &state)?;
    let mut last_routes = Vec::new();
    let last = model.forward_with_routes(&mut state, &tokens[prefix..], |l, ids| {
        last_routes.push((l, ids.to_vec()))
    })?;
    for (l, ids) in last_routes {
        oracle.observe(&model.dev, &state, l, prefix, &ids)?;
    }
    streams.push(last);
    let d = &model.dev;
    let part_val = d.ctx.alloc_device(CHUNK * 32 * 4)?;
    let part_idx = d.ctx.alloc_device(CHUNK * 32 * 4)?;
    let argmax = d.ctx.alloc_device(CHUNK * 4)?;
    let mut winners = Vec::with_capacity(n);
    let mut tail = Vec::new();
    for (chunk, x) in streams.iter().enumerate() {
        let mixed = d.mix(x, &model.final_site, CHUNK)?.0;
        let logits = d.ctx.alloc_device(CHUNK * VOCAB * 4)?;
        for row in 0..CHUNK {
            // Use the production single-row head at every position.
            d.dense.linear_exl3_typed(
                &d.s,
                &d.ds,
                mixed.at(row * D * 4),
                D,
                InputDType::F32,
                &model.head,
                logits.at(row * VOCAB * 4),
                VOCAB,
                1,
                InputDType::F32,
            )?;
        }
        d.q.argmax_f32(
            &d.s,
            logits.ptr(),
            part_val.ptr(),
            part_idx.ptr(),
            argmax.ptr(),
            CHUNK,
            VOCAB,
        )?;
        winners.extend(d.read::<i32>(&argmax)?);
        if chunk + 1 == streams.len() {
            tail = d.read::<f32>(&logits)?.split_off((CHUNK - 32) * VOCAB);
        }
    }
    let (abs, rel, cos) = metrics(&tail, &prompt.logits_tail(n));
    let clear = gaps.iter().filter(|&&g| g > 4.).count();
    let correct = winners.iter().zip(&frozen).filter(|(a, b)| a == b).count();
    let clear_matches = (0..n)
        .filter(|&p| gaps[p] > 4. && winners[p] == frozen[p])
        .count();
    println!(
        "agent/p{i} greedy={correct}/{n} routes={}/{} clear={clear_matches}/{clear} tail_max={abs:.6} tail_rel={rel:.8} tail_cos={cos:.8}",
        oracle.overlap,
        n * 480
    );
    for (l, counts) in oracle.sampled.iter().enumerate() {
        println!("agent/p{i} layer={} blocks={counts:?}/512", 4 * l + 3);
    }
    assert!(oracle.sampled.iter().flatten().all(|&v| v > 0));
    for p in n - 8..n {
        println!("prefill p{i} pos={p} winner={}", winners[p]);
    }
    model.forward(&mut decode, &tokens[prefix..n - 8])?;
    let mut bad_decode = Vec::new();
    for p in n - 8..n {
        let x = model.forward(&mut decode, &tokens[p..=p])?;
        let scores = model.last_logits(&x, 1)?;
        let id = greedy(&scores);
        println!(
            "decode p{i} pos={p} got={id} prefill={} ref={} gap={:.5}",
            winners[p], frozen[p], gaps[p]
        );
        if gaps[p] > 1. && (id != winners[p] || id != frozen[p]) {
            bad_decode.push(p);
        }
    }
    assert!(
        bad_decode.is_empty(),
        "decode misses with gap >1: {bad_decode:?}"
    );
    assert!(clear_matches * 1000 >= clear * 995, "reference gap >4");
    Ok(())
}

#[test]
#[ignore = "RTX 3090, Flash-Next checkpoint and agent/p0"]
fn unit4_state_carry_exact() -> Result<()> {
    let tokens = Prompt::fixture("agent", 0).tokens();
    let (mut model, _) = load_model(48)?;
    let mut whole = model.new_state(2072)?;
    prefill_layers(&mut model, &mut whole, &tokens[..2016], |_, _, _, _, _| {
        Ok(())
    })?;
    let mut split = fork_state(&model, &whole)?;
    let full = super::chunk_logits(&mut model, &mut whole, &tokens[2016..2064])?;
    let mut parts = super::chunk_logits(&mut model, &mut split, &tokens[2016..2051])?;
    parts.extend(super::chunk_logits(
        &mut model,
        &mut split,
        &tokens[2051..2064],
    )?);
    assert_eq!(
        first_bit_difference(&full, &parts),
        None,
        "split at the dense boundary"
    );
    let tail = super::chunk_logits(&mut model, &mut whole, &tokens[2064..2072])?;
    let mut singles = Vec::new();
    for token in &tokens[2064..2072] {
        singles.extend(super::chunk_logits(
            &mut model,
            &mut split,
            std::slice::from_ref(token),
        )?);
    }
    assert_eq!(
        first_bit_difference(&tail, &singles),
        None,
        "sparse one-token steps"
    );
    println!("bit-exact logits for 48 rows split at 2051 and 8 sparse decode steps");
    Ok(())
}
