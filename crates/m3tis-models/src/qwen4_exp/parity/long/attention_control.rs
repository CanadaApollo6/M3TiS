use super::*;
use std::io::{BufWriter, Write};
use std::process::Command;

// Swap only the twelve attention mixers. The installed reference receives the live HC-normalized
// inputs at each layer. The engine still computes both HC sites, MoE, GDN, PLE and the head.
#[test]
#[ignore = "full attention substitution with the local exllamav3 interpreter and an agent transcript"]
fn unit4_reference_attention_substitution() -> Result<()> {
    let (mut model, _) = load_model(48)?;
    let fixture = prompt_index()?;
    let prompt = Prompt::fixture("agent", fixture);
    let tokens = prompt.tokens();
    let n = tokens.len();
    assert_eq!(n, 6144);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let supplement = prompt.0.parent().unwrap().parent().unwrap().join("unit4");
    let scratch = supplement.join(format!("attention-control-{}", std::process::id()));
    std::fs::create_dir(&scratch)?;
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let python = std::env::var_os("M3TIS_EXL3_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".venvs/exl3/bin/python"));
    let weights = std::env::var_os("M3TIS_QWEN4_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("models/Qwen3.8-Flash-Next-exl3-2.68bpw"));
    let mixed_path = scratch.join("mixed.f32");
    let out_path = scratch.join("out.f32");
    let mut state = model.new_state(n)?;
    let streams = tokens
        .chunks_exact(CHUNK)
        .map(|part| model.expand(&model.embedding(part)?, CHUNK))
        .collect::<Result<Vec<_>>>()?;
    let reference_routes = prompt.routes(n);
    let mut overlap = 0;
    for i in 0..48 {
        let is_attention = matches!(model.layers[i].mixer, Mixer::Attn(_));
        let mut posts = Vec::new();
        let mut out = Vec::new();
        if is_attention {
            let mut writer = BufWriter::new(std::fs::File::create(&mixed_path)?);
            for x in &streams {
                let (y, post) = model.dev.mix(x, &model.layers[i].attn_site, CHUNK)?;
                let values = model.dev.read::<f32>(&y)?;
                let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
                writer.write_all(&bytes)?;
                posts.push(post.unwrap());
            }
            writer.flush()?;
            let status = Command::new(&python)
                .arg(root.join("tools/qwen4_exp_attention_control.py"))
                .arg(&weights)
                .arg(i.to_string())
                .arg(prompt.0.join("tokens.npy"))
                .arg(&mixed_path)
                .arg(&out_path)
                .status()?;
            assert!(status.success(), "exllamav3 attention layer {i}");
            out = std::fs::read(&out_path)?;
            assert_eq!(out.len(), n * D * 4);
        }
        for (c, (x, ids)) in streams.iter().zip(tokens.chunks_exact(CHUNK)).enumerate() {
            state.position = c * CHUNK;
            if i == 1 {
                model.apply_ple(x, ids, &mut state)?;
            }
            let routes = if is_attention {
                let d = &model.dev;
                let offset = c * CHUNK * D * 4;
                let vals = out[offset..offset + CHUNK * D * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let replacement = d.upload(&vals)?;
                d.op.apply(
                    &d.s,
                    x.ptr(),
                    posts[c].ptr(),
                    replacement.ptr(),
                    D,
                    CHUNK * HD,
                )?;
                let layer = &model.layers[i];
                let (y, post) = d.mix(x, &layer.mlp_site, CHUNK)?;
                let (o, routes) = d.moe(&y, &layer.moe, &mut model.moe, i, CHUNK)?;
                d.op.apply(&d.s, x.ptr(), post.unwrap().ptr(), o.ptr(), D, CHUNK * HD)?;
                routes
            } else {
                model.block(x, &mut state, i, c * CHUNK, CHUNK, 0)?
            };
            let off = (i * n + state.position) * 10;
            overlap += route_overlap(&routes, &reference_routes[off..off + CHUNK * 10]);
        }
        if is_attention {
            eprintln!("substituted exllamav3 attention at layer {i}");
        }
    }
    let frozen = prompt.argmax(n);
    let dir = supplement.join(format!("run{fixture}/p0"));
    let scores = read(&dir.join("top2_scores.npy"), "<f4", 4)?;
    assert_eq!(scores.shape, [n, 2]);
    let d = &model.dev;
    let val = d.ctx.alloc_device(CHUNK * 32 * 4)?;
    let idx = d.ctx.alloc_device(CHUNK * 32 * 4)?;
    let arg = d.ctx.alloc_device(CHUNK * 4)?;
    let mut winners = Vec::with_capacity(n);
    for x in streams {
        let (ids, logits) = chunk_winners(&model, &x, &val, &idx, &arg)?;
        winners.extend(ids);
        if winners.len() == n {
            let tail = d.read::<f32>(&logits)?.split_off((CHUNK - 32) * VOCAB);
            let (_, rel, cos) = metrics(&tail, &prompt.logits_tail(n));
            println!("p{fixture} substitution tail rel={rel:.8} cos={cos:.8}");
        }
    }
    println!(
        "p{fixture} substituted tail winners {:?}, frozen {:?}",
        &winners[n - 8..],
        &frozen[n - 8..]
    );
    let mut clear = 0;
    let mut misses = Vec::new();
    for (p, b) in scores.bytes.chunks_exact(8).enumerate() {
        let gap = f32::from_le_bytes(b[..4].try_into()?) - f32::from_le_bytes(b[4..].try_into()?);
        if gap > 4. {
            clear += 1;
            if winners[p] != frozen[p] {
                misses.push(p);
            }
        }
    }
    let correct = winners.iter().zip(&frozen).filter(|(a, b)| a == b).count();
    println!(
        "p{fixture} substitution greedy={correct}/{n} routes={overlap}/{} clear={}/{clear} misses={misses:?}",
        n * 480,
        clear - misses.len()
    );
    std::fs::remove_file(mixed_path)?;
    std::fs::remove_file(out_path)?;
    std::fs::remove_dir(scratch)?;
    Ok(())
}
