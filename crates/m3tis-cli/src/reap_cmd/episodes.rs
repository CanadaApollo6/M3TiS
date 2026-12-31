use super::{BpeTokenizer, CalibrateArgs, ModelArch, OwnedTempPath, write_trace_tokens};
use serde::Deserialize;
use std::{
    collections::HashSet,
    error::Error,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
pub(super) const SIDECARS: [&str; 4] = [
    "episodes.u32",
    "splits.u8",
    "token_weights.f32",
    "trace_manifest.json",
];

#[derive(Deserialize, Default, Clone, Copy)]
#[serde(rename_all = "lowercase")]
enum Split {
    #[default]
    Train,
    Val,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Special,
    Text,
}

#[derive(Deserialize)]
struct Segment {
    kind: Kind,
    text: String,
    weight: Option<f32>,
    #[serde(rename = "region")]
    _region: Option<String>,
}

#[derive(Deserialize)]
struct Record {
    id: String,
    #[serde(rename = "stratum")]
    _stratum: Option<String>,
    #[serde(rename = "source")]
    _source: Option<String>,
    #[serde(default)]
    split: Split,
    segments: Option<Vec<Segment>>,
    token_ids: Option<Vec<u32>>,
    weights: Option<Vec<f32>>,
}

pub(super) struct Episode {
    id: String,
    split: Split,
    pub tokens: Vec<i32>,
    weights: Vec<f32>,
}

impl Episode {
    pub fn limit(&mut self, cap: usize) {
        if self.tokens.len() > cap {
            eprintln!(
                "REAP warning: episode {:?} truncated from {} to {cap} tokens by --chunk or model context",
                self.id,
                self.tokens.len()
            );
            self.tokens.truncate(cap);
            self.weights.truncate(cap);
        }
    }
}

impl Record {
    fn encode(self, tokenizer: &BpeTokenizer) -> Result<Episode> {
        let (tokens, weights) = match (self.segments, self.token_ids, self.weights) {
            (Some(segments), None, None) => {
                let mut tokens = Vec::new();
                let mut weights = Vec::new();
                for seg in segments {
                    tokens.extend(match seg.kind {
                        Kind::Special => tokenizer.encode(&seg.text),
                        Kind::Text => tokenizer.encode_plain_text(&seg.text),
                    });
                    weights.resize(tokens.len(), seg.weight.unwrap_or(1.));
                }
                (tokens, weights)
            }
            (None, Some(ids), weights) => {
                let tokens = ids
                    .into_iter()
                    .map(i32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let weights = weights.unwrap_or_else(|| vec![1.; tokens.len()]);
                (tokens, weights)
            }
            _ => return Err("expected either segments or token_ids with optional weights".into()),
        };
        if self.id.trim().is_empty()
            || tokens.is_empty()
            || tokens
                .iter()
                .any(|&t| t < 0 || t as usize >= tokenizer.vocab_size())
            || weights.len() != tokens.len()
            || weights.iter().any(|w| !w.is_finite() || *w < 0.)
        {
            return Err(format!(
                "invalid episode {:?}, check ID, tokens and nonnegative per-token weights",
                self.id
            )
            .into());
        }
        Ok(Episode {
            id: self.id,
            split: self.split,
            tokens,
            weights,
        })
    }
}

pub(super) fn load(
    args: &CalibrateArgs,
    tokenizer: &BpeTokenizer,
    cap: usize,
) -> Result<Vec<Episode>> {
    let mut episodes = Vec::new();
    if let Some(path) = &args.episodes {
        let mut seen = HashSet::new();
        let mut remaining = args.max_tokens;
        for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
            let line = line?;
            let mut ep = serde_json::from_str::<Record>(&line)
                .map_err(Into::into)
                .and_then(|record| record.encode(tokenizer))
                .map_err(|err| format!("{}:{}: {err}", path.display(), i + 1))?;
            if !seen.insert(ep.id.clone()) {
                return Err(format!("duplicate episode ID {:?}", ep.id).into());
            }
            ep.limit(cap);
            if ep.tokens.len() > remaining {
                eprintln!(
                    "REAP: stopping before episode {:?} ({} tokens, {remaining} left under --max-tokens)",
                    ep.id,
                    ep.tokens.len()
                );
                break;
            }
            remaining -= ep.tokens.len();
            episodes.push(ep);
            if remaining == 0 {
                break;
            }
        }
    } else {
        let mut tokens = Vec::new();
        for path in &args.corpus_paths {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("failed to read corpus {}: {e}", path.display()))?;
            tokens.extend(tokenizer.encode(&text));
            if tokens.len() >= args.max_tokens {
                tokens.truncate(args.max_tokens);
                break;
            }
        }
        for (i, chunk) in tokens.chunks(cap).enumerate() {
            episodes.push(Episode {
                id: format!("chunk-{i}"),
                split: Split::Train,
                tokens: chunk.to_vec(),
                weights: vec![1.; chunk.len()],
            });
        }
    }
    if episodes.is_empty() {
        return Err(
            "calibration produced no tokens or no complete episode fits --max-tokens".into(),
        );
    }
    Ok(episodes)
}

pub(super) fn save(
    dir: &Path,
    episodes: &[Episode],
    arch: ModelArch,
    ckpt: &Path,
    pack: &Path,
    layers: usize,
) -> Result<()> {
    let mut tokens = Vec::new();
    let mut ids = Vec::new();
    let mut splits = Vec::new();
    let mut weights = Vec::new();
    for (index, ep) in episodes.iter().enumerate() {
        let id = u32::try_from(index)?.to_le_bytes();
        tokens.extend_from_slice(&ep.tokens);
        for weight in &ep.weights {
            ids.extend_from_slice(&id);
            splits.push(ep.split as u8);
            weights.extend_from_slice(&weight.to_le_bytes());
        }
    }
    let train = splits.iter().filter(|&&s| s == 0).count();
    let manifest = serde_json::to_vec_pretty(&serde_json::json!({
        "format_version": 2, "arch": arch.as_str(), "ckpt_dir": ckpt, "pack_path": pack,
        "pack_bytes": fs::metadata(pack)?.len(), "num_moe_layers": layers,
        "total_tokens": tokens.len(), "num_episodes": episodes.len(), "train_tokens": train,
        "val_tokens": tokens.len() - train,
        "episode_ids": episodes.iter().map(|ep| &ep.id).collect::<Vec<_>>(),
    }))?;
    write_trace_tokens(dir, &tokens)?;
    for (name, data) in SIDECARS.into_iter().zip([ids, splits, weights, manifest]) {
        let path = dir.join(name);
        let tmp = OwnedTempPath::create_sibling(&path)?;
        (&tmp.file).write_all(&data)?;
        tmp.persist(&path, false)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reap_cmd::parse_calibrate_args;

    #[test]
    fn literal_text_budget_and_sidecars_cpu() -> Result<()> {
        let tokenizer = BpeTokenizer::from_json_bytes(
            br#"{
            "added_tokens":[{"id":3,"content":"<x>","special":true}],
            "model":{"vocab":{"<":0,"x":1,">":2},"merges":[]}}"#,
        )?;
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let path = dir.join("eps");
        fs::write(
            &path,
            r#"{"id":"a","segments":[{"kind":"special","text":"<x>"},{"kind":"text","text":"<x>","weight":2}]}
{"id":"b","split":"val","token_ids":[1,2],"weights":[0,3]}
{"id":"c","token_ids":[0,1,2]}"#,
        )?;
        let mut flags = vec![
            "model".into(),
            "--episodes".into(),
            path.display().to_string(),
            "--out".into(),
            "p".into(),
            "--max-tokens".into(),
            "7".into(),
        ];
        let args = parse_calibrate_args(&flags)?;
        assert_eq!(args.chunk_tokens, 32768);
        flags.extend(["--corpus".into(), "x".into()]);
        assert!(parse_calibrate_args(&flags).is_err());
        let eps = load(&args, &tokenizer, 32768)?;
        assert_eq!(eps.len(), 2);
        assert_eq!(eps[0].tokens, [3, 0, 1, 2]);
        assert_eq!(eps[0].weights, [1., 2., 2., 2.]);
        save(dir, &eps, ModelArch::Mistral5, dir, &path, 4)?;
        assert_eq!(fs::read(dir.join("splits.u8"))?, [0, 0, 0, 0, 1, 1]);
        assert_eq!(
            fs::read(dir.join("episodes.u32"))?,
            [0u32, 0, 0, 0, 1, 1].map(u32::to_le_bytes).concat()
        );
        assert_eq!(
            fs::read(dir.join("token_weights.f32"))?,
            [1f32, 2., 2., 2., 0., 3.].map(f32::to_le_bytes).concat()
        );
        let v: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("trace_manifest.json"))?)?;
        assert_eq!(v["episode_ids"], serde_json::json!(["a", "b"]));
        assert_eq!(v["train_tokens"], 4);
        assert_eq!(v["val_tokens"], 2);
        assert_eq!(load(&args, &tokenizer, 2)?[0].weights, [1., 2.]);
        for invalid in [
            r#"{"id":"x","token_ids":[1],"segments":[]}"#,
            r#"{"id":"x","token_ids":[1],"weights":[]}"#,
            r#"{"id":"x","token_ids":[1],"weights":[-1]}"#,
            r#"{"id":"x","token_ids":[1],"split":"test"}"#,
        ] {
            fs::write(&path, invalid)?;
            assert!(load(&args, &tokenizer, 2).is_err());
        }
        Ok(())
    }
}
