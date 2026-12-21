//! Final-prompt residuals and raw logits. Nothing is allocated on ordinary forwards.
use crate::weight_patch::{read_bf16, read_f32};
use m3tis_cuda::{CuDevicePtr, Stream};
use m3tis_format::weight_patch::{sha256_hex, write_f32_safetensors};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(crate) struct WspProbe {
    dir: PathBuf,
    arch: &'static str,
    patch: Option<[u8; 32]>,
    layers: usize,
    hidden: usize,
    states: Vec<f32>,
    mixers: Vec<f32>,
    routers: Vec<f32>,
    experts: usize,
}

impl WspProbe {
    pub fn new(
        dir: &Path,
        arch: &'static str,
        patch: Option<[u8; 32]>,
        layers: usize,
        hidden: usize,
        experts: usize,
    ) -> Self {
        Self {
            dir: dir.to_owned(),
            arch,
            patch,
            layers,
            hidden,
            experts,
            states: Vec::with_capacity((layers + 1) * hidden),
            mixers: Vec::with_capacity(layers * hidden),
            routers: Vec::new(),
        }
    }

    pub fn state(&mut self, row: Vec<f32>) {
        self.states.extend(row);
    }
    pub fn mixer(&mut self, row: Vec<f32>) {
        self.mixers.extend(row);
    }

    pub fn router(&mut self, stream: &Stream, ptr: CuDevicePtr) -> Result<()> {
        self.routers.extend(read_f32(stream, ptr, self.experts)?);
        Ok(())
    }

    pub fn finish(
        self,
        stream: &Stream,
        normed: CuDevicePtr,
        logits: &[f32],
        prompt_tokens: usize,
    ) -> Result<()> {
        let h = self.hidden;
        let l = self.layers;
        let norm = read_bf16(stream, normed, h)?;
        let mixer: Vec<_> = self
            .mixers
            .iter()
            .zip(&self.states)
            .map(|(after, before)| after - before)
            .collect();
        let ffn: Vec<_> = self.states[h..]
            .iter()
            .zip(&self.mixers)
            .map(|(after, before)| after - before)
            .collect();
        let norm_shape = [h];
        let logits_shape = [logits.len()];
        let state_shape = [l + 1, h];
        let delta_shape = [l, h];
        let router_shape = [
            self.routers.len().checked_div(self.experts).unwrap_or(0),
            self.experts,
        ];
        let mut tensors: Vec<(&str, &[usize], &[f32])> = vec![
            ("hidden_states", &state_shape, &self.states),
            ("mixer_deltas", &delta_shape, &mixer),
            ("ffn_deltas", &delta_shape, &ffn),
            ("final_normed", &norm_shape, &norm),
            ("final_logits", &logits_shape, logits),
        ];
        if self.experts != 0 {
            tensors.push(("router_logits", &router_shape, &self.routers));
        }
        if !logits.iter().all(|x| x.is_finite()) {
            return Err("non-finite probe logits".into());
        }
        let mut top: Vec<_> = logits.iter().copied().enumerate().collect();
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let top: Vec<_> = top
            .iter()
            .take(32)
            .map(|(id, logit)| format!(r#"{{"id":{id},"logit":{logit}}}"#))
            .collect();
        let hash = self
            .patch
            .map_or_else(|| "null".to_owned(), |h| format!("\"{}\"", sha256_hex(&h)));
        let meta = format!(
            r#"{{"arch":"{}","prompt_tokens":{prompt_tokens},"num_layers":{l},"hidden":{h},"vocab":{},"patch_sha256":{hash},"top32":[{}]}}"#,
            self.arch,
            logits.len(),
            top.join(",")
        );
        fs::create_dir_all(&self.dir)?;
        write_f32_safetensors(
            &self.dir.join("probe.safetensors"),
            &[("m3tis_probe_format", "M3TISPRB-v1"), ("arch", self.arch)],
            &tensors,
        )?;
        fs::write(self.dir.join("probe_meta.json"), meta)?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use m3tis_format::json::{JsonVal, parse_json};
    use m3tis_format::safetensors::SafetensorsIndex;

    pub(crate) struct TempDir(pub PathBuf);
    impl TempDir {
        pub fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!("m3tis-wsp-{tag}-{}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub fn read(index: &SafetensorsIndex, name: &str, shape: &[usize]) -> Vec<f32> {
        let loc = index.get(name).unwrap();
        assert_eq!(loc.shape, shape);
        assert_eq!(loc.dtype, "F32");
        index
            .read_vec(name)
            .unwrap()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn check(
        dir: &Path,
        arch: &str,
        hash: Option<[u8; 32]>,
        tokens: usize,
        l: usize,
        embedding: &[f32],
        normed: &[f32],
        logits: &[f32],
    ) -> SafetensorsIndex {
        let h = embedding.len();
        let idx = SafetensorsIndex::open_file(&dir.join("probe.safetensors")).unwrap();
        let states = read(&idx, "hidden_states", &[l + 1, h]);
        assert_eq!(&states[..h], embedding);
        let mixer = read(&idx, "mixer_deltas", &[l, h]);
        let ffn = read(&idx, "ffn_deltas", &[l, h]);
        for i in 0..l * h {
            assert!(
                (states[i] + mixer[i] + ffn[i] - states[i + h]).abs() < 1e-5,
                "residual {i}"
            );
        }
        assert_eq!(read(&idx, "final_normed", &[h]), normed);
        assert_eq!(read(&idx, "final_logits", &[logits.len()]), logits);
        let meta = parse_json(&fs::read(dir.join("probe_meta.json")).unwrap()).unwrap();
        assert_eq!(meta.get_str("arch"), Some(arch));
        assert_eq!(meta.get_i64("prompt_tokens"), Some(tokens as i64));
        assert_eq!(meta.get_i64("num_layers"), Some(l as i64));
        assert_eq!(meta.get_i64("hidden"), Some(h as i64));
        assert_eq!(meta.get_i64("vocab"), Some(logits.len() as i64));
        assert_eq!(
            meta.get("patch_sha256"),
            Some(&hash.map_or(JsonVal::Null, |v| JsonVal::Str(sha256_hex(&v))))
        );
        let top = meta.get("top32").unwrap().as_arr().unwrap();
        assert_eq!(top.len(), 32);
        let mut reference = logits.to_vec();
        reference.sort_by(|x, y| y.total_cmp(x));
        for (entry, &value) in top.iter().zip(&reference) {
            assert_eq!(entry.get_f64("logit").unwrap() as f32, value);
            assert_eq!(logits[entry.get_i64("id").unwrap() as usize], value);
        }
        idx
    }
}
