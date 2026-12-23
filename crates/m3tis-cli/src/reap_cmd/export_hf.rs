//! Export the logical MX payload in a REAP++ pack without dequantizing it.
use crate::exl3_pack::{self, DSPARK_PACK_NAME, PACK_NAME};
use m3tis_format::{
    ComponentSpan, PackCatalog, PackVersion,
    safetensors::SafetensorsIndex,
    safetensors_write::{
        SafetensorsShardWriter, ShardSize, TensorMeta, dtype_nbytes, safetensors_index_json,
        write_safetensors_index,
    },
};
use m3tis_models::{
    deepseek_v4::{DeepseekV4Config, Variant, config::ExpertKind, validate_mx_pack_geometry},
    engine::{ModelArch, detect_model_arch},
    mistral5::{
        config::{FfnKind, Mistral5Config},
        validate_mxfp4_geometry,
    },
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Map = BTreeMap<String, String>;

const ERNIE_FLASHINDEXER: &str = "flashindexer/flashindexer.safetensors";

pub(super) const USAGE: &str = "\
usage: m3tis reap export-hf <pack.m3tis> --out <dir> [--ckpt <src_dir>]
       [--format safetensors|m3tis-bundle] [--pad-uniform <H>] [--shard-bytes <bytes|NGiB|NMiB>]
       [--title <name>] [--base-model <repo_id>] [--dry-run] [--force]
       (--force replaces matching files in an existing --out; use a fresh dir if shard count changes)";

struct Args {
    pack: PathBuf,
    ckpt: PathBuf,
    out: PathBuf,
    bundle: bool,
    pad: Option<usize>,
    limit: u64,
    title: Option<String>,
    base: Option<String>,
    dry: bool,
    force: bool,
}

fn shard_bytes(value: &str) -> Result<u64> {
    let (n, unit) = if let Some(n) = value.strip_suffix("GiB") {
        (n, 1 << 30)
    } else if let Some(n) = value.strip_suffix("MiB") {
        (n, 1 << 20)
    } else {
        (value, 1)
    };
    n.parse::<u64>()?
        .checked_mul(unit)
        .filter(|&n| n > 0)
        .ok_or_else(|| "invalid --shard-bytes".into())
}

// Resolve the existing prefix, including symlinks, without creating missing directories.
fn destination(path: &Path) -> Result<PathBuf> {
    let mut prefix = std::path::absolute(path)?;
    let mut tail = Vec::new();
    while !prefix.try_exists()? {
        if prefix.is_symlink() {
            return Err("dangling --out symlink".into());
        }
        tail.push(
            prefix
                .file_name()
                .ok_or("unresolved parent in --out")?
                .to_owned(),
        );
        prefix.pop();
    }
    if !prefix.is_dir() {
        return Err("--out must be a directory".into());
    }
    let mut path = prefix.canonicalize()?;
    path.extend(tail.into_iter().rev());
    Ok(path)
}

impl Args {
    fn parse(args: &[String]) -> Result<Self> {
        let pack = PathBuf::from(args.first().ok_or(USAGE)?);
        let (mut ckpt, mut out) = (None, None);
        let (mut bundle, mut dry, mut force) = (false, false, false);
        let (mut pad, mut title, mut base) = (None, None, None);
        let mut limit = 5 << 30;
        let mut i = 1;
        while i < args.len() {
            let flag = args[i].as_str();
            let mut val = || -> Result<&str> {
                let value = super::next_val(args, &mut i, flag, USAGE)?;
                if value.is_empty() || value.starts_with("--") {
                    return Err(format!("missing value for {flag}\n{USAGE}").into());
                }
                Ok(value)
            };
            match flag {
                "--ckpt" => ckpt = Some(PathBuf::from(val()?)),
                "--out" => out = Some(PathBuf::from(val()?)),
                "--format" => {
                    bundle = match val()? {
                        "safetensors" => false,
                        "m3tis-bundle" => true,
                        _ => return Err("--format must be safetensors or m3tis-bundle".into()),
                    }
                }
                "--pad-uniform" => pad = Some(val()?.parse()?),
                "--shard-bytes" => limit = shard_bytes(val()?)?,
                "--title" => title = Some(val()?.to_owned()),
                "--base-model" => base = Some(val()?.to_owned()),
                "--dry-run" => dry = true,
                "--force" => force = true,
                _ => return Err(format!("unexpected argument {flag}\n{USAGE}").into()),
            }
            i += 1;
        }
        if bundle && pad.is_some() {
            return Err("--pad-uniform requires --format safetensors".into());
        }
        let out = destination(&out.ok_or(USAGE)?)?;
        let ckpt = match ckpt {
            Some(p) => p,
            None => {
                let parent = std::path::absolute(&pack)?
                    .parent()
                    .ok_or(USAGE)?
                    .to_owned();
                let mut src = pack.as_os_str().to_owned();
                src.push(".src");
                if !parent.join("config.json").is_file()
                    && !parent.join("params.json").is_file()
                    && Path::new(&src).is_file()
                {
                    let record: Value = serde_json::from_slice(&fs::read(src)?)?;
                    PathBuf::from(
                        record["source_dir"]
                            .as_str()
                            .ok_or("missing source_dir in .src, pass --ckpt")?,
                    )
                } else {
                    parent
                }
            }
        }
        .canonicalize()?;
        if out.starts_with(&ckpt)
            || ckpt.starts_with(&out)
            || pack.canonicalize()?.starts_with(&out)
        {
            return Err("--out must be separate from --ckpt and the input pack".into());
        }
        if out.exists() && !force && fs::read_dir(&out)?.next().is_some() {
            return Err("--out is not empty, use --force to replace exported files".into());
        }
        Ok(Self {
            pack,
            ckpt,
            out,
            bundle,
            pad,
            limit,
            title,
            base,
            dry,
            force,
        })
    }
}

struct Layout {
    arch: &'static str,
    mistral: bool,
    prefixes: Vec<String>,
    routed: fn(&str) -> bool,
    lat: usize,
    h: usize,
    widths: Vec<usize>,
    weight: &'static str,
    scale: &'static str,
    suffix: &'static str,
    divisor: usize,
}

impl Layout {
    fn inspect(a: &Args, cat: &PackCatalog, index: &SafetensorsIndex) -> Result<Self> {
        if cat.has_pruned() {
            return Err("cannot export expert tombstones. Whole-expert removal changes n_routed_experts and gate shapes".into());
        }
        let mx8 = match cat.version {
            PackVersion::V4Mxfp4 => false,
            PackVersion::V5Mxfp8 => true,
            _ => return Err("export-hf requires M3TISPK4 or M3TISPK5".into()),
        };
        let mut align = 32;
        let layout = match detect_model_arch(&a.ckpt)? {
            ModelArch::Mistral5 => {
                let cfg = Mistral5Config::from_ckpt_dir(&a.ckpt)?;
                let params: Value = serde_json::from_slice(&fs::read(a.ckpt.join("params.json"))?)?;
                if params["moe"]["experts_fake_quant"]
                    .as_str()
                    .is_some_and(|x| !x.eq_ignore_ascii_case("mxfp4"))
                    || cat.layers > cfg.total_pack_layers_with_mtp()
                {
                    return Err("Mistral 5 MXFP4 pack and params.json disagree".into());
                }
                let halves = validate_mxfp4_geometry(
                    cat,
                    cfg.expert_latent_dim,
                    cfg.expert_hidden_dim,
                    cfg.num_moe_layers,
                    cfg.num_experts,
                    cfg.num_experts_per_tok,
                )?;
                let mut prefixes = Vec::new();
                for block in &cfg.blocks {
                    if let FfnKind::Moe { ffn_slot, .. } = block.ffn {
                        let present = |slot| {
                            index
                                .tensors
                                .contains_key(&format!("layers.{slot}.experts.0.w1.weight"))
                        };
                        let slot = if !present(block.mixer_slot) && present(ffn_slot) {
                            ffn_slot
                        } else {
                            block.mixer_slot
                        };
                        prefixes.push(format!("layers.{slot}.experts"));
                    }
                }
                for i in 0..cat.layers - cfg.num_moe_layers {
                    prefixes.push(format!("mtp_layers.{i}.experts"));
                }
                Self {
                    arch: "Mistral 5",
                    mistral: true,
                    prefixes,
                    routed: exl3_pack::is_mistral5_expert,
                    lat: cfg.expert_latent_dim,
                    h: cfg.expert_hidden_dim,
                    widths: halves.into_iter().map(|x| x as usize * 2).collect(),
                    weight: "U8",
                    scale: "U8",
                    suffix: "weight_scale",
                    divisor: 2,
                }
            }
            ModelArch::Ernie55 => {
                let root: Value = serde_json::from_slice(&fs::read(a.ckpt.join("config.json"))?)?;
                let c = root.get("text_config").unwrap_or(&root);
                let dim = |key: &str| c[key].as_u64().and_then(|x| usize::try_from(x).ok());
                let h = dim("moe_intermediate_size").unwrap_or(2048);
                let lat = dim("moe_latent_size").unwrap_or(h);
                if mx8
                    || root["quantization_config"]["expert_dtype"]
                        .as_str()
                        .is_some_and(|d| !d.eq_ignore_ascii_case("mxfp4"))
                    || dim("num_hidden_layers") != Some(43)
                    || dim("first_k_dense_replace") != Some(1)
                    || dim("n_routed_experts") != Some(cat.experts_per_layer)
                    || !(42..=45).contains(&cat.layers)
                    || lat == 0
                    || lat % 32 != 0
                    || h == 0
                    || h % 32 != 0
                {
                    return Err("ERNIE-5.5 requires an MXFP4 pack matching 42 routed layers plus up to 3 MTP layers".into());
                }
                let row = lat / 2 + lat / 32;
                let mut widths = Vec::new();
                for entry in &cat.entries {
                    let [w1, w3, w2] = entry.components;
                    let width = w1.len / row;
                    if width == 0
                        || width > h
                        || width % 32 != 0
                        || w1.len % row != 0
                        || w1.len != w3.len
                        || w1.len != w2.len
                    {
                        return Err(format!("invalid ERNIE expert {} geometry", entry.key).into());
                    }
                    widths.push(width);
                }
                let prefixes = (0..cat.layers)
                    .map(|p| {
                        if p < 42 {
                            format!("model.layers.{}.block_sparse_moe.experts", p + 1)
                        } else {
                            format!("model.mtp.{}.block_sparse_moe.experts", p - 42)
                        }
                    })
                    .collect();
                Self {
                    arch: "ERNIE-5.5",
                    mistral: false,
                    prefixes,
                    routed: exl3_pack::is_ernie_expert,
                    lat,
                    h,
                    widths,
                    weight: "U8",
                    scale: "F8_E8M0",
                    suffix: "weight_scale_inv",
                    divisor: 2,
                }
            }
            ModelArch::DeepseekV4 => {
                let cfg = DeepseekV4Config::parse(&fs::read(a.ckpt.join("config.json"))?)?;
                let source_mx8 = cfg.kind == ExpertKind::Mxfp8;
                if !a.bundle && source_mx8 != mx8 {
                    return Err("pack dtype differs from config.json. export-hf never converts weights. Use --format m3tis-bundle for MXFP4 from an MXFP8 checkpoint or rerun prune-neurons with the source format".into());
                }
                let widths = validate_mx_pack_geometry(&cfg, cat)?
                    .into_iter()
                    .map(|x| x as usize)
                    .collect();
                align = cfg.block[1].max(32);
                let arch = match (cfg.variant, source_mx8) {
                    (Variant::V41, _) => "DeepSeek-V4.1",
                    (Variant::V4, true) => "INTELLECT-4 (DeepSeek-V4 MXFP8)",
                    (Variant::V4, false) => "DeepSeek-V4",
                };
                let prefixes = (0..cat.layers)
                    .map(|p| format!("layers.{p}.ffn.experts"))
                    .collect();
                Self {
                    arch,
                    mistral: false,
                    prefixes,
                    routed: exl3_pack::is_deepseek_expert,
                    lat: cfg.h,
                    h: cfg.inter,
                    widths,
                    weight: if source_mx8 { "F8_E4M3" } else { "I8" },
                    scale: if source_mx8 { "U8" } else { "F8_E8M0" },
                    suffix: if source_mx8 { "weight_scale" } else { "scale" },
                    divisor: if mx8 { 1 } else { 2 },
                }
            }
            _ => {
                return Err(
                    "export-hf supports Mistral 5, ERNIE-5.5, DeepSeek-V4/V4.1 and INTELLECT-4"
                        .into(),
                );
            }
        };
        let max = layout.widths.iter().copied().max().ok_or("empty pack")?;
        if let Some(pad) = a.pad
            && (pad < max || pad > layout.h || pad % align != 0 || pad % 32 != 0)
        {
            return Err(format!(
                "--pad-uniform must be a multiple of {align} in {max}..={}",
                layout.h
            )
            .into());
        }
        Ok(layout)
    }
}

// Offsets and lengths describe only live bytes, never the 4 KiB pack alignment.
#[derive(Default, Clone, Copy)]
struct Span {
    offset: u64,
    len: usize,
}

fn split(component: ComponentSpan, divisor: usize, scale: bool) -> Span {
    let scales = component.len / (32 / divisor + 1);
    let data = component.len - scales;
    if scale {
        Span {
            offset: component.offset + data as u64,
            len: scales,
        }
    } else {
        Span {
            offset: component.offset,
            len: data,
        }
    }
}

fn check_scale(bytes: &[u8]) -> io::Result<()> {
    if bytes.contains(&255) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "E8M0 scale contains 0xFF (NaN)",
        ));
    }
    Ok(())
}

fn stream_span(
    file: &File,
    span: Span,
    scale: bool,
    out: &mut dyn Write,
    buf: &mut [u8],
) -> io::Result<()> {
    let mut pos = 0;
    while pos < span.len {
        let n = (span.len - pos).min(buf.len());
        file.read_exact_at(&mut buf[..n], span.offset + pos as u64)?;
        if scale {
            check_scale(&buf[..n])?;
        }
        out.write_all(&buf[..n])?;
        pos += n;
    }
    Ok(())
}

fn scan_pack(file: &File, cat: &PackCatalog) -> Result<()> {
    let divisor = if cat.version == PackVersion::V5Mxfp8 {
        1
    } else {
        2
    };
    let mut buf = vec![0; 8 << 20];
    for e in &cat.entries {
        for c in e.components {
            stream_span(
                file,
                split(c, divisor, true),
                true,
                &mut io::sink(),
                &mut buf,
            )
            .map_err(|err| format!("expert {}: {err}", e.key))?;
        }
    }
    Ok(())
}

fn source_scale(name: &str, dtype: &str) -> bool {
    dtype == "F8_E8M0"
        || (dtype == "U8"
            && name.contains(".ffn.experts.")
            && (name.ends_with(".weight_scale") || name.ends_with(".scale")))
}

enum Payload {
    Source,
    Expert {
        parts: [Span; 2],
        scale: bool,
        down: bool,
    },
}

impl Payload {
    fn write(
        &self,
        meta: &TensorMeta,
        writer: &mut SafetensorsShardWriter<'_>,
        index: &SafetensorsIndex,
        pack: &File,
    ) -> Result<()> {
        let Self::Expert { parts, scale, down } = *self else {
            let loc = index.get(&meta.name)?;
            let file = index.shard_file(loc.shard_idx)?;
            let span = Span {
                offset: loc.file_offset,
                len: loc.nbytes,
            };
            let scale = source_scale(&meta.name, &meta.dtype);
            writer.write_tensor_with(|out, buf| stream_span(file, span, scale, out, buf))?;
            return Ok(());
        };
        writer.write_tensor_with(|out, buf| {
            let fill = if scale { 127 } else { 0 };
            let live = parts[0].len + parts[1].len;
            if !down || live as u64 == meta.nbytes {
                for span in parts {
                    stream_span(pack, span, scale, out, buf)?;
                }
                let mut extra = meta.nbytes - live as u64;
                if extra > 0 {
                    let used = extra.min(buf.len() as u64) as usize;
                    buf[..used].fill(fill);
                    while extra > 0 {
                        let n = extra.min(buf.len() as u64) as usize;
                        out.write_all(&buf[..n])?;
                        extra -= n as u64;
                    }
                }
            } else {
                // Read consecutive compact w2 rows, then expand backwards in place.
                let rows = meta.shape[0];
                let src = live / rows;
                let dst = meta.shape[1];
                let batch = buf.len() / dst;
                if batch == 0 {
                    return Err(io::Error::other("padded row exceeds buffer"));
                }
                for row in (0..rows).step_by(batch) {
                    let n = batch.min(rows - row);
                    pack.read_exact_at(&mut buf[..n * src], parts[0].offset + (row * src) as u64)?;
                    if scale {
                        check_scale(&buf[..n * src])?;
                    }
                    for r in (0..n).rev() {
                        buf.copy_within(r * src..(r + 1) * src, r * dst);
                        buf[r * dst + src..(r + 1) * dst].fill(fill);
                    }
                    out.write_all(&buf[..n * dst])?;
                }
            }
            Ok(())
        })?;
        Ok(())
    }
}

struct Shard {
    tensors: Vec<TensorMeta>,
    payloads: Vec<Payload>,
    size: ShardSize,
}

#[derive(Default)]
struct Plan {
    links: Vec<(PathBuf, String)>,
    aux: Vec<PathBuf>,
    linked_scales: Vec<(usize, Span)>,
    shards: Vec<Shard>,
    weights: Map,
    metadata: Map,
    total: u64,
    expert_bytes: u64,
    source_count: usize,
    bytes: u64,
    index_name: String,
}

fn auxiliary(name: &str) -> bool {
    !name.ends_with(".partial")
        && (matches!(
            name,
            "config.json"
                | "params.json"
                | "generation_config.json"
                | "chat_template.jinja"
                | "tekken.json"
                | ".gitattributes"
                | "engram_config.json"
                | "special_tokens_map.json"
        ) || (name.starts_with("tokenizer") && name.ends_with(".json"))
            || name.starts_with("LICENSE"))
}

impl Plan {
    fn push(&mut self, t: TensorMeta, payload: Payload, limit: u64) -> Result<()> {
        let empty = ShardSize::new(None);
        let mut size = self
            .shards
            .last()
            .map_or(empty, |s| s.size)
            .with_tensor(&t)?;
        if self.shards.is_empty() || size.bytes() > limit {
            size = empty.with_tensor(&t)?;
            if size.bytes() > limit {
                return Err(format!(
                    "{} needs {} bytes including its header, increase --shard-bytes",
                    t.name,
                    size.bytes()
                )
                .into());
            }
            self.shards.push(Shard {
                tensors: Vec::new(),
                payloads: Vec::new(),
                size,
            });
        }
        let shard = self.shards.last_mut().unwrap();
        shard.size = size;
        shard.tensors.push(t);
        shard.payloads.push(payload);
        Ok(())
    }

    fn experts(
        &mut self,
        a: &Args,
        layout: &Layout,
        cat: &PackCatalog,
        index: &SafetensorsIndex,
    ) -> Result<()> {
        for entry in &cat.entries {
            let width = layout.widths[entry.key];
            let padded = a.pad.unwrap_or(width);
            let prefix = &layout.prefixes[entry.layer as usize];
            for (p, proj) in ["w1", "w3", "w2"].into_iter().enumerate() {
                if layout.mistral && p == 1 {
                    continue;
                }
                let down = p == 2;
                let (rows, cols) = if down {
                    (layout.lat, padded)
                } else {
                    (padded, layout.lat)
                };
                for scale in [false, true] {
                    let (suffix, mut dtype, d) = if scale {
                        (layout.suffix, layout.scale, 32)
                    } else {
                        ("weight", layout.weight, layout.divisor)
                    };
                    let name = format!("{prefix}.{}.{proj}.{suffix}", entry.expert);
                    if !scale
                        && layout.suffix == "weight_scale_inv"
                        && index.tensors.get(&name).is_some_and(|t| t.dtype == "I8")
                    {
                        dtype = "I8";
                    }
                    let nbytes = (rows as u64)
                        .checked_mul((cols / d) as u64)
                        .ok_or("expert size overflow")?;
                    let meta = TensorMeta {
                        name,
                        dtype: dtype.into(),
                        shape: vec![rows, cols / d],
                        nbytes,
                    };
                    let mut parts = [
                        split(entry.components[p], layout.divisor, scale),
                        Span::default(),
                    ];
                    if layout.mistral && p == 0 {
                        parts[1] = split(entry.components[1], layout.divisor, scale);
                    }
                    self.push(meta, Payload::Expert { parts, scale, down }, a.limit)?;
                    self.expert_bytes += nbytes;
                }
            }
        }
        Ok(())
    }

    fn build(
        a: &Args,
        layout: &Layout,
        cat: &PackCatalog,
        index: &SafetensorsIndex,
    ) -> Result<Self> {
        let mut plan = Self::default();
        let (listed, _) = exl3_pack::checkpoint_index(&a.ckpt)?;
        for (name, shard) in &listed {
            if !index
                .tensors
                .get(name)
                .is_some_and(|loc| index.shards[loc.shard_idx].file_name() == Some(shard.as_ref()))
            {
                return Err(format!("missing {name} from source shard {shard}").into());
            }
        }
        drop(listed);
        let mut groups = vec![Vec::new(); index.shards.len()];
        for (name, loc) in &index.tensors {
            groups[loc.shard_idx].push((name, loc));
        }
        let mut pure = Vec::new();
        for (i, mut group) in groups.into_iter().enumerate() {
            let file = index.shard_file(i)?;
            let mut len = [0; 8];
            file.read_exact_at(&mut len, 0)?;
            let mut pos = 8 + u64::from_le_bytes(len);
            group.sort_unstable_by_key(|(name, t)| (t.file_offset, t.nbytes, *name));
            let link = !group.iter().any(|(n, _)| (layout.routed)(n));
            let mut names = Vec::new();
            for (name, t) in group {
                if t.file_offset != pos || dtype_nbytes(&t.dtype, &t.shape) != Some(t.nbytes as u64)
                {
                    return Err(
                        format!("invalid source tensor {name}: {} {:?}", t.dtype, t.shape).into(),
                    );
                }
                pos = pos
                    .checked_add(t.nbytes as u64)
                    .ok_or("source size overflow")?;
                if (layout.routed)(name) {
                    let (base, rest) = name
                        .split_once(".experts.")
                        .ok_or("unexpected expert name")?;
                    let (expert, field) = rest.split_once('.').ok_or("missing expert index")?;
                    let (proj, suffix) = field.split_once('.').ok_or("missing projection")?;
                    let allowed = match suffix {
                        "weight" if layout.weight == "F8_E4M3" => {
                            matches!(t.dtype.as_str(), "F8_E4M3" | "F8_E4M3FN")
                        }
                        "weight" => matches!(t.dtype.as_str(), "U8" | "I8"),
                        x if x == layout.suffix => matches!(t.dtype.as_str(), "F8_E8M0" | "U8"),
                        _ => false,
                    };
                    if !allowed
                        || !matches!(proj, "w1" | "w2" | "w3")
                        || expert.parse::<usize>()? >= cat.experts_per_layer
                        || !layout
                            .prefixes
                            .iter()
                            .any(|p| p.strip_suffix(".experts") == Some(base))
                    {
                        return Err(
                            format!("source expert {name} disagrees with pack/config").into()
                        );
                    }
                    continue;
                }
                plan.source_count += 1;
                if link {
                    plan.total += t.nbytes as u64;
                    if source_scale(name, &t.dtype) {
                        plan.linked_scales.push((
                            i,
                            Span {
                                offset: t.file_offset,
                                len: t.nbytes,
                            },
                        ));
                    }
                    names.push(name.clone());
                } else {
                    plan.push(
                        TensorMeta {
                            name: name.clone(),
                            dtype: t.dtype.clone(),
                            shape: t.shape.clone(),
                            nbytes: t.nbytes as u64,
                        },
                        Payload::Source,
                        a.limit,
                    )?;
                }
            }
            if pos != file.metadata()?.len() {
                return Err(format!(
                    "incomplete or inconsistent shard {}",
                    index.shards[i].display()
                )
                .into());
            }
            if link {
                pure.push((index.shards[i].clone(), names));
            }
        }

        if !a.bundle {
            plan.experts(a, layout, cat, index)?;
        } else {
            plan.metadata
                .insert("m3tis_pack_file".into(), PACK_NAME.into());
            plan.expert_bytes = cat.file_bytes;
        }
        let stem = if layout.mistral {
            "consolidated"
        } else {
            "model"
        };
        plan.index_name = format!("{stem}.safetensors.index.json");
        let count = pure.len() + plan.shards.len();
        let filename = |i: usize| format!("{stem}-{:05}-of-{count:05}.safetensors", i + 1);
        for (i, (path, names)) in pure.into_iter().enumerate() {
            let shard = filename(i);
            for name in names {
                plan.weights.insert(name, shard.clone());
            }
            plan.links.push((path, shard));
        }
        for (i, s) in plan.shards.iter().enumerate() {
            let shard = filename(i + plan.links.len());
            for t in &s.tensors {
                if plan.weights.insert(t.name.clone(), shard.clone()).is_some() {
                    return Err(format!("duplicate tensor {}", t.name).into());
                }
                plan.total += t.nbytes;
            }
            plan.bytes += s.size.bytes();
        }
        let arch = detect_model_arch(&a.ckpt)?;
        if a.bundle {
            plan.links.push((a.pack.clone(), PACK_NAME.into()));
            if arch == ModelArch::DeepseekV4 {
                let cfg = DeepseekV4Config::parse(&fs::read(a.ckpt.join("config.json"))?)?;
                if cfg.dspark.is_some()
                    && let Some(path) = [
                        a.pack.with_file_name(DSPARK_PACK_NAME),
                        a.ckpt.join(DSPARK_PACK_NAME),
                    ]
                    .into_iter()
                    .find(|p| p.is_file())
                {
                    let companion = PackCatalog::open(&path)?;
                    if companion.has_pruned() {
                        return Err("DSpark pack contains expert tombstones. Whole-expert removal changes n_routed_experts and gate shapes".into());
                    }
                    cfg.check_dspark_pack(&companion)?;
                    plan.links.push((path, DSPARK_PACK_NAME.into()));
                }
            }
        }
        if arch == ModelArch::Ernie55 {
            let flash = a.ckpt.join(ERNIE_FLASHINDEXER);
            if flash.is_file() {
                plan.links.push((flash, ERNIE_FLASHINDEXER.into()));
            }
        }
        for entry in fs::read_dir(&a.ckpt)? {
            let entry = entry?;
            if entry.file_name().to_str().is_some_and(auxiliary) && entry.path().is_file() {
                plan.aux.push(entry.path());
            }
        }
        for path in plan.aux.iter().chain(plan.links.iter().map(|(p, _)| p)) {
            plan.bytes += fs::metadata(path)?.len();
        }
        plan.bytes +=
            safetensors_index_json(plan.total, &plan.weights, &plan.metadata)?.len() as u64;
        Ok(plan)
    }
}

fn report(a: &Args, layout: &Layout, cat: &PackCatalog, plan: &Plan) -> Result<String> {
    let title = a
        .title
        .clone()
        .unwrap_or_else(|| format!("{} REAP++", layout.arch));
    let base_line = a
        .base
        .as_ref()
        .map_or_else(String::new, |s| {
            format!("base_model: {}\n", serde_json::to_string(s).unwrap())
        });
    let format = if a.bundle {
        "m3tis-bundle"
    } else {
        "safetensors"
    };
    let mode = if let Some(pad) = a.pad {
        format!("uniform, padded to {pad}")
    } else if layout.widths.iter().any(|&x| x != layout.widths[0]) {
        "ragged".into()
    } else {
        format!("uniform, width {}", layout.widths[0])
    };
    let mx = if cat.version == PackVersion::V4Mxfp4 {
        "MXFP4"
    } else {
        "MXFP8"
    };
    let mean = |xs: &[usize]| xs.iter().sum::<usize>() as f64 / xs.len() as f64;
    let keep = |xs: &[usize]| 100. * mean(xs) / layout.h as f64;
    let layers = layout.widths.chunks_exact(cat.experts_per_layer);
    let active = layers
        .clone()
        .filter(|xs| xs.iter().any(|&x| x < layout.h))
        .count();
    let (source_mx, source_divisor) = if layout.weight == "F8_E4M3" {
        ("MXFP8", 1)
    } else {
        ("MXFP4", 2)
    };
    let original = (layout.h as u64)
        .checked_mul((layout.lat / source_divisor + layout.lat / 32) as u64)
        .and_then(|n| n.checked_mul(if layout.mistral { 2 } else { 3 }))
        .and_then(|n| n.checked_mul(cat.total_experts() as u64))
        .ok_or("nominal size overflow")?;
    let mut card = format!(
        "---\n{base_line}tags: [m3tis, reap-pp, moe, pruned]\n---\n\n# {title}\n\n"
    );
    writeln!(card, "| REAP++ compression | Value |\n|---|---:|")?;
    writeln!(
        card,
        "| Architecture | {} |\n| Format | {format} ({mx}) |\n| Expert widths | {mode} |",
        layout.arch
    )?;
    writeln!(
        card,
        "| Total pack layers | {} |\n| Active pruned layers | {active} |\n| Nominal width H | {} |",
        cat.layers, layout.h
    )?;
    writeln!(
        card,
        "| Mean pruned width | {:.2} |\n| Keep | {:.2}% |",
        mean(&layout.widths),
        keep(&layout.widths)
    )?;
    writeln!(
        card,
        "| Original expert bytes (nominal {source_mx}) | {original} |\n| Exported expert bytes | {} |",
        plan.expert_bytes
    )?;
    write!(card, "| Total directory bytes | ")?;
    let size_position = card.len();
    writeln!(card, " |\n")?;
    if a.bundle {
        writeln!(
            card,
            "Exported expert bytes include the main pack's alignment and table of contents.\n"
        )?;
    }
    if a.pad.is_some() {
        writeln!(
            card,
            "Widths below describe retained neurons before zero padding.\n"
        )?;
    }
    if !a.bundle && a.pad != Some(layout.h) && active > 0 {
        writeln!(
            card,
            "M3TiS packs and loads reduced widths natively. The configuration retains the shared expert width. For stock loaders that expect the nominal shape, export with `--pad-uniform {}`.\n",
            layout.h
        )?;
    }
    writeln!(card, "## Run from the downloaded directory\n\n```sh")?;
    if !a.bundle {
        writeln!(card, "m3tis pack .")?;
    }
    writeln!(
        card,
        "m3tis serve .\n```\n\n## Retained widths\n\n| Pack layer | Min | Mean | Max | Keep |\n|---:|---:|---:|---:|---:|"
    )?;
    for (i, xs) in layers.enumerate() {
        writeln!(
            card,
            "| {i} | {} | {:.2} | {} | {:.2}% |",
            xs.iter().min().unwrap(),
            mean(xs),
            xs.iter().max().unwrap(),
            keep(xs)
        )?;
    }
    // The README contributes its own size, including the digits in this row.
    let body_bytes = plan.bytes + card.len() as u64;
    let mut total = body_bytes;
    while total != body_bytes + total.to_string().len() as u64 {
        total = body_bytes + total.to_string().len() as u64;
    }
    card.insert_str(size_position, &total.to_string());
    Ok(card)
}

fn link_or_copy(source: &Path, dest: &Path) -> io::Result<()> {
    let path = source.canonicalize()?;
    match fs::hard_link(&path, dest) {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::CrossesDevices
                    | io::ErrorKind::Unsupported
                    | io::ErrorKind::PermissionDenied
            ) =>
        {
            let mut file = File::create_new(dest)?;
            let mut src = File::open(path)?;
            let size = src.metadata()?.len();
            if io::copy(&mut src, &mut file)? != size {
                return Err(io::Error::other("short copy"));
            }
            file.sync_all()
        }
        Err(e) => Err(e),
    }
}

struct Staging(PathBuf);
impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn publish_tree(src: &Path, dst: &Path, skip_top: Option<&str>, force: bool) -> Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        if skip_top.is_some_and(|s| name == s) {
            continue;
        }
        let target = dst.join(&name);
        if entry.file_type()?.is_dir() {
            fs::create_dir_all(&target)?;
            publish_tree(&entry.path(), &target, None, force)?;
        } else {
            exl3_pack::publish(&entry.path(), &target, force)?;
        }
    }
    Ok(())
}

impl Plan {
    fn check_destination(&self, a: &Args) -> Result<()> {
        if destination(&a.out)? != a.out {
            return Err("output path changed during export".into());
        }
        if !a.out.exists() {
            return Ok(());
        }
        let mut names: BTreeSet<&str> = self.weights.values().map(String::as_str).collect();
        let mut subdirs: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (_, rel) in &self.links {
            if let Some((dir, file)) = rel.split_once('/') {
                subdirs.entry(dir).or_default().insert(file);
            } else {
                names.insert(rel.as_str());
            }
        }
        names.extend(self.aux.iter().filter_map(|p| p.file_name()?.to_str()));
        names.extend([self.index_name.as_str(), "README.md"]);
        for entry in fs::read_dir(&a.out)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if names.contains(name.as_ref()) {
                if !a.force || !entry.file_type()?.is_file() {
                    return Err(format!("refusing to replace {}", entry.path().display()).into());
                }
            } else if let Some(children) = subdirs.get(name.as_ref()) {
                if !entry.file_type()?.is_dir() {
                    return Err(format!("refusing to replace {}", entry.path().display()).into());
                }
                for child in fs::read_dir(entry.path())? {
                    let child = child?;
                    let cname = child.file_name();
                    let cname = cname.to_string_lossy();
                    if children.contains(cname.as_ref()) {
                        if !a.force || !child.file_type()?.is_file() {
                            return Err(
                                format!("refusing to replace {}", child.path().display()).into(),
                            );
                        }
                    } else if cname.ends_with(".safetensors")
                        || cname.ends_with(".m3tis")
                        || cname.ends_with(".safetensors.index.json")
                    {
                        return Err(format!(
                            "unrelated model file {name}/{cname} would conflict with this export, use another directory"
                        )
                        .into());
                    }
                }
            } else if name.ends_with(".safetensors")
                || name.ends_with(".m3tis")
                || name.ends_with(".safetensors.index.json")
                || auxiliary(&name)
                || name.ends_with(".m3tis.src")
            {
                return Err(format!("unrelated model file {name} would conflict with this export, use another directory").into());
            }
        }
        Ok(())
    }

    fn publish(
        &self,
        a: &Args,
        index: &SafetensorsIndex,
        cat: &PackCatalog,
        card: &str,
    ) -> Result<()> {
        let parent = match a.out.parent() {
            Some(p)
                if !a.out.is_dir()
                    || (p.exists()
                        && fs::metadata(p).ok().map(|m| m.dev())
                            == fs::metadata(&a.out).ok().map(|m| m.dev())) =>
            {
                p
            }
            _ if a.out.is_dir() => a.out.as_path(),
            _ => return Err("invalid output parent".into()),
        };
        fs::create_dir_all(parent)?;
        let dir = parent.join(format!(
            ".m3tis-export-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        let stage = Staging(dir);
        let pack = File::open(&a.pack)?;
        if a.bundle {
            scan_pack(&pack, cat)?;
        }
        if !self.linked_scales.is_empty() {
            let mut buf = vec![0; 8 << 20];
            for &(shard, span) in &self.linked_scales {
                stream_span(
                    index.shard_file(shard)?,
                    span,
                    true,
                    &mut io::sink(),
                    &mut buf,
                )?;
            }
        }
        for (src, name) in &self.links {
            if name == DSPARK_PACK_NAME {
                let companion = PackCatalog::open(src)?;
                if matches!(
                    companion.version,
                    PackVersion::V4Mxfp4 | PackVersion::V5Mxfp8
                ) {
                    scan_pack(&File::open(src)?, &companion)?;
                }
            }
            let dst = stage.0.join(name);
            if let Some(p) = dst.parent() {
                fs::create_dir_all(p)?;
            }
            link_or_copy(src, &dst)?;
        }
        for path in &self.aux {
            fs::copy(path, stage.0.join(path.file_name().unwrap()))?;
        }
        for shard in &self.shards {
            let name = &self.weights[&shard.tensors[0].name];
            let mut w = SafetensorsShardWriter::create(&stage.0.join(name), &shard.tensors, None)?;
            for (meta, data) in shard.tensors.iter().zip(&shard.payloads) {
                data.write(meta, &mut w, index, &pack)?;
            }
            w.finish()?;
        }
        fs::write(stage.0.join("README.md"), card)?;
        write_safetensors_index(
            &stage.0.join(&self.index_name),
            self.total,
            &self.weights,
            &self.metadata,
        )?;
        self.check_destination(a)?;
        if !a.out.exists() {
            fs::rename(&stage.0, &a.out)?;
        } else {
            publish_tree(&stage.0, &a.out, Some(&self.index_name), a.force)?;
            exl3_pack::publish(
                &stage.0.join(&self.index_name),
                &a.out.join(&self.index_name),
                a.force,
            )?;
        }
        Ok(())
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if matches!(args.first().map(String::as_str), Some("--help" | "-h")) {
        eprintln!("{USAGE}");
        return Ok(());
    }
    let a = Args::parse(args)?;
    let cat = PackCatalog::open(&a.pack)?;
    let index = SafetensorsIndex::open_dir(&a.ckpt)?;
    let layout = Layout::inspect(&a, &cat, &index)?;
    let plan = Plan::build(&a, &layout, &cat, &index)?;
    plan.check_destination(&a)?;
    let card = report(&a, &layout, &cat, &plan)?;
    let device = a
        .out
        .ancestors()
        .find_map(|p| fs::metadata(p).ok())
        .ok_or("no output filesystem")?
        .dev();
    let mut links = 0;
    let mut copies = 0;
    for (src, name) in &plan.links {
        if name.ends_with(".safetensors") && !name.contains('/') {
            if fs::metadata(src)?.dev() == device {
                links += 1;
            } else {
                copies += 1;
            }
        }
    }
    println!("{card}");
    println!(
        "{} tensors ({} retained, {} expert tensors), {} payload bytes",
        plan.weights.len(),
        plan.source_count,
        plan.weights.len() - plan.source_count,
        plan.total
    );
    println!(
        "Planned shards: {links} hardlinked, {copies} copied, {} written. Estimated output: {} bytes.",
        plan.shards.len(),
        plan.bytes + card.len() as u64
    );
    if a.dry {
        println!("Dry run: headers and TOC only. Scale bytes are checked during export.");
    } else {
        plan.publish(&a, &index, &cat, &card)?;
        println!("Exported to {}", a.out.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use m3tis_format::{MAGIC_V4, MAGIC_V5};
    use std::os::unix::fs::symlink;

    const MISTRAL: &str = r#"{
        "dim":256,"n_layers":2,"head_dim":256,"hidden_dim":512,
        "n_heads":2,"n_kv_heads":1,"norm_eps":1e-5,"vocab_size":256,
        "hybrid_layer_pattern":"ME","mtp":{"n_layers":1,"is_moe":true},
        "residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        "gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},
        "dsa":{"topk":4,"n_heads":4,"head_dim":128},
        "moe":{"num_experts":2,"num_experts_per_tok":1,"routed_scale":2.0,"expert_hidden_dim":128,"expert_latent_dim":64}
    }"#;
    const ERNIE: &str = r#"{"model_type":"ernie5_5_moe","num_hidden_layers":43,"first_k_dense_replace":1,"n_routed_experts":2,
        "moe_intermediate_size":128,"moe_latent_size":64,"quantization_config":{"expert_dtype":"mxfp4"}}"#;
    const V41: &str = include_str!("../../../m3tis-models/src/deepseek_v4/fixture.json");
    const MX8: &str = include_str!("../../../m3tis-models/src/deepseek_v4/fixture_v4.json");
    const MTP: &str = "mtp.0.ffn.experts.0.w1.weight";

    fn component(key: usize, p: usize, lat: usize, mistral: bool, mx8: bool) -> Vec<u8> {
        let width = if key % 2 == 0 { 32 } else { 64 };
        let elements = lat * width / if mistral && p < 2 { 2 } else { 1 };
        let data = elements / if mx8 { 1 } else { 2 };
        let mut out: Vec<_> = (0..data).map(|i| (i + key * 3 + p) as u8).collect();
        out.extend((0..elements / 32).map(|i| (i % 64 + 100 + p + key % 8) as u8));
        out
    }

    fn fixture(root: &Path, cfg: &str) -> Result<PathBuf> {
        let ckpt = root.join("source");
        fs::create_dir(&ckpt)?;
        let (layers, experts, lat) = match cfg {
            MISTRAL => (2, 2, 64),
            ERNIE => (45, 2, 64),
            V41 => (6, 3, 128),
            MX8 => (3, 3, 128),
            _ => unreachable!(),
        };
        let mistral = cfg == MISTRAL;
        let mx8 = cfg == MX8;
        fs::write(
            ckpt.join(if mistral {
                "params.json"
            } else {
                "config.json"
            }),
            cfg,
        )?;
        fs::write(ckpt.join("tokenizer_config.json"), "{}")?;
        fs::write(ckpt.join("LICENSE.partial"), "ignore")?;
        fs::write(ckpt.join(".m3tis-download.json"), "ignore")?;
        let mut tensors = vec![TensorMeta {
            name: "dense".into(),
            dtype: "BF16".into(),
            shape: vec![2],
            nbytes: 4,
        }];
        if cfg != ERNIE {
            let prefix = if mistral {
                "layers.0.experts"
            } else {
                "layers.0.ffn.experts"
            };
            tensors.push(TensorMeta {
                name: format!("{prefix}.0.w1.weight"),
                dtype: if mx8 { "F8_E4M3" } else { "U8" }.into(),
                shape: vec![32, if mx8 { lat } else { lat / 2 }],
                nbytes: ((if mx8 { 32 } else { 16 }) * lat) as u64,
            });
            if !mistral {
                tensors.push(TensorMeta {
                    name: MTP.into(),
                    dtype: "I8".into(),
                    shape: vec![4],
                    nbytes: 4,
                });
            }
        }
        let mut writer =
            SafetensorsShardWriter::create(&ckpt.join("dense.safetensors"), &tensors, None)?;
        for (i, t) in tensors.iter().enumerate() {
            writer.write_tensor_bytes(&vec![10 + i as u8; t.nbytes as usize])?;
        }
        writer.finish()?;
        if cfg == ERNIE {
            let flash = ckpt.join(ERNIE_FLASHINDEXER);
            fs::create_dir_all(flash.parent().unwrap())?;
            let meta = [TensorMeta {
                name: "flash_gate".into(),
                dtype: "BF16".into(),
                shape: vec![4],
                nbytes: 8,
            }];
            let mut fw = SafetensorsShardWriter::create(&flash, &meta, None)?;
            fw.write_tensor_bytes(&[42; 8])?;
            fw.finish()?;
        }
        let mut bytes = vec![0; 4096];
        let mut toc = Vec::new();
        let mut strides = [0; 3];
        for k in 0..layers * experts {
            let mut rec = [0; 64];
            for p in 0..3 {
                let data = component(k, p, lat, mistral, mx8);
                let stride = data.len().next_multiple_of(4096);
                rec[p * 8..p * 8 + 8].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
                rec[24 + p * 4..28 + p * 4].copy_from_slice(&(data.len() as u32).to_le_bytes());
                rec[36 + p * 4..40 + p * 4].copy_from_slice(&(stride as u32).to_le_bytes());
                rec[52 + p] = if mx8 { 16 } else { 8 };
                strides[p] = strides[p].max(stride as u64);
                bytes.extend(data);
                bytes.resize(bytes.len().next_multiple_of(4096), 0);
            }
            toc.extend(rec);
        }
        bytes[..8].copy_from_slice(if mx8 { MAGIC_V5 } else { MAGIC_V4 });
        bytes[8..12].copy_from_slice(&(layers as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&(experts as u32).to_le_bytes());
        let offset = bytes.len() as u64;
        for (slot, v) in bytes[16..56]
            .chunks_exact_mut(8)
            .zip([offset, toc.len() as u64].into_iter().chain(strides))
        {
            slot.copy_from_slice(&v.to_le_bytes());
        }
        bytes.extend(toc);
        let pack = ckpt.join(PACK_NAME);
        fs::write(&pack, bytes)?;
        Ok(pack)
    }

    fn export(pack: &Path, out: &Path, flags: &[&str]) -> Result<()> {
        let mut args = vec![
            "export-hf".into(),
            pack.display().to_string(),
            "--out".into(),
            out.display().to_string(),
            "--shard-bytes".into(),
            "24000".into(),
            "--base-model".into(),
            "test/base".into(),
        ];
        args.extend(flags.iter().map(|s| s.to_string()));
        super::super::run(&args)
    }

    fn dir_bytes(dir: &Path) -> u64 {
        let mut sum = 0;
        for entry in fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let meta = entry.metadata().unwrap();
            if meta.is_dir() {
                sum += dir_bytes(&entry.path());
            } else {
                sum += meta.len();
            }
        }
        sum
    }

    fn verify(out: &Path, stem: &str) -> Result<SafetensorsIndex> {
        let idx = SafetensorsIndex::open_dir(out)?;
        let json: Value = serde_json::from_slice(&fs::read(
            out.join(format!("{stem}.safetensors.index.json")),
        )?)?;
        assert_eq!(
            json["weight_map"].as_object().unwrap().len(),
            idx.tensors.len()
        );
        let mut total = 0u64;
        for (name, t) in &idx.tensors {
            assert_eq!(
                json["weight_map"][name],
                idx.shards[t.shard_idx]
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
            );
            total += t.nbytes as u64;
        }
        assert_eq!(json["metadata"]["total_size"], total);
        for shard in &idx.shards {
            let data = fs::read(shard)?;
            assert!(data.len() <= 24000);
            assert_eq!(u64::from_le_bytes(data[..8].try_into()?) % 8, 0);
        }
        assert_eq!(idx.read_vec("dense")?, [10; 4]);
        let card = fs::read_to_string(out.join("README.md"))?;
        let bytes = dir_bytes(out);
        assert!(card.contains(&format!("Total directory bytes | {bytes} |")));
        assert!(card.contains("test/base") && card.contains("m3tis serve ."));
        assert!(out.join("tokenizer_config.json").exists());
        assert!(
            !out.join("LICENSE.partial").exists() && !out.join(".m3tis-download.json").exists()
        );
        Ok(idx)
    }

    fn repack(pack: &Path, out: &Path) -> Result<()> {
        assert!(!out.join(PACK_NAME).exists());
        crate::cmd_pack(&[out.display().to_string()])?;
        let input = fs::read(pack)?;
        let output = fs::read(out.join(PACK_NAME))?;
        let a = PackCatalog::open(pack)?;
        let b = PackCatalog::open(&out.join(PACK_NAME))?;
        assert_eq!(
            (a.version, a.layers, a.experts_per_layer),
            (b.version, b.layers, b.experts_per_layer)
        );
        for (x, y) in a.entries.iter().zip(&b.entries) {
            for (m, n) in x.components.into_iter().zip(y.components) {
                let i = m.offset as usize;
                let j = n.offset as usize;
                assert_eq!(
                    &input[i..i + m.len],
                    &output[j..j + n.len],
                    "expert {}",
                    x.key
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mistral_ragged_repack_and_mtp() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), MISTRAL)?;
        let out = tmp.path().join("hf");
        export(&pack, &out, &[])?;
        let idx = verify(&out, "consolidated")?;
        assert_eq!(fs::read_to_string(out.join("params.json"))?, MISTRAL);
        for (layer, prefix) in ["layers.0", "mtp_layers.0"].iter().enumerate() {
            let c = |p| component(layer * 2, p, 64, true, false);
            let t = |s: &str| idx.read_vec(&format!("{prefix}.experts.0.{s}"));
            assert_eq!(t("w1.weight")?, [&c(0)[..512], &c(1)[..512]].concat());
            assert_eq!(t("w1.weight_scale")?, [&c(0)[512..], &c(1)[512..]].concat());
            assert_eq!(t("w2.weight")?, c(2)[..1024]);
            assert_eq!(t("w2.weight_scale")?, c(2)[1024..]);
        }
        repack(&pack, &out)?;
        // Non-DeepSeek bundles must ignore stray dspark_experts.m3tis, and omitting --base-model
        // omits the YAML base_model line cleanly.
        fs::copy(&pack, pack.with_file_name(DSPARK_PACK_NAME))?;
        let bundle = tmp.path().join("bundle");
        super::super::run(&[
            "export-hf".into(),
            pack.display().to_string(),
            "--out".into(),
            bundle.display().to_string(),
            "--format".into(),
            "m3tis-bundle".into(),
        ])?;
        assert!(!bundle.join(DSPARK_PACK_NAME).exists());
        assert!(!fs::read_to_string(bundle.join("README.md"))?.contains("base_model:"));
        Ok(())
    }

    #[test]
    fn mistral_padding_preserves_every_live_block() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), MISTRAL)?;
        let out = tmp.path().join("padded");
        export(&pack, &out, &["--pad-uniform", "128"])?;
        let idx = verify(&out, "consolidated")?;
        for (expert, width) in [32, 64].into_iter().enumerate() {
            for (suffix, d, fill) in [("weight", 2, 0), ("weight_scale", 32, 127)] {
                let part = |p| {
                    let bytes = component(expert, p, 64, true, false);
                    let n = width * 64 / if p == 2 { 2 } else { 4 };
                    if d == 2 {
                        bytes[..n].to_vec()
                    } else {
                        bytes[n..].to_vec()
                    }
                };
                let name = |proj| format!("layers.0.experts.{expert}.w{proj}.{suffix}");
                assert_eq!(idx.get(&name(1))?.shape, [128, 64 / d]);
                let mut expected = [part(0), part(1)].concat();
                expected.resize(128 * 64 / d, fill);
                assert_eq!(idx.read_vec(&name(1))?, expected);
                assert_eq!(idx.get(&name(2))?.shape, [64, 128 / d]);
                let down = idx.read_vec(&name(2))?;
                for (row, live) in down
                    .chunks_exact(128 / d)
                    .zip(part(2).chunks_exact(width / d))
                {
                    assert_eq!(&row[..live.len()], live);
                    assert!(row[live.len()..].iter().all(|&b| b == fill));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ernie_dense_only_source_and_45_layer_roundtrip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), ERNIE)?;
        for format in ["m3tis-bundle", "safetensors"] {
            let out = tmp.path().join(format);
            export(&pack, &out, &["--format", format])?;
            let idx = verify(&out, "model")?;
            assert_eq!(
                fs::read(out.join(ERNIE_FLASHINDEXER))?,
                fs::read(pack.parent().unwrap().join(ERNIE_FLASHINDEXER))?
            );
            assert_eq!(
                fs::metadata(&idx.shards[idx.get("dense")?.shard_idx])?.ino(),
                fs::metadata(pack.with_file_name("dense.safetensors"))?.ino()
            );
            if format == "m3tis-bundle" {
                assert_eq!(idx.tensors.len(), 1);
                assert_eq!(exl3_pack::check_pack(&out)?, Some(out.join(PACK_NAME)));
                assert_eq!(fs::read(out.join(PACK_NAME))?, fs::read(&pack)?);
                // Re-export with --force onto an existing dir containing flashindexer/ succeeds.
                export(&pack, &out, &["--format", format, "--force"])?;
                assert_eq!(
                    fs::read(out.join(ERNIE_FLASHINDEXER))?,
                    fs::read(pack.parent().unwrap().join(ERNIE_FLASHINDEXER))?
                );
                // Without --force it refuses to overwrite the nested flashindexer file.
                assert!(export(&pack, &out, &["--format", format]).is_err());
            } else {
                for (k, layer) in [
                    (0, "layers.1"),
                    (82, "layers.42"),
                    (84, "mtp.0"),
                    (88, "mtp.2"),
                ] {
                    let name = format!("model.{layer}.block_sparse_moe.experts.0.w3");
                    assert_eq!(
                        idx.read_vec(&format!("{name}.weight"))?,
                        component(k, 1, 64, false, false)[..1024]
                    );
                    assert_eq!(
                        idx.read_vec(&format!("{name}.weight_scale_inv"))?,
                        component(k, 1, 64, false, false)[1024..]
                    );
                }
                repack(&pack, &out)?;
            }
        }
        Ok(())
    }

    #[test]
    fn deepseek_and_intellect_bundle_and_repack() -> Result<()> {
        for cfg in [V41, MX8] {
            let tmp = tempfile::tempdir()?;
            let pack = fixture(tmp.path(), cfg)?;
            for format in ["m3tis-bundle", "safetensors"] {
                let out = tmp.path().join(format);
                export(&pack, &out, &["--format", format])?;
                let idx = verify(&out, "model")?;
                assert_eq!(idx.read_vec(MTP)?, [12; 4]);
                assert_eq!(fs::read_to_string(out.join("config.json"))?, cfg);
                if format == "m3tis-bundle" {
                    assert_eq!(idx.tensors.len(), 2);
                    assert_eq!(exl3_pack::check_pack(&out)?, Some(out.join(PACK_NAME)));
                    assert_eq!(
                        fs::metadata(out.join(PACK_NAME))?.ino(),
                        fs::metadata(&pack)?.ino()
                    );
                } else {
                    let (weight, suffix, scale) = if cfg == MX8 {
                        ("F8_E4M3", "weight_scale", "U8")
                    } else {
                        ("I8", "scale", "F8_E8M0")
                    };
                    let p = "layers.0.ffn.experts.0.w1";
                    assert_eq!(idx.get(&format!("{p}.weight"))?.dtype, weight);
                    assert_eq!(idx.get(&format!("{p}.{suffix}"))?.dtype, scale);
                    repack(&pack, &out)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dry_run_paths_force_and_invalid_padding() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), MISTRAL)?;
        let ckpt = pack.parent().unwrap();
        let out = tmp.path().join("nested/hf");
        export(&pack, &out, &["--dry-run", "--shard-bytes", "1MiB"])?;
        assert!(!out.parent().unwrap().exists());
        assert_eq!(shard_bytes("5GiB")?, 5 << 30);
        assert!(
            Args::parse(&[
                pack.display().to_string(),
                "--out".into(),
                "--dry-run".into()
            ])
            .is_err()
        );
        for flags in [
            vec!["--pad-uniform", "32"],
            vec!["--pad-uniform", "99"],
            vec!["--pad-uniform", "160"],
            vec!["--pad-uniform", "128", "--format", "m3tis-bundle"],
            vec!["--shard-bytes", "100"],
        ] {
            assert!(export(&pack, &out, &flags).is_err());
        }
        let alias = tmp.path().join("alias");
        symlink(ckpt, &alias)?;
        for invalid in [
            ckpt.to_path_buf(),
            ckpt.join("child"),
            alias.join("new/sub"),
            tmp.path().to_path_buf(),
        ] {
            assert!(
                export(&pack, &invalid, &["--force"])
                    .unwrap_err()
                    .to_string()
                    .contains("separate")
            );
        }
        let other = tmp.path().join("other.m3tis");
        fs::copy(&pack, &other)?;
        fs::write(
            tmp.path().join("other.m3tis.src"),
            serde_json::json!({"source_dir":ckpt}).to_string(),
        )?;
        fs::create_dir_all(&out)?;
        fs::write(out.join("notes.txt"), "keep")?;
        assert!(export(&other, &out, &[]).is_err());
        export(&other, &out, &["--force", "--format", "m3tis-bundle"])?;
        assert_eq!(fs::read_to_string(out.join("notes.txt"))?, "keep");
        assert_eq!(exl3_pack::check_pack(&out)?, Some(out.join(PACK_NAME)));
        assert_eq!(SafetensorsIndex::open_dir(&out)?.tensors.len(), 1);
        fs::write(out.join("README.md"), "old card")?;
        export(&other, &out, &["--force", "--format", "m3tis-bundle"])?;
        assert!(fs::read_to_string(out.join("README.md"))?.contains("REAP++"));
        assert_eq!(fs::read_to_string(out.join("notes.txt"))?, "keep");
        fs::remove_file(out.join("README.md"))?;
        symlink(ckpt.join("params.json"), out.join("README.md"))?;
        assert!(export(&pack, &out, &["--force", "--format", "m3tis-bundle"]).is_err());
        assert_eq!(fs::read_to_string(ckpt.join("params.json"))?, MISTRAL);
        Ok(())
    }

    #[test]
    fn rejects_tombstones_and_nan_scales_without_publishing() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), MISTRAL)?;
        let out = tmp.path().join("hf");
        let tomb = pack.with_file_name("tomb.m3tis");
        PackCatalog::write_pruned_copy(&pack, &tomb, &[false, true, true, true], None)?;
        assert!(
            export(&tomb, &out, &["--dry-run"])
                .unwrap_err()
                .to_string()
                .contains("tombstone")
        );
        let last = PackCatalog::open(&pack)?.entries.last().unwrap().components[2];
        File::options()
            .write(true)
            .open(&pack)?
            .write_all_at(&[255], last.offset + last.len as u64 - 1)?;
        for flags in [
            vec![],
            vec!["--pad-uniform", "128"],
            vec!["--format", "m3tis-bundle"],
        ] {
            let err = export(&pack, &out, &flags).unwrap_err().to_string();
            assert!(err.contains("0xFF"), "{err}");
            assert!(!out.exists());
            assert_eq!(fs::read_dir(tmp.path())?.count(), 1);
        }
        Ok(())
    }

    #[test]
    fn converted_mxfp4_under_mxfp8_config_requires_bundle() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), V41)?;
        let cfg = V41.replace(
            r#""quant_method": "fp8""#,
            r#""quant_method": "modelopt","quant_algo":"MXFP8""#,
        );
        fs::write(pack.with_file_name("config.json"), &cfg)?;
        let source = pack.with_file_name("dense.safetensors");
        let dense = [TensorMeta {
            name: "dense".into(),
            dtype: "BF16".into(),
            shape: vec![2],
            nbytes: 4,
        }];
        let mut w = SafetensorsShardWriter::create(&source, &dense, None)?;
        w.write_tensor_bytes(&[10; 4])?;
        w.finish()?;
        let out = tmp.path().join("hf");
        assert!(
            export(&pack, &out, &[])
                .unwrap_err()
                .to_string()
                .contains("m3tis-bundle")
        );
        export(&pack, &out, &["--format", "m3tis-bundle"])?;
        assert_eq!(fs::read_to_string(out.join("config.json"))?, cfg);
        assert_eq!(exl3_pack::check_pack(&out)?, Some(out.join(PACK_NAME)));
        Ok(())
    }

    #[test]
    fn companion_and_cross_device_copy() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), V41)?;
        let mut cfg: Value = serde_json::from_str(V41)?;
        let text = &mut cfg["text_config"];
        text["num_nextn_predict_layers"] = 6.into();
        text["dspark_block_size"] = 5.into();
        text["dspark_markov_rank"] = 64.into();
        text["dspark_target_layer_ids"] = serde_json::json!([1, 4, 5]);
        text["dspark_noise_token_id"] = 125.into();
        fs::write(pack.with_file_name("config.json"), cfg.to_string())?;
        let companion = pack.with_file_name(DSPARK_PACK_NAME);
        fs::copy(&pack, &companion)?;
        let base = tempfile::tempdir_in(std::env::current_exe()?.parent().unwrap())?;
        let out = base.path().join("bundle");
        export(&pack, &out, &["--format", "m3tis-bundle"])?;
        for name in [PACK_NAME, DSPARK_PACK_NAME] {
            assert_eq!(
                fs::read(out.join(name))?,
                fs::read(pack.with_file_name(name))?
            );
        }
        assert_eq!(exl3_pack::check_pack(&out)?, Some(out.join(PACK_NAME)));
        fs::write(companion, "broken")?;
        assert!(
            export(
                &pack,
                &base.path().join("dry"),
                &["--format", "m3tis-bundle", "--dry-run"]
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn rejects_inconsistent_widths_and_qat_alignment() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), ERNIE)?;
        let out = tmp.path().join("ernie");
        export(&pack, &out, &[])?;
        let index = SafetensorsIndex::open_dir(&out)?;
        let prefix = "model.layers.1.block_sparse_moe.experts.0.w3";
        // Keep both byte counts valid, but make the w3 width disagree with w1.
        for (suffix, shape) in [("weight", [64, 16]), ("weight_scale_inv", [64, 1])] {
            let name = format!("{prefix}.{suffix}");
            let path = &index.shards[index.get(&name)?.shard_idx];
            let mut bytes = fs::read(path)?;
            let n = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
            let mut header: Value = serde_json::from_slice(&bytes[8..8 + n])?;
            header[&name]["shape"] = serde_json::json!(shape);
            let new = serde_json::to_vec(&header)?;
            bytes[8..8 + n].fill(b' ');
            bytes[8..8 + new.len()].copy_from_slice(&new);
            fs::write(path, bytes)?;
        }
        let err = crate::cmd_pack(&[out.display().to_string()])
            .unwrap_err()
            .to_string();
        assert!(err.contains(prefix) && err.contains("shape"), "{err}");
        assert!(!out.join(PACK_NAME).exists());

        let tmp = tempfile::tempdir()?;
        let pack = fixture(tmp.path(), V41)?;
        let out = tmp.path().join("qat");
        export(&pack, &out, &[])?;
        let mut cfg: Value = serde_json::from_str(MX8)?;
        cfg["quantization_config"] =
            serde_json::json!({"quant_method":"fp8","weight_block_size":[128,128]});
        fs::write(out.join("config.json"), cfg.to_string())?;
        let err = crate::cmd_pack(&[out.display().to_string()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("multiple of 128"), "{err}");
        assert!(!out.join(PACK_NAME).exists());
        Ok(())
    }
}
