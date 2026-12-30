//! Resident pinned-Host-RAM EXL3 Hadamard scale bank (`suh`/`svh`) + per-VRAM-slot mirror.
//!
//! For GLM-5.3-Flash (42 MoE layers x 288 experts = 12,096 experts, dims=4096, inter=2048):
//! - All 6 fp16 scale tables across the entire 320B model occupy only ~425 MiB of pinned Host RAM!
//! - Mirroring active VRAM slots (`vram_slots <= 600`) takes only ~21 MiB of GPU VRAM, eliminating
//!   67% of NVMe IOPS (3 cold trellis reads instead of 9 per expert!).

use m3tis_cuda::{CuDevicePtr, CudaContext, DeviceBuf, PinnedHostBuf, Stream};
use m3tis_format::safetensors::SafetensorsIndex;
use m3tis_format::{Exl3BlockMap, exl3_ref::copy_exl3_scale_blocks};
use std::sync::Arc;

/// `[suh_g, suh_u, svh_g, svh_u, suh_d, svh_d]`
pub const NUM_SCALES: usize = 6;
/// Double-buffered streaming prefill scale ring slots (`2 x 8` experts = 576 KiB VRAM).
pub const PF_SCALE_SLOTS: usize = 16;

pub struct Exl3HostScales {
    dims: usize,
    inter: usize,
    strides: [usize; NUM_SCALES],
    ram: [PinnedHostBuf; NUM_SCALES],
}

pub struct Exl3ScaleBank {
    pub dims: usize,
    pub inter: usize,
    pub vram_slots: usize,
    pub strides: [usize; NUM_SCALES], // byte length per expert for each scale
    ram: [PinnedHostBuf; NUM_SCALES],
    vram: [DeviceBuf; NUM_SCALES],
    pf_vram: [DeviceBuf; NUM_SCALES],
    slot_owner: Vec<i32>, // [vram_slots] global expert key currently mirrored in VRAM slot
}

impl Exl3ScaleBank {
    /// Allocate scale bank for `total_experts` (pinned RAM) and `vram_slots` (VRAM).
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        total_experts: usize,
        vram_slots: usize,
        dims: usize,
        inter: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Exl3HostScales::alloc(ctx, total_experts, dims, inter)?.with_vram(ctx, vram_slots)?)
    }

    pub fn load_expert_from_safetensors(
        &mut self,
        st: &SafetensorsIndex,
        prefix: &str,
        model_layer: usize,
        local_expert: usize,
        global_key: usize,
    ) -> std::io::Result<()> {
        self.load_expert_masked(st, prefix, model_layer, local_expert, global_key, None, &mut [])
    }

    /// Allocate with map.kept_inter and reuse one orig_inter * 2 byte scratch across experts.
    pub fn load_expert_masked(
        &mut self,
        st: &SafetensorsIndex,
        prefix: &str,
        model_layer: usize,
        local_expert: usize,
        global_key: usize,
        map: Option<&Exl3BlockMap>,
        scratch: &mut [u8],
    ) -> std::io::Result<()> {
        load_expert_scales(
            self.ram.each_mut().map(PinnedHostBuf::as_mut_slice),
            self.strides, st, prefix, model_layer, local_expert, global_key, map, scratch,
        )
    }

    /// Load an expert of a ragged pack, `inter_e` wide (`0` for a tombstone, which has no tensors). Its
    /// `inter`-sized scales are stored compactly and padded with zeros to the bank's stride.
    pub fn load_expert_ragged(
        &mut self,
        st: &SafetensorsIndex,
        prefix: &str,
        model_layer: usize,
        local_expert: usize,
        global_key: usize,
        inter_e: usize,
    ) -> std::io::Result<()> {
        load_ragged_scales(
            self.ram.each_mut().map(PinnedHostBuf::as_mut_slice),
            self.strides, st, prefix, model_layer, local_expert, global_key, inter_e,
        )
    }
}

impl Exl3HostScales {
    pub fn alloc(
        ctx: &Arc<CudaContext>,
        total_experts: usize,
        dims: usize,
        inter: usize,
    ) -> m3tis_cuda::Result<Self> {
        let strides = [
            dims * 2,  // suh_g
            dims * 2,  // suh_u
            inter * 2, // svh_g
            inter * 2, // svh_u
            inter * 2, // suh_d
            dims * 2,  // svh_d
        ];
        let ram = [
            ctx.alloc_pinned(total_experts * strides[0])?,
            ctx.alloc_pinned(total_experts * strides[1])?,
            ctx.alloc_pinned(total_experts * strides[2])?,
            ctx.alloc_pinned(total_experts * strides[3])?,
            ctx.alloc_pinned(total_experts * strides[4])?,
            ctx.alloc_pinned(total_experts * strides[5])?,
        ];
        Ok(Self {
            dims,
            inter,
            strides,
            ram,
        })
    }

    pub fn with_vram(
        self,
        ctx: &Arc<CudaContext>,
        vram_slots: usize,
    ) -> m3tis_cuda::Result<Exl3ScaleBank> {
        let Self {
            dims,
            inter,
            strides,
            ram,
        } = self;
        let vram = [
            ctx.alloc_device(vram_slots * strides[0])?,
            ctx.alloc_device(vram_slots * strides[1])?,
            ctx.alloc_device(vram_slots * strides[2])?,
            ctx.alloc_device(vram_slots * strides[3])?,
            ctx.alloc_device(vram_slots * strides[4])?,
            ctx.alloc_device(vram_slots * strides[5])?,
        ];
        let pf_vram = [
            ctx.alloc_device(PF_SCALE_SLOTS * strides[0])?,
            ctx.alloc_device(PF_SCALE_SLOTS * strides[1])?,
            ctx.alloc_device(PF_SCALE_SLOTS * strides[2])?,
            ctx.alloc_device(PF_SCALE_SLOTS * strides[3])?,
            ctx.alloc_device(PF_SCALE_SLOTS * strides[4])?,
            ctx.alloc_device(PF_SCALE_SLOTS * strides[5])?,
        ];
        Ok(Exl3ScaleBank {
            dims,
            inter,
            vram_slots,
            strides,
            ram,
            vram,
            pf_vram,
            slot_owner: vec![-1; vram_slots],
        })
    }

    /// Load one expert's 6 scale tensors (`suh`/`svh` for gate/up/down) from safetensors into pinned RAM.
    pub fn load_expert_from_safetensors(
        &mut self,
        st: &SafetensorsIndex,
        prefix: &str,
        model_layer: usize,
        local_expert: usize,
        global_key: usize,
    ) -> std::io::Result<()> {
        load_expert_scales(
            self.ram.each_mut().map(PinnedHostBuf::as_mut_slice),
            self.strides,
            st,
            prefix,
            model_layer,
            local_expert,
            global_key, None, &mut [],
        )
    }

    pub fn load_expert_masked(
        &mut self,
        st: &SafetensorsIndex,
        prefix: &str,
        model_layer: usize,
        local_expert: usize,
        global_key: usize,
        map: &Exl3BlockMap,
        scratch: &mut [u8],
    ) -> std::io::Result<()> {
        load_expert_scales(
            self.ram.each_mut().map(PinnedHostBuf::as_mut_slice),
            self.strides,
            st,
            prefix,
            model_layer,
            local_expert,
            global_key,
            Some(map),
            scratch,
        )
    }

    pub fn ram_slice(&self, idx: usize) -> &[u8] {
        self.ram[idx].as_slice()
    }

    pub fn ram_slice_mut(&mut self, idx: usize) -> &mut [u8] {
        self.ram[idx].as_mut_slice()
    }
}

fn scale_names(prefix: &str, model_layer: usize, local_expert: usize) -> [String; NUM_SCALES] {
    ["gate_proj.suh", "up_proj.suh", "gate_proj.svh", "up_proj.svh", "down_proj.suh", "down_proj.svh"]
        .map(|name| format!("{prefix}layers.{model_layer}.mlp.experts.{local_expert}.{name}"))
}

fn load_ragged_scales(
    ram: [&mut [u8]; NUM_SCALES],
    strides: [usize; NUM_SCALES],
    st: &SafetensorsIndex,
    prefix: &str,
    model_layer: usize,
    local_expert: usize,
    global_key: usize,
    inter_e: usize,
) -> std::io::Result<()> {
    let names = scale_names(prefix, model_layer, local_expert);
    for (s, (bank, stride)) in ram.into_iter().zip(strides).enumerate() {
        let slot = &mut bank[global_key * stride..][..stride];
        slot.fill(0);
        if inter_e == 0 {
            continue;
        }
        let len = if (2..=4).contains(&s) { inter_e * 2 } else { stride };
        let stored = st.get(&names[s])?.nbytes;
        if len > stride || stored != len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{}: {stored} bytes, an expert {inter_e} wide needs {len} of at most {stride}", names[s]),
            ));
        }
        st.read_into(&names[s], &mut slot[..len])?;
    }
    Ok(())
}

fn load_expert_scales(
    ram: [&mut [u8]; NUM_SCALES],
    strides: [usize; NUM_SCALES],
    st: &SafetensorsIndex,
    prefix: &str,
    model_layer: usize,
    local_expert: usize,
    global_key: usize,
    map: Option<&Exl3BlockMap>,
    scratch: &mut [u8],
) -> std::io::Result<()> {
    let names = scale_names(prefix, model_layer, local_expert);
    for s in 0..NUM_SCALES {
        let stride = strides[s];
        let off = global_key * stride;
        let dst = &mut ram[s][off..off + stride];
        match map {
            Some(m) if m.mask(global_key) == 0 => dst.fill(0),
            Some(m) if (2..=4).contains(&s) => {
                if stride != m.kept_inter * 2 || scratch.len() != m.orig_inter * 2 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "EXL3 scale geometry mismatch"));
                }
                st.read_into(&names[s], scratch)?;
                copy_exl3_scale_blocks(scratch, m.orig_inter, m.mask(global_key), dst);
            }
            _ => st.read_into(&names[s], dst)?,
        }
    }
    Ok(())
}

impl Exl3ScaleBank {
    fn scale_copy(
        &self,
        component: usize,
        key: usize,
        slot: usize,
    ) -> (CuDevicePtr, *const u8, usize) {
        let stride = self.strides[component];
        let src = unsafe { self.ram[component].as_ptr().add(key * stride) };
        (self.vram[component].at(slot * stride), src, stride)
    }

    /// Upload all three trellises and their scales to a leased next-layer slot.
    pub(crate) fn stage_expert(
        &mut self,
        stream: &Stream,
        key: usize,
        slot: usize,
        trellises: [(CuDevicePtr, *const u8, usize); 3],
    ) -> Result<(), m3tis_cuda::CudaError> {
        if self.slot_owner[slot] == key as i32 {
            return unsafe { stream.htod_batch(trellises) };
        }
        let copies: [_; 3 + NUM_SCALES] = std::array::from_fn(|i| {
            if i < 3 {
                trellises[i]
            } else {
                self.scale_copy(i - 3, key, slot)
            }
        });
        // A fallback can enqueue a prefix before returning a driver error.
        // Reassign the slot only after all six scales have been submitted.
        self.slot_owner[slot] = -1;
        unsafe {
            stream.htod_batch(copies)?;
        }
        self.slot_owner[slot] = key as i32;
        Ok(())
    }

    /// Asynchronously mirror scales into `vram_slot` for `global_key` if not already mirrored there.
    pub fn sync_slot_async(
        &mut self,
        copy_stream: &Stream,
        global_key: usize,
        vram_slot: usize,
    ) -> Result<bool, m3tis_cuda::CudaError> {
        if self.slot_owner[vram_slot] == global_key as i32 {
            return Ok(false);
        }
        self.slot_owner[vram_slot] = -1;
        for s in 0..NUM_SCALES {
            let (dst, src, stride) = self.scale_copy(s, global_key, vram_slot);
            unsafe {
                copy_stream.htod_async(dst, src, stride)?;
            }
        }
        self.slot_owner[vram_slot] = global_key as i32;
        Ok(true)
    }

    #[inline]
    pub fn slot_owner_key(&self, vram_slot: usize) -> Option<usize> {
        let k = self.slot_owner.get(vram_slot).copied().unwrap_or(-1);
        (k >= 0).then_some(k as usize)
    }

    #[inline]
    pub fn vram_ptr(&self, idx: usize) -> CuDevicePtr {
        self.vram[idx].ptr()
    }

    #[inline]
    pub fn pf_vram_ptr(&self, idx: usize) -> CuDevicePtr {
        self.pf_vram[idx].ptr()
    }

    /// Asynchronously copy all 6 scales of `global_key` into dedicated prefill streaming ring `stage_slot` (`0..PF_SCALE_SLOTS`).
    pub fn pf_copy_slot_async(
        &self,
        copy_stream: &Stream,
        global_key: usize,
        stage_slot: usize,
    ) -> Result<(), m3tis_cuda::CudaError> {
        debug_assert!(stage_slot < PF_SCALE_SLOTS);
        for s in 0..NUM_SCALES {
            let stride = self.strides[s];
            let src = unsafe { self.ram[s].as_ptr().add(global_key * stride) };
            let dst = self.pf_vram[s].at(stage_slot * stride);
            unsafe {
                copy_stream.htod_async(dst, src, stride)?;
            }
        }
        Ok(())
    }

    #[inline]
    pub fn ram_scale_ptr(&self, idx: usize, global_key: usize) -> *const u16 {
        let stride = self.strides[idx];
        let off = global_key * stride;
        unsafe { self.ram[idx].as_ptr().add(off) as *const u16 }
    }

    pub fn ram_scale_u16(&self, idx: usize, global_key: usize) -> Vec<u16> {
        let stride = self.strides[idx];
        let off = global_key * stride;
        let bytes = &self.ram[idx].as_slice()[off..off + stride];
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[inline]
    pub fn ram_slice(&self, idx: usize) -> &[u8] {
        self.ram[idx].as_slice()
    }

    /// Full mutable byte slice for one host-resident scale slab (`idx` in `0..NUM_SCALES`),
    /// used for bulk sequential hydration (e.g., `M3TISWGT` weight cache). Clears VRAM mirrors.
    pub fn ram_slice_mut(&mut self, idx: usize) -> &mut [u8] {
        self.slot_owner.fill(-1);
        self.ram[idx].as_mut_slice()
    }

    /// Mutable byte slice for one expert's host-resident scale tensor (`idx` in `0..NUM_SCALES`).
    /// Invalidates any active VRAM mirror for `global_key` so subsequent syncs re-upload fresh bytes.
    /// Forms the mutable slice strictly over `global_key`'s byte range without aliasing other experts.
    ///
    /// # Safety
    /// Caller must ensure no asynchronous GPU transfer (`sync_slot_async` / `pf_copy_slot_async`)
    /// or host CPU job (`ram_scale_ptr`) is concurrently reading `global_key`'s pinned scale bytes.
    pub unsafe fn ram_scale_mut(&mut self, idx: usize, global_key: usize) -> &mut [u8] {
        let stride = self.strides[idx];
        let off = global_key
            .checked_mul(stride)
            .expect("scale offset overflow");
        assert!(
            off.checked_add(stride)
                .is_some_and(|end| end <= self.ram[idx].len()),
            "scale index out of bounds: idx={idx}, global_key={global_key}"
        );
        for owner in &mut self.slot_owner {
            if *owner == global_key as i32 {
                *owner = -1;
            }
        }
        unsafe { std::slice::from_raw_parts_mut(self.ram[idx].as_mut_ptr().add(off), stride) }
    }
}

#[test]
fn exl3_block_scales_from_safetensors() -> std::io::Result<()> {
    use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta};
    let path =
        std::env::temp_dir().join(format!("m3tis-scales-{}.safetensors", std::process::id()));
    let map = Exl3BlockMap {
        layers: 1,
        experts_per_layer: 2,
        orig_inter: 512,
        kept_inter: 256,
        masks: vec![0, 0b1010],
    };
    let names = [
        "gate_proj.suh",
        "up_proj.suh",
        "gate_proj.svh",
        "up_proj.svh",
        "down_proj.suh",
        "down_proj.svh",
    ];
    let sizes = [128, 128, 512, 512, 512, 128];
    let meta: Vec<_> = names
        .iter()
        .zip(sizes)
        .map(|(name, n)| TensorMeta {
            name: format!("model.layers.3.mlp.experts.1.{name}"),
            dtype: "F16".into(),
            shape: vec![n],
            nbytes: n as u64 * 2,
        })
        .collect();
    let mut writer = SafetensorsShardWriter::create(&path, &meta, None)?;
    let raw: [Vec<u8>; 6] = std::array::from_fn(|i| {
        (0..sizes[i])
            .flat_map(|j| ((i * 1024 + j) as u16).to_le_bytes())
            .collect()
    });
    for bytes in &raw {
        writer.write_tensor_bytes(bytes)?;
    }
    writer.finish()?;
    let index = SafetensorsIndex::open_file(&path)?;
    let strides = [256, 256, 512, 512, 512, 256];
    let mut banks = strides.map(|n| vec![0xff; n * 2]);
    let mut scratch = vec![0; 1024];
    for (width, len) in [(512, 1022), (256, 1024)] {
        let mut invalid = strides;
        invalid[2] = width;
        let err = load_expert_scales(
            banks.each_mut().map(Vec::as_mut_slice),
            invalid,
            &index,
            "model.",
            3,
            1,
            1,
            Some(&map),
            &mut scratch[..len],
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
    for key in 0..2 {
        load_expert_scales(
            banks.each_mut().map(Vec::as_mut_slice),
            strides,
            &index,
            "model.",
            3,
            key,
            key,
            Some(&map),
            &mut scratch,
        )?;
    }
    for i in 0..6 {
        let (dead, live) = banks[i].split_at(strides[i]);
        assert!(dead.iter().all(|&b| b == 0));
        if (2..=4).contains(&i) {
            assert_eq!(live, [&raw[i][256..512], &raw[i][768..]].concat());
        } else {
            assert_eq!(live, raw[i]);
        }
    }
    std::fs::remove_file(path)
}

#[test]
fn ragged_scales_are_compact_on_disk_and_padded_in_ram() -> std::io::Result<()> {
    use m3tis_format::safetensors_write::{SafetensorsShardWriter, TensorMeta};
    let path =
        std::env::temp_dir().join(format!("m3tis-ragged-scales-{}.safetensors", std::process::id()));
    let (dims, inter) = (128, 1024);
    let widths = [0, 256, 512, 1024];
    let sizes = |w: usize| [dims, dims, w, w, w, dims];
    let raw = |key: usize, s: usize| -> Vec<u8> {
        (0..sizes(widths[key])[s]).flat_map(|i| ((key << 14 | s << 11 | i) as u16 | 1).to_le_bytes()).collect()
    };
    // The tombstone has no tensors.
    let stored: Vec<_> = (1..widths.len()).flat_map(|key| (0..NUM_SCALES).map(move |s| (key, s))).collect();
    let meta: Vec<_> = stored
        .iter()
        .map(|&(key, s)| TensorMeta {
            name: scale_names("model.", 3, key)[s].clone(),
            dtype: "F16".into(),
            shape: vec![sizes(widths[key])[s]],
            nbytes: sizes(widths[key])[s] as u64 * 2,
        })
        .collect();
    let mut writer = SafetensorsShardWriter::create(&path, &meta, None)?;
    for &(key, s) in &stored {
        writer.write_tensor_bytes(&raw(key, s))?;
    }
    writer.finish()?;
    let index = SafetensorsIndex::open_file(&path)?;

    let strides = sizes(inter).map(|n| n * 2);
    let mut banks = strides.map(|n| vec![0xff; n * widths.len()]);
    let mut load = |key: usize, inter_e: usize| {
        load_ragged_scales(banks.each_mut().map(Vec::as_mut_slice), strides, &index, "model.", 3, key, key, inter_e)
    };
    // A shard that disagrees with the pack, either way, and an expert wider than the bank.
    for (key, inter_e) in [(1, 512), (2, 256), (3, 768), (3, 1280)] {
        assert_eq!(load(key, inter_e).unwrap_err().kind(), std::io::ErrorKind::InvalidData, "{key} {inter_e}");
    }
    assert_eq!(load(0, 256).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    for (key, &w) in widths.iter().enumerate() {
        load(key, w)?;
    }
    for (key, &w) in widths.iter().enumerate() {
        for s in 0..NUM_SCALES {
            let (scales, pad) = banks[s][key * strides[s]..][..strides[s]].split_at(if w == 0 { 0 } else { raw(key, s).len() });
            assert!(w == 0 || scales == raw(key, s), "expert {key} scale {s}");
            assert!(pad.iter().all(|&b| b == 0), "expert {key} scale {s}");
        }
    }
    std::fs::remove_file(path)
}
