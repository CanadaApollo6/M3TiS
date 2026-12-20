//! MoE Address-Block precision guardrail (`arXiv:2611.01909`, *"Do You Even Need Attention?"*).
//!
//! Hybrid GDN + Attention MoE models concentrate long-context associative indexing inside
//! two fragile depth bands:
//! - **Encode band**: Layer 0 (initial embedding/routing projection into recurrent & MoE streams).
//! - **Address band**: Mid-to-late depth (~60%–85% of model depth, e.g. GDN blocks `G6–G8` /
//!   `L24..=34` in 40-layer 35B-A3B and `G8–G12` / `L32..=51` in 64-layer 27B).
//!
//! Quantizing routed MoE experts in these layers down to 2-bit (or shrinking their recurrent
//! state below FP32) causes disproportionate long-context retrieval collapse. This guardrail
//! identifies the protected layer indices so mixed-bitwidth packers (`m3tis pack-v2`) pin all
//! experts in Encode + Address layers at full hot precision and `/health` surfaces the policy.

/// Precision protection policy for Encode + mid-late Address layers of hybrid/MoE models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoEAddressGuardrail {
    num_layers: usize,
    protected_layers: Vec<usize>,
}

impl MoEAddressGuardrail {
    /// Construct the default Encode + Address precision guardrail for a model of depth `num_layers`.
    ///
    /// Presets grounded in `arXiv:2611.01909`:
    /// - `40` layers (Qwen3.5-35B-A3B / Ornith-35B 3:1 hybrid MoE): `L0` + `L24..=34` (`G6–G8`).
    /// - `64` layers (Qwen3.5/3.8-27B 3:1 hybrid): `L0` + `L32..=51` (`G8–G12`).
    /// - General `num_layers >= 4`: `L0` + `[floor(0.60 * L) ..= floor(0.85 * L).min(L - 1)]`.
    /// - `1..4` layers: `L0` only; `0` layers: empty.
    pub fn for_num_layers(num_layers: usize) -> Self {
        if num_layers == 0 {
            return Self {
                num_layers: 0,
                protected_layers: Vec::new(),
            };
        }
        let mut layers = vec![0usize];
        match num_layers {
            1..=3 => {}
            40 => layers.extend(24..=34),
            64 => layers.extend(32..=51),
            n => {
                let start = (n * 3) / 5;
                let end = ((n * 17) / 20).min(n - 1);
                if start <= end {
                    layers.extend(start..=end);
                }
            }
        }
        layers.sort_unstable();
        layers.dedup();
        Self {
            num_layers,
            protected_layers: layers,
        }
    }

    /// Construct an explicitly disabled guardrail (zero protected layers).
    pub fn disabled(num_layers: usize) -> Self {
        Self {
            num_layers,
            protected_layers: Vec::new(),
        }
    }

    /// Add additional layer indices (`< num_layers`) to the protected set.
    pub fn with_extra_protected_layers(mut self, extra: &[usize]) -> Self {
        for &idx in extra {
            if idx < self.num_layers {
                self.protected_layers.push(idx);
            }
        }
        self.protected_layers.sort_unstable();
        self.protected_layers.dedup();
        self
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn protected_layers(&self) -> &[usize] {
        &self.protected_layers
    }

    /// Returns `true` when routed MoE experts in `layer_idx` must stay at full hot precision
    /// (never downgraded to 2-bit cold quantization).
    #[inline]
    pub fn is_layer_protected(&self, layer_idx: usize) -> bool {
        self.protected_layers.binary_search(&layer_idx).is_ok()
    }

    /// Returns `true` when GDN / recurrent state in `layer_idx` must remain FP32.
    #[inline]
    pub fn is_recurrent_state_fp32_required(&self, layer_idx: usize) -> bool {
        self.is_layer_protected(layer_idx)
    }

    /// Return the subset of `protected_layers()` (in model-layer indices `0..num_layers`) that
    /// are actually stored above 2-bit (`k2 > 4`) in `catalog`.
    ///
    /// Model layers `< first_moe_layer` are dense prefix layers (e.g. GLM-5.3 `0..3`, ERNIE-5.5
    /// `0..1`) that do not live in the MoE expert pack and stay at full dense precision.
    /// MoE layers `>= first_moe_layer` map to pack layer `model_layer - first_moe_layer` and are
    /// reported as protected only when every expert projection in that pack layer has `k2 > 4`.
    pub fn effective_protected_layers(
        &self,
        catalog: &crate::PackCatalog,
        first_moe_layer: usize,
    ) -> Vec<usize> {
        let mut layer_has_entry = vec![false; catalog.layers];
        let mut layer_all_gt_2b = vec![true; catalog.layers];
        for entry in &catalog.entries {
            let pl = entry.layer as usize;
            if pl < catalog.layers {
                layer_has_entry[pl] = true;
                if entry.components.iter().any(|c| c.k2 <= 4) {
                    layer_all_gt_2b[pl] = false;
                }
            }
        }
        self.protected_layers
            .iter()
            .copied()
            .filter(|&model_layer| {
                if model_layer < first_moe_layer {
                    true
                } else {
                    let pl = model_layer - first_moe_layer;
                    pl < catalog.layers && layer_has_entry[pl] && layer_all_gt_2b[pl]
                }
            })
            .collect()
    }

    /// Human-readable compact summary (e.g. `"L0,L24-34 (12/40 layers)"`).
    pub fn summary_label(&self) -> String {
        if self.protected_layers.is_empty() {
            return format!("disabled (0/{} layers)", self.num_layers);
        }
        let mut ranges: Vec<String> = Vec::new();
        let mut i = 0;
        while i < self.protected_layers.len() {
            let start = self.protected_layers[i];
            let mut end = start;
            while i + 1 < self.protected_layers.len() && self.protected_layers[i + 1] == end + 1 {
                i += 1;
                end = self.protected_layers[i];
            }
            if start == end {
                ranges.push(format!("L{start}"));
            } else {
                ranges.push(format!("L{start}-{end}"));
            }
            i += 1;
        }
        format!(
            "{} ({}/{} layers)",
            ranges.join(","),
            self.protected_layers.len(),
            self.num_layers
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_40_layer_ornith_35b_protects_encode_and_g6_g8_address_band() {
        let g = MoEAddressGuardrail::for_num_layers(40);
        let expected: Vec<usize> = std::iter::once(0).chain(24..=34).collect();
        assert_eq!(g.protected_layers(), expected.as_slice());
        assert!(g.is_layer_protected(0));
        assert!(g.is_recurrent_state_fp32_required(0));
        assert!(!g.is_layer_protected(1));
        assert!(!g.is_layer_protected(23));
        for l in 24..=34 {
            assert!(g.is_layer_protected(l));
            assert!(g.is_recurrent_state_fp32_required(l));
        }
        assert!(!g.is_layer_protected(35));
        assert!(!g.is_layer_protected(39));
        assert_eq!(g.summary_label(), "L0,L24-34 (12/40 layers)");
    }

    #[test]
    fn preset_64_layer_27b_protects_encode_and_g8_g12_address_band() {
        let g = MoEAddressGuardrail::for_num_layers(64);
        let expected: Vec<usize> = std::iter::once(0).chain(32..=51).collect();
        assert_eq!(g.protected_layers(), expected.as_slice());
        assert!(g.is_layer_protected(0));
        assert!(!g.is_layer_protected(31));
        assert!(g.is_layer_protected(32));
        assert!(g.is_layer_protected(51));
        assert!(!g.is_layer_protected(52));
        assert_eq!(g.summary_label(), "L0,L32-51 (21/64 layers)");
    }

    #[test]
    fn general_and_boundary_depths_and_overrides() {
        let g0 = MoEAddressGuardrail::for_num_layers(0);
        assert!(g0.protected_layers().is_empty());
        assert!(!g0.is_layer_protected(0));
        assert_eq!(g0.summary_label(), "disabled (0/0 layers)");

        for n in 1..=3 {
            let gn = MoEAddressGuardrail::for_num_layers(n);
            assert_eq!(gn.protected_layers(), &[0]);
            assert_eq!(gn.summary_label(), format!("L0 (1/{n} layers)"));
        }

        let g4 = MoEAddressGuardrail::for_num_layers(4);
        assert_eq!(g4.protected_layers(), &[0, 2, 3]);

        let g48 = MoEAddressGuardrail::for_num_layers(48);
        let exp48: Vec<usize> = std::iter::once(0).chain(28..=40).collect();
        assert_eq!(g48.protected_layers(), exp48.as_slice());

        let g_dis = MoEAddressGuardrail::disabled(40);
        assert!(g_dis.protected_layers().is_empty());
        assert!(!g_dis.is_layer_protected(0));
        assert!(!g_dis.is_layer_protected(28));
        assert_eq!(g_dis.summary_label(), "disabled (0/40 layers)");

        let g_ext = MoEAddressGuardrail::disabled(8).with_extra_protected_layers(&[5, 2, 5, 99]);
        assert_eq!(g_ext.protected_layers(), &[2, 5]);
        assert_eq!(g_ext.summary_label(), "L2,L5 (2/8 layers)");
    }

    #[test]
    fn effective_protected_layers_reflects_actual_catalog_widths_and_dense_prefix() {
        use crate::{ComponentSpan, ExpertEntry, PackCatalog, PackVersion};

        let mk_cat = |layers: usize, e_per: usize, k2_fn: &dyn Fn(usize, usize) -> u8| {
            let mut entries = Vec::with_capacity(layers * e_per);
            for l in 0..layers {
                for e in 0..e_per {
                    let k2 = k2_fn(l, e);
                    let span = ComponentSpan {
                        offset: 4096,
                        len: 2048,
                        aligned_len: 4096,
                        k2,
                    };
                    entries.push(ExpertEntry {
                        key: l * e_per + e,
                        layer: l as u16,
                        expert: e as u16,
                        zipf_rank: 0,
                        components: [span; 3],
                    });
                }
            }
            PackCatalog {
                version: PackVersion::V2MixedZipf,
                layers,
                experts_per_layer: e_per,
                max_strides: [4096; 3],
                file_bytes: 8192,
                entries,
                pruned_provenance: None,
            }
        };

        // 40L Ornith-35B opt-out pack (all L0 & L24..=34 downgraded to 2b -> k2=4) reports empty.
        let g40 = MoEAddressGuardrail::for_num_layers(40);
        let opt_out = mk_cat(40, 2, &|l, _| if g40.is_layer_protected(l) { 4 } else { 6 });
        assert!(g40.effective_protected_layers(&opt_out, 0).is_empty());

        // Single 2-bit expert inside L24 disqualifies L24 while preserving all other protected layers.
        let partial = mk_cat(40, 2, &|l, e| if l == 24 && e == 1 { 4 } else { 6 });
        let eff = g40.effective_protected_layers(&partial, 0);
        let expected: Vec<usize> = std::iter::once(0).chain(25..=34).collect();
        assert_eq!(eff, expected);

        // 45L GLM-5.3 with 3 dense prefix layers (42 MoE pack layers):
        // model L0 is dense (<3), model L27..=38 map to pack L24..=35.
        let g45 = MoEAddressGuardrail::for_num_layers(45);
        assert_eq!(
            g45.protected_layers(),
            &[0, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38]
        );
        // Simulate a pack where pack layer 24 (model L27) was left at 2b, pack layers 25..=35 are 3b.
        let glm_misaligned = mk_cat(42, 2, &|pl, _| if (25..=35).contains(&pl) { 6 } else { 4 });
        let eff_glm = g45.effective_protected_layers(&glm_misaligned, 3);
        let expected_glm: Vec<usize> = std::iter::once(0).chain(28..=38).collect();
        assert_eq!(eff_glm, expected_glm);

        // When pack layers 24..=35 are all 3b, all of [0, 27..=38] are effectively protected.
        let glm_aligned = mk_cat(42, 2, &|pl, _| if (24..=35).contains(&pl) { 6 } else { 4 });
        assert_eq!(
            g45.effective_protected_layers(&glm_aligned, 3),
            g45.protected_layers()
        );
    }
}
