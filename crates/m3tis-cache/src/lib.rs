//! 3-Tier Residency Manager for M3TiS: VRAM <- Scan-Resistant 2Q/LFU Pinned Host RAM <- Dual-Ring NVMe.
//!
//! Key algorithmic upgrade over plain CLOCK:
//! - Tier-2 Pinned Host RAM splits slots logically (zero data copying) into:
//!   - **A1 Probation (`20%` of slots):** all cold misses, prefill scans, and speculative prefetches
//!     enter here first. A 747-token prefill scan cycles strictly through A1 and NEVER evicts the
//!     80% protected hot super-expert working set!
//!   - **Am Protected Hot Pool (`80%` of slots):** experts promote `A1 -> Am` on their 2nd demand hit
//!     (or optional Zipf seeding). Eviction inside `Am` uses frequency-decaying LFU-CLOCK.
//! - Every slot has one owner (`TieredExpertPool` on the reactor thread) and explicit `Ready` vs
//!   `Reading` state so in-flight speculative prefetches are seamlessly joined by `demand()` with
//!   ZERO duplicate NVMe reads.

use m3tis_cuda::{CudaContext, CuDevicePtr, DeviceBuf, Event, PinnedHostBuf, RouterRemapKernels, Stream};
use m3tis_format::PackCatalog;
use m3tis_io::{DirectFile, DualRingIo, ReadOp};
use std::collections::VecDeque;
use std::io;
use std::path::Path;
use std::sync::Arc;

pub mod cpu_exl3;
pub mod ddr5_kv;
pub mod kv_pool;
mod layer_lru;
pub mod layer_stream;
pub mod scales;

pub const ABSENT: i32 = -1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Scan-resistant 2Q + LFU-CLOCK (20% A1 probation, 80% Am protected hot set).
    TwoQLfu,
    /// Classic single-queue CLOCK (kept for A/B benchmarking against 2Q/LFU).
    PlainClock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueKind {
    None,
    Probation, // A1
    Protected, // Am
}

#[derive(Debug, Clone, Copy)]
pub struct Ticket {
    pub key: usize,
    pub slot: usize,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    key: Option<usize>,
    generation: u64,
    reading: bool,
    ready: bool,
    leased: bool,
    freq: u8, // saturating demand frequency (0 for untouched prefetch, 1 on 1st demand, >=2 -> Am)
    queue: QueueKind,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            key: None,
            generation: 0,
            reading: false,
            ready: false,
            leased: false,
            freq: 0,
            queue: QueueKind::None,
        }
    }
}

/// Bounded slot cache supporting both Scan-Resistant W-TinyLFU 2Q and Plain CLOCK, with explicit
/// `Ready` / `Reading` / `Leased` invariants, persistent per-key frequency history (`hist_freq`),
/// and in-flight join.
pub struct SlotCache {
    policy: EvictionPolicy,
    layer_lru: Option<layer_lru::LayerLru>,
    map: Vec<i32>,      // [num_keys] -> ready slot or ABSENT
    inflight: Vec<i32>, // [num_keys] -> reading slot or ABSENT
    slots: Vec<Slot>,
    demand_mark: Vec<bool>,
    current: Vec<usize>,
    // Persistent W-TinyLFU frequency history across ALL keys (tiny: 24 KiB for 12,096 experts!).
    // Survives A1 evictions so cyclic wide-verify scans (`rows = 4..8`) still promote super-experts into Am!
    hist_freq: Vec<u16>,
    hist_ops: u64,
    hist_decay_period: u64,
    // 2Q queues (slot indices)
    a1_fifo: VecDeque<usize>,
    am_count: usize,
    am_cap: usize,
    free_count: usize,
    hand: usize,
    pub hits: u64,
    pub evictions: u64,
    pub promotions_am: u64,
}

impl SlotCache {
    pub fn new(num_keys: usize, capacity: usize, policy: EvictionPolicy) -> Self {
        assert!(num_keys > 0 && capacity > 0);
        // 15% A1 probation scratch (covers >3x max single-layer active union) + 85% Am protected super-experts.
        let a1_target = ((capacity as f64) * 0.15).round().max(1.0) as usize;
        let am_cap = capacity.saturating_sub(a1_target);
        let hist_decay_period = (capacity as u64).saturating_mul(32).max(2048);
        Self {
            policy,
            layer_lru: None,
            map: vec![ABSENT; num_keys],
            inflight: vec![ABSENT; num_keys],
            slots: vec![Slot::default(); capacity],
            demand_mark: vec![false; num_keys],
            current: Vec::with_capacity(capacity.min(1024)),
            hist_freq: vec![0u16; num_keys],
            hist_ops: 0,
            hist_decay_period,
            a1_fifo: VecDeque::with_capacity(capacity),
            am_count: 0,
            am_cap,
            free_count: capacity,
            hand: 0,
            hits: 0,
            evictions: 0,
            promotions_am: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn map_slice(&self) -> &[i32] {
        &self.map
    }

    #[inline]
    pub fn peek(&self, key: usize) -> Option<usize> {
        let s = self.map[key];
        if s < 0 {
            return None;
        }
        let idx = s as usize;
        debug_assert!(self.slots[idx].ready && !self.slots[idx].reading && self.slots[idx].key == Some(key));
        Some(idx)
    }

    #[inline]
    pub fn pending(&self, key: usize) -> Option<Ticket> {
        let s = self.inflight[key];
        if s < 0 {
            return None;
        }
        let idx = s as usize;
        let slot = &self.slots[idx];
        debug_assert!(slot.reading && slot.key == Some(key));
        Some(Ticket {
            key,
            slot: idx,
            generation: slot.generation,
        })
    }

    /// Release leases from the previous layer's active union.
    pub fn release(&mut self) {
        for &key in &self.current {
            self.demand_mark[key] = false;
            let idx = if self.map[key] >= 0 {
                Some(self.map[key] as usize)
            } else if self.inflight[key] >= 0 {
                Some(self.inflight[key] as usize)
            } else {
                None
            };
            if let Some(i) = idx {
                self.slots[i].leased = false;
                if let Some(lru) = &mut self.layer_lru {
                    lru.touch(key, i);
                }
            }
        }
        self.current.clear();
    }

    /// Protect every key in the incoming active union BEFORE selecting any eviction victim.
    /// Also promotes A1 -> Am on 2nd demand hit under `TwoQLfu`, and leases in-flight prefetches!
    pub fn protect(&mut self, keys: &[usize]) -> io::Result<()> {
        debug_assert!(self.current.is_empty(), "must call release() before protect()");
        for &key in keys {
            if key >= self.map.len() {
                self.release();
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "expert key out of bounds"));
            }
            if !self.demand_mark[key] {
                if self.current.len() >= self.slots.len() {
                    self.release();
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        "active expert union exceeds cache capacity",
                    ));
                }
                self.demand_mark[key] = true;
                self.current.push(key);
            }
        }
        for i in 0..self.current.len() {
            let key = self.current[i];
            let hf = self.record_demand_freq(key);
            let slot_idx = if self.map[key] >= 0 {
                Some(self.map[key] as usize)
            } else if self.inflight[key] >= 0 {
                Some(self.inflight[key] as usize)
            } else {
                None
            };
            if let Some(idx) = slot_idx {
                self.slots[idx].leased = true;
                self.slots[idx].freq = self.slots[idx].freq.saturating_add(1);
                self.hits += 1;
                if self.policy == EvictionPolicy::TwoQLfu
                    && self.slots[idx].queue == QueueKind::Probation
                    && hf >= 2
                {
                    self.try_promote_to_protected(idx, hf);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn record_demand_freq(&mut self, key: usize) -> u16 {
        let v = self.hist_freq[key].saturating_add(1);
        self.hist_freq[key] = v;
        self.hist_ops += 1;
        if self.hist_ops >= self.hist_decay_period {
            self.hist_ops = 0;
            for f in &mut self.hist_freq {
                *f >>= 1;
            }
        }
        self.hist_freq[key]
    }

    /// Sample up to `SAMPLE_K` unleased Protected slots starting from `self.hand` and return the
    /// coldest one `(slot_idx, hist_freq)`. Classic Sampled-LFU / W-TinyLFU admission test!
    fn sample_coldest_protected(&mut self) -> Option<(usize, u16)> {
        const SAMPLE_K: usize = 24;
        let cap = self.slots.len();
        let mut best: Option<(usize, u16)> = None;
        let mut sampled = 0usize;
        for _ in 0..cap {
            let i = self.hand;
            self.hand = (i + 1) % cap;
            let s = &self.slots[i];
            if s.queue != QueueKind::Protected || s.reading || s.leased {
                continue;
            }
            let f = s.key.map(|k| self.hist_freq[k]).unwrap_or(0);
            if best.map_or(true, |(_, bf)| f < bf) {
                best = Some((i, f));
                if f == 0 {
                    break;
                }
            }
            sampled += 1;
            if sampled >= SAMPLE_K {
                break;
            }
        }
        best
    }

    /// W-TinyLFU promotion gate: admit `slot_idx` (`cand_freq >= 2`) into `Am` if `Am` has room OR
    /// if `cand_freq` strictly beats the coldest sampled Protected victim (demoting that victim to `A1`).
    fn try_promote_to_protected(&mut self, slot_idx: usize, cand_freq: u16) -> bool {
        if self.am_cap == 0 {
            return false;
        }
        if self.am_count >= self.am_cap {
            if let Some((demote, victim_freq)) = self.sample_coldest_protected() {
                if cand_freq <= victim_freq {
                    return false;
                }
                self.slots[demote].queue = QueueKind::Probation;
                self.am_count -= 1;
                self.a1_fifo.push_back(demote);
            } else {
                return false;
            }
        }
        self.slots[slot_idx].queue = QueueKind::Protected;
        self.am_count += 1;
        self.promotions_am += 1;
        true
    }

    #[inline]
    pub fn current_keys(&self) -> &[usize] {
        &self.current
    }

    /// Clear all cached slot entries while preserving `hist_freq` (Zipf prior) and counters.
    /// Used between Step-1 VRAM prewarm and Step-2 Exclusive Tier-2 RAM prewarm so Step-1 VRAM
    /// duplicates never lock `A_m` slots in Tier-2 RAM!
    pub fn clear_entries_keep_freq(&mut self) {
        if let Some(lru) = &mut self.layer_lru {
            lru.clear();
        }
        for s in &mut self.slots {
            *s = Slot::default();
        }
        self.map.fill(ABSENT);
        self.inflight.fill(ABSENT);
        self.demand_mark.fill(false);
        self.current.clear();
        self.a1_fifo.clear();
        self.am_count = 0;
        self.free_count = self.slots.len();
        self.hand = 0;
    }

    #[inline]
    pub fn free_slots(&self) -> usize {
        self.free_count
    }

    /// Explicitly remove a ready, non-leased key from the cache, returning its now-free slot index.
    pub fn evict_key(&mut self, key: usize) -> Option<usize> {
        let s_idx = self.map[key];
        if s_idx < 0 {
            return None;
        }
        let idx = s_idx as usize;
        let s = &mut self.slots[idx];
        if s.reading || s.leased {
            return None;
        }
        if let Some(lru) = &mut self.layer_lru {
            lru.remove(key, idx);
        }
        self.map[key] = ABSENT;
        if s.queue == QueueKind::Protected {
            self.am_count = self.am_count.saturating_sub(1);
        }
        let next_gen = s.generation.wrapping_add(1);
        *s = Slot {
            generation: next_gen,
            ..Slot::default()
        };
        self.free_count += 1;
        Some(idx)
    }

    /// Frequency-dominant sampled-LFU reservation: ONLY evicts a non-leased slot if a sampled victim
    /// has strictly fewer `expert_hits` than `in_hits` (or if a free slot exists). Eliminates cyclic
    /// thrashing and DtoH churn once the hot working set converges!
    pub fn reserve_if_hotter(
        &mut self,
        key: usize,
        in_hits: u64,
        expert_hits: &[u64],
    ) -> io::Result<Option<(Ticket, Option<usize>)>> {
        if self.layer_lru.is_some() || key >= self.map.len() || !self.demand_mark[key] {
            return Ok(None);
        }
        if self.peek(key).is_some() || self.pending(key).is_some() {
            return Ok(None);
        }
        let cap = self.slots.len();
        let mut best_slot: Option<usize> = None;
        let mut best_hits: u64 = u64::MAX;
        let samples = cap.min(96);
        let step = 37usize;
        for _ in 0..samples {
            let i = self.hand;
            self.hand = (self.hand + step) % cap;
            let s = &self.slots[i];
            if s.reading || s.leased {
                continue;
            }
            if s.key.is_none() {
                best_slot = Some(i);
                best_hits = 0;
                break;
            }
            let k = s.key.unwrap();
            let kh = expert_hits.get(k).copied().unwrap_or(0);
            if kh < best_hits {
                best_hits = kh;
                best_slot = Some(i);
                if kh == 0 {
                    break;
                }
            }
        }
        let Some(victim) = best_slot else {
            return Ok(None);
        };
        if self.slots[victim].key.is_some() && best_hits >= in_hits {
            return Ok(None);
        }
        let old_key = self.slots[victim].key;
        let old_queue = self.slots[victim].queue;
        if let Some(ok) = old_key {
            self.map[ok] = ABSENT;
            self.evictions += 1;
        } else {
            self.free_count = self.free_count.saturating_sub(1);
        }
        if old_queue == QueueKind::Protected {
            self.am_count = self.am_count.saturating_sub(1);
        }
        let gen_next = self.slots[victim].generation.wrapping_add(1);
        self.slots[victim] = Slot {
            key: Some(key),
            generation: gen_next,
            reading: true,
            ready: false,
            leased: self.demand_mark[key],
            freq: 1,
            queue: QueueKind::Protected,
        };
        self.am_count += 1;
        self.inflight[key] = victim as i32;
        Ok(Some((
            Ticket {
                key,
                slot: victim,
                generation: gen_next,
            },
            old_key,
        )))
    }

    /// Reserve a slot for `key`. Returns `Ok(None)` if `key` is already `Ready` OR already
    /// in-flight (`Reading`) — preventing duplicate NVMe reads!
    pub fn reserve(&mut self, key: usize, is_prefetch: bool) -> io::Result<Option<Ticket>> {
        Ok(self.reserve_evict(key, is_prefetch)?.map(|(t, _)| t))
    }

    /// Same as `reserve`, also returning any evicted `old_key` so outer split caches stay synchronized.
    pub fn reserve_evict(&mut self, key: usize, is_prefetch: bool) -> io::Result<Option<(Ticket, Option<usize>)>> {
        if key >= self.map.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid key"));
        }
        if !is_prefetch && !self.demand_mark[key] {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "unprotected demand"));
        }
        if self.peek(key).is_some() || self.pending(key).is_some() {
            return Ok(None);
        }

        let victim = self.select_victim(key, is_prefetch).ok_or_else(|| {
            io::Error::new(io::ErrorKind::WouldBlock, "no evictable cache slot available")
        })?;

        Ok(Some(self.reserve_slot(key, is_prefetch, victim)))
    }

    fn reserve_slot(&mut self, key: usize, is_prefetch: bool, victim: usize) -> (Ticket, Option<usize>) {
        let old_key = self.slots[victim].key;
        if let Some(lru) = &mut self.layer_lru {
            if let Some(old) = old_key {
                lru.remove(old, victim);
            }
            lru.touch(key, victim);
        }
        let old_queue = self.slots[victim].queue;
        if let Some(ok) = old_key {
            self.map[ok] = ABSENT;
            self.evictions += 1;
        } else {
            self.free_count = self.free_count.saturating_sub(1);
        }
        if old_queue == QueueKind::Protected {
            self.am_count = self.am_count.saturating_sub(1);
        }

        let gen_next = self.slots[victim].generation.wrapping_add(1);
        let init_freq = if is_prefetch { 0 } else { 1 };
        let queue = match self.policy {
            EvictionPolicy::TwoQLfu => QueueKind::Probation,
            EvictionPolicy::PlainClock => QueueKind::None,
        };
        self.slots[victim] = Slot {
            key: Some(key),
            generation: gen_next,
            reading: true,
            ready: false,
            leased: self.demand_mark[key],
            freq: init_freq,
            queue,
        };
        if queue == QueueKind::Probation {
            let hf = self.hist_freq[key];
            if !is_prefetch && hf >= 2 && self.try_promote_to_protected(victim, hf) {
                // Directly admitted to Am via W-TinyLFU persistent frequency history!
            } else {
                self.a1_fifo.push_back(victim);
            }
        }
        self.inflight[key] = victim as i32;
        (
            Ticket {
                key,
                slot: victim,
                generation: gen_next,
            },
            old_key,
        )
    }

    fn select_victim(&mut self, key: usize, is_prefetch: bool) -> Option<usize> {
        let cap = self.slots.len();
        // 1. Always grab any empty free slot first.
        if self.free_count > 0 {
            for _ in 0..cap {
                let i = self.hand;
                self.hand = (i + 1) % cap;
                let s = &self.slots[i];
                if s.key.is_none() && !s.reading && !s.leased {
                    return Some(i);
                }
            }
        }
        if let Some(lru) = &self.layer_lru {
            return lru.victim(key, self.current.len(), &self.slots);
        }

        match self.policy {
            EvictionPolicy::PlainClock => {
                let sweeps = if is_prefetch { 1 } else { 4 };
                for _ in 0..(cap * sweeps) {
                    let i = self.hand;
                    self.hand = (i + 1) % cap;
                    let s = &mut self.slots[i];
                    if s.reading || s.leased {
                        continue;
                    }
                    if s.freq > 0 {
                        if !is_prefetch {
                            s.freq -= 1;
                        }
                        continue;
                    }
                    return Some(i);
                }
                None
            }
            EvictionPolicy::TwoQLfu => {
                // 2. Evict strictly from A1 Probation FIFO first! Keeps Am hot super-experts 100% shielded
                // against one-shot prefill scans and speculative prefetch misses.
                let qlen = self.a1_fifo.len();
                for _ in 0..qlen {
                    if let Some(idx) = self.a1_fifo.pop_front() {
                        let s = &self.slots[idx];
                        if s.queue != QueueKind::Probation {
                            // Already promoted to Am; drop stale FIFO handle.
                            continue;
                        }
                        if s.reading || s.leased {
                            self.a1_fifo.push_back(idx);
                            continue;
                        }
                        return Some(idx);
                    }
                }
                // 3. Fallback: only if A1 has no evictable slot (and never let speculative prefetch evict hot Am!)
                if is_prefetch {
                    return None;
                }
                self.pick_protected_victim(false)
            }
        }
    }

    fn pick_protected_victim(&mut self, only_protected: bool) -> Option<usize> {
        let cap = self.slots.len();
        // LFU-CLOCK over Protected slots: decay freq by half per pass so hot super-experts survive.
        for pass in 0..9 {
            for _ in 0..cap {
                let i = self.hand;
                self.hand = (i + 1) % cap;
                let s = &mut self.slots[i];
                if s.reading || s.leased {
                    continue;
                }
                if only_protected && s.queue != QueueKind::Protected {
                    continue;
                }
                if s.freq == 0 || pass == 8 {
                    return Some(i);
                }
                s.freq >>= 1;
            }
        }
        None
    }

    pub fn publish(&mut self, ticket: Ticket) -> io::Result<()> {
        let s = &mut self.slots[ticket.slot];
        if s.key != Some(ticket.key) || s.generation != ticket.generation || !s.reading {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "stale cache ticket"));
        }
        self.inflight[ticket.key] = ABSENT;
        s.reading = false;
        s.ready = true;
        self.map[ticket.key] = ticket.slot as i32;
        Ok(())
    }

    pub fn abort(&mut self, ticket: Ticket) -> io::Result<()> {
        let s = &mut self.slots[ticket.slot];
        if s.key != Some(ticket.key) || s.generation != ticket.generation || !s.reading {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "stale cache ticket"));
        }
        if let Some(lru) = &mut self.layer_lru {
            lru.remove(ticket.key, ticket.slot);
        }
        self.inflight[ticket.key] = ABSENT;
        if s.queue == QueueKind::Protected {
            self.am_count = self.am_count.saturating_sub(1);
        }
        *s = Slot {
            generation: s.generation,
            ..Slot::default()
        };
        self.free_count += 1;
        Ok(())
    }

    pub fn protected_count(&self) -> usize {
        self.layer_lru.as_ref().map_or(self.am_count, |lru| lru.pinned_count())
    }

    /// Seed persistent W-TinyLFU `hist_freq` prior for keys matching `mask` (or all keys if `None`).
    pub fn seed_zipf_prior_filtered(&mut self, ranks: &[u32], mask: Option<&[bool]>, want_mask: bool) {
        if self.policy != EvictionPolicy::TwoQLfu || ranks.len() != self.hist_freq.len() {
            return;
        }
        let mut eligible: Vec<(u32, usize)> = ranks
            .iter()
            .enumerate()
            .filter(|&(k, _)| mask.map_or(true, |m| m[k] == want_mask))
            .map(|(k, &r)| (r, k))
            .collect();
        eligible.sort_unstable_by_key(|&(r, k)| (r, k));
        let take = self.am_cap.min(eligible.len());
        for &(_, key) in &eligible[..take] {
            self.hist_freq[key] = self.hist_freq[key].max(2);
        }
    }

    pub fn seed_zipf_prior(&mut self, ranks: &[u32]) {
        self.seed_zipf_prior_filtered(ranks, None, false);
    }

    #[inline]
    pub fn hist_freq(&self, key: usize) -> u16 {
        self.hist_freq[key]
    }

    /// Promote a pre-warmed resident key into Protected (`Am`) at soft baseline frequency `2`
    /// (NEVER inflating to 4!) so active session experts touched >=3 times immediately win `Am` admission!
    pub fn promote_prewarm_soft(&mut self, key: usize) {
        if key >= self.map.len() {
            return;
        }
        let slot = self.map[key];
        if slot < 0 {
            return;
        }
        let sidx = slot as usize;
        if self.hist_freq[key] < 2 {
            self.hist_freq[key] = 2;
        }
        let s = &mut self.slots[sidx];
        s.freq = s.freq.max(1);
        if self.policy == EvictionPolicy::TwoQLfu && s.queue == QueueKind::Probation {
            self.try_promote_to_protected(sidx, 2);
        }
    }

    /// Record a VRAM hit without acquiring a lease (used by zero-sync WarpZeroSync to keep W-TinyLFU hot!).
    pub fn touch_hit(&mut self, key: usize) {
        if key >= self.map.len() {
            return;
        }
        let slot = self.map[key];
        if slot < 0 {
            return;
        }
        let sidx = slot as usize;
        self.hist_freq[key] = self.hist_freq[key].saturating_add(1).min(255);
        let hf = self.hist_freq[key];
        let s = &mut self.slots[sidx];
        s.freq = s.freq.saturating_add(1).min(255);
        if self.policy == EvictionPolicy::TwoQLfu && s.queue == QueueKind::Probation && hf >= 2 {
            self.try_promote_to_protected(sidx, hf);
        }
    }

    #[cfg(debug_assertions)]
    pub fn assert_invariants(&self) {
        let mut ready_cnt = 0usize;
        let mut reading_cnt = 0usize;
        for (idx, s) in self.slots.iter().enumerate() {
            assert!(!(s.ready && s.reading));
            if let Some(k) = s.key {
                if s.ready {
                    assert_eq!(self.map[k], idx as i32);
                    assert_eq!(self.inflight[k], ABSENT);
                    ready_cnt += 1;
                } else if s.reading {
                    assert_eq!(self.inflight[k], idx as i32);
                    assert_eq!(self.map[k], ABSENT);
                    reading_cnt += 1;
                }
            }
        }
        let map_cnt = self.map.iter().filter(|&&v| v >= 0).count();
        let inf_cnt = self.inflight.iter().filter(|&&v| v >= 0).count();
        assert_eq!(ready_cnt, map_cnt);
        assert_eq!(reading_cnt, inf_cnt);
    }
}

/// Dual-partition compact slot cache for mixed-bitwidth `.m3tis` v2 packs (`hot` 3b slots `0..hot_cap`
/// + `cold` 2b slots `hot_cap..hot_cap+cold_cap`), eliminating 33% dead padding on 2b experts AND
/// physically isolating hot super-experts from cold tail evictions! For uniform v1 packs, `cold` is `None`.
pub struct SplitSlotCache {
    hot: SlotCache,
    cold: Option<SlotCache>,
    is_cold: Vec<bool>,
    hot_cap: usize,
    map: Vec<i32>,
    current: Vec<usize>,
    hot_tmp: Vec<usize>,
    cold_tmp: Vec<usize>,
}

impl SplitSlotCache {
    pub fn new(
        num_keys: usize,
        hot_cap: usize,
        cold_cap: usize,
        is_cold: Vec<bool>,
        policy: EvictionPolicy,
    ) -> Self {
        assert_eq!(is_cold.len(), num_keys);
        let hot = SlotCache::new(num_keys, hot_cap, policy);
        let cold = if cold_cap > 0 {
            Some(SlotCache::new(num_keys, cold_cap, policy))
        } else {
            None
        };
        Self {
            hot,
            cold,
            is_cold,
            hot_cap,
            map: vec![ABSENT; num_keys],
            current: Vec::with_capacity((hot_cap + cold_cap).min(1024)),
            hot_tmp: Vec::with_capacity(hot_cap.min(512)),
            cold_tmp: Vec::with_capacity(cold_cap.min(512)),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.hot_cap + self.cold.as_ref().map_or(0, |c| c.capacity())
    }

    #[inline]
    pub fn hot_capacity(&self) -> usize {
        self.hot_cap
    }

    #[inline]
    pub fn cold_capacity(&self) -> usize {
        self.cold.as_ref().map_or(0, |c| c.capacity())
    }

    #[inline]
    pub fn map_slice(&self) -> &[i32] {
        &self.map
    }

    #[inline]
    pub fn current_keys(&self) -> &[usize] {
        &self.current
    }

    #[inline]
    pub fn protected_count(&self) -> usize {
        self.hot.protected_count() + self.cold.as_ref().map_or(0, |c| c.protected_count())
    }

    #[inline]
    pub fn hist_freq(&self, key: usize) -> u16 {
        if self.cold.is_some() && self.is_cold[key] {
            self.cold.as_ref().unwrap().hist_freq(key)
        } else {
            self.hot.hist_freq(key)
        }
    }

    #[inline]
    pub fn peek(&self, key: usize) -> Option<usize> {
        let s = self.map[key];
        if s < 0 { None } else { Some(s as usize) }
    }

    #[inline]
    pub fn promote_prewarm_soft(&mut self, key: usize) {
        if self.cold.is_some() && self.is_cold[key] {
            self.cold.as_mut().unwrap().promote_prewarm_soft(key);
        } else {
            self.hot.promote_prewarm_soft(key);
        }
    }

    pub fn touch_hit(&mut self, key: usize) {
        if self.cold.is_some() && self.is_cold[key] {
            self.cold.as_mut().unwrap().touch_hit(key);
        } else {
            self.hot.touch_hit(key);
        }
    }

    #[inline]
    pub fn pending(&self, key: usize) -> Option<Ticket> {
        if self.cold.is_some() && self.is_cold[key] {
            self.cold.as_ref().unwrap().pending(key).map(|t| Ticket {
                key: t.key,
                slot: self.hot_cap + t.slot,
                generation: t.generation,
            })
        } else {
            self.hot.pending(key)
        }
    }

    pub fn release(&mut self) {
        self.hot.release();
        if let Some(c) = self.cold.as_mut() {
            c.release();
        }
        self.current.clear();
    }

    pub fn protect(&mut self, keys: &[usize]) -> io::Result<()> {
        self.hot_tmp.clear();
        self.cold_tmp.clear();
        self.current.clear();
        let has_cold = self.cold.is_some();
        for &k in keys {
            if has_cold && self.is_cold[k] {
                self.cold_tmp.push(k);
            } else {
                self.hot_tmp.push(k);
            }
        }
        if !self.hot_tmp.is_empty() {
            self.hot.protect(&self.hot_tmp)?;
            self.current.extend_from_slice(self.hot.current_keys());
        }
        if let Some(c) = self.cold.as_mut() {
            if !self.cold_tmp.is_empty() {
                if let Err(e) = c.protect(&self.cold_tmp) {
                    self.hot.release();
                    self.current.clear();
                    return Err(e);
                }
                self.current.extend_from_slice(c.current_keys());
            }
        }
        Ok(())
    }

    #[inline]
    pub fn has_free_slot_for(&self, key: usize) -> bool {
        if self.cold.is_some() && self.is_cold[key] {
            self.cold.as_ref().unwrap().free_slots() > 0
        } else {
            self.hot.free_slots() > 0
        }
    }

    pub fn evict_key(&mut self, key: usize) -> Option<usize> {
        let res = if self.cold.is_some() && self.is_cold[key] {
            self.cold.as_mut().unwrap().evict_key(key).map(|s| self.hot_cap + s)
        } else {
            self.hot.evict_key(key)
        };
        if res.is_some() {
            self.map[key] = ABSENT;
        }
        res
    }

    /// Exchange only the ready source being promoted. Its H2D completes before
    /// a writeback can overwrite the same host slot. Normal lease release still
    /// clears the source's demand mark. Other readers keep their original slots.
    fn reserve_writeback(&mut self, source: usize, displaced: usize) -> io::Result<Option<Ticket>> {
        let split = self.cold.is_some();
        if (split && self.is_cold[source] != self.is_cold[displaced])
            || self.peek(displaced).is_some() || self.pending(displaced).is_some()
        {
            return Ok(None);
        }
        let (cache, offset) = match &mut self.cold {
            Some(cold) if self.is_cold[source] => (cold, self.hot_cap),
            _ => (&mut self.hot, 0),
        };
        let slot = cache.peek(source).ok_or_else(|| io::Error::other("missing prefill DMA source"))?;
        // Only a source exclusively leased by the current staging call reaches here.
        if !cache.demand_mark[source] || !cache.slots[slot].leased {
            return Err(io::Error::other("unprotected prefill DMA source"));
        }
        cache.slots[slot].leased = false;
        let removed = cache.evict_key(source);
        debug_assert_eq!(removed, Some(slot));
        let (ticket, evicted) = cache.reserve_slot(displaced, true, slot);
        debug_assert!(evicted.is_none());
        self.map[source] = ABSENT;
        Ok(Some(Ticket { slot: ticket.slot + offset, ..ticket }))
    }

    pub fn reserve_if_hotter(
        &mut self,
        key: usize,
        in_hits: u64,
        expert_hits: &[u64],
    ) -> io::Result<Option<(Ticket, Option<usize>)>> {
        if self.cold.is_some() && self.is_cold[key] {
            let c = self.cold.as_mut().unwrap();
            if let Some((t, evicted)) = c.reserve_if_hotter(key, in_hits, expert_hits)? {
                if let Some(ok) = evicted {
                    self.map[ok] = ABSENT;
                }
                Ok(Some((
                    Ticket {
                        key: t.key,
                        slot: self.hot_cap + t.slot,
                        generation: t.generation,
                    },
                    evicted,
                )))
            } else {
                Ok(None)
            }
        } else if let Some((t, evicted)) = self.hot.reserve_if_hotter(key, in_hits, expert_hits)? {
            if let Some(ok) = evicted {
                self.map[ok] = ABSENT;
            }
            Ok(Some((t, evicted)))
        } else {
            Ok(None)
        }
    }

    pub fn reserve_evict(&mut self, key: usize, is_prefetch: bool) -> io::Result<Option<(Ticket, Option<usize>)>> {
        if self.cold.is_some() && self.is_cold[key] {
            let c = self.cold.as_mut().unwrap();
            if let Some((t, evicted)) = c.reserve_evict(key, is_prefetch)? {
                if let Some(ok) = evicted {
                    self.map[ok] = ABSENT;
                }
                Ok(Some((
                    Ticket {
                        key: t.key,
                        slot: self.hot_cap + t.slot,
                        generation: t.generation,
                    },
                    evicted,
                )))
            } else {
                Ok(None)
            }
        } else if let Some((t, evicted)) = self.hot.reserve_evict(key, is_prefetch)? {
            if let Some(ok) = evicted {
                self.map[ok] = ABSENT;
            }
            Ok(Some((t, evicted)))
        } else {
            Ok(None)
        }
    }

    pub fn reserve(&mut self, key: usize, is_prefetch: bool) -> io::Result<Option<Ticket>> {
        Ok(self.reserve_evict(key, is_prefetch)?.map(|(t, _)| t))
    }

    pub fn publish(&mut self, ticket: Ticket) -> io::Result<()> {
        if self.cold.is_some() && self.is_cold[ticket.key] {
            let local = Ticket {
                key: ticket.key,
                slot: ticket.slot - self.hot_cap,
                generation: ticket.generation,
            };
            self.cold.as_mut().unwrap().publish(local)?;
        } else {
            self.hot.publish(ticket)?;
        }
        self.map[ticket.key] = ticket.slot as i32;
        Ok(())
    }

    pub fn abort(&mut self, ticket: Ticket) -> io::Result<()> {
        if self.cold.is_some() && self.is_cold[ticket.key] {
            let local = Ticket {
                key: ticket.key,
                slot: ticket.slot - self.hot_cap,
                generation: ticket.generation,
            };
            self.cold.as_mut().unwrap().abort(local)?;
        } else {
            self.hot.abort(ticket)?;
        }
        Ok(())
    }

    pub fn seed_zipf_prior(&mut self, ranks: &[u32]) {
        if self.cold.is_some() {
            self.hot.seed_zipf_prior_filtered(ranks, Some(&self.is_cold), false);
            self.cold
                .as_mut()
                .unwrap()
                .seed_zipf_prior_filtered(ranks, Some(&self.is_cold), true);
        } else {
            self.hot.seed_zipf_prior(ranks);
        }
    }

    pub fn clear_entries_keep_freq(&mut self) {
        self.hot.clear_entries_keep_freq();
        if let Some(c) = self.cold.as_mut() {
            c.clear_entries_keep_freq();
        }
        self.map.fill(ABSENT);
        self.current.clear();
    }

    #[cfg(debug_assertions)]
    pub fn assert_invariants(&self) {
        self.hot.assert_invariants();
        if let Some(c) = self.cold.as_ref() {
            c.assert_invariants();
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PoolStats {
    pub vram_hits: u64,
    pub vram_misses: u64,
    pub ram_hits: u64,
    pub cpu_hits: u64,
    pub disk_misses: u64,
    pub nvme_tail_skipped: u64,
    pub spec_submitted: u64,
    pub spec_hits: u64,
    pub spec_ready_early: u64,
    pub htod_bytes: u64,
    pub disk_bytes: u64,
}

const MAX_SPEC_INFLIGHT: usize = 8; // 8 experts * 3 projs = 24 SQEs
const PREWARM_BATCH_SLOTS: usize = 16;
/// Double-buffered streaming prefill ring (`2 x 8 = 16` experts): zero cache eviction, full NVMe+PCIe+GPU overlap!
pub const PF_WAVE_SLOTS: usize = 8;
pub const PF_RING_BUFS: usize = 2;
pub const PF_STAGE_SLOTS: usize = PF_WAVE_SLOTS * PF_RING_BUFS;

fn classify_cold_experts(
    strides: impl Iterator<Item = [usize; 3]> + Clone,
    hot_strides: [usize; 3],
) -> (Vec<bool>, [usize; 3]) {
    let mut is_cold: Vec<_> = strides
        .clone()
        .map(|widths| widths[0] > 0 && (0..3).all(|p| widths[p] < hot_strides[p]))
        .collect();
    if !is_cold.iter().any(|&cold| cold) {
        // Some mixed layouts share one projection width across every expert.
        let max_sum = strides
            .clone()
            .filter(|w| w[0] > 0)
            .map(|widths| widths.iter().sum::<usize>())
            .max()
            .unwrap_or(0);
        for (cold, widths) in is_cold.iter_mut().zip(strides.clone()) {
            *cold = widths[0] > 0 && widths.iter().sum::<usize>() < max_sum;
        }
    }
    let mut cold_strides = [0; 3];
    let mut live_count = 0usize;
    let mut cold_count = 0usize;
    for (cold, widths) in is_cold.iter().zip(strides) {
        if widths[0] > 0 {
            live_count += 1;
        }
        if *cold {
            cold_count += 1;
            for p in 0..3 {
                cold_strides[p] = cold_strides[p].max(widths[p]);
            }
        }
    }
    // Per-projection maxima can come from different experts and erase the savings.
    if cold_count == 0
        || cold_count == live_count
        || cold_strides.iter().sum::<usize>() >= hot_strides.iter().sum()
    {
        is_cold.fill(false);
        cold_strides = [0; 3];
    }
    (is_cold, cold_strides)
}

/// Optimal continuous-width cold-slab threshold selector for pruned `V4Mxfp4` packs.
/// Picks the size threshold maximizing saved slot bytes across all compact live experts.
fn classify_cold_experts_mxfp4(
    strides: impl Iterator<Item = [usize; 3]>,
    hot_strides: [usize; 3],
) -> (Vec<bool>, [usize; 3]) {
    let all: Vec<[usize; 3]> = strides.collect();
    let hot_sum: usize = hot_strides.iter().sum();
    let live_count = all.iter().filter(|w| w[0] > 0).count();
    if live_count == 0 || hot_sum == 0 {
        return (vec![false; all.len()], [0; 3]);
    }
    let mut distinct_sums: Vec<usize> = all
        .iter()
        .filter(|w| w[0] > 0)
        .map(|w| w.iter().sum::<usize>())
        .filter(|&s| s < hot_sum)
        .collect();
    distinct_sums.sort_unstable();
    distinct_sums.dedup();
    if distinct_sums.is_empty() {
        return (vec![false; all.len()], [0; 3]);
    }
    let mut best_gain = 0u128;
    let mut best_thresh = 0usize;
    let mut best_cold = [0usize; 3];
    for &thresh in &distinct_sums {
        let mut count = 0usize;
        let mut cmax = [0usize; 3];
        for w in &all {
            if w[0] > 0 && w.iter().sum::<usize>() <= thresh {
                count += 1;
                for p in 0..3 {
                    cmax[p] = cmax[p].max(w[p]);
                }
            }
        }
        let csum: usize = cmax.iter().sum();
        if count == 0
            || count == live_count
            || csum >= hot_sum
            || (0..3).any(|p| cmax[p] > hot_strides[p])
        {
            continue;
        }
        let gain = (count as u128) * ((hot_sum - csum) as u128);
        if gain > best_gain {
            best_gain = gain;
            best_thresh = thresh;
            best_cold = cmax;
        }
    }
    if best_gain == 0 {
        return (vec![false; all.len()], [0; 3]);
    }
    let is_cold = all
        .iter()
        .map(|w| w[0] > 0 && w.iter().sum::<usize>() <= best_thresh)
        .collect();
    (is_cold, best_cold)
}

#[derive(Clone, Copy)]
enum SlotMode {
    LayerWide,
    ProportionalMxfp4,
    LayerLru(usize),
    Bounded(usize),
}

#[derive(Debug, PartialEq, Eq)]
struct ExpertSlotBudget {
    vram: (usize, usize),
    ram: (usize, usize),
    pin_first: bool,
    keep_hot_in_ram: bool,
}

fn bounded_slab_bytes(
    raw_bytes: usize,
    hot_per_exp: usize,
    cold_per_exp: usize,
    tier: &str,
) -> io::Result<usize> {
    let stage = PF_STAGE_SLOTS * hot_per_exp;
    let minimum = stage + hot_per_exp + cold_per_exp;
    if raw_bytes < minimum {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "bounded expert cache minimum required {tier} is {minimum} bytes ({:.1} MiB), got {:.1} MiB",
                minimum as f64 / (1 << 20) as f64,
                raw_bytes as f64 / (1 << 20) as f64,
            ),
        ));
    }
    Ok(raw_bytes - stage)
}

fn fit_split_slots(
    (hot, cold): (usize, usize),
    (hot_bytes, cold_bytes): (usize, usize),
    budget: usize,
    width: usize,
    cold_keys: usize,
) -> (usize, usize) {
    if hot * hot_bytes + cold * cold_bytes <= budget {
        return (hot, cold);
    }
    // Bound the hot working set and leave room for cold keys even below the preferred minima.
    let hot = hot.min(width.max(1)).min((budget / 2 / hot_bytes).max(1));
    let cold = ((budget - hot * hot_bytes) / cold_bytes).min(cold_keys);
    (hot, cold)
}

fn budget_expert_slots(
    hot_by_layer: &[usize],
    cold_by_layer: &[usize],
    hot_per_exp: usize,
    cold_per_exp: usize,
    vram_bytes: usize,
    ram_bytes: usize,
    mode: SlotMode,
) -> ExpertSlotBudget {
    let hot_keys: usize = hot_by_layer.iter().sum();
    let cold_keys: usize = cold_by_layer.iter().sum();
    let max_hot_layer = hot_by_layer.iter().copied().max().unwrap();
    let max_cold_layer = cold_by_layer.iter().copied().max().unwrap();
    let layer_lru = matches!(mode, SlotMode::LayerLru(_));
    let pin_hot = hot_by_layer[0];
    let pin_cold = cold_by_layer[0];
    let pinned_hot_min = pin_hot + hot_by_layer.iter().skip(1).max().copied().unwrap_or(0);
    let pinned_cold_min = pin_cold + cold_by_layer.iter().skip(1).max().copied().unwrap_or(0);
    let pin_first =
        layer_lru && vram_bytes >= pinned_hot_min * hot_per_exp + pinned_cold_min * cold_per_exp;
    if cold_keys == 0 {
        let (min_vram, min_ram) = if matches!(mode, SlotMode::Bounded(_)) {
            (1, 1)
        } else {
            (16.min(hot_keys), (max_hot_layer + MAX_SPEC_INFLIGHT).max(32).min(hot_keys))
        };
        return ExpertSlotBudget {
            vram: (
                (vram_bytes / hot_per_exp).clamp(min_vram, hot_keys),
                0,
            ),
            ram: ((ram_bytes / hot_per_exp).clamp(min_ram, hot_keys), 0),
            pin_first,
            keep_hot_in_ram: false,
        };
    }

    if matches!(mode, SlotMode::ProportionalMxfp4) {
        let hot_all_bytes = hot_keys * hot_per_exp;
        let cold_all_bytes = cold_keys * cold_per_exp;
        let total_all = hot_all_bytes + cold_all_bytes;
        let min_vh = 16.min(hot_keys);
        let min_vc = 16.min(cold_keys);
        let (vh, vc) = if vram_bytes >= total_all {
            (hot_keys, cold_keys)
        } else {
            let eff_min_vc = min_vc.min((vram_bytes / 2 / cold_per_exp).max(1)).min(cold_keys);
            let max_vh = (vram_bytes.saturating_sub(eff_min_vc * cold_per_exp) / hot_per_exp)
                .min(hot_keys);
            let eff_min_vh = min_vh.min(max_vh).max(1.min(hot_keys));
            let target_vh = ((vram_bytes as u128 * hot_all_bytes as u128)
                / total_all.max(1) as u128) as usize
                / hot_per_exp;
            let mut vh = target_vh.clamp(eff_min_vh, max_vh.max(eff_min_vh));
            let rem_for_cold = vram_bytes.saturating_sub(vh * hot_per_exp);
            let mut vc = (rem_for_cold / cold_per_exp).clamp(eff_min_vc, cold_keys);
            // Redistribute any leftover bytes if one class saturated before consuming its share.
            let rem = vram_bytes.saturating_sub(vh * hot_per_exp + vc * cold_per_exp);
            if vh < hot_keys && rem >= hot_per_exp {
                vh = (vh + rem / hot_per_exp).min(hot_keys);
            }
            let rem = vram_bytes.saturating_sub(vh * hot_per_exp + vc * cold_per_exp);
            if vc < cold_keys && rem >= cold_per_exp {
                vc = (vc + rem / cold_per_exp).min(cold_keys);
            }
            (vh, vc)
        };

        let min_rh = (16 + MAX_SPEC_INFLIGHT).min(hot_keys);
        let min_rc = (16 + MAX_SPEC_INFLIGHT).min(cold_keys);
        let (rh, rc) = if ram_bytes >= total_all {
            (hot_keys, cold_keys)
        } else {
            // Fill coverage outside VRAM first, then back evictable VRAM weights proportionally.
            let hot_left = (hot_keys - vh) * hot_per_exp;
            let cold_left = (cold_keys - vc) * cold_per_exp;
            let uncovered = hot_left + cold_left;
            let hot_target_bytes = if ram_bytes <= uncovered {
                (ram_bytes as u128 * hot_left as u128 / uncovered.max(1) as u128) as usize
            } else {
                let back = total_all - uncovered;
                hot_left
                    + ((ram_bytes - uncovered) as u128 * (vh * hot_per_exp) as u128
                        / back.max(1) as u128) as usize
            };
            let max_rh = (ram_bytes.saturating_sub(min_rc * cold_per_exp) / hot_per_exp)
                .min(hot_keys);
            let mut rh = (hot_target_bytes / hot_per_exp).clamp(min_rh, max_rh.max(min_rh));
            let rem_for_cold = ram_bytes.saturating_sub(rh * hot_per_exp);
            let mut rc = (rem_for_cold / cold_per_exp).clamp(min_rc, cold_keys);
            let rem = ram_bytes.saturating_sub(rh * hot_per_exp + rc * cold_per_exp);
            if rh < hot_keys && rem >= hot_per_exp {
                rh = (rh + rem / hot_per_exp).min(hot_keys);
            }
            let rem = ram_bytes.saturating_sub(rh * hot_per_exp + rc * cold_per_exp);
            if rc < cold_keys && rem >= cold_per_exp {
                rc = (rc + rem / cold_per_exp).min(cold_keys);
            }
            (rh, rc)
        };
        return ExpertSlotBudget {
            vram: (vh, vc),
            ram: (rh, rc),
            pin_first: false,
            keep_hot_in_ram: false,
        };
    }

    let min_vc = max_cold_layer.max(16).min(cold_keys);
    let min_rc = (max_cold_layer + MAX_SPEC_INFLIGHT).max(32).min(cold_keys);
    let hot_all_bytes = hot_keys * hot_per_exp;
    let cold_all_bytes = cold_keys * cold_per_exp;
    let bounded_hot = match mode {
        SlotMode::Bounded(width) => Some(width.max(PREWARM_BATCH_SLOTS).min(hot_keys)),
        _ => None,
    };
    // A small class can take a disproportionate share of VRAM. Only reduce its
    // residency when the caller bounds its leases and RAM can back every hot key.
    let favor_cold = bounded_hot.is_some_and(|width| {
        hot_keys * 20 < hot_keys + cold_keys
            && max_hot_layer * hot_per_exp > vram_bytes * 15 / 100
            && vram_bytes >= width * hot_per_exp + min_vc * cold_per_exp
            && ram_bytes >= hot_all_bytes + min_rc * cold_per_exp
    });
    let min_vh = if favor_cold {
        bounded_hot.unwrap()
    } else {
        max_hot_layer.max(16).min(hot_keys)
    };
    let (min_vh, min_vc) = if pin_first {
        (pinned_hot_min.max(min_vh), pinned_cold_min.max(min_vc))
    } else {
        (min_vh, min_vc)
    };
    let hot_vram_target = if layer_lru || favor_cold {
        let first = if pin_first {
            pin_hot * hot_per_exp + pin_cold * cold_per_exp
        } else {
            0
        };
        let pinned = if pin_first { pin_hot * hot_per_exp } else { 0 };
        let left = hot_all_bytes + cold_all_bytes - first;
        pinned
            + (vram_bytes.saturating_sub(first) as f64 * (hot_all_bytes - pinned) as f64
                / left.max(1) as f64) as usize
    } else if hot_all_bytes <= (vram_bytes as f64 * 0.82) as usize {
        hot_all_bytes
    } else {
        (vram_bytes as f64 * 0.65) as usize
    };
    let max_vh = if layer_lru || favor_cold {
        (vram_bytes.saturating_sub(min_vc * cold_per_exp) / hot_per_exp).clamp(min_vh, hot_keys)
    } else {
        hot_keys
    };
    let vh = (hot_vram_target / hot_per_exp).clamp(min_vh, max_vh);
    let vc = (vram_bytes.saturating_sub(vh * hot_per_exp) / cold_per_exp).clamp(min_vc, cold_keys);

    let min_rh = (max_hot_layer + MAX_SPEC_INFLIGHT).max(32).min(hot_keys);
    let keep_hot_in_ram = favor_cold && vh < hot_keys;
    let (rh, rc) = if layer_lru {
        // Fill coverage outside VRAM first, then back evictable VRAM weights.
        let hot_left = (hot_keys - vh) * hot_per_exp;
        let cold_left = (cold_keys - vc) * cold_per_exp;
        let uncovered = hot_left + cold_left;
        let hot_back = vh.saturating_sub(if pin_first { pin_hot } else { 0 }) * hot_per_exp;
        let cold_back = vc.saturating_sub(if pin_first { pin_cold } else { 0 }) * cold_per_exp;
        let hot_target = if ram_bytes <= uncovered {
            ram_bytes as f64 * hot_left as f64 / uncovered.max(1) as f64
        } else {
            hot_left as f64
                + (ram_bytes - uncovered) as f64 * hot_back as f64
                    / (hot_back + cold_back).max(1) as f64
        };
        let useful = hot_keys
            .saturating_sub(if pin_first { pin_hot } else { 0 })
            .max(min_rh);
        let rh = (hot_target as usize / hot_per_exp).clamp(min_rh, useful);
        let rc = (ram_bytes.saturating_sub(rh * hot_per_exp) / cold_per_exp).clamp(min_rc, cold_keys);
        (rh, rc)
    } else if keep_hot_in_ram {
        let rh = hot_keys;
        let rc = (ram_bytes.saturating_sub(rh * hot_per_exp) / cold_per_exp).clamp(min_rc, cold_keys);
        (rh, rc)
    } else if let Some(width) = bounded_hot.filter(|_| vh == hot_keys) {
        // Cold-start reads land in RAM before upload. Leave slots for the active
        // demand and outstanding speculative reads, including prewarm batches.
        let rh = (width + MAX_SPEC_INFLIGHT).min(hot_keys);
        let rc = (ram_bytes.saturating_sub(rh * hot_per_exp) / cold_per_exp).clamp(min_rc, cold_keys);
        (rh, rc)
    } else {
        let uncov_hot = hot_keys.saturating_sub(vh).max(min_rh).min(hot_keys);
        let uncov_cold = cold_keys.saturating_sub(vc).max(min_rc).min(cold_keys);
        let uncov_bytes = uncov_hot
            .saturating_mul(hot_per_exp)
            .saturating_add(uncov_cold.saturating_mul(cold_per_exp));
        if matches!(mode, SlotMode::LayerWide) && ram_bytes >= uncov_bytes {
            // Full exclusive VRAM+RAM residency fits for both classes: guarantee 100% coverage
            // of uncovered hot & cold keys first, then split surplus bytes across classes that
            // actually evict from VRAM (so hot slack never starves cold below 100% or wastes RAM
            // when all hot keys already fit in VRAM).
            let surplus = ram_bytes - uncov_bytes;
            let hot_slack_cap = if vh >= hot_keys { 0 } else { hot_keys - uncov_hot };
            let want_h = if hot_slack_cap == 0 {
                0
            } else {
                (surplus / 2).max(if surplus >= hot_per_exp + cold_per_exp {
                    hot_per_exp
                } else {
                    0
                })
            };
            let extra_h = (want_h / hot_per_exp).min(hot_slack_cap);
            let mut rh = uncov_hot + extra_h;
            let rem_c = ram_bytes.saturating_sub(rh * hot_per_exp);
            let rc = (rem_c / cold_per_exp).clamp(uncov_cold, cold_keys);
            let leftover = ram_bytes.saturating_sub(rh * hot_per_exp + rc * cold_per_exp);
            if rh < hot_keys && leftover >= hot_per_exp {
                rh = (rh + leftover / hot_per_exp).min(hot_keys);
            }
            (rh, rc)
        } else {
            let useful = (hot_keys - vh + max_hot_layer).clamp(min_rh, hot_keys);
            let rh = ((ram_bytes as f64 * 0.65) as usize / hot_per_exp).clamp(min_rh, useful);
            let rc = (ram_bytes.saturating_sub(rh * hot_per_exp) / cold_per_exp).clamp(min_rc, cold_keys);
            (rh, rc)
        }
    };
    let (mut vram, mut ram) = ((vh, vc), (rh, rc));
    if let SlotMode::Bounded(width) = mode {
        let strides = (hot_per_exp, cold_per_exp);
        vram = fit_split_slots(vram, strides, vram_bytes, width, cold_keys);
        ram = fit_split_slots(ram, strides, ram_bytes, width, cold_keys);
    }
    ExpertSlotBudget {
        vram,
        ram,
        pin_first,
        keep_hot_in_ram: keep_hot_in_ram && ram.0 == hot_keys,
    }
}

struct InflightSpec {
    tickets: [Option<Ticket>; MAX_SPEC_INFLIGHT],
    expected_lens: [usize; MAX_SPEC_INFLIGHT * 3],
    count: usize,
    done_mask: u64,
    published_mask: u16,
    queued_sqes: usize,
    submitted_sqes: usize,
    completed_sqes: usize,
    poisoned: bool,
    submit_uncertain: bool,
}

impl Default for InflightSpec {
    fn default() -> Self {
        Self {
            tickets: [None; MAX_SPEC_INFLIGHT],
            expected_lens: [0; MAX_SPEC_INFLIGHT * 3],
            count: 0,
            done_mask: 0,
            published_mask: 0,
            queued_sqes: 0,
            submitted_sqes: 0,
            completed_sqes: 0,
            poisoned: false,
            submit_uncertain: false,
        }
    }
}

/// Complete 3-tier CUDA + Dual-Ring `io_uring` (`read_fixed`) + Split-Tier Compact W-TinyLFU 2Q Pool.
/// Supports both uniform v1 (`M3TISPK1`) and mixed-bitwidth v2 (`M3TISPK2`, e.g. 3b hot / 2b cold) packs
/// with tightly packed per-bitwidth VRAM & RAM slabs (zero 2b padding!) and registered fixed I/O buffers.
/// Keys in file order within each layer. The I/O worker owns the corresponding ring slots
/// until the layer has copied its candidates into the ordinary host cache.
pub struct LayerPrefetchPlan {
    keys: Vec<usize>,
    boundaries: Vec<usize>,
}

struct LayerWriteback {
    stream: Stream,
    uploaded: Vec<Event>,
    saved: Vec<Event>,
    head: usize,
}

impl LayerWriteback {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self, m3tis_cuda::CudaError> {
        let mut uploaded = Vec::with_capacity(PF_STAGE_SLOTS);
        let mut saved = Vec::with_capacity(PF_STAGE_SLOTS);
        for _ in 0..PF_STAGE_SLOTS {
            uploaded.push(ctx.event()?);
            saved.push(ctx.event()?);
        }
        Ok(Self { stream: ctx.stream()?, uploaded, saved, head: 0 })
    }
}


pub struct TieredExpertPool {
    pub catalog: PackCatalog,
    file: DirectFile,
    pub io: DualRingIo,
    pub vram_cache: SplitSlotCache,
    pub ram_cache: SplitSlotCache,
    hot_strides: [usize; 3],
    cold_strides: [usize; 3],
    vram_hot_slots: usize,
    vram_cold_slots: usize,
    ram_hot_slots: usize,
    ram_cold_slots: usize,
    keep_hot_in_ram: bool,
    vram_slabs: [DeviceBuf; 3],
    ram_slabs: [PinnedHostBuf; 3],
    // Registered io_uring fixed-buffer chunk maps (`-1` if unregistered)
    ram_hot_buf_base: [i32; 3],
    ram_hot_chunk_slots: [usize; 3],
    ram_cold_buf_base: [i32; 3],
    ram_cold_chunk_slots: [usize; 3],
    host_map: PinnedHostBuf,
    dev_map: DeviceBuf,
    h_k2: [PinnedHostBuf; 3],
    d_k2: [DeviceBuf; 3],
    is_mixed: bool,
    k2_dirty: bool,
    dev_map_dirty: bool,
    pub copy_stream: Stream,
    copy_done: Event,
    prev_compute_done: Event,
    has_prev_compute: bool,
    bg_copy_pending: bool,
    spec: InflightSpec,
    miss_buf: Vec<usize>,
    cold_buf: Vec<usize>,
    budget_buf: Vec<usize>,
    demand_jobs: Vec<Ticket>,
    demand_ops: Vec<ReadOp>,
    demand_ring_poisoned: bool,
    copy_stream_poisoned: bool,
    // Milestone 5B: Double-buffered Expert-Major Streaming Prefill Ring (zero cache eviction!)
    pf_stage_ram: [PinnedHostBuf; 3],
    pf_stage_ram_buf_idx: [i32; 3],
    pf_stage_vram: [DeviceBuf; 3],
    layer_writeback: Option<LayerWriteback>,
    pub layer_writeback_bytes: u64,
    pf_stage_ptrs: [DeviceBuf; 3],
    pf_h_k2: [[PinnedHostBuf; 3]; PF_RING_BUFS],
    pf_d_k2: [DeviceBuf; 3],
    pf_copy_done: [Event; PF_RING_BUFS],
    pf_compute_done: [Event; PF_RING_BUFS],
    pf_copy_armed: [bool; PF_RING_BUFS],
    pf_compute_armed: [bool; PF_RING_BUFS],
    pf_io_ops: Vec<ReadOp>,
    pf_io_inflight_sqes: usize,
    pf_io_inflight_experts: usize,
    // Milestone 6: Lock-free asynchronous Layer-Ahead NVMe streamer (overlaps 100% of NVMe with Attention + Dense!)
    pub ahead: Option<layer_stream::LayerAheadStreamer>,
    ahead_disk_bytes: u64,
    pub expert_hits: Vec<u64>,
    pub zipf_hits: Vec<u64>,
    pub stats: PoolStats,
}

impl TieredExpertPool {
    pub fn open(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::LayerWide, false)
    }

    /// Use smaller hot partitions when the caller bounds each cache demand.
    /// Wider prefill must stream through staging. The limit includes any combined
    /// lease of GPU keys, CPU keys, and background promotion sources.
    pub fn open_bounded(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        max_demand_keys: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::Bounded(max_demand_keys), false)
    }

    /// Use per-layer VRAM recency for Flash-Next. Preserve the physical widths of the slabs.
    pub fn open_layer_lru(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        decode_width: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_layer_lru_with_io_priority(ctx, pack_path, vram_gib, ram_gib, policy,
            want_sqpoll, decode_width, false)
    }

    pub fn open_layer_lru_with_io_priority(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        decode_width: usize,
        prioritized_io: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::LayerLru(decode_width), prioritized_io)
    }

    fn open_inner(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        slot_mode: SlotMode,
        prioritized_io: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let catalog = PackCatalog::open(pack_path)?;
        let layer_decode_width = match slot_mode {
            SlotMode::LayerLru(width) => Some(width),
            _ => None,
        };

        let total = catalog.total_experts();
        let hot_strides = catalog.max_strides;
        let hot_per_exp: usize = hot_strides.iter().sum();

        let is_native_mx = matches!(
            catalog.version,
            m3tis_format::PackVersion::V4Mxfp4 | m3tis_format::PackVersion::V5Mxfp8
        );
        let (is_cold, cold_strides) = if is_native_mx {
            classify_cold_experts_mxfp4(
                catalog.entries.iter().map(|e| e.components.map(|c| c.aligned_len)),
                hot_strides,
            )
        } else {
            classify_cold_experts(
                catalog.entries.iter().map(|e| e.components.map(|c| c.aligned_len)),
                hot_strides,
            )
        };
        let cold_per_exp = cold_strides.iter().sum();

        let pf_stage_bytes = PF_STAGE_SLOTS * hot_per_exp;
        let raw_vram_budget = (vram_gib * (1u64 << 30) as f64) as usize;
        let raw_ram_budget = (ram_gib * (1u64 << 30) as f64) as usize;
        let bounded = matches!(slot_mode, SlotMode::Bounded(_));
        let vram_bytes_budget = if bounded {
            bounded_slab_bytes(raw_vram_budget, hot_per_exp, cold_per_exp, "VRAM")?
        } else if raw_vram_budget > pf_stage_bytes * 2 {
            raw_vram_budget - pf_stage_bytes
        } else {
            raw_vram_budget
        };
        let ram_bytes_budget = if bounded {
            bounded_slab_bytes(raw_ram_budget, hot_per_exp, cold_per_exp, "RAM")?
        } else {
            raw_ram_budget
        };
        let layer_lru = layer_decode_width.is_some();
        let ahead_slots = if bounded || ram_bytes_budget < (4usize << 30) {
            0
        } else if layer_lru {
            catalog.experts_per_layer
        } else {
            layer_stream::AHEAD_RING_SLOTS
        };
        // Layer LRU reserves one whole layer. Native MXFP4 also keeps its
        // streaming buffers within the requested pinned host budget.
        let staging_bytes = if is_native_mx {
            ahead_slots * hot_per_exp + pf_stage_bytes
        } else if layer_lru {
            ahead_slots * hot_per_exp
        } else {
            0
        };
        let ram_bytes_budget = ram_bytes_budget.saturating_sub(staging_bytes);

        let epl = catalog.experts_per_layer;
        let mut cold_by_layer = vec![0usize; catalog.layers];
        let mut hot_by_layer = vec![0usize; catalog.layers];
        for (k, entry) in catalog.entries.iter().enumerate() {
            if entry.is_pruned() {
                continue;
            }
            let l = k / epl;
            if is_cold[k] {
                cold_by_layer[l] += 1;
            } else {
                hot_by_layer[l] += 1;
            }
        }
        let budget_mode = if is_native_mx && matches!(slot_mode, SlotMode::LayerWide) {
            SlotMode::ProportionalMxfp4
        } else {
            slot_mode
        };
        let ExpertSlotBudget {
            vram: (vram_hot_slots, vram_cold_slots),
            ram: (ram_hot_slots, ram_cold_slots),
            pin_first,
            keep_hot_in_ram,
        } = budget_expert_slots(
            &hot_by_layer, &cold_by_layer, hot_per_exp, cold_per_exp,
            vram_bytes_budget, ram_bytes_budget, budget_mode,
        );
        let vram_slots = vram_hot_slots + vram_cold_slots;

        let file = DirectFile::open(pack_path)?;
        let mut io = if prioritized_io {
            DualRingIo::new_prioritized(64, want_sqpoll)?
        } else {
            DualRingIo::new(64, want_sqpoll)?
        };
        let mut vram_slabs_v = Vec::with_capacity(3);
        let mut ram_slabs_v = Vec::with_capacity(3);
        for p in 0..3 {
            let vb = vram_hot_slots * hot_strides[p] + vram_cold_slots * cold_strides[p];
            let rb = ram_hot_slots * hot_strides[p] + ram_cold_slots * cold_strides[p];
            vram_slabs_v.push(ctx.alloc_device(vb)?);
            ram_slabs_v.push(ctx.alloc_pinned(rb)?);
        }
        let vram_slabs: [DeviceBuf; 3] = vram_slabs_v.try_into().ok().unwrap();
        let mut ram_slabs: [PinnedHostBuf; 3] = ram_slabs_v.try_into().ok().unwrap();

        // Allocate Milestone 5B double-buffered Expert-Major Streaming Prefill slabs (2 x 8 = 16 hot-sized slots)
        let mut pf_stage_ram_v = Vec::with_capacity(3);
        let mut pf_stage_vram_v = Vec::with_capacity(3);
        for p in 0..3 {
            let sb = PF_STAGE_SLOTS * hot_strides[p];
            pf_stage_ram_v.push(ctx.alloc_pinned(sb)?);
            pf_stage_vram_v.push(ctx.alloc_device(sb)?);
        }
        let mut pf_stage_ram: [PinnedHostBuf; 3] = pf_stage_ram_v.try_into().ok().unwrap();
        let pf_stage_vram: [DeviceBuf; 3] = pf_stage_vram_v.try_into().ok().unwrap();

        // Register pinned RAM slabs + streaming prefill bounce slabs in <= 1 GiB chunks for zero-copy io_uring read_fixed!
        const MAX_IOVEC_BYTES: usize = 1008 * 1024 * 1024; // strictly < 1 GiB, multiple of 6 MiB
        let mut reg_slices: Vec<(*mut u8, usize)> = Vec::new();
        let mut ram_hot_buf_base = [-1i32; 3];
        let mut ram_hot_chunk_slots = [1usize; 3];
        let mut ram_cold_buf_base = [-1i32; 3];
        let mut ram_cold_chunk_slots = [1usize; 3];
        let mut pf_stage_ram_buf_idx = [-1i32; 3];
        for p in 0..3 {
            let base_ptr = ram_slabs[p].as_mut_ptr();
            let h_chunk = (MAX_IOVEC_BYTES / hot_strides[p]).max(1);
            ram_hot_chunk_slots[p] = h_chunk;
            ram_hot_buf_base[p] = reg_slices.len() as i32;
            let mut s0 = 0usize;
            while s0 < ram_hot_slots {
                let ns = h_chunk.min(ram_hot_slots - s0);
                let ptr = unsafe { base_ptr.add(s0 * hot_strides[p]) };
                reg_slices.push((ptr, ns * hot_strides[p]));
                s0 += ns;
            }
            if ram_cold_slots > 0 {
                let cold_off = ram_hot_slots * hot_strides[p];
                let c_chunk = (MAX_IOVEC_BYTES / cold_strides[p]).max(1);
                ram_cold_chunk_slots[p] = c_chunk;
                ram_cold_buf_base[p] = reg_slices.len() as i32;
                let mut c0 = 0usize;
                while c0 < ram_cold_slots {
                    let ns = c_chunk.min(ram_cold_slots - c0);
                    let ptr = unsafe { base_ptr.add(cold_off + c0 * cold_strides[p]) };
                    reg_slices.push((ptr, ns * cold_strides[p]));
                    c0 += ns;
                }
            }
            pf_stage_ram_buf_idx[p] = reg_slices.len() as i32;
            reg_slices.push((pf_stage_ram[p].as_mut_ptr(), pf_stage_ram[p].len()));
        }
        let reg_ok = io.demand.register_buffers(&reg_slices).is_ok()
            && io.prefetch.register_buffers(&reg_slices).is_ok();
        if !reg_ok {
            ram_hot_buf_base = [-1; 3];
            ram_cold_buf_base = [-1; 3];
            pf_stage_ram_buf_idx = [-1; 3];
        }

        let map_bytes = total * std::mem::size_of::<i32>();
        let mut host_map = ctx.alloc_pinned(map_bytes)?;
        host_map.as_i32_mut().fill(ABSENT);
        let dev_map = ctx.alloc_device(map_bytes)?;

        // Per-slot EXL3 k2 tables (2 * bits) for gate/up/down -> hot slots prefilled with hot bits, cold with cold bits!
        let first_live_k2 = catalog
            .entries
            .iter()
            .find(|e| !e.is_pruned())
            .map(|e| e.components.map(|c| c.k2))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "pack has zero live experts"))?;
        let first_hot_k2 = catalog
            .entries
            .iter()
            .enumerate()
            .find(|&(k, e)| !e.is_pruned() && !is_cold[k])
            .map(|(_, e)| e.components.map(|c| c.k2))
            .unwrap_or(first_live_k2);
        let first_cold_k2 = catalog
            .entries
            .iter()
            .enumerate()
            .find(|&(k, e)| !e.is_pruned() && is_cold[k])
            .map(|(_, e)| e.components.map(|c| c.k2))
            .unwrap_or(first_hot_k2);
        let is_mixed = catalog.entries.iter().filter(|e| !e.is_pruned()).any(|e| {
            e.components[0].k2 != first_hot_k2[0]
                || e.components[1].k2 != first_hot_k2[1]
                || e.components[2].k2 != first_hot_k2[2]
        });
        let k2_bytes = vram_slots * std::mem::size_of::<i32>();
        let mut h_k2_vec = Vec::with_capacity(3);
        let mut d_k2_vec = Vec::with_capacity(3);
        let copy_stream = ctx.stream()?;
        for p in 0..3 {
            let mut hk = ctx.alloc_pinned(k2_bytes)?;
            {
                let sl = hk.as_i32_mut();
                sl[..vram_hot_slots].fill(first_hot_k2[p] as i32);
                sl[vram_hot_slots..vram_slots].fill(first_cold_k2[p] as i32);
            }
            let dk = ctx.alloc_device(k2_bytes)?;
            unsafe {
                copy_stream.htod_async(dk.ptr(), hk.as_ptr(), k2_bytes)?;
            }
            h_k2_vec.push(hk);
            d_k2_vec.push(dk);
        }
        let h_k2: [PinnedHostBuf; 3] = h_k2_vec.try_into().ok().unwrap();
        let d_k2: [DeviceBuf; 3] = d_k2_vec.try_into().ok().unwrap();

        copy_stream.memset_d32_async(dev_map.ptr(), ABSENT as u32, total)?;
        copy_stream.synchronize()?;

        let copy_done = ctx.event()?;
        let prev_compute_done = ctx.event()?;

        // Pre-populate streaming prefill VRAM pointer tables & per-buffer k2 metadata
        let mut pf_stage_ptrs_v = Vec::with_capacity(3);
        let mut pf_d_k2_v = Vec::with_capacity(3);
        let mut pf_h_k2_0 = Vec::with_capacity(3);
        let mut pf_h_k2_1 = Vec::with_capacity(3);
        for p in 0..3 {
            let mut h_ptrs = vec![0u64; PF_STAGE_SLOTS];
            let base = pf_stage_vram[p].ptr();
            for s in 0..PF_STAGE_SLOTS {
                h_ptrs[s] = base + (s * hot_strides[p]) as u64;
            }
            let d_ptrs = ctx.alloc_device(PF_STAGE_SLOTS * 8)?;
            unsafe {
                copy_stream.htod_async(d_ptrs.ptr(), h_ptrs.as_ptr() as *const u8, PF_STAGE_SLOTS * 8)?;
            }
            pf_stage_ptrs_v.push(d_ptrs);
            let d_k2_buf = ctx.alloc_device(PF_STAGE_SLOTS * 4)?;
            if !is_mixed {
                let uni = first_hot_k2[p] as i32;
                let init_k2 = vec![uni; PF_STAGE_SLOTS];
                unsafe {
                    copy_stream.htod_async(d_k2_buf.ptr(), init_k2.as_ptr() as *const u8, PF_STAGE_SLOTS * 4)?;
                }
            }
            pf_d_k2_v.push(d_k2_buf);
            pf_h_k2_0.push(ctx.alloc_pinned(PF_WAVE_SLOTS * 4)?);
            pf_h_k2_1.push(ctx.alloc_pinned(PF_WAVE_SLOTS * 4)?);
        }
        copy_stream.synchronize()?;
        let pf_stage_ptrs: [DeviceBuf; 3] = pf_stage_ptrs_v.try_into().ok().unwrap();
        let pf_d_k2: [DeviceBuf; 3] = pf_d_k2_v.try_into().ok().unwrap();
        let pf_h_k2: [[PinnedHostBuf; 3]; PF_RING_BUFS] = [
            pf_h_k2_0.try_into().ok().unwrap(),
            pf_h_k2_1.try_into().ok().unwrap(),
        ];
        let pf_copy_done = [ctx.event()?, ctx.event()?];
        let pf_compute_done = [ctx.event()?, ctx.event()?];
        let ahead = if ahead_slots > 0 {
            Some(layer_stream::LayerAheadStreamer::open_with_file(ctx, file.try_clone()?, hot_strides, ahead_slots)?)
        } else {
            None
        };

        let vram_policy = if layer_lru { EvictionPolicy::PlainClock } else { policy };
        let mut vram_cache = SplitSlotCache::new(total, vram_hot_slots, vram_cold_slots, is_cold.clone(), vram_policy);
        if let Some(decode_width) = layer_decode_width {
            vram_cache.hot.layer_lru = Some(layer_lru::LayerLru::new(&hot_by_layer, epl, vram_hot_slots, pin_first, decode_width));
            if let Some(cold) = &mut vram_cache.cold {
                cold.layer_lru = Some(layer_lru::LayerLru::new(&cold_by_layer, epl, vram_cold_slots, pin_first, decode_width));
            }
        }
        let mut ram_cache = SplitSlotCache::new(total, ram_hot_slots, ram_cold_slots, is_cold, policy);
        if catalog.version != m3tis_format::PackVersion::V1Uniform {
            let ranks: Vec<u32> = catalog.entries.iter().map(|e| e.zipf_rank).collect();
            vram_cache.seed_zipf_prior(&ranks);
            ram_cache.seed_zipf_prior(&ranks);
        }

        Ok(Self {
            vram_cache,
            ram_cache,
            catalog,
            file,
            io,
            hot_strides,
            cold_strides,
            vram_hot_slots,
            vram_cold_slots,
            ram_hot_slots,
            ram_cold_slots,
            keep_hot_in_ram,
            vram_slabs,
            ram_slabs,
            ram_hot_buf_base,
            ram_hot_chunk_slots,
            ram_cold_buf_base,
            ram_cold_chunk_slots,
            host_map,
            dev_map,
            h_k2,
            d_k2,
            is_mixed,
            k2_dirty: false,
            dev_map_dirty: false,
            copy_stream,
            copy_done,
            prev_compute_done,
            has_prev_compute: false,
            bg_copy_pending: false,
            spec: InflightSpec::default(),
            miss_buf: Vec::with_capacity(vram_slots),
            cold_buf: Vec::with_capacity(vram_slots),
            budget_buf: Vec::with_capacity(512),
            demand_jobs: Vec::with_capacity(vram_slots),
            demand_ops: Vec::with_capacity(vram_slots * 3),
            demand_ring_poisoned: false,
            copy_stream_poisoned: false,
            pf_stage_ram,
            pf_stage_ram_buf_idx,
            pf_stage_vram,
            layer_writeback: if layer_decode_width.is_some() && std::env::var_os("M3TIS_QWEN4_NO_WRITEBACK").is_none() {
                Some(LayerWriteback::new(ctx)?)
            } else { None },
            layer_writeback_bytes: 0,
            pf_stage_ptrs,
            pf_h_k2,
            pf_d_k2,
            pf_copy_done,
            pf_compute_done,
            pf_copy_armed: [false; PF_RING_BUFS],
            pf_compute_armed: [false; PF_RING_BUFS],
            pf_io_ops: Vec::with_capacity(PF_WAVE_SLOTS * 3),
            pf_io_inflight_sqes: 0,
            pf_io_inflight_experts: 0,
            ahead,
            ahead_disk_bytes: 0,
            expert_hits: vec![0u64; total],
            zipf_hits: vec![0u64; total],
            stats: PoolStats::default(),
        })
    }

    #[inline]
    fn vram_slot_byte_offset(&self, comp: usize, vslot: usize) -> usize {
        if vslot < self.vram_hot_slots {
            vslot * self.hot_strides[comp]
        } else {
            self.vram_hot_slots * self.hot_strides[comp]
                + (vslot - self.vram_hot_slots) * self.cold_strides[comp]
        }
    }

    #[inline]
    fn ram_slot_byte_offset(&self, comp: usize, rslot: usize) -> usize {
        if rslot < self.ram_hot_slots {
            rslot * self.hot_strides[comp]
        } else {
            self.ram_hot_slots * self.hot_strides[comp]
                + (rslot - self.ram_hot_slots) * self.cold_strides[comp]
        }
    }

    #[inline]
    fn ram_slot_fixed_buf_idx(&self, comp: usize, rslot: usize) -> i32 {
        if rslot < self.ram_hot_slots {
            let base = self.ram_hot_buf_base[comp];
            if base < 0 { -1 } else { base + (rslot / self.ram_hot_chunk_slots[comp]) as i32 }
        } else {
            let base = self.ram_cold_buf_base[comp];
            if base < 0 {
                -1
            } else {
                base + ((rslot - self.ram_hot_slots) / self.ram_cold_chunk_slots[comp]) as i32
            }
        }
    }

    #[inline]
    pub fn expert_vram_bytes(&self) -> usize {
        self.vram_slabs[0].len()
            + self.vram_slabs[1].len()
            + self.vram_slabs[2].len()
            + self.pf_stage_vram[0].len()
            + self.pf_stage_vram[1].len()
            + self.pf_stage_vram[2].len()
    }

    /// Stage a whole next layer from ready host slots while the compute stream still uses
    /// the current layer. Hold both sets of VRAM slots until its final kernels finish.
    pub fn stage_next_prefill_layer(&mut self, current: usize, next: usize, scales: &mut scales::Exl3ScaleBank)
        -> Result<usize, Box<dyn std::error::Error>> {
        let n = self.catalog.experts_per_layer;
        let first_pinned = self.vram_cache.hot.layer_lru.as_ref().is_some_and(|lru| lru.pin_first);
        let mut hot = 0;
        let mut cold = 0;
        for l in [Some(current), Some(next), (first_pinned && current != 0 && next != 0).then_some(0)].into_iter().flatten() {
            for k in l * n..(l + 1) * n {
                if self.catalog.entries[k].is_pruned() {
                    continue;
                }
                if self.vram_cache.cold.is_some() && self.vram_cache.is_cold[k] {
                    cold += 1;
                } else {
                    hot += 1;
                }
            }
        }
        if hot > self.vram_hot_slots || cold > self.vram_cold_slots { return Ok(0); }
        let next_live_keys: Vec<usize> = (next * n..(next + 1) * n)
            .filter(|&k| !self.catalog.entries[k].is_pruned())
            .collect();
        let candidates: Vec<_> = next_live_keys
            .iter()
            .copied()
            .filter(|&key| self.vram_cache.peek(key).is_none() && self.ram_cache.peek(key).is_some())
            .collect();
        if candidates.is_empty() { return Ok(0); }
        let mut lease = self.vram_cache.current_keys().to_vec();
        lease.extend_from_slice(&next_live_keys);
        self.vram_cache.release();
        self.vram_cache.protect(&lease)?;
        // Earlier H2D sources still resident in RAM remain untouched until promotions complete on this stream.
        let mut sources: Vec<usize> = self
            .ram_cache
            .current_keys()
            .iter()
            .copied()
            .filter(|&key| self.ram_cache.peek(key).is_some())
            .collect();
        let protected_sources: std::collections::HashSet<_> = sources.iter().copied()
            .filter(|key| (next * n..(next + 1) * n).contains(key)).collect();
        sources.extend_from_slice(&candidates);
        self.ram_cache.release();
        self.ram_cache.protect(&sources)?;
        if self.has_prev_compute { self.copy_stream.wait(&self.prev_compute_done)?; }
        let writeback_start = self.layer_writeback_bytes;
        let staged = (|| -> Result<usize, Box<dyn std::error::Error>> {
            let mut promoted = 0;
            for key in candidates {
                let source = self.ram_cache.peek(key).ok_or("missing prefill DMA source")?;
                let Some((target, displaced)) = self.vram_cache.reserve_evict(key, false)? else { continue };
                self.dev_map_dirty = true;
                let mut backup = None;
                let mut submit = || -> Result<(), Box<dyn std::error::Error>> {
                    if let Some(old) = displaced.filter(|_| self.layer_writeback.is_some() && !protected_sources.contains(&key)) {
                        backup = self.ram_cache.reserve_writeback(key, old)?;
                    }
                    self.copy_prefill_expert(key, source, target, backup, scales)?;
                    if let Some(saved) = backup {
                        self.ram_cache.publish(saved)?;
                        backup = None;
                    }
                    self.vram_cache.publish(target)?;
                    Ok(())
                };
                if let Err(error) = submit() {
                    // No other thread owns these tickets. The outer fence drains
                    // all queued operations before these slots can be reused.
                    if let Some(saved) = backup { self.ram_cache.abort(saved)?; }
                    self.vram_cache.abort(target)?;
                    return Err(error);
                }
                self.record_htod(key, target.slot);
                promoted += 1;
            }
            if promoted > 0 {
                if self.layer_writeback_bytes != writeback_start {
                    let ring = self.layer_writeback.as_ref().unwrap();
                    let last = (ring.head + PF_STAGE_SLOTS - 1) % PF_STAGE_SLOTS;
                    self.copy_stream.wait(&ring.saved[last])?;
                }
                // The next demand fences both streams before releasing a CPU
                // lease or uploading the new slot map to the compute stream.
                self.copy_done.record(&self.copy_stream)?;
                self.bg_copy_pending = true;
                self.stats.ram_hits += promoted as u64;
            }
            Ok(promoted)
        })();
        if staged.is_err() {
            let upload = self.copy_stream.synchronize();
            let download = self.layer_writeback.as_ref().map(|ring| ring.stream.synchronize()).transpose();
            upload?;
            download?;
        }
        staged
    }

    fn copy_prefill_expert(
        &mut self, key: usize, source: usize, target: Ticket, backup: Option<Ticket>,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(), m3tis_cuda::CudaError> {
        let copies = std::array::from_fn(|p| self.trellis_copy(key, source, target.slot, p));
        let Some(saved) = backup else {
            return scales.stage_expert(&self.copy_stream, key, target.slot, copies);
        };
        // Keep the displaced trellises in the existing streaming ring. Each
        // writeback starts after H2D has consumed its exact host destination.
        let stage = self.layer_writeback.as_ref().unwrap().head;
        let parts: [_; 3] = std::array::from_fn(|p| {
            let offset = self.ram_slot_byte_offset(p, saved.slot);
            let host = unsafe { self.ram_slabs[p].as_mut_ptr().add(offset) };
            let bounce = self.pf_stage_vram[p].at(stage * self.hot_strides[p]);
            let len = self.catalog.entries[saved.key].components[p].len;
            (bounce, host, len)
        });
        let ring = self.layer_writeback.as_mut().unwrap();
        self.copy_stream.wait(&ring.saved[stage])?;
        for ((from, _, _), (bounce, _, len)) in copies.iter().zip(parts) {
            self.copy_stream.dtod_async(bounce, *from, len)?;
        }
        scales.stage_expert(&self.copy_stream, key, target.slot, copies)?;
        ring.uploaded[stage].record(&self.copy_stream)?;
        ring.stream.wait(&ring.uploaded[stage])?;
        for (bounce, host, len) in parts {
            unsafe { ring.stream.dtoh_async(host, bounce, len)?; }
        }
        ring.saved[stage].record(&ring.stream)?;
        ring.head = (stage + 1) % PF_STAGE_SLOTS;
        self.layer_writeback_bytes += parts.iter().map(|p| p.2 as u64).sum::<u64>();
        Ok(())
    }

    /// A layer-wide lease must fit both physical widths, including the permanent first layer.
    pub fn can_lease_layer(&self, layer: usize) -> bool {
        let n = self.catalog.experts_per_layer;
        let first_pinned = layer > 0 && self.vram_cache.hot.layer_lru.as_ref().is_some_and(|lru| lru.pin_first);
        let fits = |cache: &SplitSlotCache, pinned: bool| {
            let counts = |l: usize| {
                let mut hot = 0usize;
                let mut cold = 0usize;
                for k in l * n..(l + 1) * n {
                    if self.catalog.entries[k].is_pruned() {
                        continue;
                    }
                    if cache.cold.is_some() && cache.is_cold[k] {
                        cold += 1;
                    } else {
                        hot += 1;
                    }
                }
                (hot, cold)
            };
            let (h, c) = counts(layer);
            let (ph, pc) = if pinned { counts(0) } else { (0, 0) };
            h + ph <= cache.hot_capacity() && c + pc <= cache.cold_capacity()
        };
        fits(&self.vram_cache, first_pinned) && fits(&self.ram_cache, false)
    }

    /// Read cold experts for a long layer-major prefill while earlier layers compute.
    pub fn start_layer_prefetch(&mut self, layers: usize) -> Option<LayerPrefetchPlan> {
        let ahead = self.ahead.as_mut()?;
        let width = self.catalog.experts_per_layer;
        if ahead.ring_slots() < width { return None; }
        let mut keys = Vec::new();
        let mut boundaries = vec![0];
        for i in 0..layers {
            let start = keys.len();
            keys.extend((i * width..(i + 1) * width).filter(|&key| {
                !self.catalog.entries[key].is_pruned()
                    && self.vram_cache.peek(key).is_none()
                    && self.ram_cache.peek(key).is_none()
            }));
            keys[start..].sort_unstable_by_key(|&key| self.catalog.entries[key].components[0].offset);
            boundaries.push(keys.len());
        }
        if keys.is_empty() { return None; }
        ahead.start_plan(&self.catalog, &keys);
        Some(LayerPrefetchPlan { keys, boundaries })
    }

    pub fn accept_prefetched_layer(&mut self, plan: &LayerPrefetchPlan, layer: usize) -> Result<(), Box<dyn std::error::Error>> {
        let start = plan.boundaries[layer];
        let end = plan.boundaries[layer + 1];
        if start == end { return Ok(()); }
        // A slot from the previous layer can still be the source of an asynchronous H2D.
        self.copy_stream.synchronize()?;
        self.ram_cache.release();
        let ahead = self.ahead.as_ref().expect("active layer prefetch");
        for i in start..end {
            let key = plan.keys[i];
            if self.ram_cache.peek(key).is_some() || self.vram_cache.peek(key).is_some() { continue; }
            ahead.wait_ready(i)?;
            if let Some(ticket) = self.ram_cache.reserve(key, true)? {
                for comp in 0..3 {
                    let offset = self.ram_slot_byte_offset(comp, ticket.slot);
                    let len = self.catalog.entries[key].components[comp].aligned_len;
                    unsafe {
                        std::ptr::copy_nonoverlapping(ahead.slot_ptr(comp, i),
                            self.ram_slabs[comp].as_mut_ptr().add(offset), len);
                    }
                }
                self.ram_cache.publish(ticket)?;
            }
        }
        // Subsequent demand reads the host cache. The next layer can now use these ring slots.
        ahead.release_up_to(end);
        Ok(())
    }

    pub fn finish_layer_prefetch(&mut self) {
        if let Some(ahead) = &mut self.ahead {
            ahead.finish_and_drain();
            let (bytes, experts) = ahead.take_stats();
            self.ahead_disk_bytes += bytes;
            self.stats.spec_submitted += experts;
            self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
        }
    }

    /// Load the pinned first layer once. Small pools need those slots for wide demands.
    pub fn prewarm_first_layer(&mut self, stream: &Stream, scales: &mut scales::Exl3ScaleBank) -> Result<usize, Box<dyn std::error::Error>> {
        if !self.vram_cache.hot.layer_lru.as_ref().is_some_and(|lru| lru.pin_first) {
            return Ok(0);
        }
        let n = self.catalog.experts_per_layer;
        let keys: Vec<_> = (0..n)
            .filter(|&k| !self.catalog.entries[k].is_pruned())
            .collect();
        let loaded = keys.len();
        self.demand_with_scales(stream, 0, n, &keys, scales)?;
        stream.synchronize()?;
        Ok(loaded)
    }

    fn ensure_live_keys(&self, keys: &[usize]) -> io::Result<()> {
        if self.copy_stream_poisoned {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "expert cache copy_stream poisoned after unrecoverable DMA drain failure",
            ));
        }
        for &key in keys {
            match self.catalog.entries.get(key) {
                Some(e) if !e.is_pruned() => {}
                Some(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("cannot load structurally pruned expert key {key}"),
                    ));
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "expert key {key} out of bounds (total {})",
                            self.catalog.entries.len()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn vram_hot_cold_slots(&self) -> (usize, usize) {
        (self.vram_hot_slots, self.vram_cold_slots)
    }

    #[inline]
    pub fn ram_hot_cold_slots(&self) -> (usize, usize) {
        (self.ram_hot_slots, self.ram_cold_slots)
    }

    /// Returns `(live_hot, live_cold)` counts of non-pruned experts in each slot class.
    pub fn live_hot_cold_counts(&self) -> (usize, usize) {
        let mut hot = 0usize;
        let mut cold = 0usize;
        for (k, entry) in self.catalog.entries.iter().enumerate() {
            if entry.is_pruned() {
                continue;
            }
            if self.vram_cache.is_cold[k] {
                cold += 1;
            } else {
                hot += 1;
            }
        }
        (hot, cold)
    }

    #[inline]
    pub fn is_registered_bufs(&self) -> bool {
        self.io.demand.registered_bufs && self.io.prefetch.registered_bufs
    }

    #[inline]
    pub fn vram_k2_ptr(&self, comp: usize) -> CuDevicePtr {
        self.d_k2[comp].ptr()
    }

    #[inline]
    pub fn is_mixed_bitwidth(&self) -> bool {
        self.is_mixed
    }

    #[inline]
    pub fn vram_slab_ptr(&self, comp: usize) -> CuDevicePtr {
        self.vram_slabs[comp].ptr()
    }

    #[inline]
    pub fn vram_slab(&self, comp: usize) -> &DeviceBuf {
        &self.vram_slabs[comp]
    }

    #[inline]
    pub fn pf_stage_vram(&self, comp: usize) -> &DeviceBuf {
        &self.pf_stage_vram[comp]
    }

    #[inline]
    pub fn hot_stride(&self, comp: usize) -> usize {
        self.hot_strides[comp]
    }

    #[inline]
    pub fn cold_stride(&self, comp: usize) -> usize {
        self.cold_strides[comp]
    }

    #[inline]
    pub fn vram_hot_slots(&self) -> usize {
        self.vram_hot_slots
    }

    #[inline]
    pub fn dev_map_ptr(&self) -> CuDevicePtr {
        self.dev_map.ptr()
    }

    #[inline]
    pub fn is_direct(&self) -> bool {
        self.file.direct
    }

    #[inline]
    pub fn pack_fd(&self) -> std::os::unix::io::RawFd {
        self.file.fd()
    }

    #[inline]
    pub fn vram_slots(&self) -> usize {
        self.vram_cache.capacity()
    }

    /// Return zero-copy pinned-RAM pointers `([gate, up, down], [k2_g, k2_u, k2_d])` if `key` is
    /// currently ready in Tier-2 Pinned RAM (used by Hybrid CPU-GPU EXL3 execution!).
    #[inline]
    pub fn ram_expert_ptrs(&self, key: usize) -> Option<([*const u32; 3], [i32; 3])> {
        let rslot = self.ram_cache.peek(key)?;
        let entry = &self.catalog.entries[key];
        let mut ptrs = [std::ptr::null::<u32>(); 3];
        let mut k2s = [0i32; 3];
        for p in 0..3 {
            let off = self.ram_slot_byte_offset(p, rslot);
            ptrs[p] = unsafe { self.ram_slabs[p].as_ptr().add(off) as *const u32 };
            k2s[p] = entry.components[p].k2 as i32;
        }
        Some((ptrs, k2s))
    }

    /// Protect `cpu_keys` in Tier-2 Pinned RAM (leasing their RAM slots so neither cold NVMe reads
    /// nor speculative prefetches can evict them while background CPU SIMD workers execute them!).
    pub fn protect_ram_only(&mut self, cpu_keys: &[usize]) -> io::Result<()> {
        if cpu_keys.is_empty() {
            return Ok(());
        }
        self.ram_cache.release();
        self.ram_cache.protect(cpu_keys)
    }

    /// Build `[vram_slots]` u64 device pointer tables for gate/up/down VRAM slabs + uniform k2 table.
    pub fn build_exl3_slot_tables(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        default_k2: i32,
    ) -> Result<([DeviceBuf; 3], DeviceBuf), m3tis_cuda::CudaError> {
        let slots = self.vram_slots();
        let mut ptr_bufs = Vec::with_capacity(3);
        for p in 0..3 {
            let base = self.vram_slabs[p].ptr();
            let ptrs: Vec<u64> = (0..slots)
                .map(|s| base + self.vram_slot_byte_offset(p, s) as u64)
                .collect();
            let d = ctx.alloc_device(slots * 8)?;
            unsafe {
                stream.htod_async(d.ptr(), ptrs.as_ptr() as *const u8, slots * 8)?;
            }
            ptr_bufs.push(d);
        }
        let k2s = vec![default_k2; slots];
        let d_k2 = ctx.alloc_device(slots * 4)?;
        unsafe {
            stream.htod_async(d_k2.ptr(), k2s.as_ptr() as *const u8, slots * 4)?;
        }
        let [g, u, d]: [DeviceBuf; 3] = ptr_bufs.try_into().ok().unwrap();
        Ok(([g, u, d], d_k2))
    }

    fn drain_abandoned_pf_wave(&mut self) -> io::Result<()> {
        if self.demand_ring_poisoned || self.io.demand.is_poisoned() {
            self.demand_ring_poisoned = true;
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "demand io_uring ring retired after undrained error",
            ));
        }
        if self.pf_io_inflight_sqes > 0 {
            if let Err(e) = self.pf_reap_nvme_wave() {
                // CQE-level errors still drained every CQE (`pf_io_inflight_sqes == 0` and ring idle);
                // reap/ring errors set `demand_ring_poisoned = true`.
                if self.demand_ring_poisoned
                    || self.io.demand.is_poisoned()
                    || self.io.demand.inflight_sqes() > 0
                    || self.io.demand.sq_ready() > 0
                {
                    self.demand_ring_poisoned = true;
                    return Err(e);
                }
            }
        }
        if self.io.demand.inflight_sqes() > 0 || self.io.demand.sq_ready() > 0 {
            self.demand_ring_poisoned = true;
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "demand io_uring ring has undrained SQEs",
            ));
        }
        Ok(())
    }

    fn read_demand_and_publish(&mut self) -> io::Result<()> {
        if self.demand_ops.is_empty() {
            return Ok(());
        }
        if let Err(e) = self.drain_abandoned_pf_wave() {
            for &t in &self.demand_jobs {
                let _ = self.ram_cache.abort(t);
            }
            self.demand_jobs.clear();
            self.demand_ops.clear();
            return Err(e);
        }
        if let Err((e, ops_drained)) = self.io.read_demand_checked(&self.demand_ops) {
            if ops_drained {
                for &t in &self.demand_jobs {
                    let _ = self.ram_cache.abort(t);
                }
            } else {
                // Keep demand tickets reserved so in-flight kernel DMA cannot hit reassigned slots.
                self.demand_ring_poisoned = true;
            }
            self.demand_jobs.clear();
            self.demand_ops.clear();
            return Err(e);
        }
        for &t in &self.demand_jobs {
            self.ram_cache.publish(t)?;
        }
        Ok(())
    }

    fn finish_spec_abort_if_drained(&mut self) {
        let target_sqes = self.spec.queued_sqes.max(self.spec.submitted_sqes);
        if self.spec.completed_sqes >= target_sqes && self.io.prefetch.sq_ready() == 0 {
            for i in 0..self.spec.count {
                if (self.spec.published_mask & (1u16 << i)) == 0 {
                    if let Some(t) = self.spec.tickets[i] {
                        let _ = self.ram_cache.abort(t);
                    }
                }
            }
            self.spec = InflightSpec::default();
        } else {
            // Keep unpublished tickets reserved until every published read completes or the ring drops.
            self.spec.poisoned = true;
        }
    }

    fn drain_and_abort_spec(&mut self) {
        self.spec.poisoned = true;
        let target_sqes = self.spec.queued_sqes.max(self.spec.submitted_sqes);
        let mut ud = [0u64; 64];
        let mut res = [0i32; 64];
        // Never block waiting for completions when submission count is uncertain (partial/failed submit).
        if self.spec.submit_uncertain {
            while self.spec.completed_sqes < target_sqes {
                let rem = target_sqes - self.spec.completed_sqes;
                match self
                    .io
                    .prefetch
                    .reap_async(&mut ud[..rem], &mut res[..rem], 0, &mut self.io.prefetch_stats)
                {
                    Ok(0) | Err(_) => break,
                    Ok(got) => self.spec.completed_sqes += got,
                }
            }
            self.finish_spec_abort_if_drained();
            return;
        }
        while self.spec.completed_sqes < target_sqes {
            let rem = target_sqes - self.spec.completed_sqes;
            match self
                .io
                .prefetch
                .reap_async(&mut ud[..rem], &mut res[..rem], rem as u32, &mut self.io.prefetch_stats)
            {
                Ok(0) => break,
                Ok(got) => self.spec.completed_sqes += got,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        self.finish_spec_abort_if_drained();
    }

    /// Reap one batch of speculative prefetch CQEs with complete CQE accounting, short-read validation,
    /// and clean drain/abort on any error so the ring never hangs subsequent callers.
    fn reap_spec_batch(&mut self, wait_nr: u32, count_early: bool) -> io::Result<usize> {
        if self.spec.count == 0 {
            return Ok(0);
        }
        let target_sqes = self.spec.queued_sqes.max(self.spec.submitted_sqes);
        if self.spec.poisoned {
            if wait_nr > 0 && !self.spec.submit_uncertain {
                self.drain_and_abort_spec();
            } else if self.spec.completed_sqes < target_sqes {
                let rem = target_sqes - self.spec.completed_sqes;
                let mut ud = [0u64; 64];
                let mut res = [0i32; 64];
                if let Ok(got) = self.io.prefetch.reap_async(
                    &mut ud[..rem],
                    &mut res[..rem],
                    0,
                    &mut self.io.prefetch_stats,
                ) {
                    self.spec.completed_sqes += got;
                }
                self.finish_spec_abort_if_drained();
            } else {
                self.finish_spec_abort_if_drained();
            }
            if self.spec.poisoned {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    "speculative io_uring prefetch ring has undrained reads",
                ));
            }
            return Ok(0);
        }
        if self.spec.completed_sqes >= self.spec.submitted_sqes {
            self.spec = InflightSpec::default();
            return Ok(0);
        }
        let rem = self.spec.submitted_sqes - self.spec.completed_sqes;
        let mut ud = [0u64; 64];
        let mut res = [0i32; 64];
        let got = loop {
            match self.io.prefetch.reap_async(
                &mut ud[..rem],
                &mut res[..rem],
                wait_nr,
                &mut self.io.prefetch_stats,
            ) {
                Ok(g) => break g,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.drain_and_abort_spec();
                    return Err(e);
                }
            }
        };
        if got == 0 {
            return Ok(0);
        }
        let mut first_err: Option<io::Error> = None;
        for i in 0..got {
            self.spec.completed_sqes += 1;
            let sqe_idx = ud[i] as usize;
            if res[i] < 0 {
                if first_err.is_none() {
                    first_err = Some(io::Error::from_raw_os_error(-res[i]));
                }
            } else if sqe_idx >= self.spec.submitted_sqes
                || (res[i] as usize) != self.spec.expected_lens[sqe_idx]
            {
                if first_err.is_none() {
                    let exp = self.spec.expected_lens.get(sqe_idx).copied().unwrap_or(0);
                    first_err = Some(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("short speculative io_uring read: got {} bytes, expected {exp}", res[i]),
                    ));
                }
            } else {
                self.spec.done_mask |= 1u64 << sqe_idx;
            }
        }
        if let Some(err) = first_err {
            self.drain_and_abort_spec();
            return Err(err);
        }
        for i in 0..self.spec.count {
            let bit = 1u16 << i;
            if (self.spec.published_mask & bit) != 0 {
                continue;
            }
            let need = 0b111u64 << (i * 3);
            if (self.spec.done_mask & need) == need {
                if let Some(t) = self.spec.tickets[i] {
                    self.ram_cache.publish(t)?;
                    self.spec.published_mask |= bit;
                    if count_early {
                        self.stats.spec_ready_early += 1;
                    }
                }
            }
        }
        if self.spec.completed_sqes >= self.spec.submitted_sqes {
            self.spec = InflightSpec::default();
        }
        Ok(got)
    }

    fn poll_spec_prefetch(&mut self, wait_all: bool) -> io::Result<()> {
        if self.spec.count == 0 {
            return Ok(());
        }
        while self.spec.count > 0 && self.spec.completed_sqes < self.spec.submitted_sqes {
            let rem = self.spec.submitted_sqes - self.spec.completed_sqes;
            let wait_nr = if wait_all { rem as u32 } else { 0 };
            let got = self.reap_spec_batch(wait_nr, !wait_all)?;
            if got == 0 || !wait_all {
                break;
            }
        }
        Ok(())
    }

    /// Non-blocking Lever 2 speculative next-layer prefetch (~5 µs return).
    pub fn start_spec_prefetch(&mut self, ranked_keys: &[usize], max_experts: usize) -> io::Result<usize> {
        if ranked_keys.is_empty() || max_experts == 0 {
            return Ok(0);
        }
        if self.spec.count > 0 {
            self.poll_spec_prefetch(false)?;
            if self.spec.count > 0 {
                // Previous speculative prefetch still in flight — NEVER block compute on a mispredicted read!
                return Ok(0);
            }
        }
        let limit = max_experts.min(MAX_SPEC_INFLIGHT);
        let mut ops = [ReadOp {
            fd: 0,
            offset: 0,
            dst: std::ptr::null_mut(),
            len: 0,
            user_data: 0,
            fixed_buf_idx: -1,
        }; MAX_SPEC_INFLIGHT * 3];
        let mut count = 0usize;
        let fd = self.file.fd();

        for &key in ranked_keys {
            if count >= limit {
                break;
            }
            if self
                .catalog
                .entries
                .get(key)
                .is_none_or(|e| e.is_pruned())
            {
                continue;
            }
            if self.vram_cache.peek(key).is_some()
                || self.ram_cache.peek(key).is_some()
                || self.ram_cache.pending(key).is_some()
            {
                continue;
            }
            let ticket = match self.ram_cache.reserve(key, true) {
                Ok(Some(t)) => t,
                Ok(None) => continue,
                Err(_) => break,
            };
            let entry = &self.catalog.entries[key];
            for p in 0..3 {
                let comp = entry.components[p];
                let off = self.ram_slot_byte_offset(p, ticket.slot);
                let fidx = self.ram_slot_fixed_buf_idx(p, ticket.slot);
                let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(off) };
                ops[count * 3 + p] = ReadOp {
                    fd,
                    offset: comp.offset,
                    dst,
                    len: comp.aligned_len,
                    user_data: (count * 3 + p) as u64,
                    fixed_buf_idx: fidx,
                };
                self.spec.expected_lens[count * 3 + p] = comp.aligned_len;
            }
            self.spec.tickets[count] = Some(ticket);
            count += 1;
        }
        if count == 0 {
            return Ok(0);
        }
        let sqes = count * 3;
        match self
            .io
            .prefetch
            .submit_async_checked(&ops[..sqes], &mut self.io.prefetch_stats)
        {
            Ok(submitted) if submitted == sqes => {
                self.spec.count = count;
                self.spec.queued_sqes = sqes;
                self.spec.submitted_sqes = sqes;
                self.spec.completed_sqes = 0;
                self.spec.done_mask = 0;
                self.spec.published_mask = 0;
                self.spec.poisoned = false;
                self.spec.submit_uncertain = false;
                self.stats.spec_submitted += count as u64;
                Ok(count)
            }
            Ok(submitted) => {
                self.spec.count = count;
                self.spec.queued_sqes = sqes;
                self.spec.submitted_sqes = submitted;
                self.spec.completed_sqes = 0;
                self.spec.done_mask = 0;
                self.spec.published_mask = 0;
                self.spec.poisoned = true;
                self.spec.submit_uncertain = true;
                self.drain_and_abort_spec();
                Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!("partial speculative io_uring submit: {submitted}/{sqes} SQEs"),
                ))
            }
            Err((e, 0)) => {
                for i in 0..count {
                    if let Some(t) = self.spec.tickets[i] {
                        let _ = self.ram_cache.abort(t);
                    }
                }
                self.spec = InflightSpec::default();
                Err(e)
            }
            Err((e, queued)) => {
                self.spec.count = count;
                self.spec.queued_sqes = queued;
                self.spec.submitted_sqes = queued;
                self.spec.completed_sqes = 0;
                self.spec.done_mask = 0;
                self.spec.published_mask = 0;
                self.spec.poisoned = true;
                self.spec.submit_uncertain = true;
                Err(e)
            }
        }
    }

    /// Fill `host_map` with 3-tier residency encoding:
    /// `>= 0` = Tier-1 VRAM slot, `-2` = Tier-2 Pinned RAM resident (0.25 ms), `-1` = Cold NVMe (1.5 ms).
    /// All remap kernels test `slot >= 0`, so `-2` is 100% transparent while letting the router prefer RAM over NVMe!
    #[inline]
    fn fill_host_map_tiered(&mut self) {
        let vmap = self.vram_cache.map_slice();
        let rmap = self.ram_cache.map_slice();
        let dst = self.host_map.as_i32_mut();
        for i in 0..vmap.len() {
            let v = vmap[i];
            dst[i] = if v >= 0 {
                v
            } else if rmap[i] >= 0 {
                -2
            } else {
                ABSENT
            };
        }
    }

    /// Milestone 8 Split-Wave Resident-First Async MoE (Phase 1):
    /// Classifies `all_keys` into kept Tier-1 VRAM hits (immediately leased in `vram_cache`!) vs missing keys
    /// (`miss_buf`, in RAM or NVMe). Returns `(kept_vram_hits_count, miss_count)`.
    /// When `miss_count > 0 && kept_vram_hits_count > 0`, caller launches Wave 1 EXL3 MoE on `compute_stream`
    /// IMMEDIATELY and then calls `finish_split_demand()` to stream RAM PCIe + NVMe 100% concurrently with Wave 1!
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_split_demand(
        &mut self,
        compute_stream: &Stream,
        all_keys: &[usize],
        strict_keys: &[usize],
        use_budget: bool,
        promote_all_ram: bool,
        scales: &mut scales::Exl3ScaleBank,
        skipped_cold_out: &mut Vec<usize>,
    ) -> Result<(usize, usize), Box<dyn std::error::Error>> {
        self.ensure_live_keys(all_keys)?;
        if self.spec.count > 0 {
            self.poll_spec_prefetch(false)?;
        }
        skipped_cold_out.clear();
        self.budget_buf.clear();
        if use_budget {
            for &k in all_keys {
                let keep = strict_keys.contains(&k)
                    || self.vram_cache.peek(k).is_some()
                    || (promote_all_ram
                        && (self.ram_cache.peek(k).is_some() || self.ram_cache.pending(k).is_some()));
                if keep {
                    self.budget_buf.push(k);
                } else {
                    self.stats.nvme_tail_skipped += 1;
                    skipped_cold_out.push(k);
                }
            }
        } else {
            self.budget_buf.extend_from_slice(all_keys);
        }
        if self.budget_buf.is_empty() {
            return Ok((0, 0));
        }

        // Score speculative prefetch hits on the kept set
        if self.spec.count > 0 {
            for i in 0..self.spec.count {
                if let Some(t) = self.spec.tickets[i] {
                    if self.budget_buf.contains(&t.key) {
                        self.stats.spec_hits += 1;
                    }
                }
            }
        }

        // Protect ALL kept keys in VRAM: all ready VRAM hits are now leased and immune from eviction!
        self.vram_cache.release();
        let keys_copy = std::mem::take(&mut self.budget_buf);
        let prot_res = self.vram_cache.protect(&keys_copy);
        self.budget_buf = keys_copy;
        prot_res?;

        self.miss_buf.clear();
        for &key in self.vram_cache.current_keys() {
            if self.vram_cache.peek(key).is_none() {
                self.miss_buf.push(key);
            }
        }
        let uniq_len = self.vram_cache.current_keys().len();
        let miss_len = self.miss_buf.len();
        let hit_len = uniq_len - miss_len;
        self.stats.vram_hits += hit_len as u64;
        self.stats.vram_misses += miss_len as u64;

        // Fence any prior background L+1 RAM->VRAM promotion & ensure all Wave-1 hit scales are visible on compute_stream!
        let mut need_fence = self.bg_copy_pending;
        if hit_len > 0 {
            for &key in self.vram_cache.current_keys() {
                if let Some(vslot) = self.vram_cache.peek(key) {
                    if scales.sync_slot_async(&self.copy_stream, key, vslot)? {
                        need_fence = true;
                    }
                }
            }
        }
        if miss_len == 0 && (self.dev_map_dirty || self.k2_dirty) {
            if self.has_prev_compute {
                self.copy_stream.wait(&self.prev_compute_done)?;
            }
            if self.dev_map_dirty {
                self.fill_host_map_tiered();
                let total_bytes = self.vram_cache.map_slice().len() * std::mem::size_of::<i32>();
                unsafe {
                    self.copy_stream.htod_async(self.dev_map.ptr(), self.host_map.as_ptr(), total_bytes)?;
                }
                self.dev_map_dirty = false;
            }
            if self.k2_dirty {
                let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
                for p in 0..3 {
                    unsafe {
                        self.copy_stream.htod_async(self.d_k2[p].ptr(), self.h_k2[p].as_ptr(), k2_bytes)?;
                    }
                }
                self.k2_dirty = false;
            }
            need_fence = true;
        }
        if need_fence {
            self.copy_done.record(&self.copy_stream)?;
            compute_stream.wait(&self.copy_done)?;
            self.bg_copy_pending = false;
        }
        Ok((hit_len, miss_len))
    }

    /// Synchronize GPU `dev_map`, `d_k2`, and VRAM-resident expert scales onto `compute_stream`
    /// without mutating LRU/residency caches or touching RAM/NVMe.
    ///
    /// Used by SoloSpec VRAM-only MoE drafting so read-only GPU draft passes see coherent
    /// `dev_map` / `d_k2` / scale metadata with zero CPU-GPU syncs and zero RAM/NVMe misses.
    pub fn sync_vram_metadata_for_readonly_gpu(
        &mut self,
        compute_stream: &Stream,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(), m3tis_cuda::CudaError> {
        let mut need_fence = self.bg_copy_pending;
        let mut waited_prev = false;
        let mut wait_prev = |copy_stream: &Stream, has_prev: bool, prev: &Event| -> Result<(), m3tis_cuda::CudaError> {
            if has_prev && !waited_prev {
                copy_stream.wait(prev)?;
                waited_prev = true;
            }
            Ok(())
        };
        if self.dev_map_dirty {
            wait_prev(&self.copy_stream, self.has_prev_compute, &self.prev_compute_done)?;
            self.fill_host_map_tiered();
            let total_bytes = self.vram_cache.map_slice().len() * std::mem::size_of::<i32>();
            unsafe {
                self.copy_stream
                    .htod_async(self.dev_map.ptr(), self.host_map.as_ptr(), total_bytes)?;
            }
            self.dev_map_dirty = false;
            need_fence = true;
        }
        if self.k2_dirty {
            wait_prev(&self.copy_stream, self.has_prev_compute, &self.prev_compute_done)?;
            let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
            for p in 0..3 {
                unsafe {
                    self.copy_stream
                        .htod_async(self.d_k2[p].ptr(), self.h_k2[p].as_ptr(), k2_bytes)?;
                }
            }
            self.k2_dirty = false;
            need_fence = true;
        }
        // Mirror scales for every currently resident VRAM slot if not already mirrored on GPU.
        // In steady state every slot is already mirrored (`slot_owner[vslot] == key`) -> zero HtoD copies.
        let mut unsynced: Vec<(usize, usize)> = Vec::new();
        for (key, &slot) in self.vram_cache.map_slice().iter().enumerate() {
            if slot >= 0 {
                let vslot = slot as usize;
                if scales.slot_owner_key(vslot) != Some(key) {
                    unsynced.push((key, vslot));
                }
            }
        }
        if !unsynced.is_empty() {
            wait_prev(&self.copy_stream, self.has_prev_compute, &self.prev_compute_done)?;
            for (key, vslot) in unsynced {
                if scales.sync_slot_async(&self.copy_stream, key, vslot)? {
                    need_fence = true;
                }
            }
        }
        if need_fence {
            self.copy_done.record(&self.copy_stream)?;
            compute_stream.wait(&self.copy_done)?;
            self.bg_copy_pending = false;
        }
        Ok(())
    }

    /// Milestone 8 Split-Wave Resident-First Async MoE (Phase 2):
    /// Called IMMEDIATELY after Wave 1 EXL3 MoE is enqueued on `compute_stream`!
    /// Streams all `miss_buf` experts from Tier-2 Pinned RAM (23.5 GB/s PCIe) and cold NVMe (6.75 GB/s io_uring)
    /// into disjoint unleased VRAM slots CONCURRENTLY with Wave 1, then fences `compute_stream` for Wave 2!
    pub fn finish_split_demand(
        &mut self,
        compute_stream: &Stream,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let miss_len = self.miss_buf.len();
        if miss_len == 0 {
            return Ok(());
        }
        if self.bg_copy_pending {
            self.copy_done.synchronize()?;
            self.bg_copy_pending = false;
        }
        self.ram_cache.release();
        self.ram_cache.protect(&self.miss_buf)?;

        // Wait ONLY on Layer L-1 compute completion (already done!), NOT on Layer L Wave 1!
        // All Wave-1 VRAM slots are leased in `vram_cache` and CANNOT be evicted by `reserve()`!
        if self.has_prev_compute {
            self.copy_stream.wait(&self.prev_compute_done)?;
        }

        self.cold_buf.clear();
        self.demand_jobs.clear();
        self.demand_ops.clear();
        let fd = self.file.fd();

        let mut ready_hits = 0u64;
        for i in 0..self.miss_buf.len() {
            let key = self.miss_buf[i];
            if let Some(ram_slot) = self.ram_cache.peek(key) {
                ready_hits += 1;
                if let Some(vticket) = self.vram_cache.reserve(key, false)? {
                    self.enqueue_htod(key, ram_slot, vticket.slot)?;
                    scales.sync_slot_async(&self.copy_stream, key, vticket.slot)?;
                    self.vram_cache.publish(vticket)?;
                }
            } else {
                self.cold_buf.push(key);
                if let Some(rticket) = self.ram_cache.reserve(key, false)? {
                    let entry = &self.catalog.entries[key];
                    for p in 0..3 {
                        let comp = entry.components[p];
                        let off = self.ram_slot_byte_offset(p, rticket.slot);
                        let fidx = self.ram_slot_fixed_buf_idx(p, rticket.slot);
                        let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(off) };
                        self.demand_ops.push(ReadOp {
                            fd,
                            offset: comp.offset,
                            dst,
                            len: comp.aligned_len,
                            user_data: (self.demand_jobs.len() * 3 + p) as u64,
                            fixed_buf_idx: fidx,
                        });
                    }
                    self.demand_jobs.push(rticket);
                }
            }
        }

        let new_disk = self.demand_jobs.len() as u64;
        self.stats.disk_misses += new_disk;
        self.stats.ram_hits += (miss_len as u64).saturating_sub(new_disk).max(ready_hits);

        self.read_demand_and_publish()?;
        if self.spec.count > 0 {
            let mut wait_needed = self.cold_buf.iter().any(|&k| self.ram_cache.pending(k).is_some());
            if !wait_needed {
                self.poll_spec_prefetch(false)?;
            } else {
                while wait_needed && self.spec.count > 0 && self.spec.completed_sqes < self.spec.submitted_sqes {
                    self.reap_spec_batch(1, false)?;
                    wait_needed = self.cold_buf.iter().any(|&k| self.ram_cache.pending(k).is_some());
                }
            }
        }

        for i in 0..self.cold_buf.len() {
            let key = self.cold_buf[i];
            if let Some(vticket) = self.vram_cache.reserve(key, false)? {
                let ram_slot = self.ram_cache.peek(key).ok_or("expert not ready in RAM")?;
                self.enqueue_htod(key, ram_slot, vticket.slot)?;
                scales.sync_slot_async(&self.copy_stream, key, vticket.slot)?;
                self.vram_cache.publish(vticket)?;
            }
        }

        // Mirror updated 3-tier dev_map (Wave 1 uses explicit d_mapped, so dev_map update is 100% race-free!)
        self.fill_host_map_tiered();
        let total_bytes = self.vram_cache.map_slice().len() * std::mem::size_of::<i32>();
        unsafe {
            self.copy_stream.htod_async(self.dev_map.ptr(), self.host_map.as_ptr(), total_bytes)?;
        }
        if self.k2_dirty {
            for &key in &self.miss_buf {
                if let Some(vslot) = self.vram_cache.peek(key) {
                    for p in 0..3 {
                        unsafe {
                            self.copy_stream.htod_async(
                                self.d_k2[p].at(vslot * 4),
                                self.h_k2[p].as_ptr().add(vslot * 4),
                                4,
                            )?;
                        }
                    }
                }
            }
            self.k2_dirty = false;
        }
        self.dev_map_dirty = false;
        self.copy_done.record(&self.copy_stream)?;
        compute_stream.wait(&self.copy_done)?;
        self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
        Ok(())
    }

    /// Return the kept keys slice from the last `prepare_split_demand` call.
    #[inline]
    pub fn split_kept_keys(&self) -> &[usize] {
        &self.budget_buf
    }

    /// Never-Stall Tail demand: loads all `strict_keys` AND every key in `all_keys` already resident
    /// in VRAM (plus optionally Tier-2 RAM / in-flight prefetch when `promote_all_ram` is true),
    /// skipping unneeded tail misses without stalling compute!
    /// When `promote_all_ram == false` (True VRAM-Mass + RAM-First Gate), Tier-2 RAM tail hits are ONLY
    /// promoted if the caller explicitly included them in `strict_keys`, preventing PCIe/VRAM thrashing!
    #[allow(clippy::too_many_arguments)]
    pub fn demand_with_scales_budget(
        &mut self,
        compute_stream: &Stream,
        layer_base: usize,
        layer_experts: usize,
        all_keys: &[usize],
        strict_keys: &[usize],
        promote_all_ram: bool,
        scales: &mut scales::Exl3ScaleBank,
        skipped_cold_out: &mut Vec<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.ensure_live_keys(all_keys)?;
        self.ensure_live_keys(strict_keys)?;
        if self.spec.count > 0 {
            self.poll_spec_prefetch(false)?;
        }
        skipped_cold_out.clear();
        self.budget_buf.clear();
        for &k in all_keys {
            let keep = strict_keys.contains(&k)
                || self.vram_cache.peek(k).is_some()
                || (promote_all_ram
                    && (self.ram_cache.peek(k).is_some() || self.ram_cache.pending(k).is_some()));
            if keep {
                self.budget_buf.push(k);
            } else {
                self.stats.nvme_tail_skipped += 1;
                skipped_cold_out.push(k);
            }
        }
        if self.budget_buf.is_empty() {
            return Ok(());
        }
        let keys_copy = std::mem::take(&mut self.budget_buf);
        let res = self.demand_inner(compute_stream, layer_base, layer_experts, &keys_copy, Some(scales), &[]);
        self.budget_buf = keys_copy;
        res
    }

    /// Hybrid CPU-GPU demand: ensures `gpu_keys` are resident in Tier-1 VRAM (via RAM->VRAM HtoD + NVMe)
    /// while simultaneously leasing `cpu_keys` in Tier-2 Pinned RAM so background CPU EXL3 workers can read
    /// `cpu_keys` directly from DDR5 with ZERO PCIe transfers, ZERO VRAM evictions, and ZERO data races!
    #[allow(clippy::too_many_arguments)]
    pub fn demand_with_scales_hybrid(
        &mut self,
        compute_stream: &Stream,
        layer_base: usize,
        layer_experts: usize,
        gpu_keys: &[usize],
        cpu_keys: &[usize],
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.ensure_live_keys(gpu_keys)?;
        self.ensure_live_keys(cpu_keys)?;
        self.stats.cpu_hits += cpu_keys.len() as u64;
        if gpu_keys.is_empty() {
            if !cpu_keys.is_empty() {
                self.ram_cache.release();
                self.ram_cache.protect(cpu_keys)?;
            }
            return Ok(());
        }
        self.demand_inner(compute_stream, layer_base, layer_experts, gpu_keys, Some(scales), cpu_keys)
    }

    /// Ensure every expert in `keys` is resident in Tier-1 VRAM before `compute_stream` runs.
    /// Overlaps Tier-2 RAM-hit PCIe HtoD with `demand_ring` + in-flight `prefetch_ring` NVMe I/O!
    pub fn demand(
        &mut self,
        compute_stream: &Stream,
        layer_base: usize,
        layer_experts: usize,
        keys: &[usize],
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.demand_inner(compute_stream, layer_base, layer_experts, keys, None, &[])
    }

    /// Whether a unique key set can be leased in VRAM and its misses backed in RAM.
    pub fn can_demand(&self, keys: &[usize]) -> bool {
        let mut vram = [0; 2];
        let mut ram = [0; 2];
        for &key in keys {
            if self.catalog.entries.get(key).is_none_or(|e| e.is_pruned()) {
                return false;
            }
            let cold = usize::from(self.vram_cache.is_cold[key]);
            vram[cold] += 1;
            if self.vram_cache.peek(key).is_none() {
                ram[usize::from(self.ram_cache.is_cold[key])] += 1;
            }
        }
        // Pending reads for other keys still occupy slots and cannot be evicted.
        for ticket in self.spec.tickets.iter().flatten() {
            let key = ticket.key;
            if self.ram_cache.pending(key).is_some()
                && (self.vram_cache.peek(key).is_some() || !keys.contains(&key))
            {
                ram[usize::from(self.ram_cache.is_cold[key])] += 1;
            }
        }
        vram[0] <= self.vram_hot_slots && vram[1] <= self.vram_cold_slots
            && ram[0] <= self.ram_hot_slots && ram[1] <= self.ram_cold_slots
    }

    /// Same as `demand`, and also mirrors any missing `Exl3ScaleBank` (`suh`/`svh`) scales into the
    /// assigned VRAM slots on `copy_stream` before recording `copy_done` for `compute_stream`.
    pub fn demand_with_scales(
        &mut self,
        compute_stream: &Stream,
        layer_base: usize,
        layer_experts: usize,
        keys: &[usize],
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.demand_inner(compute_stream, layer_base, layer_experts, keys, Some(scales), &[])
    }

    fn promote_demand(&mut self, source: usize, target: Ticket, scales: Option<&mut scales::Exl3ScaleBank>)
        -> Result<(), Box<dyn std::error::Error>> {
        let key = target.key;
        let upload = if let Some(bank) = scales.filter(|_| self.vram_cache.hot.layer_lru.is_some()) {
            let copies = std::array::from_fn(|p| self.trellis_copy(key, source, target.slot, p));
            bank.stage_expert(&self.copy_stream, key, target.slot, copies).map(|()| self.record_htod(key, target.slot))
        } else {
            self.enqueue_htod(key, source, target.slot)
        };
        // Reserving the target may have displaced an old map entry even if a
        // later upload fails. Rebuild the map before the next graph uses it.
        self.dev_map_dirty = true;
        if let Err(error) = upload {
            // The sequential driver fallback may have submitted a prefix.
            // Keep the destination reserved if the stream cannot be drained.
            if let Err(sync_err) = self.copy_stream.synchronize() {
                self.copy_stream_poisoned = true;
                return Err(sync_err.into());
            }
            self.vram_cache.abort(target)?;
            return Err(error.into());
        }
        self.vram_cache.publish(target)?;
        self.host_map.as_i32_mut()[key] = target.slot as i32;
        Ok(())
    }

    fn demand_inner(
        &mut self,
        compute_stream: &Stream,
        _layer_base: usize,
        _layer_experts: usize,
        keys: &[usize],
        mut scales: Option<&mut scales::Exl3ScaleBank>,
        extra_ram_protect: &[usize],
    ) -> Result<(), Box<dyn std::error::Error>> {
        if keys.is_empty() {
            return Ok(());
        }
        self.ensure_live_keys(keys)?;
        // 1. Score speculative prefetch hits and non-blockingly reap early completions!
        if self.spec.count > 0 {
            for i in 0..self.spec.count {
                if let Some(t) = self.spec.tickets[i] {
                    if keys.contains(&t.key) {
                        self.stats.spec_hits += 1;
                    }
                }
            }
            self.poll_spec_prefetch(false)?;
        }

        // 2. Protect Tier-1 VRAM hits
        self.vram_cache.release();
        self.vram_cache.protect(keys)?;

        self.miss_buf.clear();
        for &key in self.vram_cache.current_keys() {
            if self.vram_cache.peek(key).is_none() {
                self.miss_buf.push(key);
            }
        }
        let uniq_len = self.vram_cache.current_keys().len();
        let miss_len = self.miss_buf.len();
        self.stats.vram_hits += (uniq_len - miss_len) as u64;
        self.stats.vram_misses += miss_len as u64;

        if miss_len > 0 {
            // Host-sync any prior async L+1 RAM->VRAM promotion BEFORE releasing/evicting ram_cache slots!
            if self.bg_copy_pending {
                self.copy_done.synchronize()?;
                self.bg_copy_pending = false;
            }
            // 3. Protect all VRAM misses + any active CPU-offloaded RAM experts in Tier-2 2Q/LFU RAM!
            self.ram_cache.release();
            if extra_ram_protect.is_empty() {
                self.ram_cache.protect(&self.miss_buf)?;
            } else {
                let mut prot = Vec::with_capacity(miss_len + extra_ram_protect.len());
                prot.extend_from_slice(&self.miss_buf);
                prot.extend_from_slice(extra_ram_protect);
                self.ram_cache.protect(&prot)?;
            }

            if self.has_prev_compute {
                self.copy_stream.wait(&self.prev_compute_done)?;
            }

            // 4. Separate ready Tier-2 RAM hits from cold/in-flight misses; start RAM-hit HtoD immediately!
            self.cold_buf.clear();
            self.demand_jobs.clear();
            self.demand_ops.clear();
            let fd = self.file.fd();

            let mut ready_hits = 0u64;
            for i in 0..self.miss_buf.len() {
                let key = self.miss_buf[i];
                if let Some(ram_slot) = self.ram_cache.peek(key) {
                    ready_hits += 1;
                    if let Some(vticket) = self.vram_cache.reserve(key, false)? {
                        self.promote_demand(ram_slot, vticket, scales.as_deref_mut())?;
                    }
                } else {
                    self.cold_buf.push(key);
                    if let Some(rticket) = self.ram_cache.reserve(key, false)? {
                        let entry = &self.catalog.entries[key];
                        for p in 0..3 {
                            let comp = entry.components[p];
                            let off = self.ram_slot_byte_offset(p, rticket.slot);
                            let fidx = self.ram_slot_fixed_buf_idx(p, rticket.slot);
                            let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(off) };
                            self.demand_ops.push(ReadOp {
                                fd,
                                offset: comp.offset,
                                dst,
                                len: comp.aligned_len,
                                user_data: (self.demand_jobs.len() * 3 + p) as u64,
                                fixed_buf_idx: fidx,
                            });
                        }
                        self.demand_jobs.push(rticket);
                    }
                }
            }

            let new_disk = self.demand_jobs.len() as u64;
            self.stats.disk_misses += new_disk;
            self.stats.ram_hits += (miss_len as u64).saturating_sub(new_disk).max(ready_hits);

            // 5. Execute unpredicted cold NVMe reads concurrently with RAM-hit PCIe HtoD & in-flight prefetch!
            self.read_demand_and_publish()?;
            // 6. Drain ONLY still-pending speculative prefetches that are actually needed by `cold_buf`!
            // Unneeded speculative misses stay in-flight asynchronously and never stall this layer's critical path!
            if self.spec.count > 0 {
                let mut wait_needed = self.cold_buf.iter().any(|&k| self.ram_cache.pending(k).is_some());
                if !wait_needed {
                    self.poll_spec_prefetch(false)?;
                } else {
                    while wait_needed && self.spec.count > 0 && self.spec.completed_sqes < self.spec.submitted_sqes {
                        self.reap_spec_batch(1, false)?;
                        wait_needed = self.cold_buf.iter().any(|&k| self.ram_cache.pending(k).is_some());
                    }
                }
            }

            // 7. Promote freshly loaded cold misses from Pinned RAM -> VRAM
            for i in 0..self.cold_buf.len() {
                let key = self.cold_buf[i];
                if let Some(vticket) = self.vram_cache.reserve(key, false)? {
                    let ram_slot = self.ram_cache.peek(key).ok_or("expert not ready in RAM")?;
                    self.promote_demand(ram_slot, vticket, scales.as_deref_mut())?;
                }
            }

            // Mirror ALL VRAM evictions & insertions globally into dev_map (48 KiB = ~2 us over PCIe Gen4!)
            // with 3-tier encoding (>=0 VRAM, -2 Tier-2 RAM, -1 Cold NVMe)!
            self.fill_host_map_tiered();
            let total_bytes = self.vram_cache.map_slice().len() * std::mem::size_of::<i32>();
            unsafe {
                self.copy_stream.htod_async(
                    self.dev_map.ptr(),
                    self.host_map.as_ptr(),
                    total_bytes,
                )?;
            }
            if let Some(sb) = scales.as_deref_mut() {
                for &key in self.vram_cache.current_keys() {
                    if let Some(vslot) = self.vram_cache.peek(key) {
                        sb.sync_slot_async(&self.copy_stream, key, vslot)?;
                    }
                }
            }
            if self.k2_dirty {
                let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
                for p in 0..3 {
                    unsafe {
                        self.copy_stream.htod_async(
                            self.d_k2[p].ptr(),
                            self.h_k2[p].as_ptr(),
                            k2_bytes,
                        )?;
                    }
                }
                self.k2_dirty = false;
            }
            self.copy_done.record(&self.copy_stream)?;
            compute_stream.wait(&self.copy_done)?;
            self.dev_map_dirty = false;
        } else {
            // Protect any active CPU-offloaded RAM keys so subsequent `start_spec_prefetch` cannot evict them!
            if !extra_ram_protect.is_empty() {
                if self.bg_copy_pending {
                    self.copy_done.synchronize()?;
                    self.bg_copy_pending = false;
                }
                self.ram_cache.release();
                self.ram_cache.protect(extra_ram_protect)?;
            }
            let mut need_fence = self.bg_copy_pending;
            if self.dev_map_dirty || self.k2_dirty {
                if self.has_prev_compute {
                    self.copy_stream.wait(&self.prev_compute_done)?;
                }
                if self.dev_map_dirty {
                    self.fill_host_map_tiered();
                    let total_bytes = self.vram_cache.map_slice().len() * std::mem::size_of::<i32>();
                    unsafe {
                        self.copy_stream.htod_async(
                            self.dev_map.ptr(),
                            self.host_map.as_ptr(),
                            total_bytes,
                        )?;
                    }
                    self.dev_map_dirty = false;
                }
                if self.k2_dirty {
                    let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
                    for p in 0..3 {
                        unsafe {
                            self.copy_stream.htod_async(
                                self.d_k2[p].ptr(),
                                self.h_k2[p].as_ptr(),
                                k2_bytes,
                            )?;
                        }
                    }
                    self.k2_dirty = false;
                }
                need_fence = true;
            }
            if let Some(sb) = scales.as_deref_mut() {
                // Even on 100% VRAM hit, ensure scales for all active slots are mirrored (no-op once cached).
                for &key in self.vram_cache.current_keys() {
                    if let Some(vslot) = self.vram_cache.peek(key) {
                        if sb.sync_slot_async(&self.copy_stream, key, vslot)? {
                            need_fence = true;
                        }
                    }
                }
            }
            if need_fence {
                self.copy_done.record(&self.copy_stream)?;
                compute_stream.wait(&self.copy_done)?;
            }
        }

        self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
        #[cfg(debug_assertions)]
        {
            self.vram_cache.assert_invariants();
            self.ram_cache.assert_invariants();
        }
        Ok(())
    }

    /// Milestone 7: Asynchronous L+1 Tier-2 RAM -> Tier-1 VRAM Pre-Promotion!
    /// Called right AFTER Layer L's `exl3.run_moe()` is enqueued and BEFORE `mark_compute_done()`
    /// (so `prev_compute_done` still points to finished Layer L-1 and Layer L's active VRAM slots remain
    /// `leased = true` and CANNOT be evicted!).
    /// Overlaps L+1's 23.5 GB/s PCIe HtoD concurrently with Layer L MoE + Layer L+1 Attention!
    /// Never modifies GPU `dev_map` or `d_k2` while Layer L runs (`dev_map_dirty = true` flushes at L+1).
    pub fn promote_next_layer_ram_async(
        &mut self,
        ranked_keys: &[usize],
        max_promote: usize,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        self.promote_next_layer_ram_async_inner(ranked_keys, max_promote, Some(scales))
    }

    /// Format-agnostic variant of [`Self::promote_next_layer_ram_async`] for self-contained expert
    /// slabs (such as native MXFP4 `M3TISPK4` packs that carry inline E8M0 scales).
    pub fn promote_next_layer_ram_async_raw(
        &mut self,
        ranked_keys: &[usize],
        max_promote: usize,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        self.promote_next_layer_ram_async_inner(ranked_keys, max_promote, None)
    }

    fn promote_next_layer_ram_async_inner(
        &mut self,
        ranked_keys: &[usize],
        max_promote: usize,
        mut scales: Option<&mut scales::Exl3ScaleBank>,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        if ranked_keys.is_empty() || max_promote == 0 {
            return Ok(0);
        }
        let mut cands = [0usize; 16];
        let mut n_cands = 0usize;
        let cap = max_promote.min(cands.len());
        for &k in ranked_keys {
            if n_cands >= cap {
                break;
            }
            if self.catalog.entries.get(k).is_none_or(|e| e.is_pruned()) {
                continue;
            }
            if self.vram_cache.peek(k).is_none() && self.ram_cache.peek(k).is_some() {
                cands[n_cands] = k;
                n_cands += 1;
            }
        }
        if n_cands == 0 {
            return Ok(0);
        }
        // Extend `ram_cache` leases to include our new DMA sources alongside Layer L's leased keys
        // so any subsequent `start_spec_prefetch` cannot evict a RAM buffer mid-DMA!
        let mut keep_ram = Vec::with_capacity(self.ram_cache.current_keys().len() + n_cands);
        keep_ram.extend_from_slice(self.ram_cache.current_keys());
        for &k in &cands[..n_cands] {
            if !keep_ram.contains(&k) {
                keep_ram.push(k);
            }
        }
        self.ram_cache.release();
        self.ram_cache.protect(&keep_ram)?;

        if self.has_prev_compute {
            self.copy_stream.wait(&self.prev_compute_done)?;
        }
        let mut promoted = 0usize;
        for &key in &cands[..n_cands] {
            if let Some(rslot) = self.ram_cache.peek(key) {
                if let Some(vticket) = self.vram_cache.reserve(key, true)? {
                    self.enqueue_htod(key, rslot, vticket.slot)?;
                    if let Some(sb) = scales.as_deref_mut() {
                        sb.sync_slot_async(&self.copy_stream, key, vticket.slot)?;
                    }
                    self.vram_cache.publish(vticket)?;
                    promoted += 1;
                }
            }
        }
        if promoted > 0 {
            self.dev_map_dirty = true;
            self.copy_done.record(&self.copy_stream)?;
            self.bg_copy_pending = true;
            self.stats.ram_hits += promoted as u64;
        }
        Ok(promoted)
    }

    /// Pre-gating: stage up to `max` of `ranked_keys` that sit in RAM but not VRAM into
    /// VRAM on `copy_stream`, the same way a demand miss is staged, and publish them in the
    /// host map. Victims come from the keys' layer LRU and never from leased slots. The
    /// caller must flush the map and fence the copy stream before the GPU routes that layer.
    pub fn prefetch_vram(
        &mut self,
        ranked_keys: &[usize],
        max: usize,
        scales: &mut scales::Exl3ScaleBank,
        staged: &mut Vec<usize>,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        staged.clear();
        if max == 0 {
            return Ok(0);
        }
        let mut waited = false;
        for &key in ranked_keys {
            if staged.len() >= max {
                break;
            }
            if self.vram_cache.peek(key).is_some() || staged.contains(&key) {
                continue;
            }
            let Some(ram_slot) = self.ram_cache.peek(key) else { continue };
            if !waited && self.has_prev_compute {
                self.copy_stream.wait(&self.prev_compute_done)?;
                waited = true;
            }
            let Some(ticket) = self.vram_cache.reserve(key, true)? else { continue };
            self.promote_demand(ram_slot, ticket, Some(&mut *scales))?;
            staged.push(key);
        }
        Ok(staged.len())
    }

    /// Flush any deferred `dev_map` / `d_k2` updates before a zero-demand GPU pass (`DraftResident`/`WarpZeroSync`).
    pub fn flush_dev_map_if_dirty(&mut self, compute_stream: &Stream) -> Result<(), m3tis_cuda::CudaError> {
        if !self.dev_map_dirty && !self.k2_dirty && !self.bg_copy_pending {
            return Ok(());
        }
        if self.has_prev_compute {
            self.copy_stream.wait(&self.prev_compute_done)?;
        }
        if self.dev_map_dirty {
            let slice_map = self.vram_cache.map_slice();
            let total_bytes = slice_map.len() * std::mem::size_of::<i32>();
            self.host_map.as_i32_mut()[..slice_map.len()].copy_from_slice(slice_map);
            unsafe {
                self.copy_stream.htod_async(
                    self.dev_map.ptr(),
                    self.host_map.as_ptr(),
                    total_bytes,
                )?;
            }
            self.dev_map_dirty = false;
        }
        if self.k2_dirty {
            let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
            for p in 0..3 {
                unsafe {
                    self.copy_stream.htod_async(
                        self.d_k2[p].ptr(),
                        self.h_k2[p].as_ptr(),
                        k2_bytes,
                    )?;
                }
            }
            self.k2_dirty = false;
        }
        self.copy_done.record(&self.copy_stream)?;
        compute_stream.wait(&self.copy_done)?;
        Ok(())
    }

    pub fn mark_compute_done(&mut self, compute_stream: &Stream) -> Result<(), m3tis_cuda::CudaError> {
        self.prev_compute_done.record(compute_stream)?;
        self.has_prev_compute = true;
        Ok(())
    }

    /// Non-blocking poll of any in-flight `prefetch_ring` completions (used by Oracle Self-Spec & Warp mode).
    pub fn poll_spec_only(&mut self) -> io::Result<()> {
        if self.spec.count > 0 {
            self.poll_spec_prefetch(false)?;
        }
        Ok(())
    }

    #[inline]
    pub fn spec_inflight_count(&self) -> usize {
        self.spec.count
    }

    // =========================================================================
    // Milestone 5B: Double-Buffered Expert-Major Streaming Prefill Ring API
    // =========================================================================

    #[inline]
    pub fn pf_stage_ptr_table(&self, comp: usize) -> CuDevicePtr {
        self.pf_stage_ptrs[comp].ptr()
    }

    #[inline]
    pub fn pf_stage_k2_ptr(&self, comp: usize) -> CuDevicePtr {
        self.pf_d_k2[comp].ptr()
    }

    #[inline]
    pub fn record_pf_vram_hits(&mut self, n: usize) {
        self.stats.vram_hits += n as u64;
    }

    /// Ensure any in-flight decode speculative prefetch or background promotion finishes before streaming prefill.
    pub fn pf_begin(&mut self, compute_stream: &Stream) -> Result<(), Box<dyn std::error::Error>> {
        if self.copy_stream_poisoned {
            return Err("expert cache copy_stream poisoned after unrecoverable DMA drain failure".into());
        }
        if self.bg_copy_pending {
            self.copy_done.synchronize()?;
            self.bg_copy_pending = false;
        }
        if self.spec.count > 0 {
            if self.spec.submit_uncertain {
                // Non-blocking peek only: uncertain submit entries stay retired without stalling prefill.
                let _ = self.poll_spec_prefetch(false);
            } else {
                self.poll_spec_prefetch(true)?;
            }
        }
        // Drain any abandoned in-flight prefill wave before admitting a new demand-ring batch.
        self.drain_abandoned_pf_wave()?;
        if self.has_prev_compute {
            self.copy_stream.wait(&self.prev_compute_done)?;
            self.has_prev_compute = false;
        }
        // Wait for any stage-ring waves left armed by exclusive decode before reusing `pf_stage_*`.
        for b in 0..PF_RING_BUFS {
            if self.pf_compute_armed[b] {
                self.copy_stream.wait(&self.pf_compute_done[b])?;
            }
            if self.pf_copy_armed[b] {
                self.pf_copy_done[b].synchronize()?;
            }
        }
        // Also ensure all Tier-1 VRAM experts' scales are already mirrored (no-op if prewarmed)
        self.pf_copy_armed = [false; PF_RING_BUFS];
        self.pf_compute_armed = [false; PF_RING_BUFS];
        let _ = compute_stream;
        Ok(())
    }

    /// Mirror any unsynced scales for Tier-1 VRAM hits used in a streaming prefill layer.
    pub fn pf_sync_vram_scales(
        &mut self,
        compute_stream: &Stream,
        vram_pairs: &[(usize, usize)], // (global_key, vram_slot)
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(), m3tis_cuda::CudaError> {
        let mut any = false;
        for &(gkey, vslot) in vram_pairs {
            if scales.sync_slot_async(&self.copy_stream, gkey, vslot)? {
                any = true;
            }
        }
        if any {
            self.copy_done.record(&self.copy_stream)?;
            compute_stream.wait(&self.copy_done)?;
        }
        Ok(())
    }

    /// Non-blocking `io_uring` `read_fixed` submission of `keys` (`<= PF_WAVE_SLOTS`, sorted by file offset!)
    /// directly into `pf_stage_ram[buf]`. Returns in ~5 µs while NVMe streams at ~6.8 GB/s!
    pub fn pf_submit_nvme_wave(&mut self, buf: usize, keys: &[usize]) -> Result<(), Box<dyn std::error::Error>> {
        if self.demand_ring_poisoned
            || self.pf_io_inflight_sqes > 0
            || self.io.demand.is_poisoned()
            || self.io.demand.inflight_sqes() > 0
            || self.io.demand.sq_ready() > 0
        {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!(
                    "demand io_uring ring unavailable for new wave (poisoned={}, inflight={})",
                    self.demand_ring_poisoned || self.io.demand.is_poisoned(),
                    self.pf_io_inflight_sqes.max(self.io.demand.inflight_sqes())
                ),
            )
            .into());
        }
        debug_assert!(buf < PF_RING_BUFS);
        debug_assert!(keys.len() <= PF_WAVE_SLOTS);
        if keys.is_empty() {
            return Ok(());
        }
        self.ensure_live_keys(keys)?;
        if self.pf_copy_armed[buf] {
            self.pf_copy_done[buf].synchronize()?;
            self.pf_copy_armed[buf] = false;
        }
        self.pf_io_ops.clear();
        let fd = self.file.fd();
        let slot_base = buf * PF_WAVE_SLOTS;
        for (i, &key) in keys.iter().enumerate() {
            let entry = &self.catalog.entries[key];
            let s = slot_base + i;
            for p in 0..3 {
                let comp = entry.components[p];
                let dst = unsafe { self.pf_stage_ram[p].as_mut_ptr().add(s * self.hot_strides[p]) };
                self.pf_io_ops.push(ReadOp {
                    fd,
                    offset: comp.offset,
                    dst,
                    len: comp.aligned_len,
                    user_data: (i * 3 + p) as u64,
                    fixed_buf_idx: self.pf_stage_ram_buf_idx[p],
                });
            }
        }
        let expected_sqes = self.pf_io_ops.len();
        match self
            .io
            .demand
            .submit_async_checked(&self.pf_io_ops, &mut self.io.demand_stats)
        {
            Ok(n) if n == expected_sqes => {
                self.pf_io_inflight_sqes = n;
                self.pf_io_inflight_experts = keys.len();
                Ok(())
            }
            Ok(n) => {
                self.demand_ring_poisoned = true;
                self.pf_io_inflight_sqes = 0;
                self.pf_io_inflight_experts = 0;
                Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!("partial prefill io_uring submit: {n}/{expected_sqes} SQEs"),
                )
                .into())
            }
            Err((e, queued)) => {
                if queued > 0 {
                    self.demand_ring_poisoned = true;
                }
                self.pf_io_inflight_sqes = 0;
                self.pf_io_inflight_experts = 0;
                Err(e.into())
            }
        }
    }

    /// Block until the currently in-flight streaming prefill NVMe wave completes.
    pub fn pf_reap_nvme_wave(&mut self) -> io::Result<()> {
        let mut rem = self.pf_io_inflight_sqes;
        if rem == 0 {
            return Ok(());
        }
        let mut ud = [0u64; 64];
        let mut res = [0i32; 64];
        let mut first_err: Option<io::Error> = None;
        while rem > 0 {
            let got = loop {
                match self.io.demand.reap_async(
                    &mut ud[..rem],
                    &mut res[..rem],
                    rem as u32,
                    &mut self.io.demand_stats,
                ) {
                    Ok(g) => break g,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        self.demand_ring_poisoned = true;
                        self.pf_io_inflight_sqes = 0;
                        self.pf_io_inflight_experts = 0;
                        return Err(e);
                    }
                }
            };
            if got == 0 {
                self.demand_ring_poisoned = true;
                self.pf_io_inflight_sqes = 0;
                self.pf_io_inflight_experts = 0;
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "prefill io_uring reap returned 0 before wave completed",
                ));
            }
            for i in 0..got {
                if res[i] < 0 {
                    if first_err.is_none() {
                        first_err = Some(io::Error::from_raw_os_error(-res[i]));
                    }
                } else {
                    let expected = self.pf_io_ops.get(ud[i] as usize).map_or(0, |op| op.len);
                    if (res[i] as usize) != expected && first_err.is_none() {
                        first_err = Some(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "short prefill io_uring read: got {} bytes, expected {expected}",
                                res[i]
                            ),
                        ));
                    }
                }
            }
            rem -= got;
        }
        self.stats.disk_misses += self.pf_io_inflight_experts as u64;
        self.stats.vram_misses += self.pf_io_inflight_experts as u64;
        self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
        self.pf_io_inflight_sqes = 0;
        self.pf_io_inflight_experts = 0;
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    /// Copy `keys` (`<= PF_WAVE_SLOTS`) into `pf_stage_vram[buf]` on `copy_stream` (waiting for prior
    /// compute on `buf`), mirror scales & k2s, and make `compute_stream` wait for the copy!
    /// - `from_tier2_ram = true`: copies straight from `ram_slabs` (zero NVMe, zero RAM eviction!).
    /// - `from_tier2_ram = false`: copies from `pf_stage_ram[buf]` (freshly reaped NVMe wave!).
    pub fn pf_stage_htod_wave(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
        keys: &[usize],
        from_tier2_ram: bool,
        scales: &scales::Exl3ScaleBank,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pf_stage_htod_wave_inner(compute_stream, buf, keys, from_tier2_ram, Some(scales))
    }

    /// Format-agnostic variant of [`Self::pf_stage_htod_wave`] for self-contained expert slabs
    /// (such as native MXFP4 `M3TISPK4`).
    pub fn pf_stage_htod_wave_raw(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
        keys: &[usize],
        from_tier2_ram: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pf_stage_htod_wave_inner(compute_stream, buf, keys, from_tier2_ram, None)
    }

    fn pf_stage_htod_wave_inner(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
        keys: &[usize],
        from_tier2_ram: bool,
        scales: Option<&scales::Exl3ScaleBank>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        debug_assert!(buf < PF_RING_BUFS);
        debug_assert!(keys.len() <= PF_WAVE_SLOTS);
        if keys.is_empty() {
            return Ok(());
        }
        self.ensure_live_keys(keys)?;
        if self.pf_compute_armed[buf] {
            self.copy_stream.wait(&self.pf_compute_done[buf])?;
        }
        // Only sync previous `pf_copy_done[buf]` on host if we must overwrite `pf_h_k2[buf]` (mixed-bitwidth)
        // or `pf_stage_ram[buf]` (NVMe prefill). Uniform Tier-2 RAM streaming is 100% async with ZERO host sync!
        let need_k2_upload = self.is_mixed || !from_tier2_ram;
        if need_k2_upload && self.pf_copy_armed[buf] {
            self.pf_copy_done[buf].synchronize()?;
            self.pf_copy_armed[buf] = false;
        }
        let slot_base = buf * PF_WAVE_SLOTS;
        for (i, &key) in keys.iter().enumerate() {
            let stage_slot = slot_base + i;
            let entry = &self.catalog.entries[key];
            let rslot = if from_tier2_ram {
                Some(self.ram_cache.peek(key).ok_or("pf_stage_htod_wave: key missing from Tier-2 RAM")?)
            } else {
                None
            };
            for p in 0..3 {
                let len = entry.components[p].aligned_len;
                let src = if let Some(rs) = rslot {
                    let off = self.ram_slot_byte_offset(p, rs);
                    unsafe { self.ram_slabs[p].as_ptr().add(off) }
                } else {
                    unsafe { self.pf_stage_ram[p].as_ptr().add(stage_slot * self.hot_strides[p]) }
                };
                let dst = self.pf_stage_vram[p].at(stage_slot * self.hot_strides[p]);
                unsafe {
                    self.copy_stream.htod_async(dst, src, len)?;
                }
                self.stats.htod_bytes += len as u64;
                if need_k2_upload {
                    self.pf_h_k2[buf][p].as_i32_mut()[i] = entry.components[p].k2 as i32;
                }
            }
            if let Some(sb) = scales {
                sb.pf_copy_slot_async(&self.copy_stream, key, stage_slot)?;
            }
        }
        if need_k2_upload {
            for p in 0..3 {
                let dst = self.pf_d_k2[p].at(slot_base * 4);
                unsafe {
                    self.copy_stream.htod_async(dst, self.pf_h_k2[buf][p].as_ptr(), keys.len() * 4)?;
                }
            }
        }
        if from_tier2_ram {
            self.stats.ram_hits += keys.len() as u64;
            self.stats.vram_misses += keys.len() as u64;
        }
        self.pf_copy_done[buf].record(&self.copy_stream)?;
        self.pf_copy_armed[buf] = true;
        compute_stream.wait(&self.pf_copy_done[buf])?;
        Ok(())
    }

    pub fn pf_mark_wave_compute_done(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
    ) -> Result<(), m3tis_cuda::CudaError> {
        debug_assert!(buf < PF_RING_BUFS);
        self.pf_compute_done[buf].record(compute_stream)?;
        self.pf_compute_armed[buf] = true;
        Ok(())
    }

    /// Finish streaming prefill cleanly: synchronize any remaining HtoD copy events before returning to decode.
    pub fn pf_end(&mut self) -> Result<(), m3tis_cuda::CudaError> {
        debug_assert_eq!(self.pf_io_inflight_sqes, 0);
        for b in 0..PF_RING_BUFS {
            if self.pf_copy_armed[b] {
                self.pf_copy_done[b].synchronize()?;
                self.pf_copy_armed[b] = false;
            }
            self.pf_compute_armed[b] = false;
        }
        self.pf_finish_ahead();
        Ok(())
    }

    /// Stop and drain any active Layer-Ahead NVMe streamer job and fold its stats into `self.stats`.
    pub fn pf_finish_ahead(&mut self) {
        if let Some(ref mut ah) = self.ahead {
            ah.finish_and_drain();
            let (bytes, exps) = ah.take_stats();
            self.ahead_disk_bytes += bytes;
            self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
            self.stats.disk_misses += exps;
            self.stats.vram_misses += exps;
        }
    }

    /// Synchronize any in-flight `pf_copy_done` events and release all Layer-Ahead ring slots `< layer_end`.
    pub fn pf_sync_copies_and_release_ahead(&mut self, layer_end: usize) -> Result<(), m3tis_cuda::CudaError> {
        for b in 0..PF_RING_BUFS {
            if self.pf_copy_armed[b] {
                self.pf_copy_done[b].synchronize()?;
                self.pf_copy_armed[b] = false;
            }
        }
        if let Some(ref ah) = self.ahead {
            ah.release_up_to(layer_end);
        }
        Ok(())
    }

    /// Copy a wave of `<= PF_WAVE_SLOTS` experts straight from `LayerAheadStreamer` ring slots
    /// `(global_key, plan_idx)` into `pf_stage_vram[buf]` at 23.5 GB/s PCIe Gen4!
    /// When `release_tail_on_sync` is `Some(t)`, releases ring slots `< t` right after `pf_copy_done[buf]` finishes.
    pub fn pf_stage_htod_from_ahead(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
        items: &[(usize, usize)],
        scales: &scales::Exl3ScaleBank,
        release_tail_on_sync: Option<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pf_stage_htod_from_ahead_inner(
            compute_stream,
            buf,
            items,
            Some(scales),
            release_tail_on_sync,
        )
    }

    /// Format-agnostic variant of [`Self::pf_stage_htod_from_ahead`] for self-contained expert
    /// slabs (such as native MXFP4 `M3TISPK4`).
    pub fn pf_stage_htod_from_ahead_raw(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
        items: &[(usize, usize)],
        release_tail_on_sync: Option<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pf_stage_htod_from_ahead_inner(
            compute_stream,
            buf,
            items,
            None,
            release_tail_on_sync,
        )
    }

    fn pf_stage_htod_from_ahead_inner(
        &mut self,
        compute_stream: &Stream,
        buf: usize,
        items: &[(usize, usize)],
        scales: Option<&scales::Exl3ScaleBank>,
        release_tail_on_sync: Option<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        debug_assert!(buf < PF_RING_BUFS);
        debug_assert!(items.len() <= PF_WAVE_SLOTS);
        if items.is_empty() {
            return Ok(());
        }
        for &(key, _) in items {
            if self.catalog.entries.get(key).is_none_or(|e| e.is_pruned()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("attempted to stage pruned or out-of-range expert key {key}"),
                )
                .into());
            }
        }
        if self.pf_compute_armed[buf] {
            self.copy_stream.wait(&self.pf_compute_done[buf])?;
        }
        if self.pf_copy_armed[buf] {
            self.pf_copy_done[buf].synchronize()?;
            self.pf_copy_armed[buf] = false;
        }
        let ah = self.ahead.as_ref().ok_or("LayerAheadStreamer not initialized")?;
        if let Some(rel) = release_tail_on_sync {
            ah.release_up_to(rel);
        }
        let slot_base = buf * PF_WAVE_SLOTS;
        for (i, &(key, pidx)) in items.iter().enumerate() {
            let stage_slot = slot_base + i;
            let entry = &self.catalog.entries[key];
            for p in 0..3 {
                let len = entry.components[p].aligned_len;
                let src = ah.slot_ptr(p, pidx);
                let dst = self.pf_stage_vram[p].at(stage_slot * self.hot_strides[p]);
                unsafe {
                    self.copy_stream.htod_async(dst, src, len)?;
                }
                self.stats.htod_bytes += len as u64;
                self.pf_h_k2[buf][p].as_i32_mut()[i] = entry.components[p].k2 as i32;
            }
            if let Some(sb) = scales {
                sb.pf_copy_slot_async(&self.copy_stream, key, stage_slot)?;
            }
        }
        for p in 0..3 {
            let dst = self.pf_d_k2[p].at(slot_base * 4);
            unsafe {
                self.copy_stream.htod_async(dst, self.pf_h_k2[buf][p].as_ptr(), items.len() * 4)?;
            }
        }
        self.pf_copy_done[buf].record(&self.copy_stream)?;
        self.pf_copy_armed[buf] = true;
        compute_stream.wait(&self.pf_copy_done[buf])?;
        Ok(())
    }

    /// Boot-time Exclusive Tier-1 VRAM + Tier-2 RAM Pre-Warming:
    /// 1. Sequentially streams the hottest Zipf experts evenly across all MoE layers straight from NVMe
    ///    into Tier-1 VRAM + scales + `dev_map` (~2.5s), then promotes the hottest 85% into scan-resistant `A_m`.
    /// 2. When `fill_ram` is true, streams the NEXT exclusive Zipf tier (disjoint from VRAM -> 0 duplication!)
    ///    straight into Tier-2 Pinned RAM (~3-4s at ~6.5 GB/s NVMe) and locks its hottest 85% in `A_m`.
    /// Together, Tier-1 VRAM + Tier-2 RAM hold ~45-50% of the entire 320B model hot from token #0!
    pub fn prewarm_vram(
        &mut self,
        compute_stream: &Stream,
        scales: &mut scales::Exl3ScaleBank,
        fill_cold: bool,
        fill_ram: bool,
    ) -> Result<(usize, usize, f64), Box<dyn std::error::Error>> {
        self.prewarm_vram_inner(compute_stream, Some(scales), fill_cold, fill_ram)
    }

    /// Format-agnostic variant of [`Self::prewarm_vram`] for self-contained expert slabs
    /// (such as native MXFP4 `M3TISPK4`).
    pub fn prewarm_vram_raw(
        &mut self,
        compute_stream: &Stream,
        fill_cold: bool,
        fill_ram: bool,
    ) -> Result<(usize, usize, f64), Box<dyn std::error::Error>> {
        self.prewarm_vram_inner(compute_stream, None, fill_cold, fill_ram)
    }

    fn prewarm_vram_inner(
        &mut self,
        compute_stream: &Stream,
        mut scales: Option<&mut scales::Exl3ScaleBank>,
        fill_cold: bool,
        fill_ram: bool,
    ) -> Result<(usize, usize, f64), Box<dyn std::error::Error>> {
        if self.copy_stream_poisoned {
            return Err("expert cache copy_stream poisoned after unrecoverable DMA drain failure".into());
        }
        let t0 = std::time::Instant::now();
        let total = self.catalog.total_experts();
        let mut hot_keys: Vec<((bool, u32, u32, u32), usize)> = Vec::new();
        let mut cold_keys: Vec<((bool, u32, u32, u32), usize)> = Vec::new();
        let epl = self.catalog.experts_per_layer.max(1);
        let pin_first = self.vram_cache.hot.layer_lru.as_ref().is_some_and(|lru| lru.pin_first);
        for k in 0..total {
            let e = &self.catalog.entries[k];
            if e.is_pruned() {
                continue;
            }
            let is_c = self.vram_cache.is_cold[k];
            // Tie-break equal zipf_rank by expert_idx-major so every layer receives an equal share of VRAM!
            let sort_key = (pin_first && k >= epl, e.zipf_rank, (k % epl) as u32, (k / epl) as u32);
            if is_c {
                cold_keys.push((sort_key, k));
            } else {
                hot_keys.push((sort_key, k));
            }
        }
        hot_keys.sort_unstable();
        cold_keys.sort_unstable();

        let take_hot = hot_keys.len().min(self.vram_hot_slots);
        let take_cold = if fill_cold { cold_keys.len().min(self.vram_cold_slots) } else { 0 };
        let mut plan: Vec<usize> = Vec::with_capacity(take_hot + take_cold);
        for &(_, k) in &hot_keys[..take_hot] {
            plan.push(k);
        }
        for &(_, k) in &cold_keys[..take_cold] {
            plan.push(k);
        }

        if self.vram_cache.hot.layer_lru.is_some() {
            // Selection uses training ranks. Physical read order can follow file offsets.
            plan.sort_unstable_by_key(|&k| self.catalog.entries[k].components[0].offset);
        }

        // Batch-load up to 16 experts at a time, with each class fitting its RAM scratch slots.
        let fd = self.file.fd();
        let mut vram_loaded = 0usize;
        let mut remaining = plan.as_slice();
        while !remaining.is_empty() {
            let mut room = [self.ram_hot_slots, self.ram_cold_slots];
            let count = remaining.iter().take(PREWARM_BATCH_SLOTS).take_while(|&&key| {
                let slots = &mut room[usize::from(self.ram_cache.is_cold[key])];
                let fits = *slots > 0;
                *slots = slots.saturating_sub(1);
                fits
            }).count();
            let (chunk, rest) = remaining.split_at(count);
            remaining = rest;
            self.ram_cache.release();
            self.vram_cache.release();
            self.ram_cache.protect(chunk)?;
            self.vram_cache.protect(chunk)?;
            self.demand_jobs.clear();
            self.demand_ops.clear();
            let mut batch_keys = Vec::with_capacity(chunk.len());
            for &key in chunk {
                if self.vram_cache.peek(key).is_some() {
                    continue;
                }
                batch_keys.push(key);
                if let Some(rticket) = self.ram_cache.reserve(key, false)? {
                    let entry = &self.catalog.entries[key];
                    for p in 0..3 {
                        let comp = entry.components[p];
                        let off = self.ram_slot_byte_offset(p, rticket.slot);
                        let fidx = self.ram_slot_fixed_buf_idx(p, rticket.slot);
                        let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(off) };
                        self.demand_ops.push(ReadOp {
                            fd,
                            offset: comp.offset,
                            dst,
                            len: comp.aligned_len,
                            user_data: (self.demand_jobs.len() * 3 + p) as u64,
                            fixed_buf_idx: fidx,
                        });
                    }
                    self.demand_jobs.push(rticket);
                }
            }
            self.read_demand_and_publish()?;
            for &key in &batch_keys {
                if let Some(rslot) = self.ram_cache.peek(key) {
                    if let Some(vticket) = self.vram_cache.reserve(key, false)? {
                        self.enqueue_htod(key, rslot, vticket.slot)?;
                        if let Some(sb) = scales.as_deref_mut() {
                            sb.sync_slot_async(&self.copy_stream, key, vticket.slot)?;
                        }
                        self.vram_cache.publish(vticket)?;
                        vram_loaded += 1;
                    }
                }
            }
            // Wait for copy_stream to finish reading this chunk's ram_slabs before the next chunk can evict/overwrite them!
            self.copy_stream.synchronize()?;
        }
        self.ram_cache.release();
        self.vram_cache.release();

        // Soft-promote top 50% of pre-warmed VRAM experts into Protected (A_m) at hist_freq=2
        // (leaving 35% of A_m + 15% A1 immediately open for the active prompt's working set, and letting
        // any expert hit >=3 times cleanly displace stale prewarmed entries!).
        let v_hot_am = (take_hot * 50) / 100;
        for &(_, k) in &hot_keys[..v_hot_am] {
            self.vram_cache.promote_prewarm_soft(k);
        }
        let v_cold_am = (take_cold * 50) / 100;
        for &(_, k) in &cold_keys[..v_cold_am] {
            self.vram_cache.promote_prewarm_soft(k);
        }

        // Sync global dev_map + mixed k2 tables once
        let slice_map = self.vram_cache.map_slice();
        self.host_map.as_i32_mut()[..slice_map.len()].copy_from_slice(slice_map);
        unsafe {
            self.copy_stream.htod_async(
                self.dev_map.ptr(),
                self.host_map.as_ptr(),
                slice_map.len() * std::mem::size_of::<i32>(),
            )?;
        }
        if self.k2_dirty {
            let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
            for p in 0..3 {
                unsafe {
                    self.copy_stream.htod_async(self.d_k2[p].ptr(), self.h_k2[p].as_ptr(), k2_bytes)?;
                }
            }
            self.k2_dirty = false;
        }
        self.copy_done.record(&self.copy_stream)?;
        compute_stream.wait(&self.copy_done)?;
        self.copy_stream.synchronize()?;

        // Fill RAM from the next Zipf tier in file order. When RAM backs the
        // whole hot class, include hot VRAM keys so their evictions stay off disk.
        let mut ram_loaded = 0usize;
        if fill_ram {
            let rem_hot = if self.keep_hot_in_ram { &hot_keys[..] } else { &hot_keys[take_hot..] };
            let rem_cold = &cold_keys[take_cold..];
            if self.keep_hot_in_ram {
                for &(_, key) in &cold_keys[..take_cold] {
                    self.ram_cache.evict_key(key);
                }
                ram_loaded = hot_keys.iter().filter(|&&(_, key)| self.ram_cache.peek(key).is_some()).count();
            } else if self.vram_cache.hot.layer_lru.is_some() {
                // Keep existing bounce copies only in space the exclusive tier cannot use.
                // Permanent layer-zero weights never need a second copy.
                for (selected, spare) in [
                    (&hot_keys[..take_hot], self.ram_hot_slots.saturating_sub(rem_hot.len())),
                    (&cold_keys[..take_cold], self.ram_cold_slots.saturating_sub(rem_cold.len())),
                ] {
                    let mut kept = 0;
                    for &(_, key) in selected {
                        if self.ram_cache.peek(key).is_none() { continue; }
                        if kept < spare && !(pin_first && key < epl) {
                            kept += 1;
                        } else {
                            self.ram_cache.evict_key(key);
                        }
                    }
                    ram_loaded += kept;
                }
            } else {
                self.ram_cache.clear_entries_keep_freq();
            }
            let r_take_hot = rem_hot.len().min(self.ram_hot_slots);
            let r_take_cold = if fill_cold { rem_cold.len().min(self.ram_cold_slots) } else { 0 };
            let mut ram_plan: Vec<usize> = Vec::with_capacity(r_take_hot + r_take_cold);
            for &(_, k) in &rem_hot[..r_take_hot] {
                ram_plan.push(k);
            }
            for &(_, k) in &rem_cold[..r_take_cold] {
                ram_plan.push(k);
            }
            ram_plan.sort_unstable_by_key(|&k| self.catalog.entries[k].components[0].offset);
            for chunk in ram_plan.chunks(PREWARM_BATCH_SLOTS) {
                self.demand_jobs.clear();
                self.demand_ops.clear();
                for &key in chunk {
                    if self.ram_cache.peek(key).is_some() {
                        continue;
                    }
                    if let Some(rticket) = self.ram_cache.reserve(key, true)? {
                        let entry = &self.catalog.entries[key];
                        for p in 0..3 {
                            let comp = entry.components[p];
                            let off = self.ram_slot_byte_offset(p, rticket.slot);
                            let fidx = self.ram_slot_fixed_buf_idx(p, rticket.slot);
                            let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(off) };
                            self.demand_ops.push(ReadOp {
                                fd,
                                offset: comp.offset,
                                dst,
                                len: comp.aligned_len,
                                user_data: (self.demand_jobs.len() * 3 + p) as u64,
                                fixed_buf_idx: fidx,
                            });
                        }
                        self.demand_jobs.push(rticket);
                    }
                }
                if !self.demand_ops.is_empty() {
                    let added = self.demand_jobs.len();
                    self.read_demand_and_publish()?;
                    ram_loaded += added;
                }
            }

            // Soft-promote top 50% of exclusive Tier-2 RAM experts into Protected (A_m) at hist_freq=2
            // so the active session's full working set locks into RAM A_m with zero warm-run thrashing!
            let r_hot_am = (r_take_hot * 50) / 100;
            for &(_, k) in &rem_hot[..r_hot_am] {
                self.ram_cache.promote_prewarm_soft(k);
            }
            let r_cold_am = (r_take_cold * 50) / 100;
            for &(_, k) in &rem_cold[..r_cold_am] {
                self.ram_cache.promote_prewarm_soft(k);
            }
            // Sync tiered dev_map (>=0 VRAM, -2 RAM, -1 cold) after Step-2 exclusive RAM prewarm!
            self.fill_host_map_tiered();
            unsafe {
                self.copy_stream.htod_async(
                    self.dev_map.ptr(),
                    self.host_map.as_ptr(),
                    self.vram_cache.map_slice().len() * std::mem::size_of::<i32>(),
                )?;
            }
            self.copy_done.record(&self.copy_stream)?;
            compute_stream.wait(&self.copy_done)?;
            self.copy_stream.synchronize()?;
        }

        self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
        Ok((vram_loaded, ram_loaded, t0.elapsed().as_secs_f64()))
    }

    /// Zero-Stall Background Promotion (powers `--preset warp` / `WarpZeroSync`):
    /// - Reaps completed `prefetch_ring` NVMe reads non-blockingly into Tier-2 RAM.
    /// - Promotes up to `max_ram_promote` missing Tier-2 RAM-hit experts into Tier-1 VRAM on `copy_stream`
    ///   (hidden behind DFlash2 draft + Dense Layers 0..2; `wait_bg_promote()` fences right before Layer 3!).
    /// - Fires up to `max_nvme_prefetch` missing cold NVMe experts into `prefetch_ring` asynchronously!
    pub fn promote_async_background(
        &mut self,
        ranked_missing: &[usize],
        max_ram_promote: usize,
        max_nvme_prefetch: usize,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(usize, usize), Box<dyn std::error::Error>> {
        // Ensure any previous round's async copy_stream HtoD has finished reading ram_slabs before
        // releasing/reusing RAM slots (~0 us after a 16+ ms compute token!).
        if self.bg_copy_pending {
            self.copy_done.synchronize()?;
            self.bg_copy_pending = false;
        }
        if self.spec.count > 0 {
            self.poll_spec_prefetch(false)?;
        }
        if ranked_missing.is_empty() {
            return Ok((0, 0));
        }

        // Split missing keys into ready Tier-2 RAM hits vs cold NVMe misses
        let mut ram_ready = Vec::new();
        let mut nvme_cold = Vec::new();
        for &k in ranked_missing {
            if self.vram_cache.peek(k).is_some() {
                continue;
            }
            if self.ram_cache.peek(k).is_some() {
                if ram_ready.len() < max_ram_promote {
                    ram_ready.push(k);
                }
            } else if self.ram_cache.pending(k).is_none() && nvme_cold.len() < max_nvme_prefetch {
                nvme_cold.push(k);
            }
        }

        // 1. Async RAM -> VRAM promotion on copy_stream (overlaps DFlash2 + Dense Layers 0..2!)
        // CRITICAL: keep `ram_ready` protected (`leased = true`) in `ram_cache` until the NEXT call's
        // `copy_done.synchronize()` so `start_spec_prefetch` CANNOT evict/overwrite a RAM buffer mid-DMA!
        let mut promoted = 0usize;
        self.ram_cache.release();
        if !ram_ready.is_empty() {
            if self.has_prev_compute {
                self.copy_stream.wait(&self.prev_compute_done)?;
            }
            self.vram_cache.release();
            self.ram_cache.protect(&ram_ready)?;
            self.vram_cache.protect(&ram_ready)?;
            for &key in &ram_ready {
                if let Some(rslot) = self.ram_cache.peek(key) {
                    if let Some(vticket) = self.vram_cache.reserve(key, false)? {
                        self.enqueue_htod(key, rslot, vticket.slot)?;
                        scales.sync_slot_async(&self.copy_stream, key, vticket.slot)?;
                        self.vram_cache.publish(vticket)?;
                        promoted += 1;
                    }
                }
            }
            self.vram_cache.release();
            if promoted > 0 {
                let slice_map = self.vram_cache.map_slice();
                self.host_map.as_i32_mut()[..slice_map.len()].copy_from_slice(slice_map);
                unsafe {
                    self.copy_stream.htod_async(
                        self.dev_map.ptr(),
                        self.host_map.as_ptr(),
                        slice_map.len() * std::mem::size_of::<i32>(),
                    )?;
                }
                if self.k2_dirty {
                    let k2_bytes = self.vram_slots() * std::mem::size_of::<i32>();
                    for p in 0..3 {
                        unsafe {
                            self.copy_stream.htod_async(
                                self.d_k2[p].ptr(),
                                self.h_k2[p].as_ptr(),
                                k2_bytes,
                            )?;
                        }
                    }
                    self.k2_dirty = false;
                }
                self.dev_map_dirty = false;
                self.copy_done.record(&self.copy_stream)?;
                self.bg_copy_pending = true;
                self.stats.ram_hits += promoted as u64;
            } else {
                self.ram_cache.release();
            }
        }

        // 2. Non-blocking NVMe prefetch on prefetch_ring (only submit if ring is currently idle!)
        // Protected `ram_ready` slots cannot be evicted while copy_stream reads them!
        let mut prefetched = 0usize;
        if !nvme_cold.is_empty() && self.spec.count == 0 {
            prefetched = self.start_spec_prefetch(&nvme_cold, max_nvme_prefetch)?;
        }
        self.stats.disk_bytes = self.io.demand_stats.bytes + self.io.prefetch_stats.bytes + self.ahead_disk_bytes;
        Ok((promoted, prefetched))
    }

    /// Fence `compute_stream` on any in-flight background RAM->VRAM promotion (called right before Layer 3,
    /// after DFlash2 + Dense Layers 0..2 have already hidden the PCIe DMA latency!).
    pub fn wait_bg_promote(&mut self, compute_stream: &Stream) -> Result<(), m3tis_cuda::CudaError> {
        if self.bg_copy_pending {
            compute_stream.wait(&self.copy_done)?;
        }
        Ok(())
    }

    fn enqueue_dtoh(&mut self, key: usize, vram_slot: usize, ram_slot: usize) -> Result<(), m3tis_cuda::CudaError> {
        let entry = &self.catalog.entries[key];
        for p in 0..3 {
            let len = entry.components[p].len;
            let roff = self.ram_slot_byte_offset(p, ram_slot);
            let voff = self.vram_slot_byte_offset(p, vram_slot);
            let src = self.vram_slabs[p].at(voff);
            let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(roff) };
            unsafe {
                self.copy_stream.dtoh_async(dst, src, len)?;
            }
        }
        Ok(())
    }

    /// Exclusive Zero-NVMe Split-Wave Phase 1 (for models 100% resident across `VRAM ∪ RAM`, e.g. 122B!):
    /// Protects all active keys in `vram_cache` (so Wave-1 hits are immune from eviction), syncs any
    /// stale hit scales, updates per-expert hit counts, and partitions `active_keys` into
    /// `(vram_hits, ram_misses)`.
    pub fn prepare_exclusive_demand(
        &mut self,
        compute_stream: &Stream,
        active_keys: &[usize],
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.prepare_exclusive_demand_inner(compute_stream, active_keys, Some(scales), true, true)
    }

    /// Same as [`Self::prepare_exclusive_demand`], with `count_hits = false` for callers that
    /// already tallied per-occurrence `expert_hits` before deduplicating `active_keys`.
    pub fn prepare_exclusive_demand_counted(
        &mut self,
        compute_stream: &Stream,
        active_keys: &[usize],
        scales: &mut scales::Exl3ScaleBank,
        count_hits: bool,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.prepare_exclusive_demand_inner(compute_stream, active_keys, Some(scales), count_hits, true)
    }

    /// Format-agnostic variant of [`Self::prepare_exclusive_demand`] for self-contained expert slabs
    /// (such as native MXFP4 `M3TISPK4`). When `active_keys` exceeds VRAM capacity (`!can_demand`),
    /// protects only the resident VRAM hits so the caller can skip promotion and stream all misses.
    pub fn prepare_exclusive_demand_raw(
        &mut self,
        compute_stream: &Stream,
        active_keys: &[usize],
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        let protect_all = self.can_demand(active_keys);
        self.prepare_exclusive_demand_inner(compute_stream, active_keys, None, true, protect_all)
    }

    fn prepare_exclusive_demand_inner(
        &mut self,
        compute_stream: &Stream,
        active_keys: &[usize],
        mut scales: Option<&mut scales::Exl3ScaleBank>,
        count_hits: bool,
        protect_all: bool,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.ensure_live_keys(active_keys)?;
        self.vram_cache.release();
        if protect_all {
            self.vram_cache.protect(active_keys)?;
        }
        let mut vram_hits = Vec::with_capacity(active_keys.len());
        let mut ram_misses = Vec::with_capacity(active_keys.len());
        let mut need_fence = self.bg_copy_pending;
        for &key in active_keys {
            if count_hits && key < self.expert_hits.len() {
                self.expert_hits[key] += 1;
                self.zipf_hits[key] += 1;
            }
            if let Some(vslot) = self.vram_cache.peek(key) {
                if let Some(sb) = scales.as_deref_mut() {
                    if sb.sync_slot_async(&self.copy_stream, key, vslot)? {
                        need_fence = true;
                    }
                }
                vram_hits.push(key);
            } else {
                ram_misses.push(key);
            }
        }
        if !protect_all && !vram_hits.is_empty() {
            self.vram_cache.protect(&vram_hits)?;
        }
        self.stats.vram_hits += vram_hits.len() as u64;
        if need_fence {
            self.copy_done.record(&self.copy_stream)?;
            compute_stream.wait(&self.copy_done)?;
            self.bg_copy_pending = false;
        }
        Ok((vram_hits, ram_misses))
    }

    /// Exclusive Zero-NVMe Split-Wave Phase 2 (called immediately after Wave-1 + shared_mlp launch!):
    /// Promotes up to `max_promote` genuinely hot RAM experts (`expert_hits[k] >= min_hits`) into VRAM
    /// via FIFO-safe exclusive `DtoH(victim -> free_ram_slot)` + `HtoD(src_ram_slot -> vslot)` so ZERO
    /// experts ever fall out of `VRAM ∪ RAM` (`NVMe = 0` forever!).
    /// Remaining cold RAM misses are returned in `stream_keys` to stream directly through `pf_stage`
    /// with ZERO VRAM eviction and ZERO DtoH!
    pub fn finish_exclusive_promote(
        &mut self,
        compute_stream: &Stream,
        ram_misses: &[usize],
        max_promote: usize,
        min_hits: u64,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.finish_exclusive_promote_inner(compute_stream, ram_misses, max_promote, min_hits, Some(scales))
    }

    /// Format-agnostic variant of [`Self::finish_exclusive_promote`] for self-contained expert slabs
    /// (such as native MXFP4 `M3TISPK4`).
    pub fn finish_exclusive_promote_raw(
        &mut self,
        compute_stream: &Stream,
        ram_misses: &[usize],
        max_promote: usize,
        min_hits: u64,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.finish_exclusive_promote_inner(compute_stream, ram_misses, max_promote, min_hits, None)
    }

    fn finish_exclusive_promote_inner(
        &mut self,
        compute_stream: &Stream,
        ram_misses: &[usize],
        max_promote: usize,
        min_hits: u64,
        mut scales: Option<&mut scales::Exl3ScaleBank>,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        if self.copy_stream_poisoned {
            return Err("expert cache copy_stream poisoned after unrecoverable DMA drain failure".into());
        }
        if ram_misses.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        self.ram_cache.release();
        self.ram_cache.protect(ram_misses)?;

        let mut promoted = Vec::new();
        let mut stream_keys = Vec::with_capacity(ram_misses.len());

        // Pick up to `max_promote` hottest RAM misses eligible for exclusive VRAM swap
        let mut candidates: Vec<(u64, usize)> = ram_misses
            .iter()
            .filter_map(|&k| {
                let h = self.expert_hits.get(k).copied().unwrap_or(0);
                if h >= min_hits && self.ram_cache.peek(k).is_some() {
                    Some((h, k))
                } else {
                    None
                }
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        candidates.truncate(max_promote);

        let mut did_copy = false;
        for &(in_hits, k_in) in &candidates {
            if !self.ram_cache.has_free_slot_for(k_in) {
                continue;
            }
            let Some(src_rslot) = self.ram_cache.peek(k_in) else {
                continue;
            };
            let Some((vticket, victim_opt)) = self.vram_cache.reserve_if_hotter(k_in, in_hits, &self.expert_hits)? else {
                continue;
            };
            // `reserve_if_hotter` mutated `vram_cache` (possibly evicting `victim_opt`), so GPU
            // `dev_map` is dirty immediately — even if this first candidate or the final upload fails.
            self.dev_map_dirty = true;
            let mut pending_rticket: Option<Ticket> = None;
            let step_res: Result<(), Box<dyn std::error::Error>> = (|| {
                if !did_copy {
                    if self.has_prev_compute {
                        self.copy_stream.wait(&self.prev_compute_done)?;
                    }
                    did_copy = true;
                }
                if let Some(k_vic) = victim_opt {
                    if self.ram_cache.peek(k_vic).is_none() && self.ram_cache.has_free_slot_for(k_vic) {
                        if let Some((rticket, ram_ev)) = self.ram_cache.reserve_evict(k_vic, true)? {
                            debug_assert!(ram_ev.is_none());
                            pending_rticket = Some(rticket);
                            self.enqueue_dtoh(k_vic, vticket.slot, rticket.slot)?;
                            self.ram_cache.publish(rticket)?;
                            pending_rticket = None;
                        }
                    }
                }
                self.enqueue_htod(k_in, src_rslot, vticket.slot)?;
                if self.k2_dirty {
                    for p in 0..3 {
                        unsafe {
                            self.copy_stream.htod_async(
                                self.d_k2[p].at(vticket.slot * 4),
                                self.h_k2[p].as_ptr().add(vticket.slot * 4),
                                4,
                            )?;
                        }
                    }
                    self.k2_dirty = false;
                }
                if let Some(sb) = scales.as_deref_mut() {
                    sb.sync_slot_async(&self.copy_stream, k_in, vticket.slot)?;
                }
                Ok(())
            })();
            if let Err(e) = step_res {
                if self.copy_stream.synchronize().is_err() {
                    self.copy_stream_poisoned = true;
                }
                if let Some(rt) = pending_rticket {
                    let _ = self.ram_cache.abort(rt);
                }
                let _ = self.vram_cache.abort(vticket);
                self.ram_cache.release();
                return Err(e);
            }
            self.vram_cache.publish(vticket)?;
            self.stats.ram_hits += 1;
            self.stats.vram_misses += 1;
            promoted.push(k_in);
        }

        for &k in ram_misses {
            if !promoted.contains(&k) {
                stream_keys.push(k);
            }
        }

        // Release RAM leases and free promoted keys' old RAM slots (FIFO on copy_stream guarantees
        // our HtoD completes before any subsequent layer's DtoH can reuse that RAM slot!).
        self.ram_cache.release();
        for &k_in in &promoted {
            if !self.keep_hot_in_ram || self.ram_cache.is_cold[k_in] {
                self.ram_cache.evict_key(k_in);
            }
        }

        if !promoted.is_empty() {
            // Keep GPU `dev_map` live for residency-biased routing (`>= 0` VRAM, `-2` RAM, `-1` cold)!
            // Drain `copy_stream` on any upload/fence failure so already-published VRAM slots never
            // expose in-flight DMA bytes to subsequent calls; poison the pool if draining fails.
            let finish_res: Result<(), m3tis_cuda::CudaError> = (|| {
                self.fill_host_map_tiered();
                unsafe {
                    self.copy_stream.htod_async(
                        self.dev_map.ptr(),
                        self.host_map.as_ptr(),
                        self.vram_cache.map_slice().len() * std::mem::size_of::<i32>(),
                    )?;
                }
                self.copy_done.record(&self.copy_stream)?;
                compute_stream.wait(&self.copy_done)?;
                Ok(())
            })();
            if let Err(e) = finish_res {
                if self.copy_stream.synchronize().is_err() {
                    self.copy_stream_poisoned = true;
                }
                return Err(e.into());
            }
            self.dev_map_dirty = false;
        }

        Ok((promoted, stream_keys))
    }

    fn trellis_copy(&self, key: usize, ram_slot: usize, vram_slot: usize, p: usize) -> (CuDevicePtr, *const u8, usize) {
        let roff = self.ram_slot_byte_offset(p, ram_slot);
        let voff = self.vram_slot_byte_offset(p, vram_slot);
        let src = unsafe { self.ram_slabs[p].as_ptr().add(roff) };
        (self.vram_slabs[p].at(voff), src, self.catalog.entries[key].components[p].len)
    }

    fn record_htod(&mut self, key: usize, vram_slot: usize) {
        let entry = &self.catalog.entries[key];
        for p in 0..3 {
            if self.is_mixed {
                let want_k2 = entry.components[p].k2 as i32;
                let cur_k2 = &mut self.h_k2[p].as_i32_mut()[vram_slot];
                if *cur_k2 != want_k2 {
                    *cur_k2 = want_k2;
                    self.k2_dirty = true;
                }
            }
            self.stats.htod_bytes += entry.components[p].len as u64;
        }
    }

    fn enqueue_htod(&mut self, key: usize, ram_slot: usize, vram_slot: usize) -> Result<(), m3tis_cuda::CudaError> {
        for p in 0..3 {
            let (dst, src, len) = self.trellis_copy(key, ram_slot, vram_slot, p);
            unsafe { self.copy_stream.htod_async(dst, src, len)?; }
        }
        self.record_htod(key, vram_slot);
        Ok(())
    }

    /// Run our sm_86 GPU XOR checksum kernel over an expert currently resident in VRAM to verify
    /// zero-copy `NVMe -> Pinned RAM -> VRAM` bit-exactness against ground truth.
    pub fn vram_xor_checksum(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Stream,
        kernels: &RouterRemapKernels,
        key: usize,
    ) -> Result<u32, Box<dyn std::error::Error>> {
        let vslot = self.vram_cache.peek(key).ok_or("expert not resident in VRAM")?;
        let d_out = ctx.alloc_device(4)?;
        let mut h_out = ctx.alloc_pinned(4)?;
        let entry = &self.catalog.entries[key];
        let mut total_xor = 0u32;
        for p in 0..3 {
            let words = (entry.components[p].len / 4) as u64;
            let ptr = self.vram_slabs[p].at(self.vram_slot_byte_offset(p, vslot));
            kernels.xor_checksum_u32(stream, ptr, d_out.ptr(), words)?;
            unsafe {
                stream.dtoh_async(h_out.as_mut_ptr(), d_out.ptr(), 4)?;
            }
            stream.synchronize()?;
            total_xor ^= h_out.as_i32_mut()[0] as u32;
        }
        Ok(total_xor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;
    const INKLING_BIT_BYTES: usize = 4608 * 2304 / 8;

    #[test]
    fn cold_class_can_share_the_down_stride() {
        let hot = [3 * INKLING_BIT_BYTES; 3];
        let cold = [2, 2, 3].map(|bits| bits * INKLING_BIT_BYTES);
        let (is_cold, strides) = classify_cold_experts([hot, cold, cold].into_iter(), hot);
        assert_eq!(is_cold, [false, true, true]);
        assert_eq!(strides, cold);

        let mut cache = SplitSlotCache::new(3, 1, 2, is_cold, EvictionPolicy::PlainClock);
        cache.protect(&[0, 1, 2]).unwrap();
        for key in 0..3 {
            let ticket = cache.reserve(key, false).unwrap().unwrap();
            assert_eq!(ticket.slot, key);
            cache.publish(ticket).unwrap();
        }

        let (_, strides) = classify_cold_experts(
            [[3, 3, 3], [3, 2, 2], [2, 3, 2], [2, 2, 3]].into_iter(),
            [3, 3, 3],
        );
        assert_eq!(strides, [0; 3]);
    }

    fn inkling_slots(
        widths: &[[usize; 3]; 48],
        vram_gib: usize,
        ram_bytes: usize,
        mode: SlotMode,
    ) -> ExpertSlotBudget {
        let strides = widths
            .iter()
            .map(|width| width.map(|bits| bits * INKLING_BIT_BYTES));
        let max_strides = strides.clone().fold([0; 3], |max, width| {
            std::array::from_fn(|p| max[p].max(width[p]))
        });
        let (is_cold, cold_strides) = classify_cold_experts(strides, max_strides);
        let hot_by_layer: Vec<_> = is_cold
            .iter()
            .map(|&cold| if cold { 0 } else { 384 })
            .collect();
        let cold_by_layer: Vec<_> = hot_by_layer.iter().map(|&hot| 384 - hot).collect();
        let hot_bytes = max_strides.iter().sum::<usize>();
        let cold_bytes = cold_strides.iter().sum::<usize>();
        let ram_bytes = if matches!(mode, SlotMode::Bounded(_)) {
            bounded_slab_bytes(ram_bytes, hot_bytes, cold_bytes, "RAM").unwrap()
        } else {
            ram_bytes
        };
        budget_expert_slots(
            &hot_by_layer,
            &cold_by_layer,
            hot_bytes,
            cold_bytes,
            vram_gib * GIB - PF_STAGE_SLOTS * hot_bytes,
            ram_bytes,
            mode,
        )
    }

    #[test]
    fn inkling_235_bounded_cache_fits_one_gib_per_tier() {
        let mut widths = [[2, 2, 3]; 48];
        widths[0] = [3, 3, 3];
        let budget = inkling_slots(&widths, 1, GIB, SlotMode::Bounded(64));
        for (hot, cold) in [budget.vram, budget.ram] {
            assert!((1..=64).contains(&hot));
            assert!(cold >= 1);
            assert!(((PF_STAGE_SLOTS + hot) * 9 + cold * 7) * INKLING_BIT_BYTES <= GIB);
        }
    }

    #[test]
    fn bounded_cache_requires_staging_and_one_slot_per_class() {
        let (hot, cold) = (9 * INKLING_BIT_BYTES, 7 * INKLING_BIT_BYTES);
        let minimum = (PF_STAGE_SLOTS + 1) * hot + cold;
        for tier in ["VRAM", "RAM"] {
            let err = bounded_slab_bytes(GIB / 10, hot, cold, tier).unwrap_err().to_string();
            assert!(err.contains(&format!("minimum required {tier} is {minimum} bytes")), "{err}");
            assert!(err.contains("MiB"), "{err}");
        }
        let slab = bounded_slab_bytes(minimum, hot, cold, "RAM").unwrap();
        let budget = budget_expert_slots(&[384, 0], &[0, 384], hot, cold, slab, slab, SlotMode::Bounded(64));
        assert_eq!((budget.vram, budget.ram), ((1, 1), (1, 1)));

        let slab = bounded_slab_bytes(minimum - cold, hot, 0, "RAM").unwrap();
        let budget = budget_expert_slots(&[384], &[0], hot, 0, slab, slab, SlotMode::Bounded(64));
        assert_eq!((budget.vram, budget.ram), ((1, 0), (1, 0)));
    }

    #[test]
    fn inkling_235_bounded_cache_backs_evictions_or_keeps_scratch() {
        let mut widths = [[2, 2, 3]; 48];
        widths[0] = [3, 3, 3];
        let wide = inkling_slots(&widths, 17, 44 * GIB, SlotMode::LayerWide);
        assert_eq!(wide.vram, (384, 1450));
        assert_eq!(wide.ram, (384, 4591));
        let bounded = inkling_slots(&widths, 17, 44 * GIB, SlotMode::Bounded(64));
        assert_eq!(bounded.vram, (64, 1862));
        assert_eq!(bounded.ram, (384, 4571));
        assert!(bounded.keep_hot_in_ram);

        let room_for_stage = 44 * GIB + PF_STAGE_SLOTS * 9 * INKLING_BIT_BYTES;
        let full_split = inkling_slots(&widths, 17, room_for_stage, SlotMode::Bounded(64));
        assert_eq!(full_split.vram, (64, 1862));
        assert_eq!(full_split.ram, (384, 4591));

        let fits_vram = inkling_slots(&widths, 32, 44 * GIB, SlotMode::Bounded(64));
        assert_eq!(fits_vram.vram, (384, 3184));
        assert_eq!(fits_vram.ram, (64 + MAX_SPEC_INFLIGHT, 4972));
        assert!(!fits_vram.keep_hot_in_ram);
    }

    #[test]
    fn inkling_255_keeps_the_strict_split_and_balanced_budget() {
        let mut widths = [[2, 2, 3]; 48];
        for layer in [0, 30, 31, 32, 33, 34, 35, 40, 41] {
            widths[layer] = [3, 3, 3];
        }
        for layer in [1, 2, 3, 5, 11, 17, 23, 29, 36, 37, 38, 39, 42] {
            widths[layer] = [2, 2, 4];
        }
        let (is_cold, strides) = classify_cold_experts(widths.into_iter(), [3, 3, 4]);
        assert_eq!(strides, [2, 2, 3]);
        assert_eq!(is_cold.iter().filter(|&&cold| cold).count(), 26);
        for (mode, expected_ram) in [
            (SlotMode::LayerWide, (2313, 1781)),
            (SlotMode::Bounded(64), (2303, 1772)),
        ] {
            let budget = inkling_slots(&widths, 17, 44 * GIB, mode);
            assert_eq!(budget.vram, (883, 680));
            assert_eq!(budget.ram, expected_ram);
            assert!(!budget.keep_hot_in_ram);
        }
    }

    #[test]
    fn slot_budgets_keep_legacy_layer_wide_and_layer_lru_capacity() {
        let mib = 1 << 20;
        let mut glm_hot = [0; 42];
        glm_hot[..21].fill(288);
        let glm_cold = glm_hot.map(|hot| 288 - hot);
        let glm = budget_expert_slots(
            &glm_hot,
            &glm_cold,
            9 * mib,
            6 * mib,
            17 * GIB,
            44 * GIB,
            SlotMode::LayerWide,
        );
        assert_eq!((glm.vram, glm.ram), ((1257, 1015), (3254, 2628)));

        let mut qwen_hot = [0; 48];
        qwen_hot[..4].fill(512);
        qwen_hot[44..].fill(512);
        let qwen_cold = qwen_hot.map(|hot| 512 - hot);
        let qwen = budget_expert_slots(
            &qwen_hot,
            &qwen_cold,
            3 * 3 * 204800,
            3 * 5 * 102400,
            17 * GIB,
            44 * GIB,
            SlotMode::LayerLru(10),
        );
        assert_eq!((qwen.vram, qwen.ram), ((2141, 9314), (3584, 20480)));
        assert!(qwen.pin_first);

        let ornith = budget_expert_slots(
            &[256; 48],
            &[0; 48],
            3_538_944,
            0,
            17 * GIB,
            44 * GIB,
            SlotMode::LayerWide,
        );
        assert_eq!((ornith.vram, ornith.ram), ((5157, 0), (12288, 0)));
    }

    #[test]
    fn prefill_writeback_reuses_only_its_promoted_source() {
        let mut cache = SplitSlotCache::new(6, 2, 2, vec![false, false, true, true, true, false],
                                            EvictionPolicy::TwoQLfu);
        cache.protect(&[0, 1, 2, 3]).unwrap();
        let tickets: Vec<_> = (0..4).map(|key| {
            let t = cache.reserve(key, false).unwrap().unwrap();
            cache.publish(t).unwrap();
            t
        }).collect();
        assert!(cache.reserve_writeback(0, 4).unwrap().is_none());
        assert!(cache.reserve_writeback(2, 3).unwrap().is_none());
        let saved = cache.reserve_writeback(2, 4).unwrap().unwrap();
        assert_eq!(saved.slot, tickets[2].slot);
        assert!(cache.peek(2).is_none() && cache.peek(4).is_none());
        assert_eq!(cache.pending(4).unwrap().slot, saved.slot);
        assert!(cache.reserve_writeback(3, 4).unwrap().is_none());
        assert!(cache.publish(tickets[2]).is_err());
        assert!(cache.abort(tickets[2]).is_err());
        for key in [0, 1, 3] {
            assert_eq!(cache.peek(key), Some(tickets[key].slot));
            assert!(cache.evict_key(key).is_none());
        }
        cache.publish(saved).unwrap();
        assert_eq!(cache.peek(4), Some(saved.slot));
        cache.release();
        assert!(cache.reserve_writeback(0, 5).is_err());
        assert_eq!(cache.peek(0), Some(tickets[0].slot));
        cache.protect(&[0]).unwrap();
        let abort = cache.reserve_writeback(0, 5).unwrap().unwrap();
        cache.abort(abort).unwrap();
        assert!(cache.peek(5).is_none() && cache.pending(5).is_none());
        assert_eq!(cache.evict_key(4), Some(saved.slot));
    }

    #[test]
    fn two_q_lfu_shields_hot_super_experts_against_prefill_scans() {
        let num_keys = 6000;
        let cap = 1000;
        let hot_count = 700; // fits inside Am (80% of 1000 = 800 slots)

        let mut twoq = SlotCache::new(num_keys, cap, EvictionPolicy::TwoQLfu);
        let mut clock = SlotCache::new(num_keys, cap, EvictionPolicy::PlainClock);

        // Warm up 700 hot super-experts (touched twice -> promoted into Am in 2Q/LFU)
        for _pass in 0..3 {
            for k in 0..hot_count {
                twoq.release();
                twoq.protect(&[k]).unwrap();
                if let Some(t) = twoq.reserve(k, false).unwrap() {
                    twoq.publish(t).unwrap();
                }
                clock.release();
                clock.protect(&[k]).unwrap();
                if let Some(t) = clock.reserve(k, false).unwrap() {
                    clock.publish(t).unwrap();
                }
            }
        }
        assert_eq!(twoq.protected_count(), hot_count);

        // Now stream a 4,000-expert one-shot prefill scan (keys 1000..5000)
        for k in 1000..5000 {
            twoq.release();
            twoq.protect(&[k]).unwrap();
            if let Some(t) = twoq.reserve(k, false).unwrap() {
                twoq.publish(t).unwrap();
            }
            clock.release();
            clock.protect(&[k]).unwrap();
            if let Some(t) = clock.reserve(k, false).unwrap() {
                clock.publish(t).unwrap();
            }
        }
        twoq.release();
        clock.release();

        let twoq_survivors = (0..hot_count).filter(|&k| twoq.peek(k).is_some()).count();
        let clock_survivors = (0..hot_count).filter(|&k| clock.peek(k).is_some()).count();

        // 2Q/LFU keeps 100% of hot super-experts alive; plain CLOCK wipes 100% of them!
        assert_eq!(twoq_survivors, hot_count, "2Q/LFU must shield all 700 hot super-experts");
        assert_eq!(clock_survivors, 0, "Plain CLOCK gets wiped out by one-shot scan");
    }

    #[test]
    fn inflight_prefetch_joined_by_demand_zero_duplicate_read() {
        let mut c = SlotCache::new(64, 16, EvictionPolicy::TwoQLfu);
        // Start speculative prefetch for key 7
        let t = c.reserve(7, true).unwrap().expect("reserved prefetch");
        assert!(c.peek(7).is_none());
        assert!(c.pending(7).is_some());

        // Demand arrives for key 7 while prefetch is STILL in flight
        c.protect(&[7]).unwrap();
        assert!(c.reserve(7, false).unwrap().is_none(), "must NOT issue duplicate read!");

        // Prefetch finishes and publishes
        c.publish(t).unwrap();
        assert_eq!(c.peek(7), Some(t.slot));
        c.release();
        #[cfg(debug_assertions)]
        c.assert_invariants();
    }

    #[test]
    fn wtinylfu_resists_wide_verify_cyclic_thrash() {
        // 1,600 unique accesses/round (> 1,000 cache slots): 500 recurring hot experts + 1,100 rotating cold.
        // Without persistent hist_freq, 2Q/CLOCK suffers 0% hits; W-TinyLFU locks all 500 hot experts into Am!
        let mut wt = SlotCache::new(12096, 1000, EvictionPolicy::TwoQLfu);
        let mut clk = SlotCache::new(12096, 1000, EvictionPolicy::PlainClock);
        let mut wt_hits_r4 = 0usize;
        let mut clk_hits_r4 = 0usize;
        for round in 0..5 {
            for layer in 0..40 {
                let mut keys = Vec::with_capacity(40);
                // 12 hot experts per layer (= 480 total hot experts)
                for h in 0..12 {
                    keys.push(layer * 288 + h);
                }
                // 28 cold rotating experts per layer (= 1,120 cold/round -> 1,600 total > 1,000 cap!)
                for c in 0..28 {
                    keys.push(layer * 288 + 12 + ((round * 28 + c) % 270));
                }
                wt.release();
                wt.protect(&keys).unwrap();
                clk.release();
                clk.protect(&keys).unwrap();
                for &k in &keys {
                    if wt.peek(k).is_some() {
                        if round == 4 {
                            wt_hits_r4 += 1;
                        }
                    } else if let Some(t) = wt.reserve(k, false).unwrap() {
                        wt.publish(t).unwrap();
                    }
                    if clk.peek(k).is_some() {
                        if round == 4 {
                            clk_hits_r4 += 1;
                        }
                    } else if let Some(t) = clk.reserve(k, false).unwrap() {
                        clk.publish(t).unwrap();
                    }
                }
            }
        }
        assert!(
            wt_hits_r4 >= 470,
            "W-TinyLFU must lock >=470/480 hot experts despite 1600/round > 1000 cap, got {wt_hits_r4}"
        );
        assert!(
            clk_hits_r4 < 100,
            "Plain CLOCK should thrash on 1600 > 1000 cyclic scan, got {clk_hits_r4}"
        );
    }

    #[test]
    fn split_slot_cache_isolates_hot_3b_from_cold_2b_scans() {
        let mut is_cold = vec![true; 200];
        for i in 0..40 {
            is_cold[i] = false; // 40 hot 3b keys
        }
        let mut sc = SplitSlotCache::new(200, 40, 20, is_cold, EvictionPolicy::TwoQLfu);
        // Load all 40 hot keys -> slots 0..40
        for k in 0..40 {
            sc.release();
            sc.protect(&[k]).unwrap();
            let t = sc.reserve(k, false).unwrap().unwrap();
            assert!(t.slot < 40);
            sc.publish(t).unwrap();
        }
        // Flood 160 cold keys through cold partition (slots 40..60)
        for k in 40..200 {
            sc.release();
            sc.protect(&[k]).unwrap();
            let t = sc.reserve(k, false).unwrap().unwrap();
            assert!(t.slot >= 40 && t.slot < 60);
            sc.publish(t).unwrap();
        }
        sc.release();
        // ALL 40 hot 3b keys must survive 100% untouched!
        for k in 0..40 {
            assert!(sc.peek(k).is_some(), "hot key {k} was evicted by cold scan!");
        }
    }

    #[test]
    fn classify_cold_experts_mxfp4_optimizes_continuous_widths_and_leaves_exl3_unchanged() {
        // 1. Uniform MXFP4 pack -> no cold split.
        let uniform = vec![[12288usize, 12288, 24576]; 16];
        let (is_cold, cold) = classify_cold_experts_mxfp4(uniform.into_iter(), [12288, 12288, 24576]);
        assert!(is_cold.iter().all(|&c| !c));
        assert_eq!(cold, [0, 0, 0]);

        // 2. Classic 3-tier EXL3 (20% 4b, 20% 3b, 60% 2b) stays untouched in `classify_cold_experts`:
        //    all 80% strictly below hot_strides stay cold, whereas `classify_cold_experts_mxfp4`
        //    optimizes the threshold to the 60% 2b tier.
        let mut three_tier = vec![[16384usize, 16384, 16384]; 20];
        three_tier.extend(vec![[12288, 12288, 12288]; 20]);
        three_tier.extend(vec![[8192, 8192, 8192]; 60]);
        let (exl3_cold, exl3_strides) =
            classify_cold_experts(three_tier.iter().copied(), [16384, 16384, 16384]);
        assert_eq!(exl3_cold.iter().filter(|&&c| c).count(), 80);
        assert_eq!(exl3_strides, [12288, 12288, 12288]);

        // 3. Continuous pruned MXFP4 pack:
        //    20 full (100%), 10 lightly pruned (90%), 50 medium pruned (40%), 20 heavily pruned (25%).
        //    Threshold 40% saves 70 * 60% = 4200 units vs 90% (80 * 10% = 800) vs 25% (20 * 75% = 1500).
        let hot = [40960usize, 40960, 81920];
        let p90 = [36864, 36864, 73728];
        let p40 = [16384, 16384, 32768];
        let p25 = [12288, 12288, 20480];
        let mut multi = Vec::new();
        multi.extend(std::iter::repeat_n(hot, 20));
        multi.extend(std::iter::repeat_n(p90, 10));
        multi.extend(std::iter::repeat_n(p40, 50));
        multi.extend(std::iter::repeat_n(p25, 20));
        let (is_cold, cold) = classify_cold_experts_mxfp4(multi.into_iter(), hot);
        assert_eq!(is_cold.iter().filter(|&&c| c).count(), 70);
        assert!(is_cold[..30].iter().all(|&c| !c));
        assert!(is_cold[30..].iter().all(|&c| c));
        assert_eq!(cold, p40);
    }

    #[test]
    fn mxfp4_pruned_budget_uses_full_vram_and_ram_and_respects_small_vram_on_skewed_nano() {
        // Real NemoChonk-Nano-95B-shaped skewed distribution:
        // 29 layers x 512 experts = 14,848 total; layer 0 has 488 cold, layers 1..3 share the rest
        // (1,490 cold total, 13,358 hot total), hot=3.19 MiB, cold=3.02 MiB.
        let hot_per_exp = 3_346_432usize;  // ~3.19 MiB
        let cold_per_exp = 3_166_208usize; // ~3.02 MiB
        let mut cold_by_layer = vec![0usize; 29];
        cold_by_layer[0] = 488;
        cold_by_layer[1] = 400;
        cold_by_layer[2] = 350;
        cold_by_layer[3] = 252;
        let hot_by_layer: Vec<usize> = cold_by_layer.iter().map(|&c| 512 - c).collect();
        assert_eq!(cold_by_layer.iter().sum::<usize>(), 1490);
        assert_eq!(hot_by_layer.iter().sum::<usize>(), 13358);

        let gib = 1usize << 30;
        let ram_32 = 32 * gib;

        // S2 check: small 2 GiB VRAM must stay strictly <= 2 GiB (not overshoot to 3+ GiB).
        let b2 = budget_expert_slots(
            &hot_by_layer,
            &cold_by_layer,
            hot_per_exp,
            cold_per_exp,
            2 * gib,
            ram_32,
            SlotMode::ProportionalMxfp4,
        );
        let used_vram_2 = b2.vram.0 * hot_per_exp + b2.vram.1 * cold_per_exp;
        assert!(
            used_vram_2 <= 2 * gib,
            "pruned MXFP4 exceeded 2 GiB VRAM budget: {} bytes",
            used_vram_2
        );

        // S1 check: at 8, 12, 14, 16 GiB VRAM + 32 GiB RAM, pruned residency must be >= unpruned
        // and leave less than one slot unallocated in VRAM and RAM.
        let full_hot_by_layer = vec![512usize; 29];
        let zero_cold_by_layer = vec![0usize; 29];
        for vram_g in [8usize, 12, 14, 16] {
            let vram = vram_g * gib;
            let unpruned = budget_expert_slots(
                &full_hot_by_layer,
                &zero_cold_by_layer,
                hot_per_exp,
                0,
                vram,
                ram_32,
                SlotMode::ProportionalMxfp4,
            );
            let pruned = budget_expert_slots(
                &hot_by_layer,
                &cold_by_layer,
                hot_per_exp,
                cold_per_exp,
                vram,
                ram_32,
                SlotMode::ProportionalMxfp4,
            );
            let unp_cov = (unpruned.vram.0 + unpruned.ram.0).min(14848);
            let prn_cov = (pruned.vram.0 + pruned.ram.0).min(13358)
                + (pruned.vram.1 + pruned.ram.1).min(1490);
            let prn_vram_bytes = pruned.vram.0 * hot_per_exp + pruned.vram.1 * cold_per_exp;
            let prn_ram_bytes = pruned.ram.0 * hot_per_exp + pruned.ram.1 * cold_per_exp;
            assert!(prn_vram_bytes <= vram, "VRAM exceeded at {vram_g} GiB");
            assert!(prn_ram_bytes <= ram_32, "RAM exceeded at {vram_g} GiB");
            assert!(
                prn_cov >= unp_cov,
                "pruned residency {prn_cov} < unpruned {unp_cov} at {vram_g} GiB VRAM"
            );
        }
    }

    #[test]
    fn pool_sizes_to_live_experts_skips_pruned_prewarm_and_rejects_pruned_demand() {
        let pid = std::process::id();
        let src = std::env::temp_dir().join(format!("m3tis_cache_reap_src_{pid}.m3tis"));
        let dst = std::env::temp_dir().join(format!("m3tis_cache_reap_dst_{pid}.m3tis"));
        let buf = vec![0x5Au8; 4096];
        let payloads: Vec<_> = (0..8u32)
            .map(|i| (i, [(&buf[..], 3u8), (&buf[..], 3u8), (&buf[..], 3u8)]))
            .collect();
        PackCatalog::write_v2(&src, 2, 4, &payloads).unwrap();
        // Prune 50% of experts (keep keys 0, 2, 5, 7; prune 1, 3, 4, 6).
        let live = [true, false, true, false, false, true, false, true];
        PackCatalog::write_pruned_copy(&src, &dst, &live, None).unwrap();

        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        let mut pool = TieredExpertPool::open(&ctx, &dst, 0.25, 0.25, EvictionPolicy::TwoQLfu, false)
            .expect("open pruned pool");
        assert!(pool.catalog.has_pruned());
        assert_eq!(pool.catalog.live_experts(), 4);
        // Pool slots cap at live_experts (4), not total_experts (8), and uniform pruned pack is not mixed.
        assert_eq!(pool.vram_slots(), 4);
        assert_eq!(pool.ram_hot_cold_slots(), (4, 0));
        assert!(!pool.is_mixed_bitwidth());

        let (vram_loaded, ram_loaded, _) = pool.prewarm_vram_raw(&stream, true, true).unwrap();
        assert_eq!(vram_loaded, 4);
        assert_eq!(ram_loaded, 0);
        for (k, &is_live) in live.iter().enumerate() {
            assert_eq!(pool.vram_cache.peek(k).is_some(), is_live, "key {k}");
        }
        // Speculative prefetch skips pruned keys cleanly without error.
        assert_eq!(pool.start_spec_prefetch(&[1, 3, 4, 6], 4).unwrap(), 0);
        // Demand, can_demand, budget/hybrid demand, and prefill/ahead staging fail closed on pruned keys.
        assert!(!pool.can_demand(&[0, 1]));
        assert!(pool.can_demand(&[0, 2]));
        assert!(pool.demand(&stream, 0, 4, &[0, 1]).is_err());
        assert!(pool.pf_submit_nvme_wave(0, &[3]).is_err());
        assert!(pool.pf_stage_htod_from_ahead_raw(&stream, 0, &[(1, 0)], None).is_err());
        let mut scales = scales::Exl3ScaleBank::alloc(&ctx, 8, pool.vram_slots(), 128, 128).unwrap();
        let mut skipped = Vec::new();
        assert!(pool.demand_with_scales_budget(&stream, 0, 4, &[1], &[], true, &mut scales, &mut skipped).is_err());
        assert!(pool.demand_with_scales_hybrid(&stream, 0, 4, &[], &[1], &mut scales).is_err());
        assert_eq!(pool.stats.cpu_hits, 0, "rejected hybrid demand must not increment cpu_hits");
        assert_eq!(pool.stats.nvme_tail_skipped, 0, "rejected budget demand must not increment skipped");
        // Live demand succeeds cleanly.
        pool.demand(&stream, 0, 4, &[0, 2]).unwrap();

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn mixed_full_exclusive_residency_does_not_starve_cold_ram() {
        // Exact GLM-5.3-Flash REAP 50% mixed 3b/2b geometry (42 layers: 2,382 hot @ 9 MiB, 3,666 cold @ 6 MiB)
        let mut hot_by_layer = vec![56usize; 42];
        for i in 0..30 {
            hot_by_layer[i] = 57;
        }
        let mut cold_by_layer = vec![87usize; 42];
        for i in 0..12 {
            cold_by_layer[i] = 88;
        }
        let hot_keys: usize = hot_by_layer.iter().sum();
        let cold_keys: usize = cold_by_layer.iter().sum();
        assert_eq!(hot_keys, 2382);
        assert_eq!(cold_keys, 3666);

        let hot_per_exp = 9 * (1 << 20);
        let cold_per_exp = 6 * (1 << 20);
        let vram_bytes = (11.4 * GIB as f64) as usize;
        let ram_bytes = (31.7 * GIB as f64) as usize;

        let b = budget_expert_slots(
            &hot_by_layer,
            &cold_by_layer,
            hot_per_exp,
            cold_per_exp,
            vram_bytes,
            ram_bytes,
            SlotMode::LayerWide,
        );
        assert!(
            b.vram.0 + b.ram.0 > hot_keys,
            "hot class should fit 100% + swap slack: vh={} rh={} live={}",
            b.vram.0,
            b.ram.0,
            hot_keys
        );
        assert!(
            b.vram.1 + b.ram.1 > cold_keys,
            "cold class should fit 100% + swap slack: vc={} rc={} live={}",
            b.vram.1,
            b.ram.1,
            cold_keys
        );
        assert!(
            b.ram.0 * hot_per_exp + b.ram.1 * cold_per_exp <= ram_bytes,
            "RAM budget must not overshoot"
        );
    }

    #[test]
    fn layer_lru_can_lease_and_stage_skip_pruned_tombstones() {
        let pid = std::process::id();
        let src = std::env::temp_dir().join(format!("m3tis_cache_llru_src_{pid}.m3tis"));
        let dst = std::env::temp_dir().join(format!("m3tis_cache_llru_dst_{pid}.m3tis"));
        // 3 layers x 16 experts @ 3 * 1 MiB = 3 MiB/expert. Prune 50% -> 8 live/layer (24 MiB/layer).
        let buf = vec![0x3Cu8; 1 << 20];
        let payloads: Vec<_> = (0..48u32)
            .map(|i| (i, [(&buf[..], 3u8), (&buf[..], 3u8), (&buf[..], 3u8)]))
            .collect();
        PackCatalog::write_v2(&src, 3, 16, &payloads).unwrap();
        let live: Vec<bool> = (0..48).map(|k| k % 2 == 0).collect();
        PackCatalog::write_pruned_copy(&src, &dst, &live, None).unwrap();

        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        // Budget 48 MiB VRAM (16 slots = 2 live layers, < 2 unpruned layers of 32 slots;
        // actually even 16 slots == 1 unpruned layer, so give 42 MiB -> 14 slots < 16 unpruned/layer!).
        // With 14 VRAM slots (>= 8 live/layer, < 16 unpruned/layer) and 96 MiB RAM (all 24 live fit in RAM),
        // `can_lease_layer` MUST be true when tombstones are skipped, and `stage_next_prefill_layer`
        // must stage only live keys without overflowing `protect`!
        let vram_gib = (48.0 * (1u64 << 20) as f64) / GIB as f64; // 16 slots = 2 live layers
        let ram_gib = (96.0 * (1u64 << 20) as f64) / GIB as f64;
        let mut pool = TieredExpertPool::open_layer_lru_with_io_priority(
            &ctx,
            &dst,
            vram_gib,
            ram_gib,
            EvictionPolicy::TwoQLfu,
            false,
            4,
            false,
        )
        .expect("open pruned layer-lru pool");
        assert!(pool.vram_slots() >= 8 && pool.vram_slots() < 24, "vram_slots={}", pool.vram_slots());
        for l in 0..3 {
            assert!(
                pool.can_lease_layer(l),
                "can_lease_layer({l}) must count only 8 live experts, not 16 total"
            );
        }
        // Put L0 and L1 live experts into RAM/VRAM, then evict all 8 L1 VRAM entries after sync so
        // `stage_next_prefill_layer(0, 1)` must promote every live L1 expert from RAM.
        let mut scales = scales::Exl3ScaleBank::alloc(&ctx, 48, pool.vram_slots(), 128, 128).unwrap();
        let l0_live: Vec<usize> = (0..16).filter(|&k| live[k]).collect();
        let l1_live: Vec<usize> = (16..32).filter(|&k| live[k]).collect();
        pool.demand_with_scales(&stream, 16, 16, &l1_live, &mut scales).unwrap();
        pool.mark_compute_done(&stream).unwrap();
        pool.demand_with_scales(&stream, 0, 16, &l0_live, &mut scales).unwrap();
        pool.mark_compute_done(&stream).unwrap();
        stream.synchronize().unwrap();
        for &k in &l1_live {
            assert!(pool.vram_cache.evict_key(k).is_some(), "layer 1 key {k} should be in VRAM before eviction");
            assert!(pool.vram_cache.peek(k).is_none(), "layer 1 key {k} should be evicted from VRAM");
            assert!(pool.ram_cache.peek(k).is_some(), "layer 1 key {k} should remain resident in RAM");
        }
        let staged = pool.stage_next_prefill_layer(0, 1, &mut scales).unwrap();
        assert_eq!(staged, l1_live.len(), "must promote all {} live layer-1 experts", l1_live.len());
        for &k in &l1_live {
            assert!(pool.vram_cache.peek(k).is_some(), "layer 1 key {k} should be staged into VRAM");
        }
        for (k, &is_live) in live.iter().enumerate() {
            if !is_live {
                assert!(pool.vram_cache.peek(k).is_none(), "pruned key {k} must never be staged");
            }
        }
        pool.copy_stream.synchronize().unwrap();
        pool.mark_compute_done(&stream).unwrap();

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }

    #[test]
    fn layer_lru_repeated_stage_drops_written_back_ram_leases() {
        let pid = std::process::id();
        let src = std::env::temp_dir().join(format!("m3tis_cache_llru_rep_src_{pid}.m3tis"));
        let dst = std::env::temp_dir().join(format!("m3tis_cache_llru_rep_dst_{pid}.m3tis"));
        // 8 layers x 16 experts @ 3 * 64 KiB = 192 KiB/expert. Prune 50% -> 8 live/layer (64 live total).
        let layers = 8usize;
        let epl = 16usize;
        let comp_bytes = 64usize << 10;
        let per_exp = 3 * comp_bytes;
        let buf = vec![0x5Au8; comp_bytes];
        let payloads: Vec<_> = (0..(layers * epl) as u32)
            .map(|i| (i, [(&buf[..], 3u8), (&buf[..], 3u8), (&buf[..], 3u8)]))
            .collect();
        PackCatalog::write_v2(&src, layers, epl, &payloads).unwrap();
        let live: Vec<bool> = (0..(layers * epl)).map(|k| k % 2 == 0).collect();
        PackCatalog::write_pruned_copy(&src, &dst, &live, None).unwrap();

        let ctx = CudaContext::new(0).expect("cuda ctx");
        let stream = ctx.stream().expect("stream");
        // 24 VRAM slots (L0 pinned + 2 rotating live layers) + 40 RAM slots (5 live layers) == 64 live total.
        // Add PF_STAGE_SLOTS (16) to raw VRAM budget because open_inner subtracts pf_stage_bytes when > 2x.
        let vram_gib = ((24 + PF_STAGE_SLOTS) * per_exp) as f64 / GIB as f64;
        let ram_gib = (40 * per_exp) as f64 / GIB as f64;
        let mut pool = TieredExpertPool::open_layer_lru_with_io_priority(
            &ctx,
            &dst,
            vram_gib,
            ram_gib,
            EvictionPolicy::TwoQLfu,
            false,
            4,
            false,
        )
        .expect("open pruned repeated-stage pool");
        assert_eq!(pool.vram_slots(), 24, "expected 24 VRAM slots");
        assert_eq!(pool.ram_hot_slots + pool.ram_cold_slots, 40, "expected 40 RAM slots");

        let mut scales =
            scales::Exl3ScaleBank::alloc(&ctx, layers * epl, pool.vram_slots(), 128, 128).unwrap();
        pool.prewarm_vram(&stream, &mut scales, true, true).unwrap();
        stream.synchronize().unwrap();
        let disk_after_prewarm = pool.stats.disk_misses;

        let live_by_layer: Vec<Vec<usize>> = (0..layers)
            .map(|l| (l * epl..(l + 1) * epl).filter(|&k| live[k]).collect())
            .collect();
        // Run 3 full passes: writeback swaps displaced VRAM layers into RAM on every layer transition.
        // Retaining evicted RAM sources in `ram_cache.current_keys()` overflows the 40-slot RAM cap on pass 2.
        let mut total_staged = 0usize;
        for pass in 0..3 {
            for l in 0..layers {
                pool.demand_with_scales(&stream, l * epl, epl, &live_by_layer[l], &mut scales)
                    .unwrap_or_else(|e| panic!("pass {pass} layer {l} demand failed: {e}"));
                let next = (l + 1) % layers;
                total_staged += pool
                    .stage_next_prefill_layer(l, next, &mut scales)
                    .unwrap_or_else(|e| panic!("pass {pass} stage {l}->{next} failed: {e}"));
                pool.mark_compute_done(&stream).unwrap();
            }
        }
        stream.synchronize().unwrap();
        pool.copy_stream.synchronize().unwrap();
        assert!(
            total_staged >= 15 * 8,
            "expected repeated layer staging across all 3 passes, got {total_staged}"
        );
        assert!(
            pool.layer_writeback_bytes > 0,
            "expected layer writeback to run during repeated staging"
        );
        assert_eq!(
            pool.stats.disk_misses, disk_after_prewarm,
            "expected zero NVMe reads across all 3 passes in 100% exclusive VRAM+RAM residency"
        );
        for (k, &is_live) in live.iter().enumerate() {
            if !is_live {
                assert!(pool.vram_cache.peek(k).is_none(), "pruned key {k} in VRAM");
                assert!(pool.ram_cache.peek(k).is_none(), "pruned key {k} in RAM");
            }
        }

        let _ = std::fs::remove_file(&src);
        let _ = std::fs::remove_file(&dst);
    }
}
