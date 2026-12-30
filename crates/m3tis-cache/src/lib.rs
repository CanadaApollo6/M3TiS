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
pub mod cpu_mul1;
pub mod cpu_mxfp4;
pub mod ddr5_kv;
mod duplex;
pub mod kv_pool;
mod layer_lru;
pub mod layer_stream;
pub mod scales;

use duplex::{DuplexSwap, Lane, Spare, WriteBack};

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
    pinned: bool,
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
            pinned: false,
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
    pinned_count: usize,
    held_count: usize,
    hand: usize,
    pub hits: u64,
    pub evictions: u64,
    pub promotions_am: u64,
}

impl SlotCache {
    fn am_cap_for(dynamic_cap: usize) -> usize {
        let a1_target = ((dynamic_cap as f64) * 0.15).round().max(1.0) as usize;
        dynamic_cap.saturating_sub(a1_target)
    }

    pub fn new(num_keys: usize, capacity: usize, policy: EvictionPolicy) -> Self {
        assert!(num_keys > 0 && capacity > 0);
        // 15% A1 probation scratch (covers >3x max single-layer active union) + 85% Am protected super-experts.
        let am_cap = Self::am_cap_for(capacity);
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
            pinned_count: 0,
            held_count: 0,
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

    pub fn free_or_evictable_capacity(&self) -> usize {
        self.capacity() - self.pinned_count - self.held_count
    }

    fn is_pinned(&self, key: usize) -> bool {
        self.pinned_count != 0 && self.peek(key).is_some_and(|i| self.slots[i].pinned)
    }

    /// Permanently remove a ready slot from replacement, independent of layer leases.
    pub fn pin_permanent(&mut self, key: usize) -> bool {
        let Some(&idx) = self.map.get(key).filter(|&&i| i >= 0) else {
            return false;
        };
        let slot = &mut self.slots[idx as usize];
        if !slot.pinned {
            if let Some(lru) = &mut self.layer_lru {
                lru.remove(key, idx as usize);
            }
            if slot.queue == QueueKind::Protected {
                self.am_count -= 1;
            }
            slot.queue = QueueKind::None;
            slot.pinned = true;
            self.pinned_count += 1;
            self.am_cap = Self::am_cap_for(self.slots.len() - self.pinned_count);
        }
        true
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
                if self.slots[i].pinned {
                    continue;
                }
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
        let mut dynamic = 0;
        for &key in keys {
            if key >= self.map.len() {
                self.release();
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "expert key out of bounds"));
            }
            if !self.demand_mark[key] {
                dynamic += usize::from(!self.is_pinned(key));
                if dynamic > self.free_or_evictable_capacity() {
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
            if s.queue != QueueKind::Protected || s.reading || s.leased || s.pinned {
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
        if self.am_cap == 0 || self.slots[slot_idx].pinned {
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

    /// Clear unpinned entries while preserving `hist_freq` (Zipf prior) and counters.
    /// Used between Step-1 VRAM prewarm and Step-2 Exclusive Tier-2 RAM prewarm so Step-1 VRAM
    /// duplicates never lock `A_m` slots in Tier-2 RAM!
    pub fn clear_entries_keep_freq(&mut self) {
        if let Some(lru) = &mut self.layer_lru {
            lru.clear();
        }
        for s in &mut self.slots {
            if s.pinned {
                s.leased = false;
            } else {
                if let Some(k) = s.key {
                    self.map[k] = ABSENT;
                }
                *s = Slot { generation: s.generation, ..Slot::default() };
            }
        }
        self.inflight.fill(ABSENT);
        self.demand_mark.fill(false);
        self.current.clear();
        self.a1_fifo.clear();
        self.am_count = 0;
        self.held_count = 0;
        self.free_count = self.free_or_evictable_capacity();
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
        if s.reading || s.leased || s.pinned {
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
        Ok(self.hold_colder(key, in_hits, expert_hits, |_| true).map(|(slot, old)| (self.fill_held(key, slot), old)))
    }

    /// The coldest of up to 96 sampled slots, if it is free or its expert has fewer hits than
    /// `in_hits`. Slots whose expert fails `may_leave` are passed over.
    fn sample_colder(
        &mut self,
        in_hits: u64,
        expert_hits: &[u64],
        may_leave: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let cap = self.slots.len();
        let mut best_slot: Option<usize> = None;
        let mut best_hits: u64 = u64::MAX;
        // With pins, sample dynamic slots only. A fixed stride may miss the entire tail.
        let step = if self.pinned_count == 0 { 37 } else { 1 };
        let mut samples = 0;
        for _ in 0..cap {
            if samples == 96 {
                break;
            }
            let i = self.hand;
            self.hand = (self.hand + step) % cap;
            let s = &self.slots[i];
            if s.pinned {
                continue;
            }
            samples += 1;
            if s.reading || s.leased {
                continue;
            }
            let Some(k) = s.key else { return Some(i) };
            let kh = expert_hits.get(k).copied().unwrap_or(0);
            if kh < best_hits && may_leave(k) {
                best_hits = kh;
                best_slot = Some(i);
                if kh == 0 {
                    break;
                }
            }
        }
        best_slot.filter(|_| best_hits < in_hits)
    }

    /// Empty the slot [`Self::reserve_if_hotter`] would give to `key`, but hold it out of service:
    /// no reservation takes a held slot. Returns the slot and the expert that was in it.
    fn hold_colder(
        &mut self,
        key: usize,
        in_hits: u64,
        expert_hits: &[u64],
        may_leave: impl Fn(usize) -> bool,
    ) -> Option<(usize, Option<usize>)> {
        if self.layer_lru.is_some() || key >= self.map.len() || !self.demand_mark[key] {
            return None;
        }
        if self.peek(key).is_some() || self.pending(key).is_some() {
            return None;
        }
        let slot = self.sample_colder(in_hits, expert_hits, may_leave)?;
        let Slot { key: old_key, queue, generation, .. } = self.slots[slot];
        if let Some(ok) = old_key {
            self.map[ok] = ABSENT;
            self.evictions += 1;
        } else {
            self.free_count = self.free_count.saturating_sub(1);
        }
        if queue == QueueKind::Protected {
            self.am_count = self.am_count.saturating_sub(1);
        }
        self.slots[slot] = Slot { generation: generation.wrapping_add(1), leased: true, ..Slot::default() };
        self.held_count += 1;
        Some((slot, old_key))
    }

    fn unhold(&mut self, slot: usize) {
        assert!(self.slots[slot].key.is_none() && self.slots[slot].leased, "slot {slot} is not held");
        self.slots[slot].leased = false;
        self.held_count -= 1;
    }

    /// Reserve a held slot for `key`.
    fn fill_held(&mut self, key: usize, slot: usize) -> Ticket {
        self.unhold(slot);
        let generation = self.slots[slot].generation.wrapping_add(1);
        self.slots[slot] = Slot {
            key: Some(key),
            generation,
            reading: true,
            ready: false,
            leased: self.demand_mark[key],
            pinned: false,
            freq: 1,
            queue: QueueKind::Protected,
        };
        self.am_count += 1;
        self.inflight[key] = slot as i32;
        Ticket { key, slot, generation }
    }

    /// Put a held slot back among the free ones.
    fn free_held(&mut self, slot: usize) {
        self.unhold(slot);
        self.free_count += 1;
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
        assert!(!self.slots[victim].pinned);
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
            pinned: false,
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
                for pass in 0..(cap * sweeps) {
                    let i = self.hand;
                    self.hand = (i + 1) % cap;
                    let s = &mut self.slots[i];
                    if s.reading || s.leased || s.pinned {
                        continue;
                    }
                    // A fully hot dynamic window must still serve foreground demand.
                    if self.pinned_count > 0 && !is_prefetch && pass >= 3 * cap {
                        return Some(i);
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
                        if s.reading || s.leased || s.pinned {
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
                if s.reading || s.leased || s.pinned {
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
        self.pinned_count + self.layer_lru.as_ref().map_or(self.am_count, |lru| lru.pinned_count())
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

    #[cfg(any(test, debug_assertions))]
    pub fn assert_invariants(&self) {
        assert_eq!(self.slots.iter().filter(|s| s.pinned).count(), self.pinned_count);
        assert_eq!(self.slots.iter().filter(|s| s.queue == QueueKind::Protected).count(), self.am_count);
        assert_eq!(self.slots.iter().filter(|s| s.key.is_none() && !s.leased).count(), self.free_count);
        assert_eq!(self.slots.iter().filter(|s| s.key.is_none() && s.leased).count(), self.held_count);
        assert!(self.slots.iter().all(|s| !s.pinned || (s.ready && s.queue == QueueKind::None)));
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

/// Slot cache with one partition per slot size, so a small expert never pads a large slot and a scan
/// over one size never evicts another. Slots are numbered across partitions: partition 0 first.
///
/// Mixed-bitwidth packs use two partitions (`hot` 3b slots, then `cold` 2b slots), ragged EXL3 packs
/// one per expert width, uniform packs only the first.
pub struct SplitSlotCache {
    parts: Vec<SlotCache>,
    /// First slot of each partition.
    bases: Vec<usize>,
    class_of: Vec<u8>,
    pinned_count: usize,
    map: Vec<i32>,
    current: Vec<usize>,
    demand: Vec<Vec<usize>>,
}

impl SplitSlotCache {
    pub fn new(
        num_keys: usize,
        hot_cap: usize,
        cold_cap: usize,
        is_cold: Vec<bool>,
        policy: EvictionPolicy,
    ) -> Self {
        if cold_cap == 0 {
            return Self::by_class(&[hot_cap], vec![0; num_keys], policy);
        }
        assert_eq!(is_cold.len(), num_keys);
        Self::by_class(&[hot_cap, cold_cap], is_cold.into_iter().map(u8::from).collect(), policy)
    }

    /// `caps[c]` slots for the keys with `class_of[key] == c`.
    fn by_class(caps: &[usize], class_of: Vec<u8>, policy: EvictionPolicy) -> Self {
        assert!(!caps.is_empty() && caps.len() <= MAX_RAM_BUCKETS);
        assert!(class_of.iter().all(|&c| (c as usize) < caps.len()));
        let num_keys = class_of.len();
        let bases = caps.iter().scan(0, |next, &cap| Some(std::mem::replace(next, *next + cap))).collect();
        Self {
            parts: caps.iter().map(|&cap| SlotCache::new(num_keys, cap, policy)).collect(),
            bases,
            class_of,
            pinned_count: 0,
            map: vec![ABSENT; num_keys],
            current: Vec::with_capacity(caps.iter().sum::<usize>().min(1024)),
            demand: caps.iter().map(|&cap| Vec::with_capacity(cap.min(512))).collect(),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.parts.iter().map(SlotCache::capacity).sum()
    }

    #[inline]
    pub fn free_or_evictable_capacity(&self) -> usize {
        self.parts.iter().map(SlotCache::free_or_evictable_capacity).sum()
    }

    /// The partition `key` lives in.
    #[inline]
    fn class_of(&self, key: usize) -> usize {
        self.class_of[key] as usize
    }

    #[inline]
    fn is_cold(&self, key: usize) -> bool {
        self.class_of[key] != 0
    }

    #[inline]
    fn part(&self, key: usize) -> &SlotCache {
        &self.parts[self.class_of(key)]
    }

    #[inline]
    fn part_mut(&mut self, key: usize) -> (&mut SlotCache, usize) {
        let class = self.class_of(key);
        (&mut self.parts[class], self.bases[class])
    }

    /// Set in every partition or in none.
    #[inline]
    fn layer_lru(&self) -> Option<&layer_lru::LayerLru> {
        self.parts[0].layer_lru.as_ref()
    }

    fn is_pinned(&self, key: usize) -> bool {
        self.pinned_count != 0 && self.part(key).is_pinned(key)
    }

    pub fn pin_permanent(&mut self, key: usize) -> bool {
        if key >= self.map.len() {
            return false;
        }
        let (cache, _) = self.part_mut(key);
        let before = cache.pinned_count;
        let ready = cache.pin_permanent(key);
        let added = cache.pinned_count - before;
        self.pinned_count += added;
        ready
    }

    /// Whether `used[c]` unpinned keys of every class `c` can be leased together.
    #[inline]
    fn fits_dynamic(&self, used: [usize; MAX_RAM_BUCKETS]) -> bool {
        self.parts.iter().zip(used).all(|(p, n)| n <= p.free_or_evictable_capacity())
    }

    #[inline]
    pub fn hot_capacity(&self) -> usize {
        self.parts[0].capacity()
    }

    #[inline]
    pub fn cold_capacity(&self) -> usize {
        self.capacity() - self.hot_capacity()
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
        self.parts.iter().map(SlotCache::protected_count).sum()
    }

    #[inline]
    pub fn hist_freq(&self, key: usize) -> u16 {
        self.part(key).hist_freq(key)
    }

    #[inline]
    pub fn peek(&self, key: usize) -> Option<usize> {
        let s = self.map[key];
        if s < 0 { None } else { Some(s as usize) }
    }

    #[inline]
    pub fn promote_prewarm_soft(&mut self, key: usize) {
        self.part_mut(key).0.promote_prewarm_soft(key);
    }

    pub fn touch_hit(&mut self, key: usize) {
        self.part_mut(key).0.touch_hit(key);
    }

    #[inline]
    pub fn pending(&self, key: usize) -> Option<Ticket> {
        let base = self.bases[self.class_of(key)];
        self.part(key).pending(key).map(|t| Ticket { slot: base + t.slot, ..t })
    }

    pub fn release(&mut self) {
        for p in &mut self.parts {
            p.release();
        }
        self.current.clear();
    }

    pub fn protect(&mut self, keys: &[usize]) -> io::Result<()> {
        for d in &mut self.demand {
            d.clear();
        }
        self.current.clear();
        for &k in keys {
            self.demand[self.class_of[k] as usize].push(k);
        }
        for i in 0..self.parts.len() {
            if self.demand[i].is_empty() {
                continue;
            }
            if let Err(e) = self.parts[i].protect(&self.demand[i]) {
                for p in &mut self.parts[..i] {
                    p.release();
                }
                self.current.clear();
                return Err(e);
            }
            self.current.extend_from_slice(self.parts[i].current_keys());
        }
        Ok(())
    }

    #[inline]
    pub fn has_free_slot_for(&self, key: usize) -> bool {
        self.part(key).free_slots() > 0
    }

    pub fn evict_key(&mut self, key: usize) -> Option<usize> {
        let (cache, base) = self.part_mut(key);
        let slot = base + cache.evict_key(key)?;
        self.map[key] = ABSENT;
        Some(slot)
    }

    pub fn reserve_if_hotter(
        &mut self,
        key: usize,
        in_hits: u64,
        expert_hits: &[u64],
    ) -> io::Result<Option<(Ticket, Option<usize>)>> {
        let (cache, base) = self.part_mut(key);
        let taken = cache.reserve_if_hotter(key, in_hits, expert_hits)?;
        Ok(self.unmap_evicted(taken, base))
    }

    /// Forget the expert a partition evicted and number its slot across partitions.
    fn unmap_evicted(&mut self, taken: Option<(Ticket, Option<usize>)>, base: usize) -> Option<(Ticket, Option<usize>)> {
        let (t, evicted) = taken?;
        if let Some(old) = evicted {
            self.map[old] = ABSENT;
        }
        Some((Ticket { slot: base + t.slot, ..t }, evicted))
    }

    /// [`SlotCache::hold_colder`] in `key`'s partition.
    fn hold_colder(
        &mut self,
        key: usize,
        in_hits: u64,
        expert_hits: &[u64],
        may_leave: impl Fn(usize) -> bool,
    ) -> Option<(usize, Option<usize>)> {
        let (cache, base) = self.part_mut(key);
        let (slot, old_key) = cache.hold_colder(key, in_hits, expert_hits, may_leave)?;
        if let Some(k) = old_key {
            self.map[k] = ABSENT;
        }
        Some((base + slot, old_key))
    }

    fn fill_held(&mut self, key: usize, slot: usize) -> Ticket {
        let (cache, base) = self.part_mut(key);
        let t = cache.fill_held(key, slot - base);
        Ticket { slot, ..t }
    }

    fn free_held(&mut self, class: usize, slot: usize) {
        self.parts[class].free_held(slot - self.bases[class]);
    }

    pub fn reserve_evict(&mut self, key: usize, is_prefetch: bool) -> io::Result<Option<(Ticket, Option<usize>)>> {
        let (cache, base) = self.part_mut(key);
        let taken = cache.reserve_evict(key, is_prefetch)?;
        Ok(self.unmap_evicted(taken, base))
    }

    pub fn reserve(&mut self, key: usize, is_prefetch: bool) -> io::Result<Option<Ticket>> {
        Ok(self.reserve_evict(key, is_prefetch)?.map(|(t, _)| t))
    }

    pub fn publish(&mut self, ticket: Ticket) -> io::Result<()> {
        let (cache, base) = self.part_mut(ticket.key);
        cache.publish(Ticket { slot: ticket.slot - base, ..ticket })?;
        self.map[ticket.key] = ticket.slot as i32;
        Ok(())
    }

    pub fn abort(&mut self, ticket: Ticket) -> io::Result<()> {
        let (cache, base) = self.part_mut(ticket.key);
        cache.abort(Ticket { slot: ticket.slot - base, ..ticket })
    }

    pub fn seed_zipf_prior(&mut self, ranks: &[u32]) {
        for (i, p) in self.parts.iter_mut().enumerate() {
            let mask: Vec<_> = self.class_of.iter().map(|&c| c as usize == i).collect();
            p.seed_zipf_prior_filtered(ranks, Some(&mask), true);
        }
    }

    pub fn clear_entries_keep_freq(&mut self) {
        for p in &mut self.parts {
            p.clear_entries_keep_freq();
        }
        for (k, slot) in self.map.iter_mut().enumerate() {
            if self.parts[self.class_of[k] as usize].map[k] == ABSENT {
                *slot = ABSENT;
            }
        }
        self.current.clear();
    }

    #[cfg(any(test, debug_assertions))]
    pub fn assert_invariants(&self) {
        assert_eq!(self.pinned_count, self.parts.iter().map(|p| p.pinned_count).sum::<usize>());
        for p in &self.parts {
            p.assert_invariants();
        }
        for (k, &slot) in self.map.iter().enumerate() {
            let base = self.bases[self.class_of(k)] as i32;
            let local = self.part(k).map[k];
            assert_eq!(slot, if local == ABSENT { ABSENT } else { base + local });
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
    /// Expert projection bytes uploaded from resident Tier-2 slots, excluding prewarm and disk staging.
    pub ram_to_vram_bytes: u64,
    pub disk_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UploadSource {
    RamHit,
    ColdRead,
    Prewarm,
}

impl PoolStats {
    fn record_upload(&mut self, origin: UploadSource, bytes: usize) {
        self.htod_bytes += bytes as u64;
        if origin == UploadSource::RamHit {
            self.ram_to_vram_bytes += bytes as u64;
        }
    }
}

const MAX_SPEC_INFLIGHT: usize = 8; // 8 experts * 3 projs = 24 SQEs
const PREWARM_BATCH_SLOTS: usize = 16;
/// Double-buffered streaming prefill ring (`2 x 8 = 16` experts): zero cache eviction, full NVMe+PCIe+GPU overlap!
pub const PF_WAVE_SLOTS: usize = 8;
pub const PF_RING_BUFS: usize = 2;
pub const PF_STAGE_SLOTS: usize = PF_WAVE_SLOTS * PF_RING_BUFS;
/// Host table rows per stage buffer: a mixed-width pack can queue this many waves into one buffer
/// before the host has to wait for a copy. Both buffers together cover 512 experts.
const PF_META_ROWS: usize = 32;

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

struct MxSplit {
    threshold: usize,
    cold: [usize; 3],
    count: usize,
}

/// A cutoff includes every expert of the same size. Its slot must fit each
/// projection independently, even when their maxima come from different keys.
fn mx_splits(strides: impl Iterator<Item = [usize; 3]>, hot: [usize; 3]) -> Vec<MxSplit> {
    let mut sizes: Vec<_> = strides.filter(|w| w[0] > 0)
        .map(|w| (w.iter().sum::<usize>(), w)).collect();
    sizes.sort_unstable_by_key(|&(bytes, _)| bytes);
    let mut splits = Vec::new();
    let mut cold = [0; 3];
    let mut count = 0;
    for group in sizes.chunk_by(|a, b| a.0 == b.0) {
        count += group.len();
        if count == sizes.len() { break; }
        for &(_, widths) in group {
            cold = std::array::from_fn(|p| cold[p].max(widths[p]));
        }
        if cold == hot || (0..3).any(|p| cold[p] > hot[p]) { break; }
        splits.push(MxSplit { threshold: group[0].0, cold, count });
    }
    splits
}

/// Without a traffic profile, maximize saved slot bytes over all live experts.
fn classify_cold_experts_mxfp4(
    strides: impl Iterator<Item = [usize; 3]> + Clone,
    hot_strides: [usize; 3],
) -> (Vec<bool>, [usize; 3]) {
    let hot_sum: usize = hot_strides.iter().sum();
    let best = mx_splits(strides.clone(), hot_strides).into_iter().max_by_key(|s| {
        let saved = hot_sum - s.cold.iter().sum::<usize>();
        (s.count as u128 * saved as u128, std::cmp::Reverse(s.threshold))
    });
    let threshold = best.as_ref().map_or(0, |s| s.threshold);
    let mask = strides.map(|w| w[0] > 0 && w.iter().sum::<usize>() <= threshold).collect();
    (mask, best.map_or([0; 3], |s| s.cold))
}

fn has_default_identity_ranks(catalog: &PackCatalog) -> bool {
    catalog.entries.iter().enumerate().all(|(k, e)| {
        e.is_pruned() || e.zipf_rank == 0 || e.zipf_rank == k as u32
    })
}

fn is_native_mx(catalog: &PackCatalog) -> bool {
    matches!(catalog.version, m3tis_format::PackVersion::V4Mxfp4 | m3tis_format::PackVersion::V5Mxfp8)
}

#[derive(Clone, Copy)]
enum SlotMode {
    LayerWide,
    Packed(MxVram),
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

const MAX_RAM_BUCKETS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RamResidency {
    Legacy,
    Partial,
    // All keys outside the two permanent VRAM prefixes have canonical RAM copies.
    Resident { pins: [usize; 2] },
}

#[derive(Debug)]
struct RamClass {
    strides: [usize; 3],
    is_vram_cold: bool,
    live: usize,
    cap: usize,
}

impl RamClass {
    fn bytes(&self) -> usize {
        self.strides.iter().sum()
    }
}

struct RamLayout {
    bucket_of: Vec<u8>,
    pruned: Vec<bool>,
    classes: Vec<RamClass>,
    residency: RamResidency,
}

fn ranked_experts(catalog: &PackCatalog, is_cold: &[bool], pin_first: bool) -> [Vec<usize>; 2] {
    ranked_by_class(catalog, 2, |k| usize::from(is_cold[k]), pin_first).try_into().unwrap()
}

/// The live experts of every class, most wanted first.
fn ranked_by_class(
    catalog: &PackCatalog,
    classes: usize,
    class_of: impl Fn(usize) -> usize,
    pin_first: bool,
) -> Vec<Vec<usize>> {
    let epl = catalog.experts_per_layer.max(1);
    // `m3tis pack` initializes `zipf_rank = key` (`0..N`) and synthetic fixtures use `0`.
    // Only treat `zipf_rank` as a real traffic ranking when it differs from both defaults;
    // otherwise pin the widest (highest-saliency REAP++) experts first to minimize RAM slab bytes.
    let has_real_zipf = !has_default_identity_ranks(catalog);
    let mut groups = vec![Vec::new(); classes];
    // Calibrated ranks are a dense permutation. Partition them in linear time
    // while trying cutoffs. Older packs can have gaps or duplicate ranks.
    if has_real_zipf && !pin_first {
        let mut order = vec![usize::MAX; catalog.total_experts()];
        let dense = catalog.entries.iter().enumerate().all(|(key, e)| {
            if e.is_pruned() { return true; }
            let Some(slot) = order.get_mut(e.zipf_rank as usize) else { return false };
            if *slot != usize::MAX { return false; }
            *slot = key;
            true
        });
        if dense {
            for key in order.into_iter().filter(|&k| k != usize::MAX) {
                groups[class_of(key)].push(key);
            }
            return groups;
        }
    }
    for (k, entry) in catalog.entries.iter().enumerate() {
        if !entry.is_pruned() {
            groups[class_of(k)].push(k);
        }
    }
    for group in &mut groups {
        group.sort_unstable_by_key(|&k| {
            (
                pin_first && k >= epl,
                if has_real_zipf { catalog.entries[k].zipf_rank } else { 0 },
                std::cmp::Reverse(catalog.entries[k].total_disk_bytes()),
                (k % epl) as u32,
                (k / epl) as u32,
            )
        });
    }
    groups
}

/// Minimize the total slab bytes of contiguous size classes independently on each
/// side of the VRAM split. Each interval must fit all three projections separately.
fn classify_ram_buckets_dp(
    catalog: &PackCatalog,
    is_cold: &[bool],
    limit: usize,
) -> RamLayout {
    let mut layout = RamLayout {
        bucket_of: vec![0; catalog.total_experts()],
        pruned: catalog.entries.iter().map(|e| e.is_pruned()).collect(),
        classes: Vec::new(),
        residency: RamResidency::Partial,
    };
    for cold in [false, true] {
        let mut keys: Vec<_> = catalog.entries.iter().enumerate()
            .filter(|&(k, e)| !e.is_pruned() && is_cold[k] == cold)
            .map(|(k, e)| (e.total_disk_bytes(), e.components.map(|c| c.aligned_len), k))
            .collect();
        if keys.is_empty() {
            continue;
        }
        keys.sort_unstable();
        let mut starts = vec![0];
        for i in 1..keys.len() {
            if keys[i].1 != keys[i - 1].1 {
                starts.push(i);
            }
        }
        // Bound quadratic work on pathological catalogs. Coalesce whole adjacent
        // tuples, retaining every projection maximum even when totals coincide.
        let step = starts.len().div_ceil(512);
        let mut starts: Vec<_> = starts.into_iter().step_by(step).collect();
        let n = starts.len();
        starts.push(keys.len());
        let maxima = |lo: usize, hi: usize| {
            keys[lo..hi].iter().fold([0usize; 3], |a, &(_, b, _)| {
                std::array::from_fn(|p| a[p].max(b[p]))
            })
        };
        let sizes: Vec<_> = starts.windows(2).map(|w| maxima(w[0], w[1])).collect();
        let count = n.min(limit);
        let mut cost = vec![[u128::MAX; MAX_RAM_BUCKETS + 1]; n + 1];
        let mut prev = vec![[0; MAX_RAM_BUCKETS + 1]; n + 1];
        cost[0][0] = 0;
        for end in 1..=n {
            let mut stride = [0usize; 3];
            for begin in (0..end).rev() {
                for p in 0..3 {
                    stride[p] = stride[p].max(sizes[begin][p]);
                }
                let bytes = (starts[end] - starts[begin]) as u128 * stride.iter().sum::<usize>() as u128;
                for k in 1..=count.min(begin + 1) {
                    let candidate = cost[begin][k - 1].saturating_add(bytes);
                    if candidate < cost[end][k] {
                        cost[end][k] = candidate;
                        prev[end][k] = begin;
                    }
                }
            }
        }
        let mut end = n;
        for k in (1..=count).rev() {
            let begin = prev[end][k];
            let (lo, hi) = (starts[begin], starts[end]);
            for &(_, _, key) in &keys[lo..hi] {
                layout.bucket_of[key] = layout.classes.len() as u8;
            }
            layout.classes.push(RamClass {
                strides: maxima(lo, hi),
                is_vram_cold: cold,
                live: hi - lo,
                cap: hi - lo,
            });
            end = begin;
        }
    }
    layout
}

impl RamLayout {
    fn back_unpinned(&mut self, ranked: &[Vec<usize>; 2], pins: [usize; 2], budget: usize) -> bool {
        for (keys, count) in ranked.iter().zip(pins) {
            for &key in &keys[..count] {
                self.classes[self.bucket_of[key] as usize].cap -= 1;
            }
        }
        for c in &mut self.classes {
            c.cap = c.cap.max(1); // One reusable upload slot even for a fully pinned class.
        }
        if self.slab_bytes() > budget { return false; }
        self.residency = RamResidency::Resident { pins };
        true
    }

    fn slab_bytes(&self) -> usize {
        self.classes.iter().map(|c| c.cap * c.bytes()).sum()
    }

    fn exact_classes(catalog: &PackCatalog, is_cold: &[bool]) -> Option<Self> {
        let mut classes: Vec<RamClass> = Vec::new();
        let mut bucket_of = vec![0; catalog.total_experts()];
        for (key, e) in catalog.entries.iter().enumerate() {
            if e.is_pruned() { continue; }
            let strides = e.components.map(|c| c.aligned_len);
            let cold = is_cold[key];
            let index = classes.iter().position(|c| c.strides == strides && c.is_vram_cold == cold)
                .unwrap_or(classes.len());
            if index == MAX_RAM_BUCKETS { return None; }
            if index == classes.len() {
                classes.push(RamClass { strides, is_vram_cold: cold, live: 0, cap: 0 });
            }
            bucket_of[key] = index as u8;
            classes[index].live += 1;
            classes[index].cap += 1;
        }
        Some(Self {
            classes, bucket_of, residency: RamResidency::Partial,
            pruned: catalog.entries.iter().map(|e| e.is_pruned()).collect(),
        })
    }

    fn plan(
        catalog: &PackCatalog,
        is_cold: &[bool],
        cold_strides: [usize; 3],
        slots: &ExpertSlotBudget,
        budget: usize,
        mode: SlotMode,
    ) -> io::Result<Self> {
        let native = is_native_mx(catalog);
        let mut distinct = Vec::new();
        if native {
            for e in catalog.entries.iter().filter(|e| !e.is_pruned()) {
                let size = e.components.map(|c| c.aligned_len);
                if !distinct.contains(&size) {
                    distinct.push(size);
                    if distinct.len() > 2 { break; }
                }
            }
        }
        if distinct.len() <= 2 {
            let mut classes = vec![RamClass {
                strides: catalog.max_strides, is_vram_cold: false, live: 0, cap: slots.ram.0,
            }];
            if slots.ram.1 > 0 {
                classes.push(RamClass {
                    strides: cold_strides, is_vram_cold: true, live: 0, cap: slots.ram.1,
                });
            }
            let mut bucket_of = vec![0; is_cold.len()];
            for (k, entry) in catalog.entries.iter().enumerate() {
                if !entry.is_pruned() {
                    let b = usize::from(is_cold[k] && classes.len() == 2);
                    classes[b].live += 1;
                    bucket_of[k] = b as u8;
                }
            }
            return Ok(Self {
                bucket_of, classes, residency: RamResidency::Legacy,
                pruned: catalog.entries.iter().map(|e| e.is_pruned()).collect(),
            });
        }

        let pins = [
            slots.vram.0.saturating_sub(32.max(PREWARM_BATCH_SLOTS)),
            slots.vram.1.saturating_sub(64.max(PREWARM_BATCH_SLOTS)),
        ];
        let mut ranked = None;
        let mut fits = |layout: &mut Self| {
            if layout.slab_bytes() <= budget {
                layout.residency = RamResidency::Resident { pins: [0, 0] };
                return true;
            }
            if pins == [0, 0] || matches!(mode, SlotMode::Bounded(_) | SlotMode::LayerLru(_)) {
                return false;
            }
            let ranked = ranked.get_or_insert_with(|| ranked_experts(catalog, is_cold, false));
            layout.back_unpinned(ranked, pins, budget)
        };

        // A profiled cutoff may place almost every width on one side. Use spare
        // buckets from the other side before accepting padding or disk misses.
        if !has_default_identity_ranks(catalog)
            && let Some(mut exact) = Self::exact_classes(catalog, is_cold)
            && fits(&mut exact)
        {
            return Ok(exact);
        }
        let mut limit = MAX_RAM_BUCKETS / 2;
        let mut layout = classify_ram_buckets_dp(catalog, is_cold, limit);
        if fits(&mut layout) {
            return Ok(layout);
        }

        // Tiny budgets can force fewer buckets. For non-bounded modes (`--ram-gib 0`),
        // match legacy 2-tier minimum staging slots once we collapse to 1 bucket per class.
        while layout.classes.iter().map(RamClass::bytes).sum::<usize>() > budget {
            if limit == 1 {
                if matches!(mode, SlotMode::Bounded(_)) {
                    let need: usize = layout.classes.iter().map(RamClass::bytes).sum();
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "packed RAM budget ({budget} bytes) cannot stage one expert per VRAM class (requires {need} bytes)"
                        ),
                    ));
                }
                let floor = 16 + MAX_SPEC_INFLIGHT;
                for c in &mut layout.classes {
                    c.cap = floor.min(c.live);
                }
                return Ok(layout);
            }
            limit -= 1;
            layout = classify_ram_buckets_dp(catalog, is_cold, limit);
        }
        let mut remaining = budget;
        for c in &mut layout.classes {
            c.cap = 1;
            remaining -= c.bytes();
        }
        for _ in 1..16 + MAX_SPEC_INFLIGHT {
            for c in &mut layout.classes {
                if c.cap < c.live && c.bytes() <= remaining {
                    c.cap += 1;
                    remaining -= c.bytes();
                }
            }
        }
        let uncovered: usize = layout.classes.iter().map(|c| (c.live - c.cap) * c.bytes()).sum();
        let surplus = remaining as u128;
        for c in &mut layout.classes {
            let extra = (surplus * (c.live - c.cap) as u128 / uncovered.max(1) as u128) as usize;
            c.cap += extra;
            remaining -= extra * c.bytes();
        }
        for c in &mut layout.classes {
            let extra = (remaining / c.bytes()).min(c.live - c.cap);
            c.cap += extra;
            remaining -= extra * c.bytes();
        }
        Ok(layout)
    }
}

struct RamBucket {
    cache: SlotCache,
    strides: [usize; 3],
    is_vram_cold: bool,
    slot_base: usize,
    byte_base: [usize; 3],
    buf_base: [i32; 3],
    chunk_slots: [usize; 3],
    demand: Vec<usize>,
}

/// Each bucket owns its replacement policy. All tickets and published maps use
/// global slot numbers, including when an I/O completion arrives out of order.
pub struct MultiBucketRamCache {
    buckets: Vec<RamBucket>,
    bucket_of: Vec<u8>,
    pruned: Vec<bool>,
    canonical_ready: bool,
    map: Vec<i32>,
    current: Vec<usize>,
    slab_bytes: [usize; 3],
    residency: RamResidency,
}

impl MultiBucketRamCache {
    fn new(layout: RamLayout, policy: EvictionPolicy) -> Self {
        let n = layout.bucket_of.len();
        let mut slot_base = 0;
        let mut slab_bytes = [0; 3];
        let mut buckets = Vec::with_capacity(layout.classes.len());
        for c in layout.classes {
            buckets.push(RamBucket {
                cache: SlotCache::new(n, c.cap, policy),
                strides: c.strides,
                is_vram_cold: c.is_vram_cold,
                slot_base,
                byte_base: slab_bytes,
                buf_base: [-1; 3],
                chunk_slots: [1; 3],
                demand: Vec::with_capacity(c.cap.min(64)),
            });
            slot_base += c.cap;
            for p in 0..3 {
                slab_bytes[p] += c.strides[p] * c.cap;
            }
        }
        Self {
            buckets, bucket_of: layout.bucket_of, pruned: layout.pruned,
            canonical_ready: false, map: vec![ABSENT; n],
            current: Vec::with_capacity(slot_base.min(1024)), slab_bytes, residency: layout.residency,
        }
    }

    fn keep_all_unpinned_in_ram(&self) -> bool {
        matches!(self.residency, RamResidency::Resident { .. })
    }

    fn covers_all(&self, vram: &SplitSlotCache) -> bool {
        (0..self.map.len()).all(|k| {
            self.pruned[k] || self.peek(k).is_some() || if self.keep_all_unpinned_in_ram() {
                vram.is_pinned(k)
            } else {
                vram.peek(k).is_some()
            }
        })
    }

    fn finish_prewarm(&mut self, vram: &SplitSlotCache) -> io::Result<()> {
        if self.keep_all_unpinned_in_ram() {
            if !self.covers_all(vram) {
                return Err(io::Error::other("incomplete packed RAM prewarm"));
            }
            self.canonical_ready = true;
        }
        Ok(())
    }

    fn checked_bucket(&self, key: usize) -> io::Result<usize> {
        if self.pruned.get(key) != Some(&false) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid or pruned RAM expert"));
        }
        Ok(self.bucket_of[key] as usize)
    }

    fn bucket(&self, key: usize) -> &RamBucket {
        &self.buckets[self.bucket_of[key] as usize]
    }

    fn slot_bucket(&self, slot: usize) -> &RamBucket {
        self.buckets.iter().rev().find(|b| b.slot_base <= slot).unwrap()
    }

    fn append_fixed_buffers(
        &mut self,
        comp: usize,
        base: *mut u8,
        max_bytes: usize,
        slices: &mut Vec<(*mut u8, usize)>,
    ) {
        for b in &mut self.buckets {
            let stride = b.strides[comp];
            let chunk = (max_bytes / stride).max(1);
            b.chunk_slots[comp] = chunk;
            b.buf_base[comp] = slices.len() as i32;
            for start in (0..b.cache.capacity()).step_by(chunk) {
                let count = chunk.min(b.cache.capacity() - start);
                let ptr = base.wrapping_add(b.byte_base[comp] + start * stride);
                slices.push((ptr, count * stride));
            }
        }
    }

    fn slot_byte_offset(&self, comp: usize, slot: usize) -> usize {
        let b = self.slot_bucket(slot);
        b.byte_base[comp] + (slot - b.slot_base) * b.strides[comp]
    }

    fn slot_fixed_buf_idx(&self, comp: usize, slot: usize) -> i32 {
        let b = self.slot_bucket(slot);
        let base = b.buf_base[comp];
        if base < 0 { -1 } else { base + ((slot - b.slot_base) / b.chunk_slots[comp]) as i32 }
    }

    /// Once canonical coverage is verified the RAM map cannot lose an entry,
    /// so every dynamic replacement already has a backing copy.
    fn reserve_upload(
        &self, vram: &mut SplitSlotCache, key: usize, prefetch: bool,
    ) -> io::Result<Option<(Ticket, Option<usize>)>> {
        let result = match vram.reserve_evict(key, prefetch) {
            Err(e) if prefetch && e.kind() == io::ErrorKind::WouldBlock => None,
            result => result?,
        };
        if let Some((_, Some(old))) = result {
            debug_assert!(!self.canonical_ready || self.peek(old).is_some());
        }
        Ok(result)
    }

    fn fits(&self, used: [usize; MAX_RAM_BUCKETS]) -> bool {
        self.buckets.iter().zip(used).all(|(b, n)| n <= b.cache.capacity())
    }

    fn can_demand(&self, vram: &SplitSlotCache, keys: &[usize], pending: &[Option<Ticket>]) -> bool {
        let mut dynamic = [0; MAX_RAM_BUCKETS];
        let mut ram = [0; MAX_RAM_BUCKETS];
        for &key in keys {
            if !vram.is_pinned(key) {
                dynamic[vram.class_of(key)] += 1;
            }
            if vram.peek(key).is_none() {
                ram[self.bucket_of[key] as usize] += 1;
            }
        }
        // Pending reads still occupy a slot unless already counted as a miss.
        for t in pending.iter().flatten() {
            if self.pending(t.key).is_some() && (vram.peek(t.key).is_some() || !keys.contains(&t.key)) {
                ram[self.bucket_of[t.key] as usize] += 1;
            }
        }
        vram.fits_dynamic(dynamic) && self.fits(ram)
    }

    fn capacities(&self) -> [usize; MAX_RAM_BUCKETS] {
        let mut caps = [0; MAX_RAM_BUCKETS];
        for (cap, b) in caps.iter_mut().zip(&self.buckets) {
            *cap = b.cache.capacity();
        }
        caps
    }

    pub fn capacity(&self) -> usize {
        self.buckets.iter().map(|b| b.cache.capacity()).sum()
    }

    pub fn protected_count(&self) -> usize {
        self.buckets.iter().map(|b| b.cache.protected_count()).sum()
    }

    pub fn current_keys(&self) -> &[usize] { &self.current }

    pub fn map_slice(&self) -> &[i32] { &self.map }

    pub fn peek(&self, key: usize) -> Option<usize> {
        usize::try_from(self.map[key]).ok()
    }

    pub fn hist_freq(&self, key: usize) -> u16 {
        self.bucket(key).cache.hist_freq(key)
    }

    pub fn touch_hit(&mut self, key: usize) {
        self.buckets[self.bucket_of[key] as usize].cache.touch_hit(key);
    }

    pub fn promote_prewarm_soft(&mut self, key: usize) {
        self.buckets[self.bucket_of[key] as usize].cache.promote_prewarm_soft(key);
    }

    pub fn pending(&self, key: usize) -> Option<Ticket> {
        let b = self.bucket(key);
        b.cache.pending(key).map(|t| Ticket { slot: t.slot + b.slot_base, ..t })
    }

    pub fn has_free_slot_for(&self, key: usize) -> bool {
        self.bucket(key).cache.free_slots() > 0
    }

    pub fn release(&mut self) {
        for b in &mut self.buckets {
            b.cache.release();
        }
        self.current.clear();
    }

    pub fn protect(&mut self, keys: &[usize]) -> io::Result<()> {
        for b in &mut self.buckets {
            b.demand.clear();
        }
        for &key in keys {
            let i = self.checked_bucket(key)?;
            self.buckets[i].demand.push(key);
        }
        for b in &mut self.buckets {
            if let Err(e) = b.cache.protect(&b.demand) {
                self.release();
                return Err(e);
            }
            self.current.extend_from_slice(b.cache.current_keys());
        }
        Ok(())
    }

    pub fn reserve(&mut self, key: usize, prefetch: bool) -> io::Result<Option<Ticket>> {
        Ok(self.reserve_evict(key, prefetch)?.map(|(t, _)| t))
    }

    pub fn reserve_evict(&mut self, key: usize, prefetch: bool) -> io::Result<Option<(Ticket, Option<usize>)>> {
        let i = self.checked_bucket(key)?;
        if self.canonical_ready && self.peek(key).is_none() {
            return Err(io::Error::other("cannot overwrite a canonical RAM slot"));
        }
        let b = &mut self.buckets[i];
        let Some((t, old)) = b.cache.reserve_evict(key, prefetch)? else { return Ok(None) };
        if let Some(k) = old {
            self.map[k] = ABSENT;
        }
        Ok(Some((Ticket { slot: t.slot + b.slot_base, ..t }, old)))
    }

    /// A writeback may reuse only the leased source of the same size class,
    /// after its H2D completes. Canonical RAM copies never participate in swaps.
    pub fn reserve_writeback(&mut self, source: usize, displaced: usize) -> io::Result<Option<Ticket>> {
        if self.keep_all_unpinned_in_ram() || self.checked_bucket(source)? != self.checked_bucket(displaced)?
            || self.peek(displaced).is_some() || self.pending(displaced).is_some()
        {
            return Ok(None);
        }
        let b = &mut self.buckets[self.bucket_of[source] as usize];
        let cache = &mut b.cache;
        let slot = cache.peek(source).ok_or_else(|| io::Error::other("missing prefill DMA source"))?;
        if !cache.demand_mark[source] || !cache.slots[slot].leased {
            return Err(io::Error::other("unprotected prefill DMA source"));
        }
        cache.slots[slot].leased = false;
        if cache.evict_key(source).is_none() {
            return Ok(None);
        }
        self.map[source] = ABSENT;
        let (ticket, _) = cache.reserve_slot(displaced, true, slot);
        Ok(Some(Ticket { slot: ticket.slot + b.slot_base, ..ticket }))
    }

    fn reserve_exclusive_writeback(&mut self, victim: usize) -> io::Result<Option<Ticket>> {
        if self.peek(victim).is_some() {
            return Ok(None);
        }
        if self.keep_all_unpinned_in_ram() {
            return Err(io::Error::other("dynamic VRAM victim missing its canonical RAM copy"));
        }
        if !self.has_free_slot_for(victim) {
            return Err(io::Error::other("no free slot for exclusive VRAM victim"));
        }
        self.reserve(victim, true)
    }

    fn local_ticket(&self, ticket: Ticket) -> io::Result<Ticket> {
        let b = &self.buckets[self.checked_bucket(ticket.key)?];
        let slot = ticket.slot.checked_sub(b.slot_base).filter(|&s| s < b.cache.capacity())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "wrong RAM ticket bucket"))?;
        Ok(Ticket { slot, ..ticket })
    }

    pub fn publish(&mut self, ticket: Ticket) -> io::Result<()> {
        let local = self.local_ticket(ticket)?;
        self.buckets[self.bucket_of[ticket.key] as usize].cache.publish(local)?;
        self.map[ticket.key] = ticket.slot as i32;
        Ok(())
    }

    pub fn abort(&mut self, ticket: Ticket) -> io::Result<()> {
        let local = self.local_ticket(ticket)?;
        self.buckets[self.bucket_of[ticket.key] as usize].cache.abort(local)
    }

    pub fn evict_key(&mut self, key: usize) -> Option<usize> {
        let b = &mut self.buckets[self.bucket_of[key] as usize];
        if self.canonical_ready {
            return None;
        }
        let slot = b.cache.evict_key(key)?;
        self.map[key] = ABSENT;
        Some(slot + b.slot_base)
    }

    pub fn clear_entries_keep_freq(&mut self) {
        self.canonical_ready = false;
        for b in &mut self.buckets {
            b.cache.clear_entries_keep_freq();
        }
        self.map.fill(ABSENT);
        self.current.clear();
    }

    pub fn seed_zipf_prior(&mut self, ranks: &[u32]) {
        for (i, b) in self.buckets.iter_mut().enumerate() {
            let mask: Vec<_> = self.bucket_of.iter().map(|&id| id as usize == i).collect();
            b.cache.seed_zipf_prior_filtered(ranks, Some(&mask), true);
        }
    }

    #[cfg(any(test, debug_assertions))]
    pub fn assert_invariants(&self) {
        for b in &self.buckets {
            b.cache.assert_invariants();
        }
        for key in 0..self.map.len() {
            let b = self.bucket(key);
            assert_eq!(self.peek(key), b.cache.peek(key).map(|slot| slot + b.slot_base));
        }
    }
}

struct PrewarmPlan {
    pins: Vec<usize>,
    dynamic: Vec<usize>,
    ram: Vec<usize>,
    soft_vram: Vec<usize>,
    soft_ram: Vec<usize>,
}

impl MultiBucketRamCache {
    fn prewarm_plan(
        &self, catalog: &PackCatalog, vram: &SplitSlotCache,
        fill_cold: bool, keep_hot: bool,
    ) -> PrewarmPlan {
        let lru = vram.layer_lru();
        let ranked = ranked_by_class(
            catalog, vram.parts.len(), |k| vram.class_of(k), lru.is_some_and(|l| l.pin_first),
        );
        let mut pins = Vec::new();
        let mut dynamic = Vec::new();
        let mut soft_vram = Vec::new();
        let mut per_bucket = vec![Vec::new(); self.buckets.len()];
        for (side, keys) in ranked.iter().enumerate() {
            if side > 0 && !fill_cold { continue; }
            let take = keys.len().min(vram.parts[side].capacity());
            let fixed = match self.residency {
                RamResidency::Resident { pins } => pins[side],
                _ => 0,
            };
            pins.extend_from_slice(&keys[..fixed]);
            dynamic.extend_from_slice(&keys[fixed..take]);
            soft_vram.extend_from_slice(&keys[fixed..fixed + (take - fixed) / 2]);
            let start = if self.keep_all_unpinned_in_ram() || (keep_hot && side == 0) {
                fixed
            } else {
                take
            };
            for &k in &keys[start..] {
                let i = self.bucket_of[k] as usize;
                if per_bucket[i].len() < self.buckets[i].cache.capacity() {
                    per_bucket[i].push(k);
                }
            }
        }
        let mut ram = Vec::new();
        let mut soft_ram = Vec::new();
        for keys in per_bucket {
            soft_ram.extend_from_slice(&keys[..keys.len() / 2]);
            ram.extend(keys);
        }
        let offset = |&k: &usize| catalog.entries[k].components[0].offset;
        pins.sort_unstable_by_key(|&k| (offset(&k), k));
        if lru.is_some() || self.residency != RamResidency::Legacy {
            dynamic.sort_unstable_by_key(offset);
        }
        ram.sort_unstable_by_key(offset);
        PrewarmPlan { pins, dynamic, ram, soft_vram, soft_ram }
    }

    fn batch_len(&self, keys: &[usize]) -> usize {
        let mut room = self.capacities();
        keys.iter().take(PREWARM_BATCH_SLOTS).take_while(|&&key| {
            let left = &mut room[self.bucket_of[key] as usize];
            if *left == 0 { return false; }
            *left -= 1;
            true
        }).count()
    }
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

/// Shapes whose three aligned component offsets share a single device slot index.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MxVram {
    Mistral5,
    DeepseekV4,
}

impl MxVram {
    fn block_bytes(self) -> [usize; 3] {
        match self {
            Self::Mistral5 => [128, 128, 256],
            Self::DeepseekV4 => [128; 3],
        }
    }

    fn block_total(self) -> usize {
        self.block_bytes().iter().sum()
    }

    fn slot_blocks(self, sizes: [usize; 3]) -> usize {
        let bb = self.block_bytes();
        (0..3).map(|p| sizes[p].div_ceil(bb[p])).max().unwrap()
    }

    fn slot_bytes(self, sizes: [usize; 3]) -> usize {
        self.slot_blocks(sizes) * self.block_total()
    }

    fn compatible(self, catalog: &PackCatalog) -> bool {
        // One or two block widths already have zero padding in the ordinary split.
        // Independent 4 KiB sector rounding can leave Mistral-5 w2 = 2*w1 - 4096;
        // `slot_blocks` accommodates that with <= 4 KiB padding per affected expert.
        let mut widths = Vec::new();
        if !is_native_mx(catalog) { return false; }
        for entry in catalog.entries.iter().filter(|e| !e.is_pruned()) {
            let s = entry.components.map(|c| c.aligned_len);
            if s.iter().any(|&l| l == 0 || l % 128 != 0) { return false; }
            let blocks = self.slot_blocks(s);
            if widths.len() < 3 && !widths.contains(&blocks) { widths.push(blocks); }
        }
        widths.len() > 2
    }
}

// Logical slots remain hot then cold for SplitSlotCache. Physically both pinned
// prefixes precede both dynamic tails. Only the start block goes to the GPU.
struct PackedLayout {
    slots: Vec<std::ops::Range<u32>>,
    block_bytes: [usize; 3],
    pinned_blocks: u32,
    blocks: usize,
}

impl PackedLayout {
    fn plan(
        shape: MxVram, catalog: &PackCatalog, is_cold: &[bool], cold: [usize; 3],
        budget: usize, ram_budget: usize,
    ) -> Option<(Self, ExpertSlotBudget, RamLayout)> {
        let mut ranked = ranked_experts(catalog, is_cold, false);
        let live = ranked.each_ref().map(Vec::len);
        let strides = [catalog.max_strides, cold];
        let profiled = !has_default_identity_ranks(catalog);
        let mut ram = RamLayout::exact_classes(catalog, is_cold)
            .unwrap_or_else(|| classify_ram_buckets_dp(catalog, is_cold, MAX_RAM_BUCKETS / 2));
        // Unprofiled Mistral-5 packs that already fit in RAM keep all of VRAM dynamic
        // (pins=[0,0]) in strided mode; don't lock VRAM to arbitrary file order.
        if shape == MxVram::Mistral5 && !profiled && ram.slab_bytes() <= ram_budget {
            return None;
        }
        let all: usize = catalog.entries.iter().filter(|e| !e.is_pruned())
            .map(|e| shape.slot_bytes(e.components.map(|c| c.aligned_len))).sum();
        let mut reserve = if shape == MxVram::Mistral5 && all > budget {
            [32.min(live[0]), 64.min(live[1])]
        } else {
            [0, 0]
        };
        // Small pools may not fit the usual LFU window. Shrink both tails
        // together until there is room for at least one permanent expert.
        let bytes = strides.map(|s| shape.slot_bytes(s));
        let mut left = loop {
            let reserved = reserve[0] * bytes[0] + reserve[1] * bytes[1];
            if reserve == [0, 0] || (reserve != live && reserved + bytes[0] <= budget) {
                break budget - reserved;
            }
            reserve = reserve.map(|n| n / 2);
        };

        // Merge ranked prefixes by Zipf benefit per byte. With no traffic profile
        // preserve the proportional split and widest-first ordering within each side.
        let mut pins = [0usize; 2];
        let entry_bytes = |key: usize| {
            shape.slot_bytes(catalog.entries[key].components.map(|c| c.aligned_len))
        };
        while let Some(side) = (0..2).filter(|&s| {
            pins[s] + reserve[s] < live[s] && entry_bytes(ranked[s][pins[s]]) <= left
        }).min_by_key(|&s| {
            if profiled {
                catalog.entries[ranked[s][pins[s]]].zipf_rank as usize
            } else {
                pins[s] * live[1 - s]
            }
        }) {
            left -= entry_bytes(ranked[side][pins[side]]);
            pins[side] += 1;
        }
        let counts = [pins[0] + reserve[0], pins[1] + reserve[1]];
        if pins == [0, 0] || counts[0] == 0 { return None; }
        if !ram.back_unpinned(&ranked, pins, ram_budget) { return None; }

        // Slot and capacity arguments in both kernel ABIs are signed int.
        let block_bytes = shape.block_bytes();
        let blocks = (budget - left) / shape.block_total();
        if blocks > i32::MAX as usize { return None; }
        let mut slots = vec![0..0; counts.iter().sum()];
        let mut next = 0usize;
        let base = [0, counts[0]];
        for side in 0..2 {
            // Prewarm uploads pins in file order, taking consecutive free slots per side.
            let keys = &mut ranked[side][..pins[side]];
            keys.sort_unstable_by_key(|&k| (catalog.entries[k].components[0].offset, k));
            for (i, &key) in keys.iter().enumerate() {
                let end = next + shape.slot_blocks(catalog.entries[key].components.map(|c| c.aligned_len));
                slots[base[side] + i] = next as u32..end as u32;
                next = end;
            }
        }
        let pinned_blocks = next as u32;
        for side in 0..2 {
            let stride_blocks = shape.slot_blocks(strides[side]);
            for i in pins[side]..counts[side] {
                let end = next + stride_blocks;
                slots[base[side] + i] = next as u32..end as u32;
                next = end;
            }
        }
        assert_eq!(next, blocks);
        let mut host = [0; 2];
        for c in &ram.classes { host[c.is_vram_cold as usize] += c.cap; }
        let slots_budget = ExpertSlotBudget {
            vram: (counts[0], counts[1]), ram: (host[0], host[1]),
            pin_first: false, keep_hot_in_ram: false,
        };
        Some((Self { slots, block_bytes, pinned_blocks, blocks }, slots_budget, ram))
    }

    fn slab_bytes(&self, comp: usize) -> usize {
        self.blocks * self.block_bytes[comp]
    }

    fn offset(&self, comp: usize, slot: usize) -> usize {
        self.slots[slot].start as usize * self.block_bytes[comp]
    }
}

struct PoolLayout {
    packed: Option<PackedLayout>,
    is_cold: Vec<bool>,
    cold_strides: [usize; 3],
    hot_by_layer: Vec<usize>,
    cold_by_layer: Vec<usize>,
    ahead_slots: usize,
    slots: ExpertSlotBudget,
    layout: RamLayout,
    /// VRAM slots of every class of `layout`, for packs split by width instead of hot and cold.
    by_width: Option<Vec<usize>>,
}

/// RAM slots a width class keeps free beyond the experts VRAM has no room for. Every swap parks its
/// victim in one until its batch ends, and duplex swaps hold a few more.
const WIDTH_SLACK: usize = duplex::SPARES + duplex::MIN_FREE_RAM + 10;

/// Raise `slots` towards `limit` in `order` while `budget` lasts. The first `slots[c]` experts of
/// class `c` in that order are already paid for.
fn grow_slots(slots: &mut [usize], limit: &[usize], bytes: &[usize], order: &[u8], budget: &mut usize) {
    let mut seen = vec![0; slots.len()];
    for &c in order {
        let c = c as usize;
        seen[c] += 1;
        if seen[c] > slots[c] && slots[c] < limit[c] && bytes[c] <= *budget {
            slots[c] += 1;
            *budget -= bytes[c];
        }
    }
}

impl PoolLayout {
    /// One partition per expert size in VRAM, and the same one in RAM, so experts of different
    /// widths never pad each other. Experts live in either tier and swap within their own class.
    fn by_width(catalog: &PackCatalog, mut vram: usize, mut ram: usize) -> Self {
        let total = catalog.total_experts();
        let epl = catalog.experts_per_layer;
        let mut layout = classify_ram_buckets_dp(catalog, &vec![false; total], MAX_RAM_BUCKETS);
        layout.residency = RamResidency::Legacy;
        let classes = layout.classes.len();
        let live: Vec<_> = layout.classes.iter().map(|c| c.live).collect();
        let bytes: Vec<_> = layout.classes.iter().map(RamClass::bytes).collect();
        let stage_bytes = PF_STAGE_SLOTS * catalog.max_strides.iter().sum::<usize>();
        if vram > stage_bytes * 2 {
            vram -= stage_bytes;
        }
        let ahead_slots = if ram < 4 << 30 { 0 } else { layer_stream::AHEAD_RING_SLOTS };

        // A whole layer has to fit at once, whatever the budget.
        let mut widest_layer = vec![0; classes];
        let mut by_layer = [vec![0; catalog.layers], vec![0; catalog.layers]];
        for (l, layer) in catalog.entries.chunks(epl).enumerate() {
            let mut n = vec![0; classes];
            for e in layer.iter().filter(|e| !e.is_pruned()) {
                n[layout.bucket_of[e.key] as usize] += 1;
            }
            by_layer[0][l] = n[0];
            by_layer[1][l] = n[1..].iter().sum();
            for (widest, n) in widest_layer.iter_mut().zip(n) {
                *widest = n.max(*widest);
            }
        }
        // Reading an expert back costs in proportion to its size, so a byte of VRAM is worth the same
        // for every width: go by rank alone. Without ranks, give each class the same share.
        let profiled = !has_default_identity_ranks(catalog);
        let mut seen = vec![0u64; classes];
        let mut order: Vec<_> = catalog.entries.iter().filter(|e| !e.is_pruned()).map(|e| {
            let c = layout.bucket_of[e.key];
            let i = &mut seen[c as usize];
            *i += 1;
            let at = if profiled { e.zipf_rank as u64 } else { (*i << 32) / live[c as usize] as u64 };
            (at, c)
        }).collect();
        order.sort_unstable();
        let order: Vec<_> = order.into_iter().map(|(_, c)| c).collect();

        let floor = |least: usize, spare: usize| -> Vec<usize> {
            widest_layer.iter().zip(&live).map(|(&n, &live)| (n + spare).max(least).min(live)).collect()
        };
        let cost = |slots: &[usize]| slots.iter().zip(&bytes).map(|(n, b)| n * b).sum::<usize>();
        let mut in_vram = floor(16, 0);
        vram = vram.saturating_sub(cost(&in_vram));
        grow_slots(&mut in_vram, &live, &bytes, &order, &mut vram);

        let mut in_ram = floor(32, MAX_SPEC_INFLIGHT);
        ram = ram.saturating_sub(cost(&in_ram));
        for slack in [0, WIDTH_SLACK, usize::MAX] {
            let limit: Vec<_> = live.iter().zip(&in_vram)
                .map(|(&n, &v)| (n - v).saturating_add(slack).min(n)).collect();
            grow_slots(&mut in_ram, &limit, &bytes, &order, &mut ram);
        }
        for (i, (class, &cap)) in layout.classes.iter_mut().zip(&in_ram).enumerate() {
            class.is_vram_cold = i != 0;
            class.cap = cap;
        }
        let split = |slots: &[usize]| (slots[0], slots[1..].iter().sum());
        let [hot_by_layer, cold_by_layer] = by_layer;
        Self {
            packed: None,
            is_cold: layout.bucket_of.iter().map(|&c| c != 0).collect(),
            cold_strides: layout.classes.get(1).map_or([0; 3], |c| c.strides),
            hot_by_layer,
            cold_by_layer,
            ahead_slots,
            slots: ExpertSlotBudget {
                vram: split(&in_vram), ram: split(&in_ram), pin_first: false, keep_hot_in_ram: false,
            },
            layout,
            by_width: Some(in_vram),
        }
    }

    fn plan(catalog: &PackCatalog, vram: usize, ram: usize, mode: SlotMode) -> io::Result<Self> {
        let mode = match mode {
            SlotMode::Packed(shape) if !shape.compatible(catalog) => SlotMode::LayerWide,
            _ => mode,
        };
        let strides = catalog.entries.iter().map(|e| e.components.map(|c| c.aligned_len));
        let hot = catalog.max_strides;
        if is_native_mx(catalog) && !has_default_identity_ranks(catalog) {
            let hot_bytes = hot.iter().sum::<usize>();
            let mut best = None;
            for split in mx_splits(strides.clone(), hot) {
                let mask = catalog.entries.iter()
                    .map(|e| !e.is_pruned() && e.total_disk_bytes() <= split.threshold)
                    .collect();
                let Ok(plan) = Self::for_split(catalog, vram, ram, mode, mask, split.cold) else {
                    continue;
                };
                let (vh, vc) = plan.slots.vram;
                let vram_used = PF_STAGE_SLOTS * hot_bytes + plan.packed.as_ref().map_or_else(
                    || vh * hot_bytes + vc * split.cold.iter().sum::<usize>(),
                    |p| p.blocks * p.block_bytes.iter().sum::<usize>(),
                );
                let slab = plan.layout.slab_bytes();
                let ram_used = slab + (plan.ahead_slots + PF_STAGE_SLOTS) * hot_bytes;
                if vram_used > vram || ram_used > ram { continue; }
                let resident = matches!(plan.layout.residency, RamResidency::Resident { .. });
                let score = (
                    resident,
                    plan.coverage(catalog),
                    std::cmp::Reverse(slab),
                    std::cmp::Reverse(vram_used),
                );
                if best.as_ref().is_none_or(|(old, _)| score > *old) {
                    best = Some((score, plan));
                }
            }
            if let Some((_, plan)) = best {
                return Ok(plan);
            }
        }
        // Preserve uniform layouts, default ranks and legacy minimum staging budgets.
        let (is_cold, cold_strides) = if is_native_mx(catalog) {
            classify_cold_experts_mxfp4(strides, hot)
        } else {
            classify_cold_experts(strides, hot)
        };
        Self::for_split(catalog, vram, ram, mode, is_cold, cold_strides)
    }

    fn coverage(&self, catalog: &PackCatalog) -> u128 {
        // Score the actual permanent prefixes. Without permanent pins, use the
        // prewarm prefixes (full host backing or a partial cache).
        let counts = match self.layout.residency {
            RamResidency::Resident { pins } if pins != [0, 0] => pins,
            _ => [self.slots.vram.0, self.slots.vram.1],
        };
        let groups = ranked_experts(catalog, &self.is_cold, self.slots.pin_first);
        groups.iter().zip(counts).flat_map(|(keys, n)| &keys[..n]).map(|&k| {
            let e = &catalog.entries[k];
            // Zipf alpha = 1, fixed point so identical sets always tie.
            ((e.total_disk_bytes() as u128) << 64) / (u128::from(e.zipf_rank) + 1)
        }).sum()
    }

    fn for_split(
        catalog: &PackCatalog,
        raw_vram_budget: usize,
        raw_ram_budget: usize,
        slot_mode: SlotMode,
        is_cold: Vec<bool>,
        cold_strides: [usize; 3],
    ) -> io::Result<Self> {
        let hot_strides = catalog.max_strides;
        let hot_per_exp: usize = hot_strides.iter().sum();

        let is_native_mx = is_native_mx(catalog);
        let cold_per_exp = cold_strides.iter().sum();

        let pf_stage_bytes = PF_STAGE_SLOTS * hot_per_exp;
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
        let layer_lru = matches!(slot_mode, SlotMode::LayerLru(_));
        let default_ahead_slots = if bounded || ram_bytes_budget < (4usize << 30) {
            0
        } else if layer_lru {
            catalog.experts_per_layer
        } else {
            layer_stream::AHEAD_RING_SLOTS
        };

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
        if let SlotMode::Packed(shape) = slot_mode
            && let Some(vram) = raw_vram_budget.checked_sub(pf_stage_bytes)
            && let Some(ram) = raw_ram_budget.checked_sub(pf_stage_bytes)
            && let Some((packed, slots, layout)) = PackedLayout::plan(
                shape, catalog, &is_cold, cold_strides, vram, ram,
            )
        {
            return Ok(Self {
                packed: Some(packed), is_cold, cold_strides, hot_by_layer, cold_by_layer,
                ahead_slots: 0, slots, layout, by_width: None,
            });
        }
        let budget_mode = if is_native_mx && matches!(slot_mode, SlotMode::LayerWide | SlotMode::Packed(_)) {
            SlotMode::ProportionalMxfp4
        } else {
            slot_mode
        };
        let plan_with = |ahead_slots: usize| -> io::Result<(ExpertSlotBudget, RamLayout)> {
            // Layer LRU reserves one whole layer. Native MXFP4 also keeps its
            // streaming buffers within the requested pinned host budget.
            let staging_bytes = if is_native_mx {
                ahead_slots * hot_per_exp + pf_stage_bytes
            } else if layer_lru {
                ahead_slots * hot_per_exp
            } else {
                0
            };
            let usable = ram_bytes_budget.saturating_sub(staging_bytes);
            let slots = budget_expert_slots(
                &hot_by_layer, &cold_by_layer, hot_per_exp, cold_per_exp,
                vram_bytes_budget, usable, budget_mode,
            );
            let layout = RamLayout::plan(catalog, &is_cold, cold_strides, &slots, usable, budget_mode)?;
            Ok((slots, layout))
        };
        // Skip allocating the 240-slot NVMe read-ahead ring when all native MX experts
        // achieve persistent Resident VRAM+RAM coverage without it, reclaiming multi-GiB
        // of pinned host RAM. Legacy layouts keep the streamer because ordinary demand
        // can discard VRAM victims without writeback.
        let (ahead_slots, slots, layout) = if is_native_mx && !bounded && !layer_lru && default_ahead_slots > 0 {
            let (no_ahead_slots, no_ahead_layout) = plan_with(0)?;
            if matches!(no_ahead_layout.residency, RamResidency::Resident { .. }) {
                (0, no_ahead_slots, no_ahead_layout)
            } else {
                let (s, l) = plan_with(default_ahead_slots)?;
                (default_ahead_slots, s, l)
            }
        } else {
            let (s, l) = plan_with(default_ahead_slots)?;
            (default_ahead_slots, s, l)
        };
        Ok(Self {
            packed: None, is_cold, cold_strides, hot_by_layer, cold_by_layer, ahead_slots, slots, layout,
            by_width: None,
        })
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

/// The half-bits of gate, up and down, then the EXL3 width where it is known.
fn slot_meta(catalog: &PackCatalog, inters: Option<&[u32]>, key: usize) -> [i32; 4] {
    let [g, u, d] = catalog.entries[key].components.map(|c| c.k2 as i32);
    [g, u, d, inters.map_or(0, |all| all[key] as i32)]
}

/// The slots of one [`SplitSlotCache`] partition inside the VRAM slabs.
struct VramPart {
    slot_base: usize,
    byte_base: [usize; 3],
    strides: [usize; 3],
}

impl VramPart {
    /// One partition of `caps[i]` slots of `strides[i]` bytes after another, and the slab sizes.
    fn lay_out(caps: impl Iterator<Item = usize>, strides: &[[usize; 3]]) -> (Vec<Self>, [usize; 3]) {
        let mut slot_base = 0;
        let mut byte_base = [0; 3];
        let parts = caps.zip(strides).map(|(cap, &strides)| {
            let part = Self { slot_base, byte_base, strides };
            slot_base += cap;
            byte_base = std::array::from_fn(|p| byte_base[p] + cap * strides[p]);
            part
        }).collect();
        (parts, byte_base)
    }

    fn offset(parts: &[Self], comp: usize, slot: usize) -> usize {
        let part = parts.iter().rev().find(|p| p.slot_base <= slot).unwrap();
        part.byte_base[comp] + (slot - part.slot_base) * part.strides[comp]
    }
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
    /// Dropped first, so its write-backs land before the slabs go.
    duplex: Option<DuplexSwap>,
    pub catalog: PackCatalog,
    file: DirectFile,
    pub io: DualRingIo,
    pub vram_cache: SplitSlotCache,
    packed: Option<PackedLayout>,
    pub ram_cache: MultiBucketRamCache,
    hot_strides: [usize; 3],
    vram_parts: Vec<VramPart>,
    ram_hot_slots: usize,
    ram_cold_slots: usize,
    keep_hot_in_ram: bool,
    /// EXL3 width of every expert, 0 if pruned. Known to pools opened with [`Self::open_exl3`].
    inters: Option<Vec<u32>>,
    vram_slabs: [DeviceBuf; 3],
    ram_slabs: [PinnedHostBuf; 3],
    host_map: PinnedHostBuf,
    dev_map: DeviceBuf,
    /// What kernels look up by slot: the half-bits of gate, up and down, then on ragged packs the
    /// width. `i32` each.
    h_slot_meta: Vec<PinnedHostBuf>,
    d_slot_meta: Vec<DeviceBuf>,
    /// Slots whose device entries are out of date.
    stale_meta: Vec<usize>,
    is_mixed: bool,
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
    // Same tables as `h_slot_meta`, for the stage slots.
    pf_h_meta: [Vec<PinnedHostBuf>; PF_RING_BUFS], // [PF_META_ROWS, PF_WAVE_SLOTS] i32 each
    pf_meta_next: [usize; PF_RING_BUFS],           // first row no queued copy reads
    pf_d_meta: Vec<DeviceBuf>,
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
    /// Swap steps left until one fails.
    #[cfg(test)]
    fault_in: std::cell::Cell<Option<usize>>,
}

impl TieredExpertPool {
    #[cfg(not(test))]
    #[inline(always)]
    fn fault(&self) -> Result<(), m3tis_cuda::CudaError> {
        Ok(())
    }

    /// Fail the swap step a test picked.
    #[cfg(test)]
    fn fault(&self) -> Result<(), m3tis_cuda::CudaError> {
        let left = self.fault_in.get();
        self.fault_in.set(left.and_then(|n| n.checked_sub(1)));
        if left == Some(0) {
            return Err(m3tis_cuda::CudaError { op: "injected", code: 1, msg: "test fault".into() });
        }
        Ok(())
    }

    pub fn open(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::LayerWide, false, None)
    }

    /// [`Self::open`] for EXL3 experts of `dims` x at most `max_inter`. A ragged pack, whose experts
    /// keep different numbers of intermediate channels, gets one slot size per width in both tiers.
    /// Its engine must pass [`Self::vram_inter_ptr`] and [`Self::pf_stage_inter_ptr`] to the kernels.
    #[allow(clippy::too_many_arguments)]
    pub fn open_exl3(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        dims: usize,
        max_inter: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_inner(
            ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::LayerWide, false,
            Some((dims, max_inter)),
        )
    }

    /// Opt in only for engines that translate logical VRAM slots to block indices
    /// and prewarm both permanent prefixes before issuing demands.
    pub fn open_mx(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        packing: Option<MxVram>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mode = packing.map_or(SlotMode::LayerWide, SlotMode::Packed);
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, mode, false, None)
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
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::Bounded(max_demand_keys), false, None)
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
        Self::open_inner(ctx, pack_path, vram_gib, ram_gib, policy, want_sqpoll, SlotMode::LayerLru(decode_width), prioritized_io, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_inner(
        ctx: &Arc<CudaContext>,
        pack_path: &Path,
        vram_gib: f64,
        ram_gib: f64,
        policy: EvictionPolicy,
        want_sqpoll: bool,
        slot_mode: SlotMode,
        prioritized_io: bool,
        exl3: Option<(usize, usize)>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let catalog = PackCatalog::open(pack_path)?;
        let inters = exl3.map(|(dims, inter)| catalog.exl3_inters(dims, inter)).transpose()?;
        let ragged = inters.as_ref().zip(exl3)
            .is_some_and(|(all, (_, inter))| all.iter().any(|&n| n != 0 && n as usize != inter));
        let layer_decode_width = match slot_mode {
            SlotMode::LayerLru(width) => Some(width),
            _ => None,
        };

        let total = catalog.total_experts();
        let hot_strides = catalog.max_strides;
        let epl = catalog.experts_per_layer;
        let layer_lru = layer_decode_width.is_some();
        let vram_bytes = (vram_gib * (1u64 << 30) as f64) as usize;
        let ram_bytes = (ram_gib * (1u64 << 30) as f64) as usize;
        let PoolLayout {
            packed, is_cold, cold_strides, hot_by_layer, cold_by_layer, ahead_slots, slots, layout, by_width,
        } = if ragged {
            PoolLayout::by_width(&catalog, vram_bytes, ram_bytes)
        } else {
            PoolLayout::plan(&catalog, vram_bytes, ram_bytes, slot_mode)?
        };
        let (vram_hot_slots, vram_cold_slots) = slots.vram;
        let vram_policy = if layer_lru { EvictionPolicy::PlainClock } else { policy };
        let (mut vram_cache, class_strides): (_, Vec<_>) = match by_width {
            Some(caps) => (
                SplitSlotCache::by_class(&caps, layout.bucket_of.clone(), vram_policy),
                layout.classes.iter().map(|c| c.strides).collect(),
            ),
            None => (
                SplitSlotCache::new(total, vram_hot_slots, vram_cold_slots, is_cold, vram_policy),
                vec![hot_strides, cold_strides],
            ),
        };
        let (vram_parts, vram_slab_bytes) =
            VramPart::lay_out(vram_cache.parts.iter().map(SlotCache::capacity), &class_strides);
        let pin_first = slots.pin_first;
        let keep_hot_in_ram = slots.keep_hot_in_ram && layout.residency == RamResidency::Legacy;
        let mut ram_cache = MultiBucketRamCache::new(layout, policy);
        let mut ram_hot_slots = 0;
        let mut ram_cold_slots = 0;
        for b in &ram_cache.buckets {
            if b.is_vram_cold {
                ram_cold_slots += b.cache.capacity();
            } else {
                ram_hot_slots += b.cache.capacity();
            }
        }
        let vram_slots = vram_cache.capacity();

        let file = DirectFile::open(pack_path)?;
        let mut io = if prioritized_io {
            DualRingIo::new_prioritized(64, want_sqpoll)?
        } else {
            DualRingIo::new(64, want_sqpoll)?
        };
        let mut vram_slabs_v = Vec::with_capacity(3);
        let mut ram_slabs_v = Vec::with_capacity(3);
        for p in 0..3 {
            let vb = packed.as_ref().map_or(vram_slab_bytes[p], |layout| layout.slab_bytes(p));
            let rb = ram_cache.slab_bytes[p];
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
        let mut pf_stage_ram_buf_idx = [-1i32; 3];
        for p in 0..3 {
            ram_cache.append_fixed_buffers(p, ram_slabs[p].as_mut_ptr(), MAX_IOVEC_BYTES, &mut reg_slices);
            pf_stage_ram_buf_idx[p] = reg_slices.len() as i32;
            reg_slices.push((pf_stage_ram[p].as_mut_ptr(), pf_stage_ram[p].len()));
        }
        let reg_ok = io.demand.register_buffers(&reg_slices).is_ok()
            && io.prefetch.register_buffers(&reg_slices).is_ok();
        if !reg_ok {
            for b in &mut ram_cache.buckets {
                b.buf_base = [-1; 3];
            }
            pf_stage_ram_buf_idx = [-1; 3];
        }

        let map_bytes = total * std::mem::size_of::<i32>();
        let mut host_map = ctx.alloc_pinned(map_bytes)?;
        host_map.as_i32_mut().fill(ABSENT);
        let dev_map = ctx.alloc_device(map_bytes)?;

        // Every slot starts with the half-bits (and width) of the first expert of its class.
        let slot_meta = |key: usize| slot_meta(&catalog, inters.as_deref(), key);
        let first_live = catalog.entries.iter().position(|e| !e.is_pruned())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "pack has zero live experts"))?;
        let first_of: Vec<_> = (0..vram_cache.parts.len()).map(|c| {
            let first = (0..total).find(|&k| !catalog.entries[k].is_pruned() && vram_cache.class_of(k) == c);
            slot_meta(first.unwrap_or(first_live))
        }).collect();
        let is_mixed = (0..total)
            .any(|k| !catalog.entries[k].is_pruned() && slot_meta(k)[..3] != first_of[0][..3]);
        let tables = if ragged { 4 } else { 3 };
        let table_bytes = vram_slots * std::mem::size_of::<i32>();
        let mut h_slot_meta = Vec::with_capacity(tables);
        let mut d_slot_meta = Vec::with_capacity(tables);
        let copy_stream = ctx.stream()?;
        for t in 0..tables {
            let mut host = ctx.alloc_pinned(table_bytes)?;
            for ((part, &base), first) in vram_cache.parts.iter().zip(&vram_cache.bases).zip(&first_of) {
                host.as_i32_mut()[base..base + part.capacity()].fill(first[t]);
            }
            let dev = ctx.alloc_device(table_bytes)?;
            unsafe {
                copy_stream.htod_async(dev.ptr(), host.as_ptr(), table_bytes)?;
            }
            h_slot_meta.push(host);
            d_slot_meta.push(dev);
        }

        copy_stream.memset_d32_async(dev_map.ptr(), ABSENT as u32, total)?;
        copy_stream.synchronize()?;

        let copy_done = ctx.event()?;
        let prev_compute_done = ctx.event()?;

        // Pre-populate streaming prefill VRAM pointer tables & per-buffer slot metadata
        let mut pf_stage_ptrs_v = Vec::with_capacity(3);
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
        }
        let mut pf_d_meta = Vec::with_capacity(tables);
        let mut pf_h_meta: [Vec<PinnedHostBuf>; PF_RING_BUFS] = Default::default();
        for t in 0..tables {
            let table = ctx.alloc_device(PF_STAGE_SLOTS * 4)?;
            // Waves of mixed or ragged packs bring their own values.
            copy_stream.memset_d32_async(table.ptr(), first_of[0][t] as u32, PF_STAGE_SLOTS)?;
            pf_d_meta.push(table);
            for rows in &mut pf_h_meta {
                rows.push(ctx.alloc_pinned(PF_META_ROWS * PF_WAVE_SLOTS * 4)?);
            }
        }
        copy_stream.synchronize()?;
        let pf_stage_ptrs: [DeviceBuf; 3] = pf_stage_ptrs_v.try_into().ok().unwrap();
        let pf_copy_done = [ctx.event()?, ctx.event()?];
        let pf_compute_done = [ctx.event()?, ctx.event()?];
        let ahead = if ahead_slots > 0 {
            Some(layer_stream::LayerAheadStreamer::open_with_file(ctx, file.try_clone()?, hot_strides, ahead_slots)?)
        } else {
            None
        };

        if let Some(decode_width) = layer_decode_width {
            for (part, by_layer) in vram_cache.parts.iter_mut().zip([&hot_by_layer, &cold_by_layer]) {
                let slots = part.capacity();
                part.layer_lru = Some(layer_lru::LayerLru::new(by_layer, epl, slots, pin_first, decode_width));
            }
        }
        if catalog.version != m3tis_format::PackVersion::V1Uniform {
            let ranks: Vec<u32> = catalog.entries.iter().map(|e| e.zipf_rank).collect();
            vram_cache.seed_zipf_prior(&ranks);
            ram_cache.seed_zipf_prior(&ranks);
        }

        // Only an exclusive pool writes victims back.
        let duplex = if ram_cache.residency == RamResidency::Legacy && layer_decode_width.is_none() {
            let on = std::env::var("M3TIS_DUPLEX_SWAP").map_or(true, |v| v != "0");
            Some(DuplexSwap::new(ctx, ram_cache.capacity(), vram_cache.parts.len(), packed.is_none(), on)?)
        } else {
            None
        };

        Ok(Self {
            duplex,
            packed,
            vram_cache,
            ram_cache,
            catalog,
            file,
            io,
            hot_strides,
            vram_parts,
            ram_hot_slots,
            ram_cold_slots,
            keep_hot_in_ram,
            inters,
            vram_slabs,
            ram_slabs,
            host_map,
            dev_map,
            h_slot_meta,
            d_slot_meta,
            stale_meta: Vec::new(),
            is_mixed,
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
            pf_h_meta,
            pf_meta_next: [0; PF_RING_BUFS],
            pf_d_meta,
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
            #[cfg(test)]
            fault_in: Default::default(),
        })
    }

    #[inline]
    pub fn vram_is_packed(&self) -> bool {
        self.packed.is_some()
    }

    /// Device index for a logical VRAM slot. Staging buffers always use ordinary slots.
    #[inline]
    pub fn vram_block(&self, slot: usize) -> u32 {
        self.packed.as_ref().map_or(slot as u32, |p| p.slots[slot].start)
    }

    #[inline]
    pub fn vram_blocks(&self) -> usize {
        self.vram_slabs[0].len() / 128
    }

    #[inline]
    pub fn vram_slot_byte_offset(&self, comp: usize, vslot: usize) -> usize {
        if let Some(packed) = &self.packed {
            packed.offset(comp, vslot)
        } else {
            VramPart::offset(&self.vram_parts, comp, vslot)
        }
    }

    #[inline]
    fn ram_slot_byte_offset(&self, comp: usize, rslot: usize) -> usize {
        self.ram_cache.slot_byte_offset(comp, rslot)
    }

    #[inline]
    fn ram_slot_fixed_buf_idx(&self, comp: usize, rslot: usize) -> i32 {
        self.ram_cache.slot_fixed_buf_idx(comp, rslot)
    }

    /// Verify actual coverage after prewarm. Dynamic VRAM copies may overlap RAM.
    pub fn all_experts_resident(&self) -> bool {
        self.ram_cache.covers_all(&self.vram_cache)
    }

    pub fn ram_bucket_count(&self) -> usize {
        self.ram_cache.buckets.len()
    }

    pub fn ram_slab_bytes(&self) -> usize {
        self.ram_cache.slab_bytes.iter().sum()
    }

    pub fn fits_exclusive_vram_plus_ram(&self) -> bool {
        match self.ram_cache.residency {
            // Both tiers split the experts into the same classes.
            RamResidency::Legacy => {
                let mut live = [0; MAX_RAM_BUCKETS];
                for (k, _) in self.catalog.entries.iter().enumerate().filter(|(_, e)| !e.is_pruned()) {
                    live[self.vram_cache.class_of(k)] += 1;
                }
                let ram = self.ram_cache.capacities();
                self.vram_cache.parts.iter().zip(ram).zip(live).all(|((vram, ram), n)| vram.capacity() + ram >= n)
            }
            RamResidency::Partial => false,
            RamResidency::Resident { .. } => true,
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
        let first_pinned = self.vram_cache.layer_lru().is_some_and(|lru| lru.pin_first);
        let mut used = [0; MAX_RAM_BUCKETS];
        for l in [Some(current), Some(next), (first_pinned && current != 0 && next != 0).then_some(0)].into_iter().flatten() {
            for k in l * n..(l + 1) * n {
                if self.catalog.entries[k].is_pruned() || self.vram_cache.is_pinned(k) {
                    continue;
                }
                used[self.vram_cache.class_of(k)] += 1;
            }
        }
        if !self.vram_cache.fits_dynamic(used) { return Ok(0); }
        let next_live_keys: Vec<usize> = (next * n..(next + 1) * n)
            .filter(|&k| !self.catalog.entries[k].is_pruned())
            .collect();
        let candidates: Vec<_> = next_live_keys
            .iter()
            .copied()
            .filter(|&key| self.vram_cache.peek(key).is_none() && self.ram_cache.peek(key).is_some())
            .collect();
        if candidates.is_empty() { return Ok(0); }
        self.settle_swaps()?;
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
                self.record_batch_htod(key, target.slot, UploadSource::RamHit);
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
        let first_pinned = layer > 0 && self.vram_cache.layer_lru().is_some_and(|lru| lru.pin_first);
        let mut vram = [0; MAX_RAM_BUCKETS];
        let mut ram = [0; MAX_RAM_BUCKETS];
        for l in [Some(layer), first_pinned.then_some(0)].into_iter().flatten() {
            for k in l * n..(l + 1) * n {
                if self.catalog.entries[k].is_pruned() || self.vram_cache.is_pinned(k) {
                    continue;
                }
                vram[self.vram_cache.class_of(k)] += 1;
                if l == layer {
                    ram[self.ram_cache.bucket_of[k] as usize] += 1;
                }
            }
        }
        self.vram_cache.fits_dynamic(vram) && self.ram_cache.fits(ram)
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
        self.settle_swaps()?;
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
        if !self.vram_cache.layer_lru().is_some_and(|lru| lru.pin_first) {
            return Ok(0);
        }
        let n = self.catalog.experts_per_layer;
        let keys: Vec<_> = (0..n)
            .filter(|&k| !self.catalog.entries[k].is_pruned())
            .collect();
        let loaded = keys.len();
        let before = self.stats.ram_to_vram_bytes;
        let upload = self.demand_with_scales(stream, 0, n, &keys, scales);
        self.stats.ram_to_vram_bytes = before;
        upload?;
        stream.synchronize()?;
        Ok(loaded)
    }

    /// Fails once a copy stream could not be drained: some slot may still be written to.
    fn check_streams(&self) -> io::Result<()> {
        if self.copy_stream_poisoned {
            return Err(io::Error::other(
                "expert cache copy_stream poisoned after unrecoverable DMA drain failure",
            ));
        }
        Ok(())
    }

    fn ensure_live_keys(&self, keys: &[usize]) -> io::Result<()> {
        self.check_streams()?;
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
        (self.vram_cache.hot_capacity(), self.vram_cache.cold_capacity())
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
            if self.vram_cache.is_cold(k) {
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
        self.d_slot_meta[comp].ptr()
    }

    /// EXL3 width (intermediate channels) of `key`, for pools opened with [`Self::open_exl3`].
    #[inline]
    pub fn inter(&self, key: usize) -> Option<usize> {
        self.inters.as_ref().map(|all| all[key] as usize)
    }

    /// Width per VRAM slot, `i32` each. `None` unless the pack is ragged.
    #[inline]
    pub fn vram_inter_ptr(&self) -> Option<CuDevicePtr> {
        self.d_slot_meta.get(3).map(DeviceBuf::ptr)
    }

    /// Width per stage slot, `i32` each. `None` unless the pack is ragged.
    #[inline]
    pub fn pf_stage_inter_ptr(&self) -> Option<CuDevicePtr> {
        self.pf_d_meta.get(3).map(DeviceBuf::ptr)
    }

    /// Whether slots hold experts of different widths, so the kernels need the width tables.
    #[inline]
    pub fn is_ragged(&self) -> bool {
        self.d_slot_meta.len() > 3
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
        self.vram_parts.get(1).map_or(0, |p| p.strides[comp])
    }

    #[inline]
    pub fn vram_hot_slots(&self) -> usize {
        self.vram_cache.hot_capacity()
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

    /// Bytes in the three sector-aligned components staged for one expert.
    pub fn expert_aligned_bytes(&self, key: usize) -> usize {
        self.catalog.entries[key].total_disk_bytes()
    }

    /// Return zero-copy pinned-RAM pointers `([gate, up, down], [k2_g, k2_u, k2_d])` if `key` is
    /// currently ready in Tier-2 Pinned RAM (used by Hybrid CPU-GPU EXL3 execution!).
    /// Blocks while the expert is still on its way back from VRAM.
    #[inline]
    pub fn ram_expert_ptrs(&self, key: usize) -> Option<([*const u32; 3], [i32; 3])> {
        let rslot = self.ram_cache.peek(key)?;
        if let Some(dx) = &self.duplex {
            dx.host_wait(dx.last_into(rslot)).ok()?;
        }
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
            if self.settle_swaps().is_err() {
                break;
            }
            let ticket = match self.ram_cache.reserve(key, true) {
                Ok(Some(t)) => t,
                Ok(None) => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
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
        self.settle_swaps()?;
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
        // Wave 1 reads the slot tables even when misses put off the new `dev_map`.
        if (miss_len == 0 && self.dev_map_dirty) || !self.stale_meta.is_empty() {
            if self.has_prev_compute {
                self.copy_stream.wait(&self.prev_compute_done)?;
            }
            if miss_len == 0 && self.dev_map_dirty {
                self.fill_host_map_tiered();
                let total_bytes = self.vram_cache.map_slice().len() * std::mem::size_of::<i32>();
                unsafe {
                    self.copy_stream.htod_async(self.dev_map.ptr(), self.host_map.as_ptr(), total_bytes)?;
                }
                self.dev_map_dirty = false;
            }
            self.flush_slot_meta(false)?;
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
        if !self.stale_meta.is_empty() {
            wait_prev(&self.copy_stream, self.has_prev_compute, &self.prev_compute_done)?;
            self.flush_slot_meta(false)?;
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
                    self.enqueue_htod(key, ram_slot, vticket.slot, UploadSource::RamHit)?;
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
                self.enqueue_htod(key, ram_slot, vticket.slot, UploadSource::ColdRead)?;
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
        self.flush_slot_meta(true)?;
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
        keys.iter().all(|&k| self.catalog.entries.get(k).is_some_and(|e| !e.is_pruned()))
            && self.ram_cache.can_demand(&self.vram_cache, keys, &self.spec.tickets)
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

    fn promote_demand(
        &mut self, source: usize, target: Ticket, scales: Option<&mut scales::Exl3ScaleBank>,
        origin: UploadSource,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let key = target.key;
        let upload = if let Some(bank) = scales.filter(|_| self.vram_cache.layer_lru().is_some()) {
            let copies = std::array::from_fn(|p| self.trellis_copy(key, source, target.slot, p));
            bank.stage_expert(&self.copy_stream, key, target.slot, copies)
                .map(|()| self.record_batch_htod(key, target.slot, origin))
        } else {
            self.enqueue_htod(key, source, target.slot, origin)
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
        self.settle_swaps()?;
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
                    if let Some((vticket, _)) = self.ram_cache.reserve_upload(&mut self.vram_cache, key, false)? {
                        self.promote_demand(ram_slot, vticket, scales.as_deref_mut(), UploadSource::RamHit)?;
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
                if let Some((vticket, _)) = self.ram_cache.reserve_upload(&mut self.vram_cache, key, false)? {
                    let ram_slot = self.ram_cache.peek(key).ok_or("expert not ready in RAM")?;
                    self.promote_demand(ram_slot, vticket, scales.as_deref_mut(), UploadSource::ColdRead)?;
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
            self.flush_slot_meta(false)?;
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
            if self.dev_map_dirty || !self.stale_meta.is_empty() {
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
                self.flush_slot_meta(false)?;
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
        self.settle_swaps()?;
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
                if let Some((vticket, _)) = self.ram_cache.reserve_upload(&mut self.vram_cache, key, true)? {
                    self.enqueue_htod(key, rslot, vticket.slot, UploadSource::RamHit)?;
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
        self.settle_swaps()?;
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
            self.promote_demand(ram_slot, ticket, Some(&mut *scales), UploadSource::RamHit)?;
            staged.push(key);
        }
        Ok(staged.len())
    }

    /// Flush any deferred `dev_map` / `d_k2` updates before a zero-demand GPU pass (`DraftResident`/`WarpZeroSync`).
    pub fn flush_dev_map_if_dirty(&mut self, compute_stream: &Stream) -> Result<(), m3tis_cuda::CudaError> {
        if !self.dev_map_dirty && self.stale_meta.is_empty() && !self.bg_copy_pending {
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
        self.flush_slot_meta(false)?;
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
        self.pf_d_meta[comp].ptr()
    }

    #[inline]
    pub fn record_pf_vram_hits(&mut self, n: usize) {
        self.stats.vram_hits += n as u64;
    }

    /// Ensure any in-flight decode speculative prefetch or background promotion finishes before streaming prefill.
    pub fn pf_begin(&mut self, compute_stream: &Stream) -> Result<(), Box<dyn std::error::Error>> {
        self.check_streams()?;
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
        self.pf_copy_wave(buf, keys, from_tier2_ram, scales)?;
        if !keys.is_empty() {
            self.pf_wait_wave_copy(compute_stream, buf)?;
        }
        Ok(())
    }

    /// Copy half of [`Self::pf_stage_htod_wave`], see [`Self::pf_copy_wave_raw`].
    pub fn pf_copy_wave(
        &mut self,
        buf: usize,
        keys: &[usize],
        from_tier2_ram: bool,
        scales: &scales::Exl3ScaleBank,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pf_stage_htod_wave_inner(buf, keys, from_tier2_ram, Some(scales))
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
        self.pf_copy_wave_raw(buf, keys, from_tier2_ram)?;
        if !keys.is_empty() {
            self.pf_wait_wave_copy(compute_stream, buf)?;
        }
        Ok(())
    }

    /// Copy half of [`Self::pf_stage_htod_wave_raw`], so a copy can start while the compute stream
    /// still has unrelated work to enqueue. Call [`Self::pf_wait_wave_copy`] before reading `buf`.
    pub fn pf_copy_wave_raw(
        &mut self,
        buf: usize,
        keys: &[usize],
        from_tier2_ram: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.pf_stage_htod_wave_inner(buf, keys, from_tier2_ram, None)
    }

    /// Make later work on `compute_stream` wait for the last copy into `pf_stage_vram[buf]`.
    pub fn pf_wait_wave_copy(
        &self,
        compute_stream: &Stream,
        buf: usize,
    ) -> Result<(), m3tis_cuda::CudaError> {
        compute_stream.wait(&self.pf_copy_done[buf])
    }

    fn pf_stage_htod_wave_inner(
        &mut self,
        buf: usize,
        keys: &[usize],
        from_tier2_ram: bool,
        scales: Option<&scales::Exl3ScaleBank>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        debug_assert!(buf < PF_RING_BUFS);
        debug_assert!(keys.len() <= PF_WAVE_SLOTS);
        self.check_streams()?;
        if keys.is_empty() {
            return Ok(());
        }
        self.ensure_live_keys(keys)?;
        if self.pf_compute_armed[buf] {
            self.copy_stream.wait(&self.pf_compute_done[buf])?;
        }
        // Only sync previous `pf_copy_done[buf]` on host if we must overwrite `pf_stage_ram[buf]` (NVMe
        // prefill) or a mixed-width pack ran out of `pf_h_meta[buf]` rows. Other Tier-2 RAM streaming is
        // 100% async with ZERO host sync!
        let upload_meta = self.slot_meta_varies() || !from_tier2_ram;
        let origin = if from_tier2_ram { UploadSource::RamHit } else { UploadSource::ColdRead };
        let rows_full = self.slot_meta_varies() && self.pf_meta_next[buf] == PF_META_ROWS;
        if self.pf_copy_armed[buf] && (!from_tier2_ram || rows_full) {
            self.pf_copy_done[buf].synchronize()?;
            self.pf_copy_armed[buf] = false;
        }
        if !self.pf_copy_armed[buf] {
            self.pf_meta_next[buf] = 0;
        }
        let row = self.pf_meta_next[buf] * PF_WAVE_SLOTS;
        if upload_meta {
            self.pf_meta_next[buf] += 1;
        }
        let slot_base = buf * PF_WAVE_SLOTS;
        for (i, &key) in keys.iter().enumerate() {
            let stage_slot = slot_base + i;
            let rslot = if from_tier2_ram {
                let slot = self.ram_cache.peek(key).ok_or("pf_stage_htod_wave: key missing from Tier-2 RAM")?;
                self.order_ram_read(slot)?;
                Some(slot)
            } else {
                None
            };
            let entry = &self.catalog.entries[key];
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
                self.stats.record_upload(origin, len);
            }
            if upload_meta {
                self.write_stage_meta(buf, row + i, key);
            }
            if let Some(sb) = scales {
                sb.pf_copy_slot_async(&self.copy_stream, key, stage_slot)?;
            }
        }
        if upload_meta {
            self.copy_stage_meta(buf, row, keys.len())?;
        }
        if from_tier2_ram {
            self.stats.ram_hits += keys.len() as u64;
            self.stats.vram_misses += keys.len() as u64;
        }
        self.pf_copy_done[buf].record(&self.copy_stream)?;
        self.pf_copy_armed[buf] = true;
        Ok(())
    }

    fn write_stage_meta(&mut self, buf: usize, at: usize, key: usize) {
        let values = slot_meta(&self.catalog, self.inters.as_deref(), key);
        for (table, value) in self.pf_h_meta[buf].iter_mut().zip(values) {
            table.as_i32_mut()[at] = value;
        }
    }

    /// Queue `n` table entries from host row offset `row` for the first slots of stage buffer `buf`.
    fn copy_stage_meta(&self, buf: usize, row: usize, n: usize) -> Result<(), m3tis_cuda::CudaError> {
        for (host, dev) in self.pf_h_meta[buf].iter().zip(&self.pf_d_meta) {
            unsafe {
                self.copy_stream.htod_async(dev.at(buf * PF_WAVE_SLOTS * 4), host.as_ptr().add(row * 4), n * 4)?;
            }
        }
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

    /// Synchronize any in-flight `pf_copy_done` events, which also frees their `pf_h_meta` rows. Costs
    /// next to nothing once the compute stream has drained, because every wave waits for its copy.
    pub fn pf_sync_copies(&mut self) -> Result<(), m3tis_cuda::CudaError> {
        for b in 0..PF_RING_BUFS {
            if self.pf_copy_armed[b] {
                self.pf_copy_done[b].synchronize()?;
                self.pf_copy_armed[b] = false;
            }
        }
        Ok(())
    }

    /// Wait out every copy a failed layer left in flight, in both directions, so no later call can
    /// meet half-written slots or reuse a host buffer that is still being read. Poisons the pool if
    /// that fails.
    pub fn drain_copies(&mut self) -> Result<(), m3tis_cuda::CudaError> {
        let uploads = self.copy_stream.synchronize();
        let write_backs = self.duplex.as_ref().map_or(Ok(()), DuplexSwap::drain);
        if let Err(e) = uploads.and(write_backs) {
            self.copy_stream_poisoned = true;
            return Err(e);
        }
        self.bg_copy_pending = false;
        self.pf_copy_armed = [false; PF_RING_BUFS];
        Ok(())
    }

    /// Synchronize any in-flight `pf_copy_done` events and release all Layer-Ahead ring slots `< layer_end`.
    pub fn pf_sync_copies_and_release_ahead(&mut self, layer_end: usize) -> Result<(), m3tis_cuda::CudaError> {
        self.pf_sync_copies()?;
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
        self.pf_meta_next[buf] = 1; // This wave fills row 0.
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
                self.stats.record_upload(UploadSource::ColdRead, len);
            }
            if let Some(sb) = scales {
                sb.pf_copy_slot_async(&self.copy_stream, key, stage_slot)?;
            }
        }
        for (i, &(key, _)) in items.iter().enumerate() {
            self.write_stage_meta(buf, i, key);
        }
        self.copy_stage_meta(buf, 0, items.len())?;
        self.pf_copy_done[buf].record(&self.copy_stream)?;
        self.pf_copy_armed[buf] = true;
        compute_stream.wait(&self.pf_copy_done[buf])?;
        Ok(())
    }

    /// Warm VRAM by Zipf rank, then fill RAM in physical read order. Fully
    /// resident packed layouts retain the RAM copies of dynamic VRAM keys.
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

    fn prewarm_read(&mut self, keys: &[usize], prefetch: bool) -> io::Result<()> {
        self.demand_jobs.clear();
        self.demand_ops.clear();
        for &key in keys {
            if !prefetch && self.vram_cache.peek(key).is_some() { continue; }
            let Some(t) = self.ram_cache.reserve(key, prefetch)? else { continue };
            for p in 0..3 {
                let comp = self.catalog.entries[key].components[p];
                let offset = self.ram_slot_byte_offset(p, t.slot);
                self.demand_ops.push(ReadOp {
                    fd: self.file.fd(),
                    offset: comp.offset,
                    dst: unsafe { self.ram_slabs[p].as_mut_ptr().add(offset) },
                    len: comp.aligned_len,
                    user_data: (self.demand_jobs.len() * 3 + p) as u64,
                    fixed_buf_idx: self.ram_slot_fixed_buf_idx(p, t.slot),
                });
            }
            self.demand_jobs.push(t);
        }
        self.read_demand_and_publish()
    }

    fn prewarm_upload(
        &mut self, keys: &[usize], mut scales: Option<&mut scales::Exl3ScaleBank>,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        self.vram_cache.protect(keys)?;
        let mut loaded = 0;
        for &key in keys {
            if self.vram_cache.peek(key).is_some() { continue; }
            let source = self.ram_cache.peek(key).ok_or("missing RAM prewarm source")?;
            if let Some(t) = self.vram_cache.reserve(key, false)? {
                self.enqueue_htod(key, source, t.slot, UploadSource::Prewarm)?;
                if let Some(sb) = scales.as_deref_mut() {
                    sb.sync_slot_async(&self.copy_stream, key, t.slot)?;
                }
                self.vram_cache.publish(t)?;
                loaded += 1;
            }
        }
        self.vram_cache.release();
        Ok(loaded)
    }

    fn prewarm_vram_inner(
        &mut self,
        compute_stream: &Stream,
        mut scales: Option<&mut scales::Exl3ScaleBank>,
        fill_cold: bool,
        fill_ram: bool,
    ) -> Result<(usize, usize, f64), Box<dyn std::error::Error>> {
        self.check_streams()?;
        self.settle_swaps()?;
        let t0 = std::time::Instant::now();
        let plan = self.ram_cache.prewarm_plan(&self.catalog, &self.vram_cache, fill_cold, self.keep_hot_in_ram);
        let canonical = fill_ram && self.ram_cache.keep_all_unpinned_in_ram();
        let mut vram_loaded = 0;
        let mut ram_loaded = 0;
        self.vram_cache.release();
        self.ram_cache.release();

        // Finish each upload before reusing even a one-slot bounce bucket.
        for (keys, pin) in [(&plan.pins, true), (&plan.dynamic, false)] {
            if canonical && !pin { break; }
            let mut remaining = keys.as_slice();
            while !remaining.is_empty() {
                let n = self.ram_cache.batch_len(remaining);
                let (chunk, rest) = remaining.split_at(n);
                remaining = rest;
                self.ram_cache.protect(chunk)?;
                self.prewarm_read(chunk, false)?;
                vram_loaded += self.prewarm_upload(chunk, scales.as_deref_mut())?;
                self.copy_stream.synchronize()?;
                self.ram_cache.release();
                if pin {
                    for &key in chunk {
                        if !self.vram_cache.pin_permanent(key) {
                            return Err("missing prewarmed VRAM pin".into());
                        }
                        self.ram_cache.evict_key(key);
                    }
                }
            }
        }

        if fill_ram {
            if self.keep_hot_in_ram {
                for &key in &plan.dynamic {
                    if self.vram_cache.is_cold(key) {
                        self.ram_cache.evict_key(key);
                    }
                }
            } else if let Some(lru) = self.vram_cache.layer_lru()
                .filter(|_| self.ram_cache.residency == RamResidency::Legacy)
            {
                // Only retain LRU bounce copies in space unused by the exclusive tier.
                let mut spare = self.ram_cache.capacities();
                for &key in &plan.ram {
                    spare[self.ram_cache.bucket_of[key] as usize] -= 1;
                }
                // Prefer the original training ranks when deciding which copies to retain.
                let vram = &self.vram_cache;
                let ranked = ranked_by_class(&self.catalog, vram.parts.len(), |k| vram.class_of(k), lru.pin_first);
                for &key in ranked.iter().flatten() {
                    if self.vram_cache.peek(key).is_none() || self.ram_cache.peek(key).is_none() {
                        continue;
                    }
                    let room = &mut spare[self.ram_cache.bucket_of[key] as usize];
                    if *room > 0 && !(lru.pin_first && key < self.catalog.experts_per_layer) {
                        *room -= 1;
                        ram_loaded += 1;
                    } else {
                        self.ram_cache.evict_key(key);
                    }
                }
            } else {
                self.ram_cache.clear_entries_keep_freq();
            }
            for chunk in plan.ram.chunks(PREWARM_BATCH_SLOTS) {
                self.prewarm_read(chunk, true)?;
                ram_loaded += chunk.len();
            }
            if fill_cold {
                self.ram_cache.finish_prewarm(&self.vram_cache)?;
            }
            if canonical {
                // The dynamic prefix is already in RAM. Warm VRAM without a second disk pass.
                for chunk in plan.dynamic.chunks(PREWARM_BATCH_SLOTS) {
                    vram_loaded += self.prewarm_upload(chunk, scales.as_deref_mut())?;
                }
            }
            for &k in &plan.soft_ram {
                self.ram_cache.promote_prewarm_soft(k);
            }
        }
        for &k in &plan.soft_vram {
            self.vram_cache.promote_prewarm_soft(k);
        }

        if fill_ram {
            self.fill_host_map_tiered();
        } else {
            self.host_map.as_i32_mut().copy_from_slice(self.vram_cache.map_slice());
        }
        unsafe {
            self.copy_stream.htod_async(
                self.dev_map.ptr(),
                self.host_map.as_ptr(),
                self.vram_cache.map_slice().len() * std::mem::size_of::<i32>(),
            )?;
        }
        self.flush_slot_meta(false)?;
        self.copy_done.record(&self.copy_stream)?;
        compute_stream.wait(&self.copy_done)?;
        self.copy_stream.synchronize()?;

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
        self.settle_swaps()?;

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
                        self.enqueue_htod(key, rslot, vticket.slot, UploadSource::RamHit)?;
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
                self.flush_slot_meta(false)?;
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

    /// Whether promotions upload into spare slots while their victims drain on a second stream.
    pub fn duplex_swap(&self) -> bool {
        self.duplex.as_ref().is_some_and(|dx| dx.on)
    }

    /// Switch duplex promotion swaps on or off. `M3TIS_DUPLEX_SWAP=0` starts every pool with them
    /// off, `M3TIS_Q35_DUPLEX_SWAP=0` only those of Qwen3.5-MoE and Ornith. Pools that never write a
    /// victim back have none.
    pub fn set_duplex_swap(&mut self, on: bool) -> Result<(), m3tis_cuda::CudaError> {
        self.settle_swaps()?;
        if let Some(dx) = &mut self.duplex {
            dx.on = on && dx.able;
        }
        Ok(())
    }

    /// Land every write-back and give the spare slots back. Whatever picks slots by its own rules,
    /// or reads RAM slots without [`Self::order_ram_read`], starts with this.
    fn settle_swaps(&mut self) -> Result<(), m3tis_cuda::CudaError> {
        let Some(dx) = &mut self.duplex else { return Ok(()) };
        if dx.in_flight() {
            if let Err(e) = dx.drain() {
                self.copy_stream_poisoned = true;
                return Err(e);
            }
        }
        for (class, spares) in dx.spares.iter_mut().enumerate() {
            for spare in spares.drain(..) {
                self.vram_cache.free_held(class, spare.slot);
            }
        }
        Ok(())
    }

    /// Hold back uploads from `ram_slot` until its last write-back has landed.
    fn order_ram_read(&mut self, ram_slot: usize) -> Result<(), m3tis_cuda::CudaError> {
        match &mut self.duplex {
            Some(dx) => dx.order_after(&self.copy_stream, dx.last_into(ram_slot)),
            None => Ok(()),
        }
    }

    /// Queue a displaced expert's way back to a free RAM slot, unless RAM still has it. After an
    /// error the caller must drain both streams before it reuses either slot.
    fn write_back(&mut self, key: usize, vram_slot: usize, lane: Lane) -> Result<WriteBack, Box<dyn std::error::Error>> {
        let Some(ticket) = self.ram_cache.reserve_exclusive_writeback(key)? else {
            return Ok(WriteBack::NONE);
        };
        let copies: [_; 3] = std::array::from_fn(|p| {
            let dst = unsafe { self.ram_slabs[p].as_mut_ptr().add(self.ram_slot_byte_offset(p, ticket.slot)) };
            let src = self.vram_slabs[p].at(self.vram_slot_byte_offset(p, vram_slot));
            (dst, src, self.catalog.entries[key].components[p].len)
        });
        let sent = (|| {
            let stream = match &self.duplex {
                Some(dx) if lane == Lane::D2h => &dx.stream,
                _ => &self.copy_stream,
            };
            for (dst, src, len) in copies {
                self.fault()?;
                unsafe { stream.dtoh_async(dst, src, len)?; }
            }
            self.fault()?;
            match &mut self.duplex {
                Some(dx) => dx.record(lane, &self.copy_stream, ticket.slot),
                None => Ok(WriteBack::NONE),
            }
        })();
        match sent {
            Ok(drained) => {
                self.ram_cache.publish(ticket)?;
                Ok(drained)
            }
            Err(e) => {
                self.ram_cache.abort(ticket)?;
                Err(e.into())
            }
        }
    }

    /// Hold the slot of an expert colder than `key`, with that expert on its way to RAM. `None` when
    /// nothing colder was found.
    fn free_colder_slot(&mut self, key: usize, in_hits: u64, lane: Lane) -> Result<Option<Spare>, Box<dyn std::error::Error>> {
        let ram = &self.ram_cache;
        let may_leave = |k| ram.peek(k).is_some() || ram.has_free_slot_for(k);
        let Some((slot, victim)) = self.vram_cache.hold_colder(key, in_hits, &self.expert_hits, may_leave) else {
            return Ok(None);
        };
        // The GPU's `dev_map` is out of date from here on, even if a later step fails.
        self.dev_map_dirty = true;
        let drained = match victim.map(|k| self.write_back(k, slot, lane)) {
            None => WriteBack::NONE,
            Some(Ok(drained)) => drained,
            Some(Err(e)) => {
                // Nothing has overwritten the victim, so it stays where it was.
                let ticket = self.vram_cache.fill_held(victim.unwrap(), slot);
                self.vram_cache.publish(ticket)?;
                return Err(e);
            }
        };
        Ok(Some(Spare { slot, drained }))
    }

    /// Fill up the spare slots of `key`'s partition with slots colder than `key`. `false` when the
    /// pool cannot keep any, or needs none.
    fn ready_spares(&mut self, key: usize, in_hits: u64) -> Result<bool, Box<dyn std::error::Error>> {
        let class = self.vram_cache.class_of(key);
        if !self.duplex_swap() || self.vram_cache.parts[class].capacity() < duplex::MIN_CLASS_SLOTS {
            return Ok(false);
        }
        loop {
            let ready = self.duplex.as_ref().unwrap().spares[class].len();
            let room = self.ram_cache.bucket(key).cache.free_slots() > duplex::MIN_FREE_RAM;
            if ready >= duplex::SPARES || !room {
                return Ok(ready > 0);
            }
            let Some(spare) = self.free_colder_slot(key, in_hits, Lane::D2h)? else {
                return Ok(ready > 0);
            };
            self.duplex.as_mut().unwrap().spares[class].push_back(spare);
        }
    }

    /// Reserve a VRAM slot for `key` if a colder expert can make way for it, with that expert's
    /// write-back queued. The upload may follow at once on the copy stream: into the oldest spare
    /// slot while the victim drains beside it, or without spares into the victim's own slot.
    fn reserve_swap(&mut self, key: usize, in_hits: u64) -> Result<Option<Ticket>, Box<dyn std::error::Error>> {
        let class = self.vram_cache.class_of(key);
        let spares_before = self.duplex.as_ref().map_or(0, |dx| dx.spares[class].len());
        let duplex = self.ready_spares(key, in_hits)?;
        let evicted_for_key = self.duplex.as_ref().map_or(0, |dx| dx.spares[class].len()) > spares_before;
        let lane = if duplex { Lane::D2h } else { Lane::Copy };
        let fresh = self.free_colder_slot(key, in_hits, lane)?;
        let slot = if duplex {
            let dx = self.duplex.as_mut().unwrap();
            if let Some(s) = fresh {
                dx.spares[class].push_back(s);
            } else if !evicted_for_key {
                return Ok(None);
            }
            let slot = dx.spares[class][0];
            dx.order_after(&self.copy_stream, slot.drained)?;
            dx.spares[class].pop_front();
            slot
        } else {
            let Some(slot) = fresh else {
                return Ok(None);
            };
            slot
        };
        Ok(Some(self.vram_cache.fill_held(key, slot.slot)))
    }

    /// Order a batch of swaps after the GPU work that still reads their VRAM slots. Write-backs on
    /// their own stream also follow every upload so far: one may have filled the slot they read, or
    /// still read the RAM slot they fill.
    fn fence_swaps(&mut self) -> Result<(), m3tis_cuda::CudaError> {
        if self.has_prev_compute {
            self.copy_stream.wait(&self.prev_compute_done)?;
        }
        if let Some(dx) = self.duplex.as_ref().filter(|dx| dx.on) {
            if self.has_prev_compute {
                dx.stream.wait(&self.prev_compute_done)?;
            }
            dx.stream.wait(&self.copy_done)?;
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
        self.make_room_for(active_keys)?;
        let protect_all = self.can_demand(active_keys);
        self.prepare_exclusive_demand_inner(compute_stream, active_keys, None, true, protect_all)
    }

    /// Give up the spare slots if `keys` do not fit beside them.
    fn make_room_for(&mut self, keys: &[usize]) -> Result<(), m3tis_cuda::CudaError> {
        if self.duplex.as_ref().is_some_and(DuplexSwap::holds_spares) && !self.can_demand(keys) {
            self.settle_swaps()?;
        }
        Ok(())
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
        self.make_room_for(active_keys)?;
        self.vram_cache.release();
        if protect_all {
            self.vram_cache.protect(active_keys)?;
        }
        let mut vram_hits = Vec::with_capacity(active_keys.len());
        let mut ram_misses = Vec::with_capacity(active_keys.len());
        let mut need_fence = self.bg_copy_pending;
        if !self.stale_meta.is_empty() {
            if self.has_prev_compute {
                self.copy_stream.wait(&self.prev_compute_done)?;
            }
            self.flush_slot_meta(false)?;
            need_fence = true;
        }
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

    /// Promote from canonical RAM without writeback. Legacy exclusive pools
    /// swap the victim into a free RAM slot. Stream the remaining keys directly.
    pub fn finish_exclusive_promote(
        &mut self,
        compute_stream: &Stream,
        ram_misses: &[usize],
        max_promote: usize,
        min_hits: u64,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.finish_exclusive_promote_inner(Some(compute_stream), ram_misses, max_promote, min_hits, Some(scales))
    }

    /// [`Self::finish_exclusive_promote`] without its wait on the compute stream, so work queued
    /// next (the hit wave) does not stall behind the copies. The caller must call
    /// [`Self::fence_promoted`] before a wave reads a promoted slot. Until then the copies count as
    /// a pending background promotion, which the next demand call fences too.
    pub fn start_exclusive_promote(
        &mut self,
        ram_misses: &[usize],
        max_promote: usize,
        min_hits: u64,
        scales: &mut scales::Exl3ScaleBank,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.finish_exclusive_promote_inner(None, ram_misses, max_promote, min_hits, Some(scales))
    }

    /// Make later work on `compute_stream` wait for [`Self::start_exclusive_promote`]'s copies.
    pub fn fence_promoted(&mut self, compute_stream: &Stream) -> Result<(), m3tis_cuda::CudaError> {
        self.wait_bg_promote(compute_stream)?;
        self.bg_copy_pending = false;
        Ok(())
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
        self.finish_exclusive_promote_inner(Some(compute_stream), ram_misses, max_promote, min_hits, None)
    }

    /// End the RAM leases of a batch. Only legacy exclusive swaps free the source of a promotion:
    /// the next write-back waits for the upload before it reuses the slot.
    fn release_sources(&mut self, promoted: &[usize]) {
        self.ram_cache.release();
        for &k_in in promoted {
            if !self.ram_cache.keep_all_unpinned_in_ram()
                && (!self.keep_hot_in_ram || self.vram_cache.is_cold(k_in))
            {
                self.ram_cache.evict_key(k_in);
            }
        }
    }

    /// `compute_stream: None` leaves the copies pending for [`Self::fence_promoted`].
    fn finish_exclusive_promote_inner(
        &mut self,
        compute_stream: Option<&Stream>,
        ram_misses: &[usize],
        max_promote: usize,
        min_hits: u64,
        mut scales: Option<&mut scales::Exl3ScaleBank>,
    ) -> Result<(Vec<usize>, Vec<usize>), Box<dyn std::error::Error>> {
        self.check_streams()?;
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

        let mut fenced = false;
        for &(in_hits, k_in) in &candidates {
            if !self.ram_cache.keep_all_unpinned_in_ram() && !self.ram_cache.has_free_slot_for(k_in) {
                continue;
            }
            let Some(src_rslot) = self.ram_cache.peek(k_in) else {
                continue;
            };
            let reserved = if fenced { Ok(()) } else { self.fence_swaps().map_err(Into::into) }
                .and_then(|()| self.reserve_swap(k_in, in_hits));
            fenced = true;
            let vticket = match reserved {
                Ok(Some(t)) => t,
                Ok(None) => continue,
                Err(e) => {
                    let _ = self.drain_copies();
                    self.release_sources(&promoted);
                    return Err(e);
                }
            };
            let step_res: Result<(), m3tis_cuda::CudaError> = (|| {
                self.enqueue_htod(k_in, src_rslot, vticket.slot, UploadSource::RamHit)?;
                self.flush_slot_meta(true)?;
                if let Some(sb) = scales.as_deref_mut() {
                    sb.sync_slot_async(&self.copy_stream, k_in, vticket.slot)?;
                }
                Ok(())
            })();
            if let Err(e) = step_res {
                let _ = self.drain_copies();
                let _ = self.vram_cache.abort(vticket);
                self.release_sources(&promoted);
                return Err(e.into());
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

        self.release_sources(&promoted);

        if !promoted.is_empty() || self.dev_map_dirty {
            // Keep GPU `dev_map` live for residency-biased routing (`>= 0` VRAM, `-2` RAM, `-1` cold)!
            // Drain `copy_stream` on any upload/fence failure so already-published VRAM slots never
            // expose in-flight DMA bytes to subsequent calls; poison the pool if draining fails.
            let finish_res: Result<(), m3tis_cuda::CudaError> = (|| {
                self.fault()?;
                if !fenced && self.has_prev_compute {
                    self.copy_stream.wait(&self.prev_compute_done)?;
                }
                self.fill_host_map_tiered();
                unsafe {
                    self.copy_stream.htod_async(
                        self.dev_map.ptr(),
                        self.host_map.as_ptr(),
                        self.vram_cache.map_slice().len() * std::mem::size_of::<i32>(),
                    )?;
                }
                self.copy_done.record(&self.copy_stream)?;
                match compute_stream {
                    Some(s) => s.wait(&self.copy_done)?,
                    None => self.bg_copy_pending = true,
                }
                Ok(())
            })();
            if let Err(e) = finish_res {
                let _ = self.drain_copies();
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

    fn record_batch_htod(&mut self, key: usize, vram_slot: usize, origin: UploadSource) {
        for component in &self.catalog.entries[key].components {
            self.stats.record_upload(origin, component.len);
        }
        self.update_slot_meta(key, vram_slot);
    }

    /// Whether the slot tables depend on which expert a slot holds.
    #[inline]
    fn slot_meta_varies(&self) -> bool {
        self.is_mixed || self.is_ragged()
    }

    fn update_slot_meta(&mut self, key: usize, vram_slot: usize) {
        if !self.slot_meta_varies() {
            return;
        }
        let mut changed = false;
        for (table, want) in self.h_slot_meta.iter_mut().zip(slot_meta(&self.catalog, self.inters.as_deref(), key)) {
            let cur = &mut table.as_i32_mut()[vram_slot];
            changed |= *cur != want;
            *cur = want;
        }
        if changed {
            self.stale_meta.push(vram_slot);
        }
    }

    /// Queue the table entries of every slot that changed hands. The copy stream must already wait
    /// for the last wave that read those slots. `beside_wave` leaves the entries of all other slots
    /// alone, for a wave that is reading them right now.
    fn flush_slot_meta(&mut self, beside_wave: bool) -> Result<(), m3tis_cuda::CudaError> {
        if self.stale_meta.is_empty() {
            return Ok(());
        }
        let table_bytes = self.vram_slots() * 4;
        for (host, dev) in self.h_slot_meta.iter().zip(&self.d_slot_meta) {
            if beside_wave || self.stale_meta.len() <= 2 {
                for &slot in &self.stale_meta {
                    unsafe { self.copy_stream.htod_async(dev.at(slot * 4), host.as_ptr().add(slot * 4), 4)?; }
                }
            } else {
                unsafe { self.copy_stream.htod_async(dev.ptr(), host.as_ptr(), table_bytes)?; }
            }
        }
        self.stale_meta.clear();
        Ok(())
    }

    fn enqueue_htod(
        &mut self, key: usize, ram_slot: usize, vram_slot: usize, origin: UploadSource,
    ) -> Result<(), m3tis_cuda::CudaError> {
        if let Some(layout) = &self.packed {
            let range = &layout.slots[vram_slot];
            assert!(range.start >= layout.pinned_blocks || origin == UploadSource::Prewarm);
            for p in 0..3 {
                assert!(
                    self.catalog.entries[key].components[p].aligned_len
                        <= range.len() * layout.block_bytes[p]
                );
            }
        }
        self.order_ram_read(ram_slot)?;
        for p in 0..3 {
            self.fault()?;
            let (dst, src, len) = self.trellis_copy(key, ram_slot, vram_slot, p);
            unsafe { self.copy_stream.htod_async(dst, src, len)?; }
            self.stats.record_upload(origin, len);
        }
        self.update_slot_meta(key, vram_slot);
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

    fn synthetic_mx(sizes: impl IntoIterator<Item = [usize; 3]>, epl: usize) -> PackCatalog {
        let mut max_strides = [0usize; 3];
        let mut offset = 4096u64;
        let entries: Vec<_> = sizes.into_iter().enumerate().map(|(key, size)| {
            let components = std::array::from_fn(|p| {
                let len = size[p];
                max_strides[p] = max_strides[p].max(len);
                let c = m3tis_format::ComponentSpan { offset, len, aligned_len: len, k2: 8 };
                offset += len as u64;
                c
            });
            m3tis_format::ExpertEntry {
                key, components, layer: (key / epl) as u16, expert: (key % epl) as u16, zipf_rank: 0,
            }
        }).collect();
        PackCatalog {
            version: m3tis_format::PackVersion::V4Mxfp4,
            layers: entries.len().div_ceil(epl), experts_per_layer: epl, max_strides,
            file_bytes: offset, entries, pruned_provenance: None,
        }
    }

    const EXL3_DIMS: usize = 3072;

    /// An EXL3 catalog of `(width, k2)` experts with shuffled traffic ranks. Width 0 is pruned.
    fn synthetic_exl3(experts: impl IntoIterator<Item = (usize, u8)>, epl: usize) -> PackCatalog {
        let align4k = |b: usize| b.next_multiple_of(4096);
        let experts: Vec<_> = experts.into_iter().collect();
        let sizes = experts.iter().map(|&(inter, k2)| [align4k(EXL3_DIMS * inter * k2 as usize / 16); 3]);
        let mut cat = synthetic_mx(sizes, epl);
        cat.version = m3tis_format::PackVersion::V3HalfBit;
        let n = cat.entries.len();
        for (e, &(inter, k2)) in cat.entries.iter_mut().zip(&experts) {
            // 7919 is coprime to every catalog size used here.
            e.zipf_rank = (e.key * 7919 % n) as u32;
            for c in &mut e.components {
                c.k2 = if inter == 0 { 0 } else { k2 };
                c.len = EXL3_DIMS * inter * k2 as usize / 16;
            }
        }
        cat
    }

    /// 48 layers of 256 experts, 15% pruned and 45% of the channels gone.
    fn ragged_122b() -> (PackCatalog, Vec<usize>) {
        let mut seed = 7u64;
        let widths: Vec<_> = (0..48 * 256).map(|_| match lcg(&mut seed) % 100 {
            0..15 => 0,
            15..40 => 256,
            40..65 => 512,
            65..82 => 768,
            _ => 1024,
        }).collect();
        (synthetic_exl3(widths.iter().map(|&w| (w, 8)), 256), widths)
    }

    #[test]
    fn ragged_exl3_slabs_take_exactly_the_bytes_of_the_experts() {
        let (cat, widths) = ragged_122b();
        let live = cat.live_experts();
        let payload: usize = cat.entries.iter().map(|e| e.total_disk_bytes()).sum();
        let stage = PF_STAGE_SLOTS * cat.max_strides.iter().sum::<usize>();
        let inters = cat.exl3_inters(EXL3_DIMS, 1024).unwrap();
        assert!(inters.iter().zip(&widths).all(|(&a, &b)| a as usize == b));

        let slabs = |plan: &PoolLayout| {
            let caps = plan.by_width.as_ref().unwrap();
            let strides: Vec<_> = plan.layout.classes.iter().map(|c| c.strides).collect();
            let (parts, slab) = VramPart::lay_out(caps.iter().copied(), &strides);
            // Every slot lies behind the one before it, right up to the end of the slab.
            for p in 0..3 {
                let mut end = 0;
                for (class, &cap) in caps.iter().enumerate() {
                    for i in 0..cap {
                        assert_eq!(VramPart::offset(&parts, p, parts[class].slot_base + i), end);
                        end += strides[class][p];
                    }
                }
                assert_eq!(end, slab[p]);
            }
            slab.iter().sum::<usize>()
        };

        // Room for everything: both slabs are the payload, to the byte.
        let full = PoolLayout::by_width(&cat, payload + stage, payload);
        assert_eq!(full.layout.classes.len(), 4);
        for (e, &class) in cat.entries.iter().zip(&full.layout.bucket_of).filter(|(e, _)| !e.is_pruned()) {
            assert_eq!(full.layout.classes[class as usize].strides, e.components.map(|c| c.aligned_len));
        }
        assert_eq!(slabs(&full), payload);
        assert_eq!(full.layout.slab_bytes(), payload);
        assert_eq!(full.slots.vram.0 + full.slots.vram.1, live);

        // Two slot sizes round 256, 512 and 768 up to 768.
        let hot_cold = PoolLayout::plan(&cat, 64 * GIB, 64 * GIB, SlotMode::LayerWide).unwrap();
        assert!(hot_cold.by_width.is_none());
        let unit = 3 * EXL3_DIMS * 256 * 8 / 16;
        let count = |w: usize| widths.iter().filter(|&&x| x == w).count();
        let padding = (2 * count(256) + count(512)) * unit;
        assert_eq!(hot_cold.layout.slab_bytes(), payload + padding);

        // A 3090's share of VRAM, and just enough RAM for the rest with room to swap.
        let vram = 12 * GIB;
        let tight = PoolLayout::by_width(&cat, vram, 0);
        let caps = tight.by_width.clone().unwrap();
        let left: usize = tight.layout.classes.iter().zip(&caps)
            .map(|(c, v)| (c.live - v + WIDTH_SLACK).min(c.live) * c.bytes()).sum();
        let split = PoolLayout::by_width(&cat, vram, left);
        assert_eq!(split.by_width.as_ref(), Some(&caps));
        let slab = slabs(&split);
        assert!(slab + stage <= vram && vram - slab - stage < unit, "VRAM budget left unused");
        assert_eq!(split.layout.slab_bytes(), left);
        assert_eq!(split.layout.residency, RamResidency::Legacy);
        for (c, &v) in split.layout.classes.iter().zip(&caps) {
            assert_eq!(v + c.cap, c.live + WIDTH_SLACK);
        }
        // The same budgets leave experts on disk when narrow ones are padded.
        let padded = PoolLayout::plan(&cat, vram, left, SlotMode::LayerWide).unwrap();
        let slots = padded.slots.vram.0 + padded.slots.vram.1 + padded.slots.ram.0 + padded.slots.ram.1;
        assert!(slots < live, "{slots} of {live}");
        eprintln!(
            "payload {:.2} GiB, hot/cold slab {:.2} GiB, slots {slots}/{live} at the same budgets",
            payload as f64 / GIB as f64, hot_cold.layout.slab_bytes() as f64 / GIB as f64,
        );

        // VRAM takes the most wanted experts whatever their width.
        let picked: usize = ranked_by_class(&cat, 4, |k| split.layout.bucket_of[k] as usize, false)
            .iter().zip(&caps).flat_map(|(keys, &n)| &keys[..n])
            .filter(|&&k| (cat.entries[k].zipf_rank as usize) < caps.iter().sum::<usize>() * 11 / 10)
            .count();
        assert!(picked * 100 > caps.iter().sum::<usize>() * 85, "{picked}");
    }

    #[test]
    fn ragged_exl3_layout_covers_layers_and_odd_catalogs() {
        // No budget at all still fits one whole layer, plus the reads in flight in RAM.
        let (mut cat, widths) = ragged_122b();
        for (ranks, name) in [(true, "ranked"), (false, "unranked")] {
            if !ranks {
                cat.entries.iter_mut().for_each(|e| e.zipf_rank = e.key as u32);
            }
            for (vram, ram) in [(0, 0), (GIB, GIB), (6 * GIB, 10 * GIB)] {
                let plan = PoolLayout::by_width(&cat, vram, ram);
                let caps = plan.by_width.as_ref().unwrap();
                for (class, c) in plan.layout.classes.iter().enumerate() {
                    let width = c.strides[0] * 16 / (EXL3_DIMS * 8);
                    let layer = widths.chunks(256).map(|l| l.iter().filter(|&&w| w == width).count()).max().unwrap();
                    assert!((layer..=c.live).contains(&caps[class]), "{name} {width}");
                    assert!((layer + MAX_SPEC_INFLIGHT..=c.live).contains(&c.cap), "{name} {width}");
                }
            }
            // Without ranks every width gets the same share.
            let plan = PoolLayout::by_width(&cat, 8 * GIB, 0);
            let share: Vec<_> = plan.layout.classes.iter().zip(plan.by_width.unwrap())
                .map(|(c, v)| v as f64 / c.live as f64).collect();
            if !ranks {
                assert!(share.iter().all(|s| (s - share[0]).abs() < 0.01), "{share:?}");
            }
        }

        // Equal sizes share a class even if width and bits differ, so slots need per-slot widths.
        let cat = synthetic_exl3([(512, 8), (1024, 4), (256, 8), (512, 4)].into_iter().cycle().take(64), 16);
        assert_eq!(PoolLayout::by_width(&cat, GIB, GIB).layout.classes.len(), 2);
        // More sizes than classes: neighbours share, nothing outgrows its slot.
        let many = (0..320).map(|i| ([256, 512, 768, 1024][i % 4], [4, 5, 6, 7, 8][i / 4 % 5]));
        let cat = synthetic_exl3(many, 32);
        let plan = PoolLayout::by_width(&cat, GIB, GIB);
        assert_eq!(plan.layout.classes.len(), MAX_RAM_BUCKETS);
        for (e, &class) in cat.entries.iter().zip(&plan.layout.bucket_of) {
            assert!((0..3).all(|p| e.components[p].aligned_len <= plan.layout.classes[class as usize].strides[p]));
        }
    }

    #[test]
    fn ragged_exl3_swaps_stay_inside_their_width() {
        let widths = [0, 256, 512, 768, 1024, 256, 512, 256];
        let cat = synthetic_exl3((0..768).map(|i| (widths[i * 5 % 8], 8)), 32);
        let payload: usize = cat.entries.iter().map(|e| e.total_disk_bytes()).sum();
        let plan = PoolLayout::by_width(&cat, payload / 2, payload * 3 / 4);
        let caps = plan.by_width.unwrap();
        let class_of = plan.layout.bucket_of.clone();
        let mut vram = SplitSlotCache::by_class(&caps, class_of.clone(), EvictionPolicy::TwoQLfu);
        let mut ram = MultiBucketRamCache::new(plan.layout, EvictionPolicy::TwoQLfu);
        let live: Vec<_> = (0..768).filter(|&k| !cat.entries[k].is_pruned()).collect();

        let warm = ram.prewarm_plan(&cat, &vram, true, false);
        assert!(warm.pins.is_empty());
        assert_eq!(warm.dynamic.len(), vram.capacity());
        for &k in &warm.dynamic {
            let t = vram.reserve(k, true).unwrap().unwrap();
            vram.publish(t).unwrap();
        }
        for &k in &warm.ram {
            let t = ram.reserve(k, true).unwrap().unwrap();
            ram.publish(t).unwrap();
        }
        assert!(ram.covers_all(&vram));

        let mut seed = 3u64;
        let mut hits = vec![0u64; 768];
        let mut swaps = vec![0; caps.len()];
        for _ in 0..4000 {
            let key = live[lcg(&mut seed) as usize % live.len()];
            hits[key] += 1 + (lcg(&mut seed) % 8) as u64;
            vram.release();
            ram.release();
            if vram.peek(key).is_some() {
                continue;
            }
            vram.protect(&[key]).unwrap();
            ram.protect(&[key]).unwrap();
            let Some((slot, victim)) = vram.hold_colder(key, hits[key], &hits, |k| ram.has_free_slot_for(k)) else {
                continue;
            };
            let class = class_of[key] as usize;
            assert!((vram.bases[class]..vram.bases[class] + caps[class]).contains(&slot));
            if let Some(old) = victim {
                assert_eq!(class_of[old], class_of[key]);
                let t = ram.reserve_exclusive_writeback(old).unwrap().unwrap();
                ram.publish(t).unwrap();
                swaps[class] += 1;
            }
            let t = vram.fill_held(key, slot);
            vram.publish(t).unwrap();
            ram.release();
            assert!(ram.evict_key(key).is_some());
            assert!(vram.peek(key) == Some(slot) && ram.peek(key).is_none());
        }
        assert!(ram.covers_all(&vram));
        assert!(swaps.iter().all(|&n| n > 50), "{swaps:?}");
        vram.assert_invariants();
        ram.assert_invariants();

        // Leases count every width on its own.
        vram.release();
        let widest = |class: u8, n: usize| live.iter().copied().filter(|&k| class_of[k] == class).take(n).collect::<Vec<_>>();
        for class in 0..caps.len() {
            let mut keys = widest(class as u8, caps[class] + 1);
            let last = keys.pop().unwrap();
            vram.protect(&keys).unwrap();
            vram.release();
            keys.push(last);
            assert!(vram.protect(&keys).is_err());
        }
    }

    #[test]
    fn packed_vram_resident_budget_flash_and_intellect() {
        // Simulated ten-width catalogs with realistic 4 KiB sector rounding
        // (for Mistral-5 lat=1536, widths such as half_n=128/256/384 round to w2 = 2*w1 - 4096).
        let align4k = |b: usize| b.div_ceil(4096) * 4096;
        let flash_sizes = |w: usize| {
            let raw_w1 = w * 128 * 1536 * 17 / 32;
            let w1 = align4k(raw_w1);
            let w2 = align4k(2 * raw_w1);
            [w1, w1, w2]
        };
        let ds_sizes = |w: usize| {
            let b = align4k(w * 128 * 4096 * 17 / 32);
            [b, b, b]
        };
        let flash_hist = [
            (1, 80), (2, 5400), (3, 300), (4, 7650), (6, 250),
            (8, 3102), (12, 600), (16, 700), (20, 750), (28, 112),
        ];
        let ds_hist = [
            (1, 1000), (2, 2000), (3, 2000), (4, 1500), (5, 1200),
            (6, 1000), (8, 1000), (10, 600), (12, 500), (16, 208),
        ];
        let flash_entries: Vec<_> = flash_hist.into_iter()
            .flat_map(|(w, c)| std::iter::repeat_n(flash_sizes(w), c)).collect();
        assert!(flash_entries.iter().any(|s| s[2] + 4096 == 2 * s[0]));
        let ds_entries: Vec<_> = ds_hist.into_iter()
            .flat_map(|(w, c)| std::iter::repeat_n(ds_sizes(w), c)).collect();

        for (name, shape, sizes, n, vram) in [
            ("Flash-422B 80%", MxVram::Mistral5, flash_entries, 18_944, 12 * GIB),
            ("INTELLECT-4 70%", MxVram::DeepseekV4, ds_entries, 11_008, 16 * GIB),
        ] {
            let mut cat = synthetic_mx(sizes, 256);
            assert_eq!(cat.live_experts(), n);
            let mut seed = 42u32;
            let mut order: Vec<_> = cat.entries.iter().map(|e| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (std::cmp::Reverse(seed as usize * (10 + e.components[0].aligned_len / 4096)), e.key)
            }).collect();
            order.sort_unstable();
            for (rank, (_, key)) in order.into_iter().enumerate() {
                cat.entries[key].zipf_rank = rank as u32;
            }
            let stage = cat.max_strides.iter().sum::<usize>() * PF_STAGE_SLOTS;
            let payload: usize = cat.entries.iter().map(|e| e.total_disk_bytes()).sum();
            let ram = payload - GIB;
            let plan = |mode| PoolLayout::plan(&cat, vram, ram, mode).unwrap();
            let before = plan(SlotMode::LayerWide);
            let after = plan(SlotMode::Packed(shape));
            let packed = after.packed.as_ref().unwrap();
            let metrics = |p: &PoolLayout| {
                let RamResidency::Resident { pins } = p.layout.residency else { panic!("{name} not resident") };
                assert_eq!(p.ahead_slots, 0);
                let ranked = ranked_experts(&cat, &p.is_cold, false);
                let mut remaining = vec![0usize; p.layout.classes.len()];
                let mut pinned_bytes = 0usize;
                for (keys, count) in ranked.iter().zip(pins) {
                    for &key in &keys[..count] { pinned_bytes += cat.entries[key].total_disk_bytes(); }
                    for &key in &keys[count..] { remaining[p.layout.bucket_of[key] as usize] += 1; }
                }
                for (class, needed) in p.layout.classes.iter().zip(remaining) {
                    assert_eq!(class.cap, needed.max(1));
                }
                let (h, c) = p.slots.vram;
                let hot = cat.max_strides.iter().sum::<usize>();
                let cold = p.cold_strides.iter().sum::<usize>();
                let slab = p.packed.as_ref().map_or(h * hot + c * cold, |l| {
                    (0..3).map(|i| l.slab_bytes(i)).sum()
                });
                let host = p.layout.slab_bytes();
                assert!(slab + stage <= vram && host + stage <= ram);
                let dyn_bytes = (h - pins[0]) * shape.slot_bytes(cat.max_strides)
                    + (c - pins[1]) * shape.slot_bytes(p.cold_strides);
                let waste = slab - pinned_bytes - if p.packed.is_some() {
                    dyn_bytes
                } else {
                    (h - pins[0]) * hot + (c - pins[1]) * cold
                };
                (h + c, pins.iter().sum::<usize>(), slab, waste, host)
            };
            let (slots0, pins0, _slab0, _waste0, ram0) = metrics(&before);
            let (slots1, pins1, slab1, waste1, ram1) = metrics(&after);
            assert!(waste1 <= pins1 * 4096, "{name} waste={waste1} pins={pins1}");
            assert!(pins1 > pins0 && slots1 > slots0 && ram1 + 2 * GIB < ram0);
            assert!(after.coverage(&cat) >= before.coverage(&cat));
            assert_eq!(slab1, packed.blocks * packed.block_bytes.iter().sum::<usize>());
            assert!((0..slots1).any(|slot| packed.offset(2, slot) > u32::MAX as usize));
            // The exact reduced RAM budget still covers every non-pinned key.
            let tight = PoolLayout::plan(&cat, vram, ram1 + stage, SlotMode::Packed(shape)).unwrap();
            assert!(tight.packed.is_some());
            assert_eq!(metrics(&tight), metrics(&after));
        }
    }

    #[test]
    fn packed_vram_falls_back_for_incompatible_partial_and_uniform_pools() {
        let plan_with_ranks = |sizes: Vec<[usize; 3]>, ram, profiled: bool| {
            let mut cat = synthetic_mx(sizes, 16);
            if profiled {
                let n = cat.entries.len();
                for (i, e) in cat.entries.iter_mut().enumerate() {
                    e.zipf_rank = (n - 1 - i) as u32;
                }
            }
            PoolLayout::plan(&cat, 64 * 4 * 4 * 4096, ram, SlotMode::Packed(MxVram::Mistral5)).unwrap()
        };
        let sizes: Vec<_> = (0..512).map(|i| {
            let w = (i % 4 + 1) * 4096;
            [w, w, 2 * w]
        }).collect();
        // Profiled small pool shrinks LFU reserve to keep permanent pins.
        let small = plan_with_ranks(sizes.clone(), GIB, true);
        assert!(small.packed.is_some());
        let RamResidency::Resident { pins } = small.layout.residency else { panic!() };
        assert!(pins[0] > 0 && pins[1] > 0);
        assert!(small.slots.vram.0 > pins[0] && small.slots.vram.1 > pins[1]);
        // Unprofiled Mistral-5 that already fits in RAM keeps full dynamic strided LFU.
        assert!(plan_with_ranks(sizes.clone(), GIB, false).packed.is_none());
        // Partial residency cannot use packed VRAM.
        let partial = plan_with_ranks(sizes.clone(), 1 << 20, true);
        assert_eq!(partial.layout.residency, RamResidency::Partial);
        assert!(partial.packed.is_none());
        // Independent 4 KiB sector rounding (w2 = 2*w1 - 4096) MUST still pack cleanly.
        let mut rounded = sizes;
        rounded[0][2] -= 4096;
        assert!(plan_with_ranks(rounded, GIB, true).packed.is_some());
        // Uniform width has zero padding in strided mode, so stays strided.
        assert!(plan_with_ranks(vec![[4096, 4096, 8192]; 512], GIB, true).packed.is_none());
    }

    #[test]
    fn packed_vram_prewarm_and_promotions_preserve_pins() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("m3tis_packed_vram_{}.m3tis", std::process::id()));
        let data: Vec<_> = (0..512).map(|key| {
            let mut bytes = vec![key as u8; 2 * (1 + key % 4) * 4096];
            bytes[..4].copy_from_slice(&(key as u32).to_le_bytes());
            bytes
        }).collect();
        let payloads: Vec<_> = data.iter().enumerate().map(|(key, b)| {
            let half = &b[..b.len() / 2];
            ((512 - key) as u32, [(half, 8), (half, 8), (b.as_slice(), 8)])
        }).collect();
        // Indexed V4 uses the same records with width byte 8 for MXFP4.
        PackCatalog::write_v2(&path, 2, 256, &payloads).unwrap();
        std::fs::OpenOptions::new().write(true).open(&path).unwrap()
            .write_all(m3tis_format::MAGIC_V4).unwrap();
        let cat = PackCatalog::open(&path).unwrap();
        let vram = 8 << 20;
        let old = PoolLayout::plan(&cat, vram, GIB, SlotMode::LayerWide).unwrap();
        assert_eq!(old.layout.residency, RamResidency::Resident { pins: [0, 0] });
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.stream().unwrap();
        let mut pool = TieredExpertPool::open_mx(
            &ctx, &path, vram as f64 / GIB as f64, 0.0625, EvictionPolicy::TwoQLfu,
            false, Some(MxVram::Mistral5),
        ).unwrap();
        std::fs::remove_file(path).unwrap();
        let (loaded, _, _) = pool.prewarm_vram_raw(&stream, true, true).unwrap();
        assert_eq!(loaded, pool.vram_slots());
        assert!(pool.all_experts_resident() && pool.expert_vram_bytes() <= vram);
        assert!(pool.ram_slab_bytes() < old.layout.slab_bytes());
        let layout = pool.packed.as_ref().unwrap();
        let end = layout.pinned_blocks;
        let mut ranges = layout.slots.clone();
        ranges.sort_by_key(|r| r.start);
        let mut next = 0;
        for r in &ranges {
            assert_eq!(r.start, next);
            assert!(r.end > r.start && r.end <= pool.vram_blocks() as u32);
            next = r.end;
        }
        assert_eq!(next as usize, pool.vram_blocks());
        let pins: Vec<_> = (0..512).filter(|&k| pool.vram_cache.is_pinned(k))
            .map(|k| (k, pool.vram_cache.peek(k).unwrap())).collect();
        assert_eq!(pins.len() + 32 + 64, loaded);
        for key in 0..512 {
            let Some(slot) = pool.vram_cache.peek(key) else { continue };
            let fixed = pool.vram_cache.is_pinned(key);
            assert_eq!(fixed, pool.vram_block(slot) < end);
            for p in 0..3 {
                let off = pool.vram_slot_byte_offset(p, slot);
                let len = cat.entries[key].components[p].aligned_len;
                let size = layout.slots[slot].len() * layout.block_bytes[p];
                assert_eq!(off % 4096, 0);
                assert_eq!(off % 128, 0);
                assert!(len <= size && off + size <= pool.vram_slab(p).len());
                let expected = if fixed {
                    len
                } else if pool.vram_cache.is_cold(key) {
                    pool.cold_stride(p)
                } else {
                    pool.hot_stride(p)
                };
                assert_eq!(size, expected);
            }
        }
        let disk = pool.stats.disk_misses;
        let mut promoted = [0; 2];
        for k in 0..512 {
            if pool.vram_cache.peek(k).is_some() { continue; }
            pool.expert_hits[k] = 1000 + k as u64;
            let (_, misses) = pool.prepare_exclusive_demand_raw(&stream, &[k]).unwrap();
            let (moved, _) = pool.finish_exclusive_promote_raw(&stream, &misses, 1, 2).unwrap();
            pool.vram_cache.release();
            if !moved.is_empty() {
                assert_eq!(moved, [k]);
                assert!(pool.vram_block(pool.vram_cache.peek(k).unwrap()) >= end);
                promoted[pool.vram_cache.is_cold(k) as usize] += 1;
            }
        }
        stream.synchronize().unwrap();
        assert!(promoted[0] >= 32 && promoted[1] >= 64, "{promoted:?}");
        assert_eq!(pool.stats.disk_misses, disk);
        assert!(pool.all_experts_resident());
        for &(key, slot) in &pins {
            assert_eq!(pool.vram_cache.peek(key), Some(slot));
            assert!(pool.vram_cache.is_pinned(key));
        }
        for p in 0..3 {
            let mut slab = vec![0u8; pool.vram_slab(p).len()];
            unsafe { stream.dtoh_async(slab.as_mut_ptr(), pool.vram_slab(p).ptr(), slab.len()).unwrap(); }
            stream.synchronize().unwrap();
            for (key, bytes) in data.iter().enumerate() {
                let Some(slot) = pool.vram_cache.peek(key) else { continue };
                let off = pool.vram_slot_byte_offset(p, slot);
                let len = cat.entries[key].components[p].len;
                assert_eq!(&slab[off..off + len], &bytes[..len]);
            }
        }
        eprintln!("packed pins={} promotions={promoted:?} disk_misses=0", pins.len());
    }

    #[test]
    fn profiled_mxfp8_prefers_resident_over_higher_coverage_partial() {
        let mut catalog = synthetic_mx([1, 2, 4].into_iter()
            .flat_map(|w| std::iter::repeat_n([w * 4096; 3], 100)), 10);
        catalog.version = m3tis_format::PackVersion::V5Mxfp8;
        for e in &mut catalog.entries {
            for c in &mut e.components { c.k2 = 16; }
            // Medium, narrow, wide in descending popularity.
            e.zipf_rank = match e.key {
                0..100 => e.key + 100,
                100..200 => e.key - 100,
                _ => e.key,
            } as u32;
        }
        let vram = (500 + PF_STAGE_SLOTS * 4) * 3 * 4096;
        let ram = (480 + PF_STAGE_SLOTS * 4) * 3 * 4096;
        let partial = PoolLayout::for_split(
            &catalog, vram, ram, SlotMode::LayerWide,
            (0..300).map(|k| k < 100).collect(), [4096; 3],
        ).unwrap();
        let chosen = PoolLayout::plan(&catalog, vram, ram, SlotMode::LayerWide).unwrap();
        assert_eq!(partial.layout.residency, RamResidency::Partial);
        assert!(partial.coverage(&catalog) > chosen.coverage(&catalog));
        assert_eq!(chosen.cold_strides, [8192; 3]);
        assert!(matches!(chosen.layout.residency, RamResidency::Resident { .. }));
    }

    #[test]
    fn flash_422b_calibrated_split_preserves_residency_and_cuts_pcie() {
        // 74 layers × 256 experts, 256 channels per unit. The rare full-width
        // experts are unprofiled. Traffic otherwise correlates with width.
        let histogram = [
            (1, 80), (2, 4800), (3, 300), (4, 7550), (6, 250),
            (8, 3152), (12, 600), (16, 700), (20, 1400), (28, 112),
        ];
        let unit = 136 * 1024;
        let mut widths: Vec<_> = histogram.into_iter().flat_map(|(w, n)| std::iter::repeat_n(w, n)).collect();
        let mut seed = 42u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as usize
        };
        for i in (1..widths.len()).rev() {
            widths.swap(i, random() % (i + 1));
        }
        let mut catalog = synthetic_mx(widths.iter().map(|&w| [w * unit; 3]), 256);
        assert_eq!(catalog.total_experts(), 18_944);
        let mut order: Vec<_> = widths.iter().enumerate().map(|(key, &w)| {
            let traffic = match w {
                28 => 0,
                20 => 44,
                16 => 31,
                12 => 24,
                _ => 10 + w,
            };
            (std::cmp::Reverse(random() * traffic), std::cmp::Reverse(w), key)
        }).collect();
        order.sort_unstable();
        let mut ranks = vec![0; widths.len()];
        for (rank, &(_, _, key)) in order.iter().enumerate() {
            ranks[key] = rank as u32;
        }
        let vram = (11.2 * GIB as f64) as usize;
        let ram = 37 * GIB;
        let stage = PF_STAGE_SLOTS * 28 * 3 * unit;
        let plan = |cat: &PackCatalog| PoolLayout::plan(cat, vram, ram, SlotMode::LayerWide).unwrap();
        // Estimate bytes per routed expert using a flatter distribution than
        // the planner. Give Partial the benefit of every prewarmed VRAM slot.
        let measure = |cat: &PackCatalog, p: &PoolLayout| {
            let (vh, vc) = p.slots.vram;
            let pins = match p.layout.residency {
                RamResidency::Resident { pins } => pins,
                _ => [vh, vc],
            };
            let ranked = ranked_experts(cat, &p.is_cold, false);
            let mut bytes = 0.;
            let mut mass = 0.;
            for (keys, n) in ranked.iter().zip(pins) {
                for (i, &key) in keys.iter().enumerate() {
                    let weight = (1.0 + ranks[key] as f64).powf(-0.8);
                    let size = cat.entries[key].total_disk_bytes();
                    mass += weight;
                    if i >= n {
                        bytes += weight * size as f64;
                    }
                }
            }
            let cold: usize = p.cold_strides.iter().sum();
            let allocated = vh * 28 * 3 * unit + vc * cold + stage;
            let slab = p.layout.slab_bytes();
            let host = slab + stage + p.ahead_slots * 28 * 3 * unit;
            assert!(allocated <= vram && host <= ram);
            bytes / mass
        };
        for (key, e) in catalog.entries.iter_mut().enumerate() {
            e.zipf_rank = key as u32;
        }
        let original = plan(&catalog);
        assert_eq!(original.cold_strides, [8 * unit; 3]);
        assert!(matches!(original.layout.residency, RamResidency::Resident { .. }));
        let widest = measure(&catalog, &original);
        for (e, &rank) in catalog.entries.iter_mut().zip(&ranks) {
            e.zipf_rank = rank;
        }
        let fixed = PoolLayout::for_split(
            &catalog, vram, ram, SlotMode::LayerWide, original.is_cold, original.cold_strides,
        ).unwrap();
        assert_eq!(fixed.layout.residency, RamResidency::Partial);
        let naive = measure(&catalog, &fixed);
        let chosen = plan(&catalog);
        let optimized = measure(&catalog, &chosen);
        assert_eq!(chosen.cold_strides, [20 * unit; 3]);
        assert!(matches!(chosen.layout.residency, RamResidency::Resident { .. }));
        assert_eq!(chosen.ahead_slots, 0);
        assert!(chosen.layout.slab_bytes() + stage < ram - GIB / 4);
        assert!(optimized < widest * 0.8 && optimized < naive * 0.8);
    }

    #[test]
    fn dp_ram_buckets_eliminates_flash_422b_ragged_fragmentation() {
        // Synthetic counts, each unit is 256 channels at 1024 * 17/32 bytes per projection.
        let histogram = [
            (1, 500), (2, 700), (3, 1000), (4, 2000), (6, 3036), (8, 5658),
            (10, 1400), (12, 1600), (14, 1300), (16, 1000), (18, 50), (19, 600), (28, 100),
        ];
        let unit = 136 * 1024;
        let catalog = synthetic_mx(histogram.into_iter().flat_map(|(w, n)| {
            std::iter::repeat_n([w * unit; 3], n)
        }), 256);
        assert_eq!(catalog.live_experts(), 18_944);
        let (cold, strides) = classify_cold_experts_mxfp4(
            catalog.entries.iter().map(|e| e.components.map(|c| c.aligned_len)), catalog.max_strides,
        );
        assert_eq!(strides, [8 * unit; 3]);
        let slots = ExpertSlotBudget {
            vram: (0, 0), ram: (6050, 12894), pin_first: false, keep_hot_in_ram: false,
        };
        let old: usize = cold.iter().map(|&c| if c { 8 } else { 28 }).sum::<usize>() * 3 * unit;
        let payload: usize = catalog.entries.iter().map(|e| e.total_disk_bytes()).sum();
        let layout = RamLayout::plan(&catalog, &cold, strides, &slots, old, SlotMode::ProportionalMxfp4).unwrap();
        let packed = layout.slab_bytes();
        assert_eq!(layout.classes.len(), 12);
        assert_eq!(layout.classes.iter().map(|c| c.cap).sum::<usize>(), 18_944);
        assert!(old * 10 > payload * 17);
        assert!(packed >= payload && (packed - payload) * 1000 < payload);
        assert_eq!(packed - payload, 50 * 3 * unit);
        for (key, entry) in catalog.entries.iter().enumerate() {
            let class = &layout.classes[layout.bucket_of[key] as usize];
            assert_eq!(class.is_vram_cold, cold[key]);
            assert!((0..3).all(|p| class.strides[p] >= entry.components[p].aligned_len));
        }
        eprintln!("Flash synthetic: 18944 slots, payload={payload}, dual={old}, packed={packed}, saved={}", old - packed);

        for (version, sizes, expected) in [
            (m3tis_format::PackVersion::V4Mxfp4, vec![[8192; 3], [0; 3]], 1),
            (m3tis_format::PackVersion::V5Mxfp8, vec![[8192; 3], [4096; 3]], 2),
            (m3tis_format::PackVersion::V2MixedZipf, vec![[12288; 3], [8192; 3], [4096; 3]], 2),
        ] {
            let mut fixture = synthetic_mx(sizes, 2);
            fixture.version = version;
            let (mask, small) = classify_cold_experts(
                fixture.entries.iter().map(|e| e.components.map(|c| c.aligned_len)), fixture.max_strides,
            );
            let slots = ExpertSlotBudget { ram: (1, expected - 1), ..slots };
            let layout = RamLayout::plan(&fixture, &mask, small, &slots, GIB, SlotMode::LayerWide).unwrap();
            assert_eq!(layout.residency, RamResidency::Legacy);
            assert_eq!(layout.classes.len(), expected);
            assert_eq!(layout.classes[0].strides, fixture.max_strides);
            if expected == 2 { assert_eq!(layout.classes[1].strides, small); }
        }
    }

    #[test]
    fn dp_cost_matches_exhaustive_partition_and_bounds_pathological_catalogs() {
        let sizes = [[1, 1, 8], [2, 2, 7], [2, 2, 7], [5, 5, 2], [4, 4, 6], [7, 7, 1], [8, 8, 4]];
        let catalog = synthetic_mx(sizes, sizes.len());
        let layout = classify_ram_buckets_dp(&catalog, &[false; 7], 3);
        let interval = |a: usize, b: usize| {
            (b - a) * (0..3).map(|p| sizes[a..b].iter().map(|s| s[p]).max().unwrap()).sum::<usize>()
        };
        let mut best = usize::MAX;
        for i in 1..sizes.len() {
            for j in i + 1..sizes.len() {
                best = best.min(interval(0, i) + interval(i, j) + interval(j, sizes.len()));
            }
        }
        assert_eq!(layout.slab_bytes(), best);

        let catalog = synthetic_mx((0..1025).map(|i| [i, i, 2050 - i]), 32);
        let layout = classify_ram_buckets_dp(&catalog, &[false; 1025], 6);
        assert_eq!(layout.bucket_of[0], 0);
        assert_eq!(layout.classes.iter().map(|c| c.live).sum::<usize>(), 1024);
        for i in 1..1025 {
            let class = &layout.classes[layout.bucket_of[i] as usize];
            assert!(class.strides[0] >= i && class.strides[2] >= 2050 - i);
        }
    }

    #[test]
    fn ragged_zero_zipf_pins_largest_experts_first_to_shrink_ram_slab() {
        // On ragged REAP++ packs without Zipf ranks, pinning the widest (highest-saliency)
        // experts into VRAM minimizes remaining RAM slab bytes; explicit zipf_rank still wins.
        let unit = 4096usize;
        let sizes = (0..100).map(|i| {
            if i < 40 {
                [unit, unit, 2 * unit]
            } else if i < 60 {
                [2 * unit, 2 * unit, 4 * unit]
            } else {
                [8 * unit, 8 * unit, 16 * unit]
            }
        });
        let catalog = synthetic_mx(sizes, 100);
        let cold = vec![false; 100];
        let slots = ExpertSlotBudget {
            vram: (72, 0), // 72 - 32 = 40 pinned hot VRAM slots == all 40 wide experts
            ram: (0, 0),
            pin_first: false,
            keep_hot_in_ram: false,
        };
        // Remaining 40 narrow (160*unit) + 20 mid (160*unit) + 1 upload slot for wide (32*unit)
        // = 352*unit total (far below expert-major pinning which would leave wide experts in RAM).
        let layout =
            RamLayout::plan(&catalog, &cold, [0; 3], &slots, 360 * unit, SlotMode::LayerWide)
                .unwrap();
        assert_eq!(layout.residency, RamResidency::Resident { pins: [40, 0] });
        assert_eq!(layout.slab_bytes(), (40 * 4 + 20 * 8 + 32) * unit);

        // Default `m3tis pack` identity ranks (`zipf_rank == key`) still pin largest-first.
        let mut id_cat = catalog;
        for (i, e) in id_cat.entries.iter_mut().enumerate() {
            e.zipf_rank = i as u32;
        }
        let id_layout =
            RamLayout::plan(&id_cat, &cold, [0; 3], &slots, 360 * unit, SlotMode::LayerWide)
                .unwrap();
        assert_eq!(id_layout.residency, RamResidency::Resident { pins: [40, 0] });
        assert_eq!(id_layout.slab_bytes(), (40 * 4 + 20 * 8 + 32) * unit);

        // Explicit non-identity zipf_rank takes priority over size when present.
        let mut ranked_cat = id_cat;
        for (i, e) in ranked_cat.entries.iter_mut().enumerate() {
            e.zipf_rank = (i as u32).wrapping_add(1) % 100;
        }
        let ranked = ranked_experts(&ranked_cat, &cold, false);
        assert_eq!(&ranked[0][..5], &[99, 0, 1, 2, 3]);
    }

    #[test]
    fn packed_ram_flat_tickets_and_fixed_buffers_cover_exactly_one_slot() {
        let mut catalog = synthetic_mx((1..=12).cycle().take(120)
            .map(|w| [w * 4, w * 4, w * 8]).chain([[0; 3]]), 12);
        catalog.version = m3tis_format::PackVersion::V5Mxfp8;
        let (cold, small) = classify_cold_experts_mxfp4(
            catalog.entries.iter().map(|e| e.components.map(|c| c.aligned_len)), catalog.max_strides,
        );
        let slots = ExpertSlotBudget {
            vram: (0, 0), ram: (0, 0), pin_first: false, keep_hot_in_ram: false,
        };
        let layout = RamLayout::plan(&catalog, &cold, small, &slots, GIB, SlotMode::LayerWide).unwrap();
        let mut ram = MultiBucketRamCache::new(layout, EvictionPolicy::PlainClock);
        assert!(ram.reserve(120, true).is_err());
        assert!(ram.protect(&[0, 120]).is_err());
        let mut tickets: Vec<_> = (0..120).map(|k| ram.reserve(k, true).unwrap().unwrap()).collect();
        assert!(ram.publish(Ticket { slot: tickets[1].slot, ..tickets[0] }).is_err());
        tickets.reverse();
        for &t in &tickets {
            assert_eq!(ram.pending(t.key).unwrap().slot, t.slot);
            ram.publish(t).unwrap();
            assert_eq!(ram.peek(t.key), Some(t.slot));
        }
        tickets.sort_unstable_by_key(|t| t.slot);
        let mut buffers = Vec::new();
        let mut slabs = ram.slab_bytes.map(|len| vec![0u8; len]);
        for p in 0..3 {
            assert_eq!(ram.slot_fixed_buf_idx(p, 119), -1);
            let base = slabs[p].as_mut_ptr();
            ram.append_fixed_buffers(p, base, 128, &mut buffers);
            let mut offset = 0;
            for (slot, t) in tickets.iter().enumerate() {
                assert_eq!(t.slot, slot);
                assert_eq!(ram.slot_byte_offset(p, slot), offset);
                let len = catalog.entries[t.key].components[p].aligned_len;
                let (ptr, span) = buffers[ram.slot_fixed_buf_idx(p, slot) as usize];
                assert!(ptr >= base && ptr <= base.wrapping_add(offset));
                assert!(base.wrapping_add(offset + len) <= ptr.wrapping_add(span));
                assert!(span <= 128);
                offset += len;
            }
            assert_eq!(offset, slabs[p].len());
        }
        ram.clear_entries_keep_freq();
        let next = ram.reserve(tickets[0].key, true).unwrap().unwrap();
        assert!(ram.publish(tickets[0]).is_err());
        ram.abort(next).unwrap();
        ram.assert_invariants();
    }

    #[test]
    fn multi_bucket_ram_cache_regimes_1_2_3_and_zero_writeback() {
        // Equal ranks pin the largest (widest) experts on each side first: entire
        // widths 12 (hot) and 6 (cold), plus the first 32 experts of width 5.
        let unit = 3 * 4096;
        let catalog = synthetic_mx((1..=12).cycle().take(768).map(|w| [w * 4096; 3]), 12);
        let (cold, small) = classify_cold_experts_mxfp4(
            catalog.entries.iter().map(|e| e.components.map(|c| c.aligned_len)), catalog.max_strides,
        );
        assert_eq!(small, [6 * 4096; 3]);
        let slots = ExpertSlotBudget {
            vram: (96, 160), ram: (0, 0), pin_first: false, keep_hot_in_ram: false,
        };
        let full = 64 * 78 * unit;
        let exclusive = full - (63 * (12 + 6) + 32 * 5) * unit;
        let layout = |budget, mode| RamLayout::plan(&catalog, &cold, small, &slots, budget, mode);
        let mode = SlotMode::ProportionalMxfp4;
        for (budget, pins) in [(full, [0, 0]), (exclusive, [64, 96])] {
            let layout = layout(budget, mode).unwrap();
            assert_eq!(layout.slab_bytes(), budget);
            assert_eq!(layout.residency, RamResidency::Resident { pins });
            let mut ram = MultiBucketRamCache::new(layout, EvictionPolicy::TwoQLfu);
            let mut vram = SplitSlotCache::new(768, 96, 160, cold.clone(), EvictionPolicy::TwoQLfu);
            let plan = ram.prewarm_plan(&catalog, &vram, true, false);
            assert_eq!(ram.buckets.len(), 12);
            assert_eq!(plan.pins.len(), pins.iter().sum::<usize>());
            assert_eq!(plan.ram.len() + plan.pins.len(), 768);
            assert!(plan.ram.windows(2).all(|w| w[0] < w[1]));
            let mut left = plan.pins.as_slice();
            while !left.is_empty() {
                let (chunk, rest) = left.split_at(ram.batch_len(left));
                assert!(!chunk.is_empty());
                left = rest;
                ram.protect(chunk).unwrap();
                vram.protect(chunk).unwrap();
                for &k in chunk {
                    let r = ram.reserve(k, false).unwrap().unwrap();
                    ram.publish(r).unwrap();
                    let v = vram.reserve(k, false).unwrap().unwrap();
                    vram.publish(v).unwrap();
                    assert!(vram.pin_permanent(k) && vram.pin_permanent(k));
                }
                ram.release();
                vram.release();
                for &k in chunk { assert!(ram.evict_key(k).is_some()); }
            }
            ram.clear_entries_keep_freq();
            assert!(ram.finish_prewarm(&vram).is_err());
            for &k in &plan.ram {
                let t = ram.reserve(k, true).unwrap().unwrap();
                assert_eq!(ram.pending(k).unwrap().slot, t.slot);
                ram.publish(t).unwrap();
            }
            ram.finish_prewarm(&vram).unwrap();
            assert!(ram.covers_all(&vram));
            assert!(ram.evict_key(plan.ram[0]).is_none());
            if !plan.pins.is_empty() {
                assert!(ram.reserve(plan.pins[0], true).is_err());
            }
            for &k in &plan.dynamic {
                assert!(ram.peek(k).is_some());
                let v = vram.reserve(k, true).unwrap().unwrap();
                vram.publish(v).unwrap();
            }
            for &k in &plan.soft_vram { vram.promote_prewarm_soft(k); }
            for &k in &plan.soft_ram { ram.promote_prewarm_soft(k); }
            assert_eq!(vram.free_or_evictable_capacity(), plan.dynamic.len());
            if budget == exclusive {
                for k in 0..768 {
                    assert_eq!(vram.is_pinned(k), matches!(k % 12, 5 | 11) || (k % 12 == 4 && k / 12 < 32));
                }
                for (is_cold, limit) in [(false, 32), (true, 64)] {
                    let mut keys = plan.pins.clone();
                    let mut others = plan.ram.iter().copied().filter(|&k| cold[k] == is_cold);
                    keys.extend(others.by_ref().take(limit));
                    assert!(ram.can_demand(&vram, &keys, &[]));
                    vram.protect(&keys).unwrap();
                    vram.release();
                    keys.push(others.next().unwrap());
                    assert!(!ram.can_demand(&vram, &keys, &[]));
                    assert!(vram.protect(&keys).is_err());
                }
            }

            // Background promotion is optional when every dynamic slot is leased.
            vram.protect(&plan.dynamic).unwrap();
            let key = plan.ram.iter().copied().find(|&k| vram.peek(k).is_none()).unwrap();
            assert!(ram.reserve_upload(&mut vram, key, true).unwrap().is_none());
            vram.release();
            let canonical = ram.map_slice().to_vec();
            let mut state = 98765u32;
            let (mut misses, mut writes, mut replacements) = (0, 0, 0);
            for step in 0..5000 {
                let mut keys = Vec::new();
                while keys.len() < 10 {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let k = (state >> 8) as usize % 768;
                    if !keys.contains(&k) { keys.push(k); }
                }
                assert!(ram.can_demand(&vram, &keys, &[]));
                vram.protect(&keys).unwrap();
                let needed: Vec<_> = keys.iter().copied().filter(|&k| vram.peek(k).is_none()).collect();
                ram.protect(&needed).unwrap();
                for k in needed {
                    if ram.reserve(k, false).unwrap().is_some() { misses += 1; }
                    let (v, old) = if step % 3 == 0 {
                        vram.reserve_if_hotter(k, 1, &[]).unwrap().unwrap()
                    } else {
                        ram.reserve_upload(&mut vram, k, false).unwrap().unwrap()
                    };
                    if let Some(key) = old {
                        replacements += 1;
                        assert!(ram.peek(key).is_some());
                        if ram.reserve_writeback(k, key).unwrap().is_some() { writes += 1; }
                        if ram.reserve_exclusive_writeback(key).unwrap().is_some() { writes += 1; }
                    }
                    vram.publish(v).unwrap();
                }
                ram.release();
                vram.release();
                assert_eq!(ram.map_slice(), canonical);
                vram.assert_invariants();
            }
            assert!(replacements > 10_000);
            assert_eq!((misses, writes), (0, 0));
            assert!(ram.buckets.iter().all(|b| b.cache.evictions == 0));
            ram.assert_invariants();
            let before = vram.map_slice().to_vec();
            vram.clear_entries_keep_freq();
            for &k in &plan.pins { assert_eq!(vram.map_slice()[k], before[k]); }
            vram.assert_invariants();
            eprintln!("pins={pins:?} replacements={replacements} disk_misses={misses} writebacks={writes}");
        }

        for guarded in [SlotMode::Bounded(10), SlotMode::LayerLru(10)] {
            assert_eq!(layout(exclusive, guarded).unwrap().residency, RamResidency::Partial);
        }
        assert_eq!(layout(exclusive - 1, mode).unwrap().residency, RamResidency::Partial);
        assert!(layout(18 * unit - 1, SlotMode::Bounded(10)).is_err());
        let zero_ram = layout(0, mode).unwrap();
        assert_eq!(zero_ram.residency, RamResidency::Partial);
        assert_eq!(zero_ram.classes.len(), 2);
        assert!(zero_ram.classes.iter().all(|c| c.cap == (16 + MAX_SPEC_INFLIGHT).min(c.live)));
        for bytes in [18 * unit, 60 * unit, 78 * unit, full / 4, full / 2, exclusive - 1] {
            let l = layout(bytes, mode).unwrap();
            assert_eq!(l.residency, RamResidency::Partial);
            assert!(l.slab_bytes() <= bytes);
            assert!(l.classes.iter().all(|c| (1..=c.live).contains(&c.cap)));
            assert!(l.classes.iter().all(|c| c.cap == c.live || c.bytes() > bytes - l.slab_bytes()));
        }
        let mut ram = MultiBucketRamCache::new(layout(full / 2, mode).unwrap(), EvictionPolicy::TwoQLfu);
        let mut vram = SplitSlotCache::new(768, 96, 160, cold, EvictionPolicy::TwoQLfu);
        // S1 regression: prefetch reserve_upload returns Ok(None) on WouldBlock even when canonical_ready is false.
        let lease_hot: Vec<_> = (0..768).filter(|&k| !vram.is_cold(k)).take(96).collect();
        let extra_hot = (0..768).filter(|&k| !vram.is_cold(k)).nth(96).unwrap();
        vram.protect(&lease_hot).unwrap();
        for &k in &lease_hot {
            let t = vram.reserve(k, false).unwrap().unwrap();
            vram.publish(t).unwrap();
        }
        assert!(ram.reserve_upload(&mut vram, extra_hot, true).unwrap().is_none());
        vram.release();
        vram.clear_entries_keep_freq();
        let plan = ram.prewarm_plan(&catalog, &vram, true, false);
        assert!(plan.pins.is_empty());
        assert!(plan.ram.windows(2).all(|w| w[0] < w[1]));
        assert!(plan.ram.iter().all(|k| !plan.dynamic.contains(k)));
        assert_eq!(ram.buckets.len(), 12);
        for i in 0..12 {
            let keys: Vec<_> = (0..768).filter(|&k| ram.bucket_of[k] as usize == i).collect();
            let cap = ram.buckets[i].cache.capacity();
            assert_eq!(cap, 32);
            assert!(ram.can_demand(&vram, &keys[..cap], &[]));
            assert!(!ram.can_demand(&vram, &keys[..=cap], &[]));
            assert!(ram.protect(&keys[..=cap]).is_err());
            let pending = ram.reserve(keys[cap], true).unwrap().unwrap();
            assert!(!ram.can_demand(&vram, &keys[..cap], &[Some(pending)]));
            assert!(ram.can_demand(&vram, &keys[1..=cap], &[Some(pending)]));
            ram.abort(pending).unwrap();
            assert!(ram.publish(pending).is_err());
            ram.protect(&keys[..cap]).unwrap();
            for &key in &keys[..cap] {
                let t = ram.reserve(key, false).unwrap().unwrap();
                ram.publish(t).unwrap();
            }
            ram.release();
            ram.protect(&keys[cap..=cap]).unwrap();
            let (t, displaced) = ram.reserve_evict(keys[cap], false).unwrap().unwrap();
            assert!(ram.peek(displaced.unwrap()).is_none());
            ram.publish(t).unwrap();
            ram.release();
        }
        ram.assert_invariants();
    }

    #[test]
    fn slot_cache_pin_permanent_never_evicted() {
        for policy in [EvictionPolicy::TwoQLfu, EvictionPolicy::PlainClock] {
            let mut cache = SlotCache::new(200, 32, policy);
            for k in 0..32 {
                let t = cache.reserve(k, true).unwrap().unwrap();
                assert!(!cache.pin_permanent(k));
                cache.publish(t).unwrap();
                if k < 10 {
                    cache.promote_prewarm_soft(k);
                }
                if k < 20 {
                    assert!(cache.pin_permanent(k) && cache.pin_permanent(k));
                }
            }
            assert_eq!(cache.protected_count(), 20);
            assert_eq!(cache.free_or_evictable_capacity(), 12);
            assert_eq!(cache.am_cap, SlotCache::am_cap_for(12));
            assert!(cache.protect(&(20..33).collect::<Vec<_>>()).is_err());
            cache.protect(&(0..32).collect::<Vec<_>>()).unwrap();
            cache.release();
            let mut state = 41u32;
            for step in 0..5000 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let key = (state >> 8) as usize % 200;
                cache.protect(&[key, key]).unwrap();
                let next = if step % 3 == 0 {
                    cache.reserve_if_hotter(key, 1, &[]).unwrap()
                } else {
                    cache.reserve_evict(key, false).unwrap()
                };
                if let Some((t, old)) = next {
                    assert!(old.is_none_or(|k| k >= 20));
                    cache.publish(t).unwrap();
                }
                cache.release();
                if step % 701 == 0 {
                    cache.clear_entries_keep_freq();
                    assert_eq!(cache.free_slots(), 12);
                }
                for k in 0..20 {
                    assert_eq!(cache.evict_key(k), None);
                    assert_eq!(cache.peek(k), Some(k));
                }
                cache.assert_invariants();
            }
        }
    }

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
        let mut cache = MultiBucketRamCache::new(RamLayout {
            bucket_of: vec![0, 0, 1, 1, 1, 0],
            pruned: vec![false; 6],
            classes: vec![
                RamClass { strides: [8; 3], is_vram_cold: false, live: 3, cap: 2 },
                RamClass { strides: [4; 3], is_vram_cold: true, live: 3, cap: 2 },
            ],
            residency: RamResidency::Legacy,
        }, EvictionPolicy::TwoQLfu);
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

    /// Mixed-width waves queued far past `PF_META_ROWS`, without the caller ever waiting, each reach
    /// the GPU with their own widths and bytes. Then a promotion fenced late does too.
    #[test]
    fn mixed_width_waves_and_late_fenced_promotions_arrive_intact() {
        const KEYS: usize = 64;
        const LEN: usize = 192 << 10;
        let path = std::env::temp_dir().join(format!("m3tis_cache_k2_rows_{}.m3tis", std::process::id()));
        // Widths follow the key's bits, so neighbouring waves differ, and every matrix is one byte value.
        let width = |key: usize, p: usize| 2 + ((key >> p) & 1) as u8;
        let bytes: Vec<Vec<u8>> = (0..KEYS).map(|key| vec![1 + key as u8; LEN]).collect();
        let payloads: Vec<_> = (0..KEYS)
            .map(|key| (key as u32, std::array::from_fn(|p| (&bytes[key][..], width(key, p)))))
            .collect();
        PackCatalog::write_v2(&path, 2, KEYS / 2, &payloads).unwrap();
        let ctx = CudaContext::new(0).expect("cuda ctx");
        let compute = ctx.stream().expect("stream");
        let gib = |slots: usize| (slots * 3 * LEN) as f64 / GIB as f64;
        let mut pool =
            TieredExpertPool::open(&ctx, &path, gib(48), gib(KEYS), EvictionPolicy::TwoQLfu, false).unwrap();
        assert!(pool.is_mixed_bitwidth());
        let mut scales = scales::Exl3ScaleBank::alloc(&ctx, KEYS, pool.vram_slots(), 128, 128).unwrap();
        pool.prewarm_vram(&compute, &mut scales, true, true).unwrap();
        compute.synchronize().unwrap();

        // What the GPU sees of each wave: its widths and the first and last word of every matrix.
        let ram: Vec<usize> = (0..KEYS).filter(|&k| pool.ram_cache.peek(k).is_some()).collect();
        assert!(ram.len() >= PF_WAVE_SLOTS, "{} experts in RAM", ram.len());
        let waves = 2 * PF_RING_BUFS * PF_META_ROWS + 5;
        let keys_of = |w: usize| -> Vec<usize> { (0..PF_WAVE_SLOTS).map(|i| ram[(w * 3 + i) % ram.len()]).collect() };
        const WORDS: usize = 3 * PF_WAVE_SLOTS * 3;
        let mut seen = ctx.alloc_pinned(waves * WORDS * 4).unwrap();
        for w in 0..waves {
            let buf = w % PF_RING_BUFS;
            pool.pf_copy_wave(buf, &keys_of(w), true, &scales).unwrap();
            pool.pf_wait_wave_copy(&compute, buf).unwrap();
            for p in 0..3 {
                for i in 0..PF_WAVE_SLOTS {
                    let slot = buf * PF_WAVE_SLOTS + i;
                    let at = pool.pf_stage_vram[p].at(slot * pool.hot_strides[p]);
                    let from = [pool.pf_stage_k2_ptr(p) + (slot * 4) as u64, at, at + (LEN - 4) as u64];
                    for (j, src) in from.into_iter().enumerate() {
                        let word = ((w * 3 + p) * PF_WAVE_SLOTS + i) * 3 + j;
                        unsafe { compute.dtoh_async(seen.as_mut_ptr().add(word * 4), src, 4).unwrap() };
                    }
                }
            }
            pool.pf_mark_wave_compute_done(&compute, buf).unwrap();
        }
        compute.synchronize().unwrap();
        for w in 0..waves {
            for p in 0..3 {
                for (i, key) in keys_of(w).into_iter().enumerate() {
                    let word = ((w * 3 + p) * PF_WAVE_SLOTS + i) * 3;
                    let fill = i32::from_le_bytes([1 + key as u8; 4]);
                    assert_eq!(
                        seen.as_i32_mut()[word..word + 3],
                        [2 * width(key, p) as i32, fill, fill],
                        "wave {w} matrix {p} expert {key}"
                    );
                }
            }
        }

        // Promote without a fence, queue unrelated work, then fence and read the new slots.
        let layer: Vec<usize> = (0..KEYS / 2).collect();
        let (hits, misses) = pool.prepare_exclusive_demand(&compute, &layer, &mut scales).unwrap();
        pool.pf_sync_copies().unwrap();
        let (promoted, streamed) = pool.start_exclusive_promote(&misses, 12, 1, &mut scales).unwrap();
        assert_eq!(hits.len() + promoted.len() + streamed.len(), layer.len());
        assert!(!promoted.is_empty() && pool.bg_copy_pending);
        assert!(hits.iter().all(|&k| pool.vram_cache.peek(k).is_some()), "a promotion evicted a hit");
        pool.fence_promoted(&compute).unwrap();
        assert!(!pool.bg_copy_pending);
        let mut got = ctx.alloc_pinned(promoted.len() * 4).unwrap();
        for (i, &key) in promoted.iter().enumerate() {
            let at = pool.vram_slot_byte_offset(1, pool.vram_cache.peek(key).unwrap());
            let src = pool.vram_slabs[1].at(at + LEN - 4);
            unsafe { compute.dtoh_async(got.as_mut_ptr().add(i * 4), src, 4).unwrap() };
        }
        compute.synchronize().unwrap();
        for (i, &key) in promoted.iter().enumerate() {
            assert_eq!(got.as_i32_mut()[i], i32::from_le_bytes([1 + key as u8; 4]), "promoted expert {key}");
        }
        let _ = std::fs::remove_file(&path);
    }

    /// An exclusive pool over a synthetic pack whose every word names its expert, matrix and place.
    struct SwapRig {
        path: std::path::PathBuf,
        ctx: Arc<CudaContext>,
        compute: Stream,
        pool: TieredExpertPool,
        scales: scales::Exl3ScaleBank,
        lens: Vec<usize>,
        per_layer: usize,
    }

    impl Drop for SwapRig {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    impl SwapRig {
        /// `lens[key % lens.len()]` bytes per matrix. The pack's widths follow the lengths.
        fn new(name: &str, layers: usize, per_layer: usize, lens: &[usize], vram: f64, ram: f64) -> Self {
            let path = std::env::temp_dir().join(format!("m3tis_cache_{name}_{}.m3tis", std::process::id()));
            let keys = layers * per_layer;
            let lens: Vec<usize> = (0..keys).map(|k| lens[k % lens.len()]).collect();
            let widest = *lens.iter().max().unwrap();
            let bytes: Vec<[Vec<u8>; 3]> = (0..keys)
                .map(|k| std::array::from_fn(|p| (0..lens[k] / 4).flat_map(|i| Self::word(k, p, i).to_le_bytes()).collect()))
                .collect();
            let payloads: Vec<_> = (0..keys)
                .map(|k| (k as u32, std::array::from_fn(|p| (&bytes[k][p][..], if lens[k] == widest { 3u8 } else { 2 }))))
                .collect();
            PackCatalog::write_v2(&path, layers, per_layer, &payloads).unwrap();
            drop(payloads);
            let total: usize = lens.iter().map(|l| 3 * l).sum();
            let gib = |share: f64| share * total as f64 / GIB as f64;
            let ctx = CudaContext::new(0).expect("cuda ctx");
            let compute = ctx.stream().unwrap();
            let mut pool =
                TieredExpertPool::open(&ctx, &path, gib(vram), gib(ram), EvictionPolicy::TwoQLfu, false).unwrap();
            let mut scales = scales::Exl3ScaleBank::alloc(&ctx, keys, pool.vram_slots(), 128, 128).unwrap();
            pool.prewarm_vram(&compute, &mut scales, true, true).unwrap();
            compute.synchronize().unwrap();
            assert!(pool.all_experts_resident() && pool.ram_cache.residency == RamResidency::Legacy);
            assert!(!pool.ram_cache.buckets.iter().any(|b| b.cache.free_slots() == 0));
            Self { path, ctx, compute, pool, scales, lens, per_layer }
        }

        fn word(key: usize, p: usize, i: usize) -> u32 {
            ((key * 3 + p + 1) as u32).wrapping_mul(0x9E37_79B1) ^ (i as u32).wrapping_mul(0x85EB_CA6B)
        }

        fn issued(&self) -> u64 {
            self.pool.duplex.as_ref().unwrap().issued(Lane::D2h)
        }

        /// The words a wave reads from each expert here: both ends and two places between.
        fn probes(&self, key: usize) -> [usize; 4] {
            let n = self.lens[key] / 4;
            [0, n / 3, n * 2 / 3, n - 1]
        }

        fn check(&self, key: usize, got: &[i32], what: &str) {
            for p in 0..3 {
                for (j, i) in self.probes(key).into_iter().enumerate() {
                    assert_eq!(got[p * 4 + j] as u32, Self::word(key, p, i), "{what}: expert {key} matrix {p} word {i}");
                }
            }
        }

        /// Compare every byte of every expert, wherever it lives, and the bookkeeping.
        fn check_all(&mut self, what: &str) {
            let pool = &mut self.pool;
            pool.drain_copies().unwrap();
            self.compute.synchronize().unwrap();
            assert!(pool.all_experts_resident(), "{what}: an expert is gone");
            pool.vram_cache.assert_invariants();
            pool.ram_cache.assert_invariants();
            let slabs: [PinnedHostBuf; 3] = std::array::from_fn(|p| {
                let len = pool.vram_slabs[p].len();
                let mut host = self.ctx.alloc_pinned(len).unwrap();
                unsafe { self.compute.dtoh_async(host.as_mut_ptr(), pool.vram_slabs[p].ptr(), len).unwrap() };
                self.compute.synchronize().unwrap();
                host
            });
            for key in 0..self.lens.len() {
                assert!(pool.vram_cache.peek(key).is_none() || pool.ram_cache.peek(key).is_none(), "{what}: {key} twice");
                for p in 0..3 {
                    let ptr = match (pool.vram_cache.peek(key), pool.ram_cache.peek(key)) {
                        (Some(v), _) => unsafe { slabs[p].as_ptr().add(pool.vram_slot_byte_offset(p, v)) },
                        (None, Some(r)) => unsafe { pool.ram_slabs[p].as_ptr().add(pool.ram_slot_byte_offset(p, r)) },
                        _ => unreachable!(),
                    };
                    let words = unsafe { std::slice::from_raw_parts(ptr as *const u32, self.lens[key] / 4) };
                    let bad = words.iter().enumerate().position(|(i, &w)| w != Self::word(key, p, i));
                    assert_eq!(bad, None, "{what}: expert {key} matrix {p}");
                }
            }
        }

        /// One layer the way the engine runs it: promotions and the first waves are queued, then the
        /// hits, the promoted and the streamed experts are read on the compute stream. Checks what
        /// each wave read and returns how many experts were promoted.
        fn layer(&mut self, layer: usize, active: &[usize]) -> Result<usize, Box<dyn std::error::Error>> {
            let keys: Vec<usize> = active.iter().map(|e| layer * self.per_layer + e).collect();
            let mut seen = self.ctx.alloc_pinned(keys.len() * 12 * 4)?;
            let mut order = Vec::new();
            let probes: Vec<[usize; 4]> = (0..self.lens.len()).map(|k| self.probes(k)).collect();
            let pool = &mut self.pool;
            let (hits, misses) = pool.prepare_exclusive_demand(&self.compute, &keys, &mut self.scales)?;
            pool.pf_sync_copies()?;
            let (promoted, streamed) = pool.start_exclusive_promote(&misses, 12, 1, &mut self.scales)?;
            for (buf, wave) in streamed.chunks(PF_WAVE_SLOTS).take(PF_RING_BUFS).enumerate() {
                pool.pf_copy_wave(buf, wave, true, &self.scales)?;
            }
            let mut read = |pool: &TieredExpertPool, key: usize, stage: Option<usize>| {
                for p in 0..3 {
                    let base = match stage {
                        Some(s) => pool.pf_stage_vram[p].at(s * pool.hot_strides[p]),
                        None => pool.vram_slabs[p].at(pool.vram_slot_byte_offset(p, pool.vram_cache.peek(key).unwrap())),
                    };
                    for (j, i) in probes[key].into_iter().enumerate() {
                        let at = (order.len() * 12 + p * 4 + j) * 4;
                        unsafe { self.compute.dtoh_async(seen.as_mut_ptr().add(at), base + i as u64 * 4, 4).unwrap() };
                    }
                }
                order.push(key);
            };
            hits.iter().for_each(|&k| read(pool, k, None));
            pool.fence_promoted(&self.compute)?;
            promoted.iter().for_each(|&k| read(pool, k, None));
            pool.mark_compute_done(&self.compute)?;
            for (i, wave) in streamed.chunks(PF_WAVE_SLOTS).enumerate() {
                let buf = i % PF_RING_BUFS;
                pool.pf_wait_wave_copy(&self.compute, buf)?;
                wave.iter().enumerate().for_each(|(j, &k)| read(pool, k, Some(buf * PF_WAVE_SLOTS + j)));
                pool.pf_mark_wave_compute_done(&self.compute, buf)?;
                if let Some(next) = streamed.chunks(PF_WAVE_SLOTS).nth(i + PF_RING_BUFS) {
                    pool.pf_copy_wave(buf, next, true, &self.scales)?;
                }
            }
            assert_eq!(order.len(), keys.len());
            self.compute.synchronize()?;
            for (i, &key) in order.iter().enumerate() {
                self.check(key, &seen.as_i32_mut()[i * 12..(i + 1) * 12], "wave");
            }
            Ok(promoted.len())
        }
    }

    fn lcg(seed: &mut u64) -> usize {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as usize
    }

    /// Heavy churn with popularity reshuffled every round and write-backs held up behind a long copy,
    /// so a slot reused or read too early shows wrong bytes.
    #[test]
    fn duplex_swaps_keep_every_expert_intact_under_churn() {
        const LEN: usize = 192 << 10;
        for (name, lens) in [("duplex_uniform", &[LEN][..]), ("duplex_mixed", &[LEN, LEN * 2 / 3])] {
            for duplex in [true, false] {
                let (layers, per_layer) = (4, 40);
                let mut rig = SwapRig::new(name, layers, per_layer, lens, 0.6, 0.75);
                rig.pool.set_duplex_swap(duplex).unwrap();
                assert_eq!(rig.pool.duplex_swap(), duplex);
                let ballast = rig.ctx.alloc_device(64 << 20).unwrap();
                let mut sink = rig.ctx.alloc_pinned(64 << 20).unwrap();
                let (mut seed, mut promoted) = (7u64, 0);
                let mut evicted: Vec<usize> = Vec::new();
                for round in 0..24 {
                    for h in &mut rig.pool.expert_hits {
                        *h = 1 + (lcg(&mut seed) % 50) as u64;
                    }
                    for l in 0..layers {
                        if round % 2 == 0 {
                            let dx = rig.pool.duplex.as_ref().unwrap();
                            let lane = if duplex { &dx.stream } else { &rig.pool.copy_stream };
                            unsafe { lane.dtoh_async(sink.as_mut_ptr(), ballast.ptr(), 64 << 20).unwrap() };
                        }
                        // Ask for what the last layer evicted, while it is still on its way to RAM.
                        let mut active: Vec<usize> =
                            evicted.iter().filter(|&&k| k / per_layer == l).map(|k| k % per_layer).take(10).collect();
                        while active.len() < 20 {
                            let e = lcg(&mut seed) % per_layer;
                            if !active.contains(&e) {
                                active.push(e);
                            }
                        }
                        let before: Vec<bool> = (0..rig.lens.len()).map(|k| rig.pool.vram_cache.peek(k).is_some()).collect();
                        promoted += rig.layer(l, &active).unwrap();
                        evicted = (0..rig.lens.len()).filter(|&k| before[k] && rig.pool.vram_cache.peek(k).is_none()).collect();
                        let held: usize = rig.pool.duplex.as_ref().unwrap().spares.iter().map(|s| s.len()).sum();
                        assert!(held <= 2 * duplex::SPARES && (held > 0) <= duplex);
                    }
                    if round % 6 == 5 {
                        rig.check_all(&format!("{name} duplex={duplex} round {round}"));
                    }
                }
                assert!(promoted > 300, "{promoted} promotions");
                assert_eq!(rig.issued() > 0, duplex);
                assert!(!duplex || rig.issued() >= promoted as u64 * 9 / 10, "{} of {promoted}", rig.issued());
                // Demands by any other path get the whole cache back.
                let all: Vec<usize> = (0..8).collect();
                rig.pool.demand_with_scales(&rig.compute, 0, per_layer, &all, &mut rig.scales).unwrap();
                rig.compute.synchronize().unwrap();
                assert!(rig.pool.duplex.as_ref().unwrap().spares.iter().all(|s| s.is_empty()));
                rig.pool.vram_cache.assert_invariants();
            }
        }
    }

    /// The host gets a pointer to an evicted expert only once its bytes are back in RAM.
    #[test]
    fn host_reads_wait_for_the_write_back() {
        const BALLAST: usize = 256 << 20;
        for duplex in [true, false] {
            let mut rig = SwapRig::new("swap_host", 2, 48, &[192 << 10], 0.5, 0.75);
            rig.pool.set_duplex_swap(duplex).unwrap();
            let ballast = rig.ctx.alloc_device(BALLAST).unwrap();
            let mut sink = rig.ctx.alloc_pinned(BALLAST).unwrap();
            let mut reads = 0;
            for round in 0..6 {
                rig.pool.expert_hits.iter_mut().enumerate().for_each(|(k, h)| *h = 1 + ((k * 7 + round * 5) % 11) as u64);
                let keys: Vec<usize> = (0..20).map(|e| (round % 2) * 48 + (e * 2 + round) % 48).collect();
                let before: Vec<usize> = (0..96).filter(|&k| rig.pool.vram_cache.peek(k).is_some()).collect();
                let (_, misses) = rig.pool.prepare_exclusive_demand(&rig.compute, &keys, &mut rig.scales).unwrap();
                let lane = if duplex { &rig.pool.duplex.as_ref().unwrap().stream } else { &rig.pool.copy_stream };
                unsafe { lane.dtoh_async(sink.as_mut_ptr(), ballast.ptr(), BALLAST).unwrap() };
                rig.pool.start_exclusive_promote(&misses, 4, 1, &mut rig.scales).unwrap();
                for k in before.into_iter().filter(|&k| rig.pool.vram_cache.peek(k).is_none()).collect::<Vec<_>>() {
                    let (ptrs, _) = rig.pool.ram_expert_ptrs(k).unwrap();
                    for (p, ptr) in ptrs.into_iter().enumerate() {
                        let words = unsafe { std::slice::from_raw_parts(ptr, rig.lens[k] / 4) };
                        let bad = words.iter().enumerate().position(|(i, &w)| w != SwapRig::word(k, p, i));
                        assert_eq!(bad, None, "duplex={duplex}: host read of expert {k} matrix {p}");
                    }
                    reads += 1;
                }
                rig.pool.fence_promoted(&rig.compute).unwrap();
                rig.pool.mark_compute_done(&rig.compute).unwrap();
                rig.check_all("host reads");
            }
            assert!(reads >= 12, "{reads} host reads");
        }
    }

    /// Fail every step of a batch of swaps in turn. No expert may be lost, and the layer must run
    /// right afterwards.
    #[test]
    fn a_failed_swap_loses_no_expert() {
        for duplex in [true, false] {
            let mut rig = SwapRig::new("swap_fault", 2, 48, &[96 << 10], 0.5, 0.75);
            rig.pool.set_duplex_swap(duplex).unwrap();
            let mut seed = 3u64;
            let mut failures = 0;
            for step in 0..64 {
                for h in &mut rig.pool.expert_hits {
                    *h = 1 + (lcg(&mut seed) % 50) as u64;
                }
                let active: Vec<usize> = (0..16).map(|i| (i * 3 + step) % 48).collect();
                rig.pool.fault_in.set(Some(step % 32));
                let failed = rig.layer(step % 2, &active);
                rig.pool.fault_in.set(None);
                if let Err(e) = failed {
                    assert!(e.to_string().contains("test fault"), "{e}");
                    failures += 1;
                    rig.check_all(&format!("duplex={duplex} step {step}"));
                }
                rig.layer(step % 2, &active).unwrap();
                rig.check_all(&format!("duplex={duplex} after step {step}"));
            }
            assert!(failures > 40, "{failures} injected failures");
            // A stream that cannot be drained closes the pool, staging included.
            rig.pool.copy_stream_poisoned = true;
            assert!(rig.layer(0, &[0, 1]).is_err());
            assert!(rig.pool.pf_copy_wave(0, &[], true, &rig.scales).is_err());
            assert!(rig.pool.finish_exclusive_promote(&rig.compute, &[], 1, 1, &mut rig.scales).is_err());
        }
    }

    /// Without room to keep spares, promotions still go through on the copy stream alone.
    #[test]
    fn tight_ram_falls_back_to_single_stream_swaps() {
        let mut rig = SwapRig::new("swap_tight", 2, 48, &[96 << 10], 0.5, 0.7);
        let free = rig.pool.ram_cache.buckets[0].cache.free_slots();
        assert!((1..=duplex::MIN_FREE_RAM).contains(&free), "{free} free RAM slots");
        assert!(rig.pool.duplex_swap());
        let (mut seed, mut promoted) = (5u64, 0);
        for round in 0..40 {
            for h in &mut rig.pool.expert_hits {
                *h = 1 + (lcg(&mut seed) % 50) as u64;
            }
            let active: Vec<usize> = (0..12).map(|i| (i * 4 + round) % 48).collect();
            promoted += rig.layer(round % 2, &active).unwrap();
        }
        assert!(promoted > 40, "{promoted} promotions");
        assert_eq!(rig.issued(), 0);
        rig.check_all("tight RAM");

        // A demand for every slot takes the spares back.
        let mut rig = SwapRig::new("swap_full", 2, 48, &[96 << 10], 0.68, 0.8);
        assert_eq!(rig.pool.vram_slots(), 49);
        rig.pool.expert_hits.iter_mut().enumerate().for_each(|(k, h)| *h = (k % 7) as u64);
        rig.layer(0, &(0..30).collect::<Vec<_>>()).unwrap();
        assert!(rig.pool.duplex.as_ref().unwrap().holds_spares());
        rig.pool.vram_cache.release();
        assert_eq!(rig.pool.vram_cache.free_or_evictable_capacity(), 49 - duplex::SPARES);
        rig.layer(1, &(0..48).collect::<Vec<_>>()).unwrap();
        rig.check_all("full layer");
    }

    /// When `spares` starts empty and only 1–2 unleased VRAM slots are colder than an incoming hot
    /// expert, `ready_spares` drains those slots into `spares`; `reserve_swap` must still pop a
    /// spare to promote the key (never stranding spares or leaving GPU `dev_map` stale).
    #[test]
    fn duplex_promotes_when_only_one_or_two_colder_slots_exist() {
        for colder_count in [1usize, 2] {
            let mut rig = SwapRig::new(&format!("swap_few_colder_{colder_count}"), 2, 48, &[96 << 10], 0.5, 0.75);
            rig.pool.set_duplex_swap(true).unwrap();
            assert!(rig.pool.ram_cache.buckets[0].cache.free_slots() > duplex::MIN_FREE_RAM);
            assert!(rig.pool.duplex.as_ref().unwrap().spares[0].is_empty());

            // Pick one RAM-only expert to promote; mark every resident VRAM expert hotter except `colder_count`.
            let vram_keys: Vec<usize> = (0..96).filter(|&k| rig.pool.vram_cache.peek(k).is_some()).collect();
            let hot_ram_key = (0..96).find(|&k| rig.pool.vram_cache.peek(k).is_none()).unwrap();
            rig.pool.expert_hits.fill(100);
            for &k in vram_keys.iter().take(colder_count) {
                rig.pool.expert_hits[k] = 1;
            }
            rig.pool.expert_hits[hot_ram_key] = 50;

            let (hits, misses) = rig.pool.prepare_exclusive_demand(&rig.compute, &[hot_ram_key], &mut rig.scales).unwrap();
            assert!(hits.is_empty());
            assert_eq!(misses, vec![hot_ram_key]);
            // `prepare_exclusive_demand` bumped `hot_ram_key` from 50 to 51 (`1 < 51 < 100`).
            let (promoted, streamed) =
                rig.pool.finish_exclusive_promote(&rig.compute, &misses, 4, 2, &mut rig.scales).unwrap();
            rig.compute.synchronize().unwrap();

            assert_eq!(promoted, vec![hot_ram_key], "colder_count={colder_count}: key must promote into freed spare");
            assert!(streamed.is_empty(), "colder_count={colder_count}: key must not fall back to streaming");
            assert_eq!(
                rig.pool.duplex.as_ref().unwrap().spares[0].len(),
                colder_count - 1,
                "colder_count={colder_count}: unexpected spare count"
            );
            assert!(!rig.pool.dev_map_dirty, "colder_count={colder_count}: dev_map must be flushed");

            // Read GPU `dev_map` back and verify it matches `vram_cache` / `ram_cache` identically.
            let n = rig.pool.vram_cache.map_slice().len();
            let mut gpu_map = vec![0i32; n];
            unsafe {
                rig.compute
                    .dtoh_async(gpu_map.as_mut_ptr() as *mut u8, rig.pool.dev_map.ptr(), n * std::mem::size_of::<i32>())
                    .unwrap();
            }
            rig.compute.synchronize().unwrap();
            for k in 0..n {
                let expected = match rig.pool.vram_cache.peek(k) {
                    Some(slot) => slot as i32,
                    None if rig.pool.ram_cache.peek(k).is_some() => -2,
                    None => -1,
                };
                assert_eq!(gpu_map[k], expected, "colder_count={colder_count}: stale GPU dev_map at expert {k}");
            }
            rig.check_all(&format!("few_colder_{colder_count}"));
        }
    }

    /// Promotion swaps of Ornith-sized experts (3.5 MB) on one stream and on two.
    #[test]
    #[ignore = "3090 timing"]
    fn duplex_swap_bench() {
        let mut rig = SwapRig::new("swap_bench", 2, 80, &[3072 * 1024 * 3 / 8], 0.5, 0.75);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for n in [1, 2, 4, 8] {
            let mut row = format!("{n} promotions:");
            for duplex in [false, true] {
                rig.pool.set_duplex_swap(duplex).unwrap();
                let (mut ready, mut drained) = (Vec::new(), Vec::new());
                for round in 0..40 {
                    let l = round % 2;
                    let keys: Vec<usize> =
                        (l * 80..(l + 1) * 80).filter(|&k| rig.pool.vram_cache.peek(k).is_none()).take(n).collect();
                    rig.pool.expert_hits.iter_mut().for_each(|h| *h = 1);
                    keys.iter().for_each(|&k| rig.pool.expert_hits[k] = 9);
                    let (_, misses) = rig.pool.prepare_exclusive_demand(&rig.compute, &keys, &mut rig.scales).unwrap();
                    let t = std::time::Instant::now();
                    let (promoted, _) = rig.pool.start_exclusive_promote(&misses, n, 1, &mut rig.scales).unwrap();
                    rig.pool.copy_done.synchronize().unwrap();
                    let up = t.elapsed();
                    rig.pool.drain_copies().unwrap();
                    assert_eq!(promoted.len(), n);
                    // The first round also fills the spares.
                    if round >= 4 {
                        ready.push(up.as_secs_f64() * 1e6);
                        drained.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                }
                let (ready, drained) = (median(ready), median(drained));
                row += &format!("  {} streams: ready {ready:.0} us, drained {drained:.0} us", 1 + duplex as usize);
            }
            println!("{row}");
        }
    }
}
