//! Decode reuses the least recently used slot in the requesting layer. A wide prefill
//! can borrow more slots for one layer. Subsequent layers reclaim those slots first.
use crate::Slot;
use std::cmp::Reverse;
use std::collections::BTreeSet;

pub(super) struct LayerLru {
    experts_per_layer: usize,
    decode_width: usize,
    quota: Vec<usize>,
    pub(super) pin_first: bool,
    order: Vec<BTreeSet<(u64, usize)>>,
    stamp: Vec<u64>,
    clock: u64,
}

impl LayerLru {
    pub fn new(
        counts: &[usize],
        experts_per_layer: usize,
        capacity: usize,
        pin_first: bool,
        decode_width: usize,
    ) -> Self {
        let pinned = if pin_first { counts[0] } else { 0 };
        let others = counts.iter().sum::<usize>() - pinned;
        let quota = counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                if pin_first && i == 0 {
                    pinned
                } else {
                    (capacity - pinned) * count / others.max(1)
                }
            })
            .collect();
        Self {
            experts_per_layer,
            decode_width,
            quota,
            pin_first,
            order: vec![BTreeSet::new(); counts.len()],
            stamp: vec![0; capacity],
            clock: 0,
        }
    }

    pub fn clear(&mut self) {
        self.order.iter_mut().for_each(BTreeSet::clear);
        self.stamp.fill(0);
        self.clock = 0;
    }

    pub fn remove(&mut self, key: usize, slot: usize) {
        self.order[key / self.experts_per_layer].remove(&(self.stamp[slot], slot));
        self.stamp[slot] = 0;
    }

    pub fn touch(&mut self, key: usize, slot: usize) {
        let layer = &mut self.order[key / self.experts_per_layer];
        layer.remove(&(self.stamp[slot], slot));
        self.clock += 1;
        self.stamp[slot] = self.clock;
        layer.insert((self.clock, slot));
    }

    pub fn pinned_count(&self) -> usize {
        if self.pin_first {
            self.order[0].len()
        } else {
            0
        }
    }

    pub fn victim(&self, key: usize, demand: usize, slots: &[Slot]) -> Option<usize> {
        let layer = key / self.experts_per_layer;
        let oldest = |i: usize| {
            self.order[i]
                .iter()
                .copied()
                .find(|&(_, s)| !slots[s].leased && !slots[s].reading)
        };
        let local = if self.pin_first && layer == 0 {
            None
        } else {
            oldest(layer)
        };
        if demand <= self.decode_width
            && self.order[layer].len() >= self.quota[layer]
            && local.is_some()
        {
            return local.map(|(_, slot)| slot);
        }
        // Borrow from the layer furthest over its share. Break ties by recency. Leases
        // cover the entire current demand, including the tickets awaiting a transfer.
        self.order
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != layer && !(self.pin_first && *i == 0))
            .filter_map(|(i, entries)| {
                let (age, slot) = oldest(i)?;
                Some((
                    entries.len() as isize - self.quota[i] as isize,
                    Reverse(age),
                    slot,
                ))
            })
            .max()
            .map(|(_, _, slot)| slot)
            .or_else(|| local.map(|(_, slot)| slot))
    }
}

#[cfg(test)]
mod tests {
    use super::LayerLru;
    use crate::{EvictionPolicy, SlotCache};

    fn request(cache: &mut SlotCache, keys: &[usize]) {
        cache.release();
        cache.protect(keys).unwrap();
        for &key in keys {
            if let Some(ticket) = cache.reserve(key, false).unwrap() {
                cache.publish(ticket).unwrap();
            }
        }
        assert!(keys.iter().all(|&k| cache.peek(k).is_some()));
    }

    #[test]
    fn pinned_layer_survives_wide_borrows_and_decode_respects_recency() {
        let mut c = SlotCache::new(12, 8, EvictionPolicy::PlainClock);
        c.layer_lru = Some(LayerLru::new(&[4; 3], 4, 8, true, 1));
        for keys in [
            &[0, 1, 2, 3][..],
            &[4, 5, 6, 7],
            &[8, 9, 10, 11],
            &[4],
            &[5],
            &[4],
            &[6],
        ] {
            request(&mut c, keys);
        }
        assert!(c.peek(4).is_some());
        assert!(c.peek(5).is_none());
        assert!(c.peek(6).is_some());
        assert!((0..4).all(|k| c.peek(k).is_some()));
        assert_eq!(c.protected_count(), 4);
    }

    #[test]
    fn reading_and_leased_slots_are_excluded_and_abort_releases_ownership() {
        let mut c = SlotCache::new(6, 2, EvictionPolicy::PlainClock);
        c.layer_lru = Some(LayerLru::new(&[3; 2], 3, 2, false, 1));
        let pending = c.reserve(0, true).unwrap().unwrap();
        request(&mut c, &[3]);
        assert_eq!(c.reserve(4, true).unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
        c.abort(pending).unwrap();
        request(&mut c, &[3, 4]);
        assert!(c.publish(pending).is_err());
        c.clear_entries_keep_freq();
        request(&mut c, &[1, 2]);
        assert!(c.peek(4).is_none());
    }
}
