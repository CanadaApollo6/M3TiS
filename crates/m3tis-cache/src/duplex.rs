//! Promotion swaps over both PCIe directions at once.
//!
//! An exclusive pool keeps each expert in VRAM or in RAM, so promoting one means writing another
//! back. On one stream the write-back has to finish before the upload may overwrite its slot. Here
//! the upload goes to a spare slot instead while the victim drains on a stream of its own, and the
//! victim's slot becomes the next spare:
//!
//! ```text
//! d2h stream    victim 1 ──► RAM    victim 2 ──► RAM    victim 3 ──► RAM
//! copy stream   key 1 ──► spare A   key 2 ──► spare B   key 3 ──► slot of victim 1
//! ```
//!
//! Every write-back is numbered. A spare VRAM slot and a RAM slot each remember the last write-back
//! that touched them. Nothing overwrites the one or reads the other before it has landed.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::Arc;

use m3tis_cuda::{CudaContext, CudaError, Event, Stream};

/// Spare slots per VRAM partition. One already lets every upload overlap a write-back. The second
/// keeps uploads going when a write-back is the slower of the two.
pub(crate) const SPARES: usize = 2;
/// Smallest VRAM partition that gives up slots for spares.
pub(crate) const MIN_CLASS_SLOTS: usize = 32;
/// Free RAM slots that must remain after a spare took one. A swap needs one until its batch ends.
pub(crate) const MIN_FREE_RAM: usize = 4;

const EVENTS: usize = 64;

/// The stream a write-back runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lane {
    /// The copy stream, in order with the uploads.
    Copy = 0,
    /// The write-back stream.
    D2h = 1,
}

/// The `n`-th write-back of a lane. `NONE` has always landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WriteBack {
    lane: Lane,
    n: u64,
}

impl WriteBack {
    pub(crate) const NONE: Self = Self { lane: Lane::Copy, n: 0 };
}

/// An empty VRAM slot, free to overwrite once `drained` has landed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Spare {
    pub slot: usize,
    pub drained: WriteBack,
}

/// `events[n % EVENTS]` marks write-back `n`. A reused event marks a later write-back on the same
/// in-order stream, so waiting for it covers `n` too.
struct Marks {
    events: Vec<Event>,
    issued: u64,
    /// The host knows that every write-back up to here has landed.
    landed: Cell<u64>,
}

impl Marks {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self, CudaError> {
        let events = (0..EVENTS).map(|_| ctx.event()).collect::<Result<_, _>>()?;
        Ok(Self { events, issued: 0, landed: Cell::new(0) })
    }

    fn event(&self, n: u64) -> &Event {
        &self.events[n as usize % EVENTS]
    }
}

pub(crate) struct DuplexSwap {
    /// Slots are interchangeable, so spares can stand in for victims.
    pub able: bool,
    pub on: bool,
    pub stream: Stream,
    lanes: [Marks; 2],
    /// The copy stream already waits for every [`Lane::D2h`] write-back up to here.
    ordered: u64,
    /// Last write-back into each RAM slot.
    ram: Vec<WriteBack>,
    /// Oldest first, by VRAM partition.
    pub spares: Vec<VecDeque<Spare>>,
}

impl DuplexSwap {
    pub fn new(
        ctx: &Arc<CudaContext>,
        ram_slots: usize,
        partitions: usize,
        able: bool,
        on: bool,
    ) -> Result<Self, CudaError> {
        Ok(Self {
            able,
            on: able && on,
            stream: ctx.stream()?,
            lanes: [Marks::new(ctx)?, Marks::new(ctx)?],
            ordered: 0,
            ram: vec![WriteBack::NONE; ram_slots],
            spares: vec![VecDeque::new(); partitions],
        })
    }

    /// Number the write-back just queued into `ram_slot`.
    pub fn record(&mut self, lane: Lane, copy_stream: &Stream, ram_slot: usize) -> Result<WriteBack, CudaError> {
        let marks = &mut self.lanes[lane as usize];
        let n = marks.issued + 1;
        marks.event(n).record(if lane == Lane::Copy { copy_stream } else { &self.stream })?;
        marks.issued = n;
        self.ram[ram_slot] = WriteBack { lane, n };
        Ok(self.ram[ram_slot])
    }

    pub fn last_into(&self, ram_slot: usize) -> WriteBack {
        self.ram[ram_slot]
    }

    /// Make later work on the copy stream wait for `w`.
    pub fn order_after(&mut self, copy_stream: &Stream, w: WriteBack) -> Result<(), CudaError> {
        let marks = &self.lanes[w.lane as usize];
        if w.lane == Lane::D2h && w.n > marks.landed.get().max(self.ordered) {
            copy_stream.wait(marks.event(w.n))?;
            self.ordered = w.n;
        }
        Ok(())
    }

    /// Block until `w` has landed.
    pub fn host_wait(&self, w: WriteBack) -> Result<(), CudaError> {
        let marks = &self.lanes[w.lane as usize];
        if w.n > marks.landed.get() {
            marks.event(w.n).synchronize()?;
            marks.landed.set(w.n);
        }
        Ok(())
    }

    /// Block until every write-back on [`Lane::D2h`] has landed.
    pub fn drain(&self) -> Result<(), CudaError> {
        let marks = &self.lanes[Lane::D2h as usize];
        self.stream.synchronize()?;
        marks.landed.set(marks.issued);
        Ok(())
    }

    pub fn in_flight(&self) -> bool {
        let marks = &self.lanes[Lane::D2h as usize];
        marks.landed.get() < marks.issued
    }

    #[cfg(test)]
    pub fn issued(&self, lane: Lane) -> u64 {
        self.lanes[lane as usize].issued
    }

    pub fn holds_spares(&self) -> bool {
        self.spares.iter().any(|s| !s.is_empty())
    }
}

impl Drop for DuplexSwap {
    fn drop(&mut self) {
        // The pool frees the slabs next.
        let _ = self.stream.synchronize();
    }
}
