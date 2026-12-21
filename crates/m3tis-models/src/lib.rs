//! Clean-room model implementations for M3TiS (`sm_86` CUDA + 3-tier MoE streaming).

pub mod akv;
pub mod dense_rope;
pub mod dflash2;
pub mod dflash_gen;
pub mod dice;
pub mod engine;
pub mod ernie55;
pub(crate) mod fs_private;
pub mod glm53;
pub mod hybridspec;
pub mod inkling2;
pub mod inkling2_dspark;
mod inkling2_exl3;
pub mod mistral5;
pub mod muse_glimmer;
pub mod ngram_index;
mod pack_identity;
pub mod prefix_disk;
pub mod qwen35_moe;
pub mod qwen4_exp;
pub mod vision;
pub mod weight_cache;
pub mod weight_patch;
mod wsp_probe;

/// Synchronization state guarding a reusable pinned host staging buffer across async `htod_async` calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StagingFence {
    Idle,
    Event,
    Poisoned(m3tis_cuda::CuResult),
}

impl StagingFence {
    /// Wait until any prior async `htod_async` reading the guarded pinned host buffer has finished.
    pub(crate) fn wait_idle(&mut self, ev: &m3tis_cuda::Event) -> m3tis_cuda::Result<()> {
        match *self {
            StagingFence::Idle => Ok(()),
            StagingFence::Event => {
                ev.synchronize()?;
                *self = StagingFence::Idle;
                Ok(())
            }
            StagingFence::Poisoned(code) => Err(m3tis_cuda::CudaError {
                op: "staging_fence",
                code,
                msg: "pinned staging buffer poisoned after failed stream sync".to_string(),
            }),
        }
    }

    /// Record `ev` on `stream` after at least one `htod_async` has been enqueued.
    /// If any subsequent staging step or `ev.record` fails, immediately drains `stream` so the
    /// pinned buffer is either proven finished (`Idle`) or permanently fenced off (`Poisoned`).
    pub(crate) fn record_after_enqueue(
        &mut self,
        stream: &m3tis_cuda::Stream,
        ev: &m3tis_cuda::Event,
        stage_tail: m3tis_cuda::Result<()>,
    ) -> m3tis_cuda::Result<()> {
        match stage_tail.and_then(|()| ev.record(stream)) {
            Ok(()) => {
                *self = StagingFence::Event;
                Ok(())
            }
            Err(e) => {
                if let Err(sync_err) = stream.synchronize() {
                    *self = StagingFence::Poisoned(sync_err.code);
                } else {
                    *self = StagingFence::Idle;
                }
                Err(e)
            }
        }
    }
}

/// Exact 6-gram suffix lookup over recent prompt and generated history (`history` + `cur_tok`).
/// Returns `Some(drafts)` (up to `want_d` tokens) on an exact match with at least 2 continuation
/// tokens, avoiding a GPU drafter pass during code edits, quotes, and repetitive spans.
pub(crate) fn propose_ngram_copy(history: &[i32], cur_tok: i32, want_d: usize) -> Option<Vec<i32>> {
    const NGRAM: usize = 6;
    if want_d < 2 || history.len() < NGRAM + 2 {
        return None;
    }
    let tail = &history[history.len() - (NGRAM - 1)..];
    let end_limit = history.len() - 2; // need at least 2 continuation tokens after match
    let scan_lo = end_limit.saturating_sub(16_384).max(NGRAM - 1);
    for j in (scan_lo..end_limit).rev() {
        if history[j] == cur_tok && &history[j + 1 - NGRAM..j] == tail {
            let take = want_d.min(history.len() - (j + 1));
            if take >= 2 {
                return Some(history[j + 1..j + 1 + take].to_vec());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::propose_ngram_copy;

    #[test]
    fn ngram_copy_matches_most_recent_span() {
        let mut hist = vec![10, 20, 30, 40, 50, 60, 101, 102, 103, 999];
        hist.extend_from_slice(&[10, 20, 30, 40, 50, 60, 201, 202, 203, 204, 888]);
        hist.extend_from_slice(&[10, 20, 30, 40, 50]);
        assert_eq!(
            propose_ngram_copy(&hist, 60, 3),
            Some(vec![201, 202, 203])
        );
        assert_eq!(
            propose_ngram_copy(&hist, 60, 7),
            Some(vec![201, 202, 203, 204, 888, 10, 20])
        );
    }

    #[test]
    fn ngram_copy_rejects_short_continuation_and_small_want() {
        let hist = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
        assert_eq!(propose_ngram_copy(&hist, 6, 1), None);
        assert_eq!(propose_ngram_copy(&hist, 99, 5), None);
        assert_eq!(propose_ngram_copy(&[1, 2, 3, 4, 5, 6, 7], 6, 4), None);
        // Exact 6-gram [1, 2, 1, 2, 1, 2] at indices 1..=6 has only 1 continuation token left -> None
        let one_cont = vec![99, 1, 2, 1, 2, 1, 2, 1];
        assert_eq!(propose_ngram_copy(&one_cont, 2, 4), None);
    }
}
