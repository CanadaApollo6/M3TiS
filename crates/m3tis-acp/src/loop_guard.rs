//! Canonical tool-loop repetition and alternating `A-B-A-B` cycle guard.
//!
//! Inspired by `lxe/inference-optimization`'s `agent-tool-loop-repetition-mitigations`,
//! extended to detect alternating 2-call cycles across distinct canonical tool signatures.

use std::collections::VecDeque;

use serde_json::Value;

const HISTORY_CAP: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopAdvisory {
    IdenticalRepeat {
        tool_name: String,
        count: usize,
        message: String,
    },
    AlternatingCycle {
        tool_a: String,
        tool_b: String,
        cycles: usize,
        message: String,
    },
}

impl LoopAdvisory {
    pub fn message(&self) -> &str {
        match self {
            Self::IdenticalRepeat { message, .. } => message,
            Self::AlternatingCycle { message, .. } => message,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ToolLoopGuard {
    last_sig: Option<String>,
    consecutive_count: usize,
    alt_run_len: usize,
    history: VecDeque<(String, String)>,
}

impl ToolLoopGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.last_sig = None;
        self.consecutive_count = 0;
        self.alt_run_len = 0;
        self.history.clear();
    }

    pub fn record(&mut self, tool_name: &str, normalized_args: &Value) -> Option<LoopAdvisory> {
        let sig = canonicalize_tool_signature(tool_name, normalized_args);

        if self.last_sig.as_deref() == Some(sig.as_str()) {
            self.consecutive_count += 1;
        } else {
            self.last_sig = Some(sig.clone());
            self.consecutive_count = 1;
        }

        if self.history.len() == HISTORY_CAP {
            self.history.pop_front();
        }
        self.history.push_back((tool_name.to_owned(), sig));

        if self.consecutive_count > 1 {
            self.alt_run_len = 1;
            if is_identical_repeat_threshold(self.consecutive_count) {
                let count = self.consecutive_count;
                let message = format!(
                    "[Loop guard advisory: you called {tool_name} {count} times in a row with identical arguments. Stop repeating the same call, inspect the previous output, and try a different approach.]"
                );
                return Some(LoopAdvisory::IdenticalRepeat {
                    tool_name: tool_name.to_owned(),
                    count,
                    message,
                });
            }
            return None;
        }

        // Track trailing alternating `A, B, A, B, ...` run length across the history cap so
        // cycle thresholds past `HISTORY_CAP / 2` (cycles 9, 11, ...) still fire accurately.
        let n = self.history.len();
        if n >= 2 && self.history[n - 1].1 != self.history[n - 2].1 {
            if self.alt_run_len >= 2 && n >= 3 && self.history[n - 1].1 == self.history[n - 3].1 {
                self.alt_run_len += 1;
            } else {
                self.alt_run_len = 2;
            }
        } else {
            self.alt_run_len = 1;
        }

        if self.alt_run_len >= 4 && self.alt_run_len % 2 == 0 {
            let cycles = self.alt_run_len / 2;
            if is_alternating_cycle_threshold(cycles) {
                let tool_a = self.history[n - 2].0.clone();
                let tool_b = self.history[n - 1].0.clone();
                let message = if tool_a == tool_b {
                    format!(
                        "[Loop guard advisory: you alternated between two distinct {tool_a} calls for {cycles} cycles without breaking the loop. Summarize what changed, inspect the error or state, and try a different approach.]"
                    )
                } else {
                    format!(
                        "[Loop guard advisory: you alternated between {tool_a} and {tool_b} for {cycles} cycles without breaking the loop. Summarize what changed, inspect the error or state, and try a different approach.]"
                    )
                };
                return Some(LoopAdvisory::AlternatingCycle {
                    tool_a,
                    tool_b,
                    cycles,
                    message,
                });
            }
        }

        None
    }
}

pub fn canonicalize_tool_signature(tool_name: &str, args: &Value) -> String {
    let mut out = String::with_capacity(tool_name.len() + 16);
    out.push_str(tool_name);
    out.push(':');
    write_canonical_json(&mut out, args);
    out
}

fn is_identical_repeat_threshold(count: usize) -> bool {
    matches!(count, 3 | 5 | 8) || (count > 8 && (count - 8) % 3 == 0)
}

fn is_alternating_cycle_threshold(cycles: usize) -> bool {
    matches!(cycles, 2 | 3 | 5) || (cycles > 5 && (cycles - 5) % 2 == 0)
}

fn write_canonical_json(out: &mut String, value: &Value) {
    match value {
        Value::Object(map) => {
            // Sort explicitly so canonicalization stays deterministic even if another crate
            // enables `serde_json/preserve_order` via Cargo feature unification.
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            out.push('{');
            for (idx, key) in keys.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).expect("string JSON encoding"));
                out.push(':');
                write_canonical_json(out, &map[key]);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(out, item);
            }
            out.push(']');
        }
        scalar => {
            out.push_str(&serde_json::to_string(scalar).expect("scalar JSON encoding"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonicalize_sorts_nested_object_keys_and_preserves_array_order() {
        let a = json!({
            "b": 2,
            "a": {"z": true, "y": [1, {"d": 4, "c": 3}]},
        });
        let b = json!({
            "a": {"y": [1, {"c": 3, "d": 4}], "z": true},
            "b": 2,
        });
        assert_eq!(
            canonicalize_tool_signature("bash", &a),
            canonicalize_tool_signature("bash", &b)
        );
        assert_ne!(
            canonicalize_tool_signature("bash", &json!([1, 2])),
            canonicalize_tool_signature("bash", &json!([2, 1]))
        );
        assert_ne!(
            canonicalize_tool_signature("bash", &a),
            canonicalize_tool_signature("python", &b)
        );
    }

    #[test]
    fn identical_repeat_fires_on_expected_counts_and_resets_on_change() {
        let mut guard = ToolLoopGuard::new();
        let mut fired = Vec::new();
        for i in 1..=15 {
            let args = if i % 2 == 0 {
                json!({"b": 2, "a": 1})
            } else {
                json!({"a": 1, "b": 2})
            };
            if let Some(adv) = guard.record("read_file", &args) {
                match adv {
                    LoopAdvisory::IdenticalRepeat {
                        tool_name,
                        count,
                        message,
                    } => {
                        assert_eq!(tool_name, "read_file");
                        assert!(message.starts_with("[Loop guard advisory:"));
                        fired.push(count);
                    }
                    other => panic!("expected IdenticalRepeat, got {other:?}"),
                }
            }
        }
        assert_eq!(fired, vec![3, 5, 8, 11, 14]);

        assert!(guard.record("read_file", &json!({"a": 2})).is_none());
        assert!(guard.record("read_file", &json!({"a": 2})).is_none());
        assert!(matches!(
            guard.record("read_file", &json!({"a": 2})),
            Some(LoopAdvisory::IdenticalRepeat { count: 3, .. })
        ));

        guard.reset();
        assert!(guard.record("read_file", &json!({"a": 2})).is_none());
        assert!(guard.record("read_file", &json!({"a": 2})).is_none());
    }

    #[test]
    fn alternating_cycle_fires_once_per_threshold_including_past_history_cap() {
        let mut guard = ToolLoopGuard::new();
        let mut fired = Vec::new();

        for step in 0..24 {
            let (tool, args) = if step % 2 == 0 {
                ("edit_file", json!({"path": "a.rs"}))
            } else {
                ("bash", json!({"command": "cargo test"}))
            };
            if let Some(adv) = guard.record(tool, &args) {
                match adv {
                    LoopAdvisory::AlternatingCycle {
                        tool_a,
                        tool_b,
                        cycles,
                        message,
                    } => {
                        assert_eq!(tool_a, "edit_file");
                        assert_eq!(tool_b, "bash");
                        assert!(message.starts_with("[Loop guard advisory:"));
                        fired.push(cycles);
                    }
                    other => panic!("expected AlternatingCycle, got {other:?}"),
                }
            }
        }

        // Cycles 2, 3, 5, 7, 9, 11 (24 steps = 12 full cycles).
        assert_eq!(fired, vec![2, 3, 5, 7, 9, 11]);
    }

    #[test]
    fn alternating_same_tool_with_distinct_args_triggers_cycle() {
        let mut guard = ToolLoopGuard::new();
        assert!(guard.record("read_file", &json!({"path": "a.rs"})).is_none());
        assert!(guard.record("read_file", &json!({"path": "b.rs"})).is_none());
        assert!(guard.record("read_file", &json!({"path": "a.rs"})).is_none());
        let adv = guard
            .record("read_file", &json!({"path": "b.rs"}))
            .expect("cycle 2 should fire");
        assert!(matches!(
            adv,
            LoopAdvisory::AlternatingCycle {
                ref tool_a,
                ref tool_b,
                cycles: 2,
                ..
            } if tool_a == "read_file" && tool_b == "read_file"
        ));
        assert!(adv.message().contains("two distinct read_file calls"));
    }

    #[test]
    fn non_alternating_or_broken_cycle_resets_alt_run() {
        let mut guard = ToolLoopGuard::new();
        assert!(guard.record("a", &json!({})).is_none());
        assert!(guard.record("b", &json!({})).is_none());
        assert!(guard.record("b", &json!({})).is_none());
        assert!(guard.record("a", &json!({})).is_none());
        assert!(guard.record("b", &json!({})).is_none());
        assert!(matches!(
            guard.record("a", &json!({})),
            Some(LoopAdvisory::AlternatingCycle {
                ref tool_a,
                ref tool_b,
                cycles: 2,
                ..
            }) if tool_a == "b" && tool_b == "a"
        ));
        // Interjecting a third tool breaks the A-B cycle.
        assert!(guard.record("c", &json!({})).is_none());
        assert!(guard.record("b", &json!({})).is_none());
        assert!(guard.record("a", &json!({})).is_none());
    }
}
