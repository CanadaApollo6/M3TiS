//! Personal M3TiS ACP coding-agent harness (`m3tis acp` + `m3tis tool`).
//!
//! Combines three complementary patterns tailored for local M3TiS models on a single GPU:
//! - Explicit `read_file` / `edit_file` / `write_file` tools with native ACP diff output.
//! - Omnara-style CLI code mode: MCP servers live behind a per-session Unix socket
//!   (`$M3TIS_TOOL_SOCK`) owned by `m3tis acp`, keeping MCP schemas out of the LLM prompt
//!   prefix while letting `bash` pipe `m3tis-tool search|schema|call` with `jq`/`rg`/etc.
//! - Optional persistent Python/IPython REPL (`python` tool) sharing the same tool socket,
//!   toggleable per session via ACP config options (`bash` / `python` / `both`).

pub mod acp;
pub mod agent;
pub mod daemon;
pub mod harness;
pub mod llm;
pub mod loop_guard;
pub mod mcp_hub;
pub mod repl;
pub mod subagent;
pub mod tool_cli;
pub mod tools;

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Optional architecture-aware serving preflight hook supplied by `m3tis-cli`.
/// Receives `(checkpoint_dir, effective_serve_args)` matching the exact args `m3tis serve` would get.
pub type PreflightTargetFn = Arc<dyn Fn(&Path, &[String]) -> Result<(), String> + Send + Sync>;

/// Metadata about an M3TiS catalog model passed in from `m3tis-cli`.
#[derive(Debug, Clone)]
pub struct CatalogModelInfo {
    pub id: String,
    pub display_name: String,
    pub default_preset: String,
    pub default_max_ctx: usize,
    pub default_thinking: bool,
    pub supports_vision: bool,
    pub max_output_tokens: usize,
    pub on_disk: bool,
    pub local_dir: Option<PathBuf>,
    pub ark_gdn_dir: Option<PathBuf>,
}

/// Runtime options for `m3tis acp`.
#[derive(Clone)]
pub struct AcpConfig {
    /// Target `m3tis serve` base URL (e.g. `http://127.0.0.1:8080`).
    pub server_url: String,
    /// Optional explicit initial model ID.
    pub default_model: Option<String>,
    /// Optional explicit preset override (`exact|balanced|turbo|ludicrous|warp`).
    pub default_preset: Option<String>,
    /// Optional explicit Ark-GDN adapter directory override.
    pub ark_gdn_dir: Option<PathBuf>,
    /// Extra CLI flags forwarded to `m3tis serve` when spawning a managed daemon.
    pub extra_serve_args: Vec<String>,
    /// Path to the `m3tis` executable (used to spawn `m3tis serve` and `m3tis-tool` shims).
    pub m3tis_bin: PathBuf,
    /// Catalog entries + on-disk discovery supplied by `m3tis-cli`.
    pub catalog: Vec<CatalogModelInfo>,
    /// Optional serving-path prerequisite validator run before stopping a healthy daemon (S7).
    pub preflight_target: Option<PreflightTargetFn>,
    /// If true, never spawn or swap `m3tis serve`; only attach to `server_url`.
    pub no_spawn: bool,
    /// If true, stop any `m3tis serve` child spawned by this process on exit.
    pub stop_on_exit: bool,
    /// Directory for managed daemon metadata + serve logs (defaults to `~/.cache/m3tis`).
    pub state_dir: PathBuf,
    /// Default code execution runtime (`bash`, `python`, or `both`).
    pub default_runtime: RuntimeMode,
    /// Default permission mode (`code`, `ask`, or `yolo`).
    pub default_mode: PermissionMode,
    /// Optional HTTP request timeout per LLM call (seconds).
    pub llm_timeout_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeMode {
    Bash,
    Python,
    Both,
}

impl RuntimeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Python => "python",
            Self::Both => "both",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bash" => Some(Self::Bash),
            "python" | "ipython" | "repl" => Some(Self::Python),
            "both" => Some(Self::Both),
            _ => None,
        }
    }

    pub fn has_bash(self) -> bool {
        matches!(self, Self::Bash | Self::Both)
    }

    pub fn has_python(self) -> bool {
        matches!(self, Self::Python | Self::Both)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionMode {
    /// Auto-approve local workspace edits, bash, and python; ask for edits outside cwd and MCP calls.
    Code,
    /// Ask permission before edits, writes, bash, python, and MCP calls.
    Ask,
    /// Auto-approve all local tools and MCP calls.
    Yolo,
}

impl PermissionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Ask => "ask",
            Self::Yolo => "yolo",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "code" | "default" => Some(Self::Code),
            "ask" => Some(Self::Ask),
            "yolo" | "auto" | "bypass" => Some(Self::Yolo),
            _ => None,
        }
    }
}

/// Entry point for `m3tis acp`. Speaks pure ACP v1 JSON-RPC 2.0 over stdin/stdout.
pub fn run_acp(cfg: AcpConfig) -> Result<(), Box<dyn Error>> {
    agent::run_stdio_agent(cfg)
}

/// Entry point for `m3tis tool ...`. Connects to `$M3TIS_TOOL_SOCK` with zero GPU init.
pub fn run_tool_cli(args: &[String]) -> Result<(), Box<dyn Error>> {
    tool_cli::run(args)
}
