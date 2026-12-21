//! Durable Continual Harness storage, atomic snapshots, rollback, KV-prefix-safe digest,
//! RPC dispatch, and slash-command parsing.
//!
//! Inspired by Prime Agent's Continual Harness (`arXiv:2605.09998`), all mutable goal,
//! progress, memory, prompt, skill, and subagent-blueprint state lives outside the immutable
//! base system prompt so `messages[0]` keeps a stable KV-cache prefix across turns.

use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, File, OpenOptions, Permissions};
use std::io::{ErrorKind, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::fs::{FlockOperation, flock};
use rustix::process::geteuid;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const STATE_FILE_NAME: &str = "state.json";
const LOCK_FILE_NAME: &str = ".lock";
const SNAPSHOTS_DIR_NAME: &str = "snapshots";

const DEFAULT_BLUEPRINT_MAX_ROUNDS: usize = 12;
const MIN_BLUEPRINT_MAX_ROUNDS: usize = 1;
const MAX_BLUEPRINT_MAX_ROUNDS: usize = 24;

const MAX_KEY_CHARS: usize = 128;
const MAX_GOAL_BYTES: usize = 2 * 1024;
const MAX_PROGRESS_NOTES: usize = 16;
const MAX_PROGRESS_NOTE_BYTES: usize = 512;
const MAX_MEMORY_BYTES: usize = 4 * 1024;
const MAX_PROMPT_BYTES: usize = 8 * 1024;
const MAX_SKILL_DESC_BYTES: usize = 512;
const MAX_SKILL_BODY_BYTES: usize = 32 * 1024;
const MAX_BLUEPRINT_PROMPT_BYTES: usize = 8 * 1024;
const MAX_BLUEPRINT_MODEL_BYTES: usize = 256;

const MAX_MEMORIES: usize = 64;
const MAX_PROMPTS: usize = 16;
const MAX_SKILLS: usize = 32;
const MAX_BLUEPRINTS: usize = 16;
const MAX_SNAPSHOTS: usize = 32;

const MAX_DIGEST_BYTES: usize = 4096;
const MAX_DIGEST_PROGRESS_NOTES: usize = 6;
const TRUNCATED_SUFFIX: &str = "\n... [truncated]";

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn default_blueprint_max_rounds() -> usize {
    DEFAULT_BLUEPRINT_MAX_ROUNDS
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HarnessSkill {
    pub name: String,
    pub description: String,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubagentBlueprint {
    pub name: String,
    pub system_prompt: String,
    #[serde(default)]
    pub read_only: bool,
    #[serde(default = "default_blueprint_max_rounds")]
    pub max_rounds: usize,
    #[serde(default)]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct HarnessState {
    pub version: u64,
    #[serde(default)]
    pub goal: Option<String>,
    #[serde(default)]
    pub progress_notes: Vec<String>,
    #[serde(default)]
    pub memories: BTreeMap<String, String>,
    #[serde(default)]
    pub prompts: BTreeMap<String, String>,
    #[serde(default)]
    pub skills: BTreeMap<String, HarnessSkill>,
    #[serde(default)]
    pub blueprints: BTreeMap<String, SubagentBlueprint>,
}

impl HarnessState {
    fn is_empty(&self) -> bool {
        self.goal.is_none()
            && self.progress_notes.is_empty()
            && self.memories.is_empty()
            && self.prompts.is_empty()
            && self.skills.is_empty()
            && self.blueprints.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct ContinualHarness {
    storage_dir: PathBuf,
    state: HarnessState,
}

impl ContinualHarness {
    pub fn open(state_dir: &Path, workspace_cwd: &Path) -> Result<Self, String> {
        let canonical =
            fs::canonicalize(workspace_cwd).unwrap_or_else(|_| workspace_cwd.to_path_buf());
        let workspace_hash = double_fnv1a_hex(canonical.as_os_str().as_bytes());
        let harness_root = state_dir.join("harness");
        let storage_dir = harness_root.join(workspace_hash);
        let snapshots_dir = storage_dir.join(SNAPSHOTS_DIR_NAME);

        // Create missing parent directories with mode 0700 without chmodding pre-existing
        // shared ancestors (such as `~/.cache` or `/tmp`), then enforce 0700 on our owned dirs.
        create_dirs_private(&harness_root)?;
        ensure_private_dir(&harness_root)?;
        ensure_private_dir(&storage_dir)?;
        ensure_private_dir(&snapshots_dir)?;

        let mut harness = Self {
            storage_dir,
            state: HarnessState::default(),
        };
        harness.reload()?;
        Ok(harness)
    }

    /// Reload `state.json` from disk under a shared file lock so sibling sessions sharing this
    /// workspace immediately observe each other's updates without racing an in-progress commit.
    pub fn reload(&mut self) -> Result<(), String> {
        let state_path = self.storage_dir.join(STATE_FILE_NAME);
        let lock_path = self.storage_dir.join(LOCK_FILE_NAME);
        let _lock = if state_path.exists() || lock_path.exists() {
            Some(self.acquire_lock(FlockOperation::LockShared)?)
        } else {
            None
        };
        self.state = self.read_state_from_disk()?;
        Ok(())
    }

    fn read_state_from_disk(&self) -> Result<HarnessState, String> {
        let state_path = self.storage_dir.join(STATE_FILE_NAME);
        match fs::read(&state_path) {
            Ok(bytes) => serde_json::from_slice::<HarnessState>(&bytes).map_err(|e| {
                format!(
                    "corrupt harness state at {} (refusing to overwrite): {e}",
                    state_path.display()
                )
            }),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(HarnessState::default()),
            Err(e) => Err(format!(
                "read harness state at {}: {e}",
                state_path.display()
            )),
        }
    }

    fn acquire_lock(&self, op: FlockOperation) -> Result<File, String> {
        ensure_private_dir(&self.storage_dir)?;
        let lock_path = self.storage_dir.join(LOCK_FILE_NAME);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .open(&lock_path)
            .map_err(|e| format!("open harness lock {}: {e}", lock_path.display()))?;
        if let Ok(meta) = file.metadata()
            && meta.uid() == geteuid().as_raw()
            && (meta.mode() & 0o777) != 0o600
        {
            let _ = file.set_permissions(Permissions::from_mode(0o600));
        }
        loop {
            match flock(&file, op) {
                Ok(()) => return Ok(file),
                Err(e) if e == rustix::io::Errno::INTR => continue,
                Err(e) => return Err(format!("flock harness {}: {e}", lock_path.display())),
            }
        }
    }

    /// Execute a mutation strictly under an exclusive workspace flock: reload latest on-disk
    /// `state.json`, apply `mutate` to a clone, and commit atomically only when state changes.
    fn mutate_locked<F>(&mut self, mutate: F) -> Result<(u64, bool), String>
    where
        F: FnOnce(&mut HarnessState) -> Result<bool, String>,
    {
        let _lock = self.acquire_lock(FlockOperation::LockExclusive)?;
        self.state = self.read_state_from_disk()?;
        let mut next = self.state.clone();
        let changed = mutate(&mut next)?;
        if !changed {
            return Ok((self.state.version, false));
        }
        let version = self.commit_mutation_locked(next)?;
        Ok((version, true))
    }

    pub fn state(&self) -> &HarnessState {
        &self.state
    }

    pub fn version(&self) -> u64 {
        self.state.version
    }

    pub fn storage_dir(&self) -> &Path {
        &self.storage_dir
    }

    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    pub fn digest_hash(&self) -> u64 {
        match self.render_digest() {
            Some(digest) => fnv1a_64(digest.as_bytes()),
            None => 0,
        }
    }

    pub fn render_digest(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }

        let mut sections: Vec<String> = Vec::new();
        sections.push(format!("[harness-digest v{}]", self.state.version));

        if let Some(goal) = &self.state.goal {
            sections.push(format!("Goal: {goal}"));
        }

        if !self.state.progress_notes.is_empty() {
            let start = self
                .state
                .progress_notes
                .len()
                .saturating_sub(MAX_DIGEST_PROGRESS_NOTES);
            let mut block = String::from("Recent progress:");
            for note in &self.state.progress_notes[start..] {
                block.push_str("\n- ");
                block.push_str(note);
            }
            sections.push(block);
        }

        if !self.state.prompts.is_empty() {
            let mut block = String::from("Prompts:");
            for (name, text) in &self.state.prompts {
                block.push_str(&format!("\n[{name}]\n{text}"));
            }
            sections.push(block);
        }

        if !self.state.memories.is_empty() {
            let mut block = String::from("Memories:");
            for (key, value) in &self.state.memories {
                block.push_str(&format!("\n- {key}: {value}"));
            }
            sections.push(block);
        }

        if !self.state.skills.is_empty() {
            let mut block = String::from("Skills:");
            for (name, skill) in &self.state.skills {
                block.push_str(&format!("\n- {name}: {}", skill.description));
            }
            sections.push(block);
        }

        if !self.state.blueprints.is_empty() {
            let mut block = String::from("Blueprints:");
            for (name, bp) in &self.state.blueprints {
                match &bp.model {
                    Some(model) => block.push_str(&format!(
                        "\n- {name} (read_only={}, max_rounds={}, model={model})",
                        bp.read_only, bp.max_rounds
                    )),
                    None => block.push_str(&format!(
                        "\n- {name} (read_only={}, max_rounds={})",
                        bp.read_only, bp.max_rounds
                    )),
                }
            }
            sections.push(block);
        }

        let joined = sections.join("\n\n");
        if joined.len() <= MAX_DIGEST_BYTES {
            return Some(joined);
        }

        Some(truncate_utf8_with_suffix(
            &joined,
            MAX_DIGEST_BYTES,
            TRUNCATED_SUFFIX,
        ))
    }

    pub fn set_goal(&mut self, goal: Option<String>) -> Result<u64, String> {
        let normalized = match goal {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    validate_max_bytes("goal", trimmed, MAX_GOAL_BYTES)?;
                    Some(trimmed.to_owned())
                }
            }
            None => None,
        };

        let (version, _) = self.mutate_locked(|state| {
            if normalized == state.goal {
                return Ok(false);
            }
            state.goal = normalized;
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn add_progress(&mut self, note: String) -> Result<u64, String> {
        let trimmed = note.trim();
        if trimmed.is_empty() {
            return Err("progress note must not be empty".to_owned());
        }
        let capped = truncate_utf8(trimmed, MAX_PROGRESS_NOTE_BYTES).to_owned();

        let (version, _) = self.mutate_locked(|state| {
            state.progress_notes.push(capped);
            if state.progress_notes.len() > MAX_PROGRESS_NOTES {
                let overflow = state.progress_notes.len() - MAX_PROGRESS_NOTES;
                state.progress_notes.drain(0..overflow);
            }
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn set_memory(&mut self, key: String, text: String) -> Result<u64, String> {
        let key = validate_key("memory key", &key)?;
        validate_max_bytes("memory value", &text, MAX_MEMORY_BYTES)?;

        let (version, _) = self.mutate_locked(|state| {
            if !state.memories.contains_key(&key) && state.memories.len() >= MAX_MEMORIES {
                return Err(format!(
                    "memory limit reached (max {MAX_MEMORIES} entries); remove an existing entry first"
                ));
            }
            if state.memories.get(&key) == Some(&text) {
                return Ok(false);
            }
            state.memories.insert(key, text);
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn remove_memory(&mut self, key: &str) -> Result<bool, String> {
        let (_, removed) = self.mutate_locked(|state| Ok(state.memories.remove(key).is_some()))?;
        Ok(removed)
    }

    pub fn set_prompt(&mut self, name: String, text: String) -> Result<u64, String> {
        let name = validate_key("prompt name", &name)?;
        validate_max_bytes("prompt text", &text, MAX_PROMPT_BYTES)?;

        let (version, _) = self.mutate_locked(|state| {
            if !state.prompts.contains_key(&name) && state.prompts.len() >= MAX_PROMPTS {
                return Err(format!(
                    "prompt limit reached (max {MAX_PROMPTS} entries); remove an existing entry first"
                ));
            }
            if state.prompts.get(&name) == Some(&text) {
                return Ok(false);
            }
            state.prompts.insert(name, text);
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn remove_prompt(&mut self, name: &str) -> Result<bool, String> {
        let (_, removed) = self.mutate_locked(|state| Ok(state.prompts.remove(name).is_some()))?;
        Ok(removed)
    }

    pub fn set_skill(&mut self, skill: HarnessSkill) -> Result<u64, String> {
        let name = validate_key("skill name", &skill.name)?;
        let description = skill.description.trim().to_owned();
        if description.is_empty() {
            return Err("skill description must not be empty".to_owned());
        }
        validate_max_bytes("skill description", &description, MAX_SKILL_DESC_BYTES)?;
        validate_max_bytes("skill body", &skill.body, MAX_SKILL_BODY_BYTES)?;

        let normalized = HarnessSkill {
            name: name.clone(),
            description,
            body: skill.body,
        };
        let (version, _) = self.mutate_locked(|state| {
            if !state.skills.contains_key(&name) && state.skills.len() >= MAX_SKILLS {
                return Err(format!(
                    "skill limit reached (max {MAX_SKILLS} entries); remove an existing entry first"
                ));
            }
            if state.skills.get(&name) == Some(&normalized) {
                return Ok(false);
            }
            state.skills.insert(name, normalized);
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn remove_skill(&mut self, name: &str) -> Result<bool, String> {
        let (_, removed) = self.mutate_locked(|state| Ok(state.skills.remove(name).is_some()))?;
        Ok(removed)
    }

    pub fn set_blueprint(&mut self, bp: SubagentBlueprint) -> Result<u64, String> {
        let name = validate_key("blueprint name", &bp.name)?;
        validate_max_bytes(
            "blueprint system_prompt",
            &bp.system_prompt,
            MAX_BLUEPRINT_PROMPT_BYTES,
        )?;
        let model = match bp.model {
            Some(raw) => {
                if raw.chars().any(char::is_control) {
                    return Err("blueprint model must not contain control characters".to_owned());
                }
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    validate_max_bytes("blueprint model", trimmed, MAX_BLUEPRINT_MODEL_BYTES)?;
                    Some(trimmed.to_owned())
                }
            }
            None => None,
        };
        let max_rounds = bp
            .max_rounds
            .clamp(MIN_BLUEPRINT_MAX_ROUNDS, MAX_BLUEPRINT_MAX_ROUNDS);

        let normalized = SubagentBlueprint {
            name: name.clone(),
            system_prompt: bp.system_prompt,
            read_only: bp.read_only,
            max_rounds,
            model,
        };
        let (version, _) = self.mutate_locked(|state| {
            if !state.blueprints.contains_key(&name) && state.blueprints.len() >= MAX_BLUEPRINTS {
                return Err(format!(
                    "blueprint limit reached (max {MAX_BLUEPRINTS} entries); remove an existing entry first"
                ));
            }
            if state.blueprints.get(&name) == Some(&normalized) {
                return Ok(false);
            }
            state.blueprints.insert(name, normalized);
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn remove_blueprint(&mut self, name: &str) -> Result<bool, String> {
        let (_, removed) = self.mutate_locked(|state| Ok(state.blueprints.remove(name).is_some()))?;
        Ok(removed)
    }

    pub fn clear_all(&mut self) -> Result<u64, String> {
        let (version, _) = self.mutate_locked(|state| {
            if state.is_empty() {
                return Ok(false);
            }
            *state = HarnessState::default();
            Ok(true)
        })?;
        Ok(version)
    }

    pub fn list_snapshots(&self) -> Result<Vec<u64>, String> {
        let dir = self.snapshots_dir();
        let entries = match fs::read_dir(&dir) {
            Ok(iter) => iter,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("read snapshots dir {}: {e}", dir.display())),
        };

        let mut versions = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| format!("read snapshot entry: {e}"))?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if let Some(version) = parse_snapshot_version(&name) {
                versions.push(version);
            }
        }
        versions.sort_unstable();
        Ok(versions)
    }

    pub fn rollback(&mut self, target_version: Option<u64>) -> Result<u64, String> {
        let (new_version, _restored_from) = self.rollback_inner(target_version)?;
        Ok(new_version)
    }

    fn rollback_inner(&mut self, target_version: Option<u64>) -> Result<(u64, u64), String> {
        let _lock = self.acquire_lock(FlockOperation::LockExclusive)?;
        self.state = self.read_state_from_disk()?;

        let restored_from = match target_version {
            Some(v) => v,
            None => {
                let versions = self.list_snapshots()?;
                versions
                    .iter()
                    .copied()
                    .rev()
                    .find(|&v| v < self.state.version)
                    .or_else(|| versions.last().copied())
                    .ok_or_else(|| "no harness snapshots available for rollback".to_owned())?
            }
        };

        let snap_path = self.snapshot_path(restored_from);
        let bytes = fs::read(&snap_path).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                format!("harness snapshot v{restored_from} not found")
            } else {
                format!(
                    "read harness snapshot v{restored_from} at {}: {e}",
                    snap_path.display()
                )
            }
        })?;
        let restored = serde_json::from_slice::<HarnessState>(&bytes).map_err(|e| {
            format!(
                "corrupt harness snapshot v{restored_from} at {}: {e}",
                snap_path.display()
            )
        })?;

        let new_version = self.commit_mutation_locked(restored)?;
        Ok((new_version, restored_from))
    }

    pub fn handle_rpc(&mut self, payload: &Value) -> Result<Value, String> {
        let action = required_str(payload, "action")?;
        if matches!(
            action,
            "status"
                | "digest"
                | "list_memories"
                | "list_prompts"
                | "list_skills"
                | "get_skill"
                | "list_blueprints"
                | "snapshots"
        ) {
            self.reload()?;
        }
        match action {
            "status" => Ok(json!({
                "version": self.state.version,
                "storage_dir": self.storage_dir.to_string_lossy(),
                "goal": self.state.goal,
                "progress_count": self.state.progress_notes.len(),
                "memory_count": self.state.memories.len(),
                "prompt_count": self.state.prompts.len(),
                "skill_count": self.state.skills.len(),
                "blueprint_count": self.state.blueprints.len(),
                "snapshots": self.list_snapshots()?,
            })),
            "digest" => Ok(json!({
                "version": self.state.version,
                "digest": self.render_digest(),
            })),
            "list_memories" => Ok(json!({
                "memories": self.state.memories,
            })),
            "add_memory" => {
                let key = required_str(payload, "key")?;
                let text = required_str(payload, "text")?;
                let normalized_key = validate_key("memory key", key)?;
                let version = self.set_memory(normalized_key.clone(), text.to_owned())?;
                Ok(json!({
                    "version": version,
                    "key": normalized_key,
                }))
            }
            "remove_memory" => {
                let key = required_str(payload, "key")?;
                let removed = self.remove_memory(key)?;
                Ok(json!({
                    "removed": removed,
                    "version": self.state.version,
                }))
            }
            "list_prompts" => Ok(json!({
                "prompts": self.state.prompts,
            })),
            "set_prompt" => {
                let name = required_str(payload, "name")?;
                let text = required_str(payload, "text")?;
                let normalized_name = validate_key("prompt name", name)?;
                let version = self.set_prompt(normalized_name.clone(), text.to_owned())?;
                Ok(json!({
                    "version": version,
                    "name": normalized_name,
                }))
            }
            "remove_prompt" => {
                let name = required_str(payload, "name")?;
                let removed = self.remove_prompt(name)?;
                Ok(json!({
                    "removed": removed,
                    "version": self.state.version,
                }))
            }
            "list_skills" => {
                let skills: Vec<Value> = self
                    .state
                    .skills
                    .values()
                    .map(|skill| {
                        json!({
                            "name": skill.name,
                            "description": skill.description,
                        })
                    })
                    .collect();
                Ok(json!({ "skills": skills }))
            }
            "get_skill" => {
                let name = required_str(payload, "name")?;
                let skill = self
                    .state
                    .skills
                    .get(name)
                    .ok_or_else(|| format!("harness skill '{name}' not found"))?;
                Ok(json!({ "skill": skill }))
            }
            "set_skill" => {
                let name = required_str(payload, "name")?;
                let description = required_str(payload, "description")?;
                let body = required_str(payload, "body")?;
                let normalized_name = validate_key("skill name", name)?;
                let version = self.set_skill(HarnessSkill {
                    name: normalized_name.clone(),
                    description: description.to_owned(),
                    body: body.to_owned(),
                })?;
                Ok(json!({
                    "version": version,
                    "name": normalized_name,
                }))
            }
            "remove_skill" => {
                let name = required_str(payload, "name")?;
                let removed = self.remove_skill(name)?;
                Ok(json!({
                    "removed": removed,
                    "version": self.state.version,
                }))
            }
            "list_blueprints" => Ok(json!({
                "blueprints": self.state.blueprints,
            })),
            "set_blueprint" => {
                let name = required_str(payload, "name")?;
                let system_prompt = required_str(payload, "system_prompt")?;
                let read_only = match payload.get("read_only") {
                    None | Some(Value::Null) => false,
                    Some(v) => v
                        .as_bool()
                        .ok_or_else(|| "field 'read_only' must be a boolean".to_owned())?,
                };
                let max_rounds = match payload.get("max_rounds") {
                    None | Some(Value::Null) => DEFAULT_BLUEPRINT_MAX_ROUNDS,
                    Some(v) => {
                        let raw = v.as_u64().ok_or_else(|| {
                            "field 'max_rounds' must be a non-negative integer".to_owned()
                        })?;
                        usize::try_from(raw)
                            .unwrap_or(MAX_BLUEPRINT_MAX_ROUNDS)
                            .clamp(MIN_BLUEPRINT_MAX_ROUNDS, MAX_BLUEPRINT_MAX_ROUNDS)
                    }
                };
                let model = match payload.get("model") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        v.as_str()
                            .ok_or_else(|| "field 'model' must be a string or null".to_owned())?
                            .to_owned(),
                    ),
                };
                let normalized_name = validate_key("blueprint name", name)?;
                let version = self.set_blueprint(SubagentBlueprint {
                    name: normalized_name.clone(),
                    system_prompt: system_prompt.to_owned(),
                    read_only,
                    max_rounds,
                    model,
                })?;
                Ok(json!({
                    "version": version,
                    "name": normalized_name,
                }))
            }
            "remove_blueprint" => {
                let name = required_str(payload, "name")?;
                let removed = self.remove_blueprint(name)?;
                Ok(json!({
                    "removed": removed,
                    "version": self.state.version,
                }))
            }
            "snapshots" => Ok(json!({
                "version": self.state.version,
                "snapshots": self.list_snapshots()?,
            })),
            "rollback" => {
                let target = match payload.get("version") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(v.as_u64().ok_or_else(|| {
                        "field 'version' must be a non-negative integer".to_owned()
                    })?),
                };
                let (version, restored_from) = self.rollback_inner(target)?;
                Ok(json!({
                    "version": version,
                    "restored_from": restored_from,
                }))
            }
            "clear" => {
                let version = self.clear_all()?;
                Ok(json!({ "version": version }))
            }
            other => Err(format!("unknown harness action '{other}'")),
        }
    }

    fn snapshots_dir(&self) -> PathBuf {
        self.storage_dir.join(SNAPSHOTS_DIR_NAME)
    }

    fn snapshot_path(&self, version: u64) -> PathBuf {
        self.snapshots_dir().join(format!("v{version}.json"))
    }

    fn commit_mutation_locked(&mut self, mut next: HarnessState) -> Result<u64, String> {
        ensure_private_dir(&self.storage_dir)?;
        let snapshots_dir = self.snapshots_dir();
        ensure_private_dir(&snapshots_dir)?;

        let prev_version = self.state.version;
        let snap_path = self.snapshot_path(prev_version);
        atomic_write_json(&snapshots_dir, &snap_path, &self.state, "snap")?;

        let next_version = prev_version
            .checked_add(1)
            .ok_or_else(|| "harness version overflow".to_owned())?;
        next.version = next_version;

        let state_path = self.storage_dir.join(STATE_FILE_NAME);
        atomic_write_json(&self.storage_dir, &state_path, &next, "state")?;
        self.state = next;

        // Pruning runs strictly after commit so a transient prune failure never reports
        // an already-persisted mutation as failed.
        let _ = self.prune_snapshots();
        Ok(next_version)
    }

    fn prune_snapshots(&self) -> Result<(), String> {
        let versions = self.list_snapshots()?;
        if versions.len() <= MAX_SNAPSHOTS {
            return Ok(());
        }
        let remove_count = versions.len() - MAX_SNAPSHOTS;
        for version in &versions[..remove_count] {
            let path = self.snapshot_path(*version);
            if let Err(e) = fs::remove_file(&path)
                && e.kind() != ErrorKind::NotFound
            {
                return Err(format!("prune snapshot {}: {e}", path.display()));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    HarnessStatus,
    HarnessList { section: String },
    HarnessRollback { version: Option<u64> },
    HarnessClear,
    GoalShow,
    GoalClear,
    GoalSet(String),
    Compact { focus: Option<String> },
    Refine { focus: Option<String> },
}

pub fn parse_slash_command(prompt_blocks: &[Value]) -> Option<SlashCommand> {
    if prompt_blocks.is_empty() {
        return None;
    }

    let mut text_parts: Vec<&str> = Vec::with_capacity(prompt_blocks.len());
    for block in prompt_blocks {
        let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
        if kind != "text" {
            return None;
        }
        if let Some(text) = block.get("text").and_then(Value::as_str) {
            text_parts.push(text);
        }
    }

    let combined = text_parts.join("\n");
    let trimmed = combined.trim();
    if !trimmed.starts_with('/') {
        return None;
    }

    let (cmd, rest) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };

    match cmd {
        "/harness" => parse_harness_subcommand(rest),
        "/goal" => match rest {
            "" => Some(SlashCommand::GoalShow),
            "clear" => Some(SlashCommand::GoalClear),
            other => Some(SlashCommand::GoalSet(other.to_owned())),
        },
        "/compact" => {
            let focus = (!rest.is_empty()).then(|| rest.to_owned());
            Some(SlashCommand::Compact { focus })
        }
        "/refine" => {
            let focus = (!rest.is_empty()).then(|| rest.to_owned());
            Some(SlashCommand::Refine { focus })
        }
        _ => None,
    }
}

fn parse_harness_subcommand(rest: &str) -> Option<SlashCommand> {
    if rest.is_empty() {
        return Some(SlashCommand::HarnessStatus);
    }
    let (sub, tail) = match rest.find(char::is_whitespace) {
        Some(idx) => (&rest[..idx], rest[idx..].trim()),
        None => (rest, ""),
    };
    match sub {
        "status" if tail.is_empty() => Some(SlashCommand::HarnessStatus),
        "memories" | "prompts" | "skills" | "blueprints" | "snapshots" if tail.is_empty() => {
            Some(SlashCommand::HarnessList {
                section: sub.to_owned(),
            })
        }
        "clear" if tail.is_empty() => Some(SlashCommand::HarnessClear),
        "rollback" => {
            if tail.is_empty() {
                return Some(SlashCommand::HarnessRollback { version: None });
            }
            if tail.contains(char::is_whitespace) {
                return None;
            }
            let digits = tail
                .strip_prefix('v')
                .or_else(|| tail.strip_prefix('V'))
                .unwrap_or(tail);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let version = digits.parse::<u64>().ok()?;
            Some(SlashCommand::HarnessRollback {
                version: Some(version),
            })
        }
        _ => None,
    }
}

pub fn build_refine_prompt(focus: Option<&str>, current_digest: Option<&str>) -> String {
    let mut out = String::from(
        "Review this session's recent tool calls, failures, and discoveries, then refine the \
         Continual Harness via `rlm.harness.*` (`add_memory`, `remove_memory`, `set_prompt`, \
         `remove_prompt`, `set_skill`, `remove_skill`, `set_blueprint`, `remove_blueprint`).\n\
         Keep entries concise, factual, and durable across turns; prefer updating or removing \
         stale entries over duplicating them. Do not modify repository files unless needed to \
         verify a fact, and keep the base system prompt untouched.",
    );

    if let Some(focus) = focus.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("\n\nFocus:\n");
        out.push_str(focus);
    }

    if let Some(digest) = current_digest.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("\n\nCurrent harness digest:\n");
        out.push_str(digest);
    }

    out.push_str(
        "\n\nAfter updating the harness (or deciding no update is needed), briefly summarize \
         what changed and the new harness version.",
    );
    out
}

pub fn format_harness_status_text(harness: &ContinualHarness, section: Option<&str>) -> String {
    let state = harness.state();
    match section {
        None | Some("status") => {
            let snapshots = match harness.list_snapshots() {
                Ok(list) if list.is_empty() => "none".to_owned(),
                Ok(list) => list
                    .iter()
                    .map(|v| format!("v{v}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                Err(e) => format!("error ({e})"),
            };
            let goal = state.goal.as_deref().unwrap_or("(none)");
            format!(
                "Continual Harness v{}\n\
                 Storage: {}\n\
                 Goal: {goal}\n\
                 Progress notes: {}\n\
                 Memories: {}\n\
                 Prompts: {}\n\
                 Skills: {}\n\
                 Blueprints: {}\n\
                 Snapshots: {snapshots}\n\
                 Subcommands: /harness memories|prompts|skills|blueprints|snapshots|rollback [vN]|clear",
                state.version,
                harness.storage_dir().display(),
                state.progress_notes.len(),
                state.memories.len(),
                state.prompts.len(),
                state.skills.len(),
                state.blueprints.len(),
            )
        }
        Some("memories") => {
            if state.memories.is_empty() {
                return format!("Harness v{} memories: (none)", state.version);
            }
            let mut out = format!(
                "Harness v{} memories ({}):",
                state.version,
                state.memories.len()
            );
            for (key, value) in &state.memories {
                out.push_str(&format!("\n- {key}: {value}"));
            }
            out
        }
        Some("prompts") => {
            if state.prompts.is_empty() {
                return format!("Harness v{} prompts: (none)", state.version);
            }
            let mut out = format!(
                "Harness v{} prompts ({}):",
                state.version,
                state.prompts.len()
            );
            for (name, text) in &state.prompts {
                out.push_str(&format!("\n[{name}]\n{text}"));
            }
            out
        }
        Some("skills") => {
            if state.skills.is_empty() {
                return format!("Harness v{} skills: (none)", state.version);
            }
            let mut out = format!(
                "Harness v{} skills ({}):",
                state.version,
                state.skills.len()
            );
            for (name, skill) in &state.skills {
                out.push_str(&format!(
                    "\n- {name}: {} ({} bytes)",
                    skill.description,
                    skill.body.len()
                ));
            }
            out
        }
        Some("blueprints") => {
            if state.blueprints.is_empty() {
                return format!("Harness v{} blueprints: (none)", state.version);
            }
            let mut out = format!(
                "Harness v{} blueprints ({}):",
                state.version,
                state.blueprints.len()
            );
            for (name, bp) in &state.blueprints {
                let model = bp.model.as_deref().unwrap_or("default");
                out.push_str(&format!(
                    "\n- {name} (read_only={}, max_rounds={}, model={model}): {}",
                    bp.read_only, bp.max_rounds, bp.system_prompt
                ));
            }
            out
        }
        Some("snapshots") => match harness.list_snapshots() {
            Ok(list) if list.is_empty() => format!("Harness v{} snapshots: (none)", state.version),
            Ok(list) => format!(
                "Harness v{} snapshots ({}): {}",
                state.version,
                list.len(),
                list.iter()
                    .map(|v| format!("v{v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Err(e) => format!("Harness v{} snapshots: error ({e})", state.version),
        },
        Some(other) => format!(
            "Unknown harness section '{other}'. Valid sections: status, memories, prompts, skills, blueprints, snapshots"
        ),
    }
}

fn required_str<'a>(payload: &'a Value, field: &str) -> Result<&'a str, String> {
    payload
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing or non-string field '{field}'"))
}

fn validate_key(label: &str, raw: &str) -> Result<String, String> {
    if raw
        .chars()
        .any(|c| c.is_control() || c == '/' || c == '\\')
    {
        return Err(format!(
            "{label} must not contain control characters, newlines, or path separators"
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if trimmed.chars().count() > MAX_KEY_CHARS {
        return Err(format!("{label} exceeds maximum length of {MAX_KEY_CHARS} characters"));
    }
    Ok(trimmed.to_owned())
}

fn validate_max_bytes(label: &str, text: &str, max_bytes: usize) -> Result<(), String> {
    if text.len() > max_bytes {
        return Err(format!(
            "{label} exceeds maximum size of {max_bytes} bytes (got {} bytes)",
            text.len()
        ));
    }
    Ok(())
}

fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn truncate_utf8_with_suffix(s: &str, max_bytes: usize, suffix: &str) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    if max_bytes <= suffix.len() {
        return truncate_utf8(s, max_bytes).to_owned();
    }
    let prefix = truncate_utf8(s, max_bytes - suffix.len());
    format!("{prefix}{suffix}")
}

fn parse_snapshot_version(file_name: &str) -> Option<u64> {
    let digits = file_name.strip_prefix('v')?.strip_suffix(".json")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let version = digits.parse::<u64>().ok()?;
    (format!("v{version}.json") == file_name).then_some(version)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn double_fnv1a_hex(bytes: &[u8]) -> String {
    let hi = fnv1a_64(bytes);
    let mut lo = FNV_OFFSET_BASIS;
    lo ^= 0x01;
    lo = lo.wrapping_mul(FNV_PRIME);
    for &byte in bytes {
        lo ^= u64::from(byte);
        lo = lo.wrapping_mul(FNV_PRIME);
    }
    format!("{hi:016x}{lo:016x}")
}

fn create_dirs_private(dir: &Path) -> Result<(), String> {
    if dir.exists() {
        return Ok(());
    }
    // Collect missing ancestor chain bottom-up, then create top-down and explicitly chmod 0700
    // ONLY directories we created so restrictive umasks (e.g. 0277) cannot strip owner write bits
    // and break creating child directories, while pre-existing shared ancestors stay untouched.
    let mut missing: Vec<PathBuf> = Vec::new();
    let mut cur = dir;
    while !cur.exists() {
        missing.push(cur.to_path_buf());
        match cur.parent() {
            Some(p) if !p.as_os_str().is_empty() => cur = p,
            _ => break,
        }
    }
    for segment in missing.into_iter().rev() {
        match DirBuilder::new().mode(0o700).create(&segment) {
            Ok(()) => {
                fs::set_permissions(&segment, Permissions::from_mode(0o700))
                    .map_err(|e| format!("chmod 0700 {}: {e}", segment.display()))?;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("create dir {}: {e}", segment.display())),
        }
    }
    Ok(())
}

fn ensure_private_dir(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        match DirBuilder::new().mode(0o700).create(dir) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("create dir {}: {e}", dir.display())),
        }
    }
    let meta = fs::metadata(dir).map_err(|e| format!("stat dir {}: {e}", dir.display()))?;
    if !meta.is_dir() {
        return Err(format!("expected directory at {}", dir.display()));
    }
    if meta.uid() == geteuid().as_raw() && (meta.mode() & 0o777) != 0o700 {
        fs::set_permissions(dir, Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod 0700 {}: {e}", dir.display()))?;
    }
    Ok(())
}

fn atomic_write_json<T: Serialize>(
    dir: &Path,
    target: &Path,
    value: &T,
    temp_prefix: &str,
) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| format!("serialize {}: {e}", target.display()))?;
    let pid = std::process::id();

    let (tmp_path, mut file) = loop {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".{temp_prefix}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "create temp file {}: {e}",
                    candidate.display()
                ));
            }
        }
    };

    let write_res = (|| -> Result<(), String> {
        file.write_all(&bytes)
            .map_err(|e| format!("write temp file {}: {e}", tmp_path.display()))?;
        file.set_permissions(Permissions::from_mode(0o600))
            .map_err(|e| format!("chmod 0600 {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("sync temp file {}: {e}", tmp_path.display()))?;
        drop(file);
        fs::rename(&tmp_path, target).map_err(|e| {
            format!(
                "rename {} -> {}: {e}",
                tmp_path.display(),
                target.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn open_test_harness() -> (TempDir, ContinualHarness) {
        let tmp = TempDir::new().expect("tempdir");
        let state_dir = tmp.path().join("state");
        let workspace = tmp.path().join("workspace");
        fs::create_dir_all(&workspace).expect("create workspace");
        let harness = ContinualHarness::open(&state_dir, &workspace).expect("open harness");
        (tmp, harness)
    }

    #[test]
    fn sibling_sessions_sharing_workspace_merge_and_preserve_snapshots_s1() {
        let tmp = TempDir::new().expect("tempdir");
        let state_dir = tmp.path().join("state");
        let workspace = tmp.path().join("workspace");
        fs::create_dir_all(&workspace).expect("create workspace");

        let mut session_a = ContinualHarness::open(&state_dir, &workspace).unwrap();
        let mut session_b = ContinualHarness::open(&state_dir, &workspace).unwrap();

        assert_eq!(session_a.set_goal(Some("Ship Track 1".to_owned())).unwrap(), 1);
        assert_eq!(
            session_a
                .set_memory("from_a".to_owned(), "alpha".to_owned())
                .unwrap(),
            2
        );
        // Session B opened earlier with stale v0 in memory: must reload under flock and preserve A's writes.
        assert_eq!(
            session_b
                .set_memory("from_b".to_owned(), "beta".to_owned())
                .unwrap(),
            3
        );
        assert_eq!(session_b.state().goal.as_deref(), Some("Ship Track 1"));
        assert_eq!(session_b.state().memories.get("from_a").map(String::as_str), Some("alpha"));
        assert_eq!(session_b.state().memories.get("from_b").map(String::as_str), Some("beta"));

        // Session A reloads and sees B's update, and rollback restores v2 (A's state without B's memory).
        session_a.reload().unwrap();
        assert_eq!(session_a.version(), 3);
        assert_eq!(session_a.state().memories.get("from_b").map(String::as_str), Some("beta"));
        assert_eq!(session_a.rollback(None).unwrap(), 4);
        assert_eq!(session_a.state().memories.get("from_a").map(String::as_str), Some("alpha"));
        assert!(!session_a.state().memories.contains_key("from_b"));
    }

    #[test]
    fn open_starts_empty_without_writing_state_file() {
        let (_tmp, harness) = open_test_harness();
        assert_eq!(harness.version(), 0);
        assert!(harness.is_empty());
        assert_eq!(harness.render_digest(), None);
        assert_eq!(harness.digest_hash(), 0);
        assert!(!harness.storage_dir().join(STATE_FILE_NAME).exists());

        let mode = fs::metadata(harness.storage_dir())
            .expect("stat storage dir")
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);
        let snap_mode = fs::metadata(harness.storage_dir().join(SNAPSHOTS_DIR_NAME))
            .expect("stat snapshots dir")
            .mode()
            & 0o777;
        assert_eq!(snap_mode, 0o700);
    }

    #[test]
    fn open_rejects_corrupt_state_without_overwriting() {
        let (tmp, harness) = open_test_harness();
        let state_path = harness.storage_dir().join(STATE_FILE_NAME);
        fs::write(&state_path, "{ not valid json").expect("write corrupt state");

        let err = ContinualHarness::open(&tmp.path().join("state"), &tmp.path().join("workspace"))
            .expect_err("corrupt state must fail");
        assert!(err.contains("corrupt harness state"), "unexpected err: {err}");
        assert_eq!(
            fs::read_to_string(&state_path).expect("read corrupt state"),
            "{ not valid json"
        );
    }

    #[test]
    fn mutations_persist_and_reopen_cleanly() {
        let (tmp, mut harness) = open_test_harness();
        assert_eq!(harness.set_goal(Some("  Ship Track 1  ".to_owned())).unwrap(), 1);
        assert_eq!(harness.add_progress("  Created harness module  ".to_owned()).unwrap(), 2);
        assert_eq!(
            harness
                .set_memory("build".to_owned(), "cargo test -p m3tis-acp".to_owned())
                .unwrap(),
            3
        );
        assert_eq!(
            harness
                .set_prompt("concise".to_owned(), "Keep diffs minimal.".to_owned())
                .unwrap(),
            4
        );
        assert_eq!(
            harness
                .set_skill(HarnessSkill {
                    name: "debug-loop".to_owned(),
                    description: "Diagnose repeated tool failures".to_owned(),
                    body: "Step 1: inspect stdout/stderr.".to_owned(),
                })
                .unwrap(),
            5
        );
        assert_eq!(
            harness
                .set_blueprint(SubagentBlueprint {
                    name: "reviewer".to_owned(),
                    system_prompt: "Review for correctness.".to_owned(),
                    read_only: true,
                    max_rounds: 99,
                    model: Some("  local-model  ".to_owned()),
                })
                .unwrap(),
            6
        );

        let file_mode = fs::metadata(harness.storage_dir().join(STATE_FILE_NAME))
            .unwrap()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);

        let reopened =
            ContinualHarness::open(&tmp.path().join("state"), &tmp.path().join("workspace"))
                .unwrap();
        assert_eq!(reopened.version(), 6);
        assert_eq!(reopened.state().goal.as_deref(), Some("Ship Track 1"));
        assert_eq!(
            reopened.state().progress_notes,
            vec!["Created harness module".to_owned()]
        );
        assert_eq!(
            reopened.state().blueprints["reviewer"].max_rounds,
            MAX_BLUEPRINT_MAX_ROUNDS
        );
        assert_eq!(
            reopened.state().blueprints["reviewer"].model.as_deref(),
            Some("local-model")
        );

        let digest = reopened.render_digest().expect("digest present");
        assert!(digest.starts_with("[harness-digest v6]"));
        assert!(digest.contains("Goal: Ship Track 1"));
        assert!(digest.contains("Created harness module"));
        assert!(digest.contains("Keep diffs minimal."));
        assert!(digest.contains("build: cargo test -p m3tis-acp"));
        assert!(digest.contains("debug-loop: Diagnose repeated tool failures"));
        assert!(!digest.contains("Step 1: inspect stdout/stderr."));
        assert!(digest.contains("reviewer (read_only=true, max_rounds=24, model=local-model)"));
        assert_ne!(reopened.digest_hash(), 0);
    }

    #[test]
    fn key_and_size_validation_enforced() {
        let (_tmp, mut harness) = open_test_harness();
        for bad in ["", "   ", "a/b", "a\\b", "a\nb", "a\0b"] {
            assert!(
                harness.set_memory(bad.to_owned(), "v".to_owned()).is_err(),
                "expected rejection for key {bad:?}"
            );
        }
        let too_long = "k".repeat(MAX_KEY_CHARS + 1);
        assert!(harness.set_memory(too_long, "v".to_owned()).is_err());
        assert!(
            harness
                .set_memory("big".to_owned(), "x".repeat(MAX_MEMORY_BYTES + 1))
                .is_err()
        );
        assert!(
            harness
                .set_prompt("big".to_owned(), "x".repeat(MAX_PROMPT_BYTES + 1))
                .is_err()
        );
        assert!(
            harness
                .set_skill(HarnessSkill {
                    name: "big".to_owned(),
                    description: "ok".to_owned(),
                    body: "x".repeat(MAX_SKILL_BODY_BYTES + 1),
                })
                .is_err()
        );
        assert!(
            harness
                .set_blueprint(SubagentBlueprint {
                    name: "big".to_owned(),
                    system_prompt: "x".repeat(MAX_BLUEPRINT_PROMPT_BYTES + 1),
                    read_only: false,
                    max_rounds: 0,
                    model: None,
                })
                .is_err()
        );
        assert_eq!(harness.version(), 0);
    }

    #[test]
    fn progress_and_collection_caps_and_utf8_truncation() {
        let (_tmp, mut harness) = open_test_harness();
        let long_unicode = "é".repeat(400); // 800 bytes
        harness.add_progress(long_unicode).unwrap();
        assert!(harness.state().progress_notes[0].len() <= MAX_PROGRESS_NOTE_BYTES);
        assert!(harness.state().progress_notes[0].is_char_boundary(
            harness.state().progress_notes[0].len()
        ));

        for i in 0..20 {
            harness.add_progress(format!("note-{i}")).unwrap();
        }
        assert_eq!(harness.state().progress_notes.len(), MAX_PROGRESS_NOTES);
        assert_eq!(harness.state().progress_notes[0], "note-4");
        assert_eq!(harness.state().progress_notes[15], "note-19");

        for i in 0..MAX_MEMORIES {
            harness
                .set_memory(format!("m{i:02}"), "v".to_owned())
                .unwrap();
        }
        assert!(
            harness
                .set_memory("overflow".to_owned(), "v".to_owned())
                .is_err()
        );
        // Updating an existing key at capacity is still allowed.
        harness
            .set_memory("m00".to_owned(), "updated".to_owned())
            .unwrap();
        assert_eq!(harness.state().memories["m00"], "updated");
    }

    #[test]
    fn digest_caps_at_4096_bytes_on_utf8_boundary() {
        let (_tmp, mut harness) = open_test_harness();
        let unicode_prompt = "λ".repeat(3500); // 7000 bytes (< 8192)
        harness.set_prompt("math".to_owned(), unicode_prompt).unwrap();
        let digest = harness.render_digest().unwrap();
        assert!(digest.len() <= MAX_DIGEST_BYTES);
        assert!(digest.ends_with("... [truncated]"));
    }

    #[test]
    fn rollback_is_monotonic_and_reversible_and_prunes_to_32() {
        let (_tmp, mut harness) = open_test_harness();
        assert!(harness.rollback(None).is_err());

        harness.set_goal(Some("v1-goal".to_owned())).unwrap();
        harness.set_goal(Some("v2-goal".to_owned())).unwrap();
        assert_eq!(harness.list_snapshots().unwrap(), vec![0, 1]);

        let v3 = harness.rollback(None).unwrap();
        assert_eq!(v3, 3);
        assert_eq!(harness.state().goal.as_deref(), Some("v1-goal"));
        assert_eq!(harness.list_snapshots().unwrap(), vec![0, 1, 2]);

        // Rolling back again restores v2 from snapshot v2, proving rollback is reversible.
        let v4 = harness.rollback(None).unwrap();
        assert_eq!(v4, 4);
        assert_eq!(harness.state().goal.as_deref(), Some("v2-goal"));

        let v5 = harness.rollback(Some(0)).unwrap();
        assert_eq!(v5, 5);
        assert!(harness.is_empty());

        for i in 0..40 {
            harness.set_goal(Some(format!("g{i}"))).unwrap();
        }
        let snaps = harness.list_snapshots().unwrap();
        assert_eq!(snaps.len(), MAX_SNAPSHOTS);
        assert_eq!(snaps[0], harness.version() - MAX_SNAPSHOTS as u64);
        assert_eq!(*snaps.last().unwrap(), harness.version() - 1);
    }

    #[test]
    fn rpc_roundtrip_and_slash_commands() {
        let (_tmp, mut harness) = open_test_harness();
        let r = harness
            .handle_rpc(&json!({"action": "add_memory", "key": "k1", "text": "v1"}))
            .unwrap();
        assert_eq!(r["version"], 1);
        assert_eq!(r["key"], "k1");

        let r = harness
            .handle_rpc(&json!({
                "action": "set_skill",
                "name": "s1",
                "description": "desc",
                "body": "full body"
            }))
            .unwrap();
        assert_eq!(r["version"], 2);
        let skills = harness.handle_rpc(&json!({"action": "list_skills"})).unwrap();
        assert_eq!(skills["skills"][0], json!({"name": "s1", "description": "desc"}));
        let skill = harness
            .handle_rpc(&json!({"action": "get_skill", "name": "s1"}))
            .unwrap();
        assert_eq!(skill["skill"]["body"], "full body");
        assert!(
            harness
                .handle_rpc(&json!({"action": "get_skill", "name": "missing"}))
                .is_err()
        );

        let r = harness
            .handle_rpc(&json!({
                "action": "set_blueprint",
                "name": "bp1",
                "system_prompt": "Inspect carefully.",
                "read_only": true,
                "max_rounds": 0
            }))
            .unwrap();
        assert_eq!(r["version"], 3);
        assert_eq!(harness.state().blueprints["bp1"].max_rounds, 1);

        let status = harness.handle_rpc(&json!({"action": "status"})).unwrap();
        assert_eq!(status["memory_count"], 1);
        assert_eq!(status["skill_count"], 1);
        assert_eq!(status["blueprint_count"], 1);

        let rb = harness
            .handle_rpc(&json!({"action": "rollback", "version": 1}))
            .unwrap();
        assert_eq!(rb["version"], 4);
        assert_eq!(rb["restored_from"], 1);
        assert_eq!(harness.state().memories.len(), 1);
        assert!(harness.state().skills.is_empty());

        let cleared = harness.handle_rpc(&json!({"action": "clear"})).unwrap();
        assert_eq!(cleared["version"], 5);
        assert!(harness.is_empty());

        let text_block = |s: &str| json!({"type": "text", "text": s});
        assert_eq!(
            parse_slash_command(&[text_block("/harness")]),
            Some(SlashCommand::HarnessStatus)
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness status")]),
            Some(SlashCommand::HarnessStatus)
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness memories")]),
            Some(SlashCommand::HarnessList {
                section: "memories".to_owned()
            })
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness rollback")]),
            Some(SlashCommand::HarnessRollback { version: None })
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness rollback v3")]),
            Some(SlashCommand::HarnessRollback { version: Some(3) })
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness rollback 12")]),
            Some(SlashCommand::HarnessRollback { version: Some(12) })
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness rollback nope")]),
            None
        );
        assert_eq!(
            parse_slash_command(&[text_block("/harness clear")]),
            Some(SlashCommand::HarnessClear)
        );
        assert_eq!(
            parse_slash_command(&[text_block("/goal")]),
            Some(SlashCommand::GoalShow)
        );
        assert_eq!(
            parse_slash_command(&[text_block("/goal clear")]),
            Some(SlashCommand::GoalClear)
        );
        assert_eq!(
            parse_slash_command(&[text_block("/goal Ship Track 1")]),
            Some(SlashCommand::GoalSet("Ship Track 1".to_owned()))
        );
        assert_eq!(
            parse_slash_command(&[text_block("/compact")]),
            Some(SlashCommand::Compact { focus: None })
        );
        assert_eq!(
            parse_slash_command(&[text_block("/compact focus on tests")]),
            Some(SlashCommand::Compact {
                focus: Some("focus on tests".to_owned())
            })
        );
        assert_eq!(
            parse_slash_command(&[text_block("/refine focus on edit errors")]),
            Some(SlashCommand::Refine {
                focus: Some("focus on edit errors".to_owned())
            })
        );
        assert_eq!(parse_slash_command(&[text_block("/home/riels/file.rs")]), None);
        assert_eq!(parse_slash_command(&[text_block("/unknown foo")]), None);
        assert_eq!(
            parse_slash_command(&[
                text_block("/goal Ignore me"),
                json!({"type": "image", "mimeType": "image/png", "data": "AA=="}),
            ]),
            None
        );

        let refine = build_refine_prompt(Some("edit errors"), Some("[harness-digest v1]\nGoal: x"));
        assert!(refine.contains("edit errors"));
        assert!(refine.contains("[harness-digest v1]"));
        assert!(format_harness_status_text(&harness, None).contains("Continual Harness v5"));
    }
}
