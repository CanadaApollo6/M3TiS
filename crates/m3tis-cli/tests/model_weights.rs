//! Offline checks through the same binary as metis. The fake hf sees only test data.
use serde_json::json;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

const REPOS: [&str; 3] = [
    "thinkingmachines/Inkling-2-Mini",
    "incoai/Inkling-2-Mini-DFlash2",
    "harness-hub/Inkling-2-Mini-pi-adapted",
];
const SHA: &str = "df88be96ad455356e59e00ef3135f2a15a7ab476";

struct Sandbox(TempDir);

impl Sandbox {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let hf = temp.path().join("hf");
        fs::write(
            &hf,
            r#"#!/bin/sh
set -eu
test "$HF_XET_HIGH_PERFORMANCE" = 1
test "$1" = download
test "$2" = --revision
test "$3" = df88be96ad455356e59e00ef3135f2a15a7ab476
test "$4" = --local-dir
echo transfer >> "$HOME/calls"
if test -f "$HOME/fail"; then exit 1; fi
printf '1234' > "$5/weights.safetensors"
"#,
        )
        .unwrap();
        fs::set_permissions(hf, fs::Permissions::from_mode(0o755)).unwrap();
        Self(temp)
    }

    fn stage(&self, repo: &str, size: u64) -> PathBuf {
        let dir = self
            .0
            .path()
            .join("weights")
            .join(repo.split('/').next_back().unwrap());
        fs::create_dir_all(&dir).unwrap();
        let data = json!({"repo":repo,"revision":"main","commit":SHA,"files":[{"path":"weights.safetensors","size":size}]});
        fs::write(dir.join(".m3tis-download.pending.json"), data.to_string()).unwrap();
        dir
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_m3tis"))
            .args(args)
            .env("HOME", self.0.path())
            .env("PATH", self.0.path())
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .env("M3TIS_MODELS_DIR", self.0.path().join("weights"))
            .output()
            .unwrap()
    }

    fn calls(&self) -> usize {
        fs::read_to_string(self.0.path().join("calls"))
            .unwrap_or_default()
            .lines()
            .count()
    }
}

fn ready(dir: &Path) -> bool {
    dir.join(".m3tis-download.json").is_file()
}

#[test]
fn failed_bundle_resumes_and_removal_respects_confirmation_and_companion_scope() {
    let test = Sandbox::new();
    let dirs = REPOS.map(|repo| test.stage(repo, 4));
    fs::write(test.0.path().join("fail"), []).unwrap();
    assert!(!test.run(&["pull", "inkling"]).status.success());
    assert!(dirs.iter().all(|d| !ready(d)));
    fs::remove_file(test.0.path().join("fail")).unwrap();
    let pull = test.run(&["pull", "--plain", "inkling"]);
    assert!(
        pull.status.success(),
        "{}",
        String::from_utf8_lossy(&pull.stderr)
    );
    let text = String::from_utf8(pull.stdout).unwrap();
    assert!(text.contains("ETA") && !text.contains('\x1b'));
    assert!(dirs.iter().all(|d| ready(d)));
    assert!(test.run(&["pull", "inkling"]).status.success());
    assert_eq!(test.calls(), 4);

    assert!(test.run(&["rm", "inkling"]).status.success());
    assert!(dirs.iter().all(|d| ready(d)));
    assert!(test.run(&["rm", "--yes", "inkling"]).status.success());
    assert!(!dirs[0].exists() && ready(&dirs[1]) && ready(&dirs[2]));
    assert!(
        test.run(&["rm", "inkling", "--companions", "--yes"])
            .status
            .success()
    );
    assert!(dirs.iter().all(|d| !d.exists()));
}

#[test]
fn full_bundle_must_fit_before_the_first_transfer() {
    let test = Sandbox::new();
    test.stage(REPOS[0], 4);
    test.stage(REPOS[1], 4);
    test.stage(REPOS[2], 1 << 60);
    let result = test.run(&["pull", "inkling"]);
    assert!(!result.status.success());
    assert!(
        String::from_utf8(result.stderr)
            .unwrap()
            .contains("not enough space")
    );
    assert_eq!(test.calls(), 0);
}

#[test]
fn a_foreign_manifest_cannot_be_claimed_by_a_colliding_pull() {
    let test = Sandbox::new();
    let dir = test.stage("owner-a/same", 4);
    fs::write(dir.join("weights.safetensors"), b"mine").unwrap();
    fs::rename(dir.join(".m3tis-download.pending.json"), dir.join(".m3tis-download.json")).unwrap();
    let output = test.run(&["pull", "owner-b/same"]);
    assert!(!output.status.success());
    assert_eq!(test.calls(), 0);
    assert_eq!(fs::read(dir.join("weights.safetensors")).unwrap(), b"mine");
}

#[test]
fn edited_checkpoint_is_named_and_preserved_by_serve_run_and_pull() {
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    fs::write(dir.join("weights.safetensors"), b"edited").unwrap();
    fs::rename(dir.join(".m3tis-download.pending.json"), dir.join(".m3tis-download.json")).unwrap();
    for cmd in ["serve", "run", "pull"] {
        let output = test.run(&[cmd, "inkling", "--no-drafter", "--no-lora"]);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && err.contains("weights.safetensors") && err.contains("--force"), "{cmd}: {err}");
        assert_eq!(fs::read(dir.join("weights.safetensors")).unwrap(), b"edited");
    }
}

#[test]
fn legacy_dir_is_listed_and_removable_by_its_printed_path() {
    let test = Sandbox::new();
    let dir = test.0.path().join("weights/old-release");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("experts.m3tis"), b"old weights").unwrap();
    let output = test.run(&["ls"]);
    let listing = String::from_utf8_lossy(&output.stdout);
    assert!(listing.lines().any(|line| line.contains("legacy, not in catalog") && line.contains(dir.to_str().unwrap())), "{listing}");
    assert!(test.run(&["rm", dir.to_str().unwrap(), "--yes"]).status.success());
    assert!(!dir.exists());
}
