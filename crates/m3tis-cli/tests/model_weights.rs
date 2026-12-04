//! Offline checks through the same binary as metis. The fake hf sees only test data.
use serde_json::json;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use tempfile::TempDir;

const REPOS: [&str; 3] = [
    "CanadaApollo6/Inkling-2-Mini-M3TiS-v2",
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

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_m3tis"));
        cmd.args(args)
            .env("HOME", self.0.path())
            .env("PATH", self.0.path())
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .env("M3TIS_MODELS_DIR", self.0.path().join("weights"))
            .env_remove("HF_TOKEN")
            .env_remove("HF_HOME")
            .env_remove("HF_TOKEN_PATH");
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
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

    assert!(!test.run(&["rm", "inkling"]).status.success());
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
    fs::rename(
        dir.join(".m3tis-download.pending.json"),
        dir.join(".m3tis-download.json"),
    )
    .unwrap();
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
    fs::rename(
        dir.join(".m3tis-download.pending.json"),
        dir.join(".m3tis-download.json"),
    )
    .unwrap();
    for cmd in ["serve", "run", "pull"] {
        let output = test.run(&[cmd, "inkling", "--no-drafter", "--no-lora"]);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success()
                && err.contains("weights.safetensors")
                && err.contains("--force"),
            "{cmd}: {err}"
        );
        assert_eq!(
            fs::read(dir.join("weights.safetensors")).unwrap(),
            b"edited"
        );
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
    assert!(
        listing
            .lines()
            .any(|line| line.contains("legacy, not in catalog")
                && line.contains(dir.to_str().unwrap())),
        "{listing}"
    );
    assert!(
        test.run(&["rm", dir.to_str().unwrap(), "--yes"])
            .status
            .success()
    );
    assert!(!dir.exists());
}

#[test]
fn missing_empty_and_relative_home_do_not_make_cwd_a_models_root() {
    let test = Sandbox::new();
    for root in ["models", ".cache/m3tis/models"] {
        let dam = test.0.path().join(root).join("Inkling-2-Mini-M3TiS-v2");
        fs::create_dir_all(&dam).unwrap();
        fs::write(dam.join("weight.m3tis"), b"keep").unwrap();
    }
    for home in [None, Some(""), Some(".")] {
        let run = |args: &[&str]| {
            let mut cmd = test.command(args);
            cmd.current_dir(test.0.path())
                .env_remove("M3TIS_MODELS_DIR")
                .env_remove("HOME");
            if let Some(value) = home {
                cmd.env("HOME", value);
            }
            cmd.output().unwrap()
        };
        assert!(run(&["rm", "inkling", "--yes"]).status.success());
        let output = run(&["pull", "inkling", "--no-lora", "--no-drafter"]);
        assert!(String::from_utf8_lossy(&output.stderr).contains("absolute HOME"));
        for root in ["models", ".cache/m3tis/models"] {
            assert!(
                test.0
                    .path()
                    .join(root)
                    .join("Inkling-2-Mini-M3TiS-v2/weight.m3tis")
                    .is_file()
            );
        }
    }
}

#[test]
fn download_follows_only_in_root_model_link_and_rm_names_both_paths() {
    use std::os::unix::fs::symlink;
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    let sibling = dir.with_file_name("installed-weights");
    fs::rename(&dir, &sibling).unwrap();
    symlink("installed-weights", &dir).unwrap();
    let pull = ["pull", "inkling", "--no-lora", "--no-drafter"];
    assert!(test.run(&pull).status.success());
    assert!(ready(&sibling));
    for target in ["inkling", dir.to_str().unwrap()] {
        let rm = test.run(&["rm", target, "--yes"]);
        let err = String::from_utf8_lossy(&rm.stderr);
        assert!(
            !rm.status.success()
                && err.contains(dir.to_str().unwrap())
                && err.contains(sibling.to_str().unwrap())
        );
    }
    fs::remove_file(&dir).unwrap();
    let outside = test.0.path().join("outside");
    fs::rename(sibling, &outside).unwrap();
    fs::rename(
        outside.join(".m3tis-download.json"),
        outside.join(".m3tis-download.pending.json"),
    )
    .unwrap();
    symlink(&outside, &dir).unwrap();
    assert!(!test.run(&pull).status.success());
    assert!(!ready(&outside));
    assert_eq!(test.calls(), 1);
}

#[test]
fn cleanup_removes_stale_incomplete_files_before_and_after_hf() {
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    let cache = dir.join(".cache/huggingface/download/nested");
    fs::create_dir_all(&cache).unwrap();
    fs::write(cache.join("before.incomplete"), b"abandoned").unwrap();
    fs::write(
        test.0.path().join("hf"),
        r#"#!/bin/sh
set -eu
test ! -e .cache/huggingface/download/nested/before.incomplete
echo unfinished > .cache/huggingface/download/nested/after.incomplete
echo kept > .cache/huggingface/download/nested/keep.metadata
printf 1234 > weights.safetensors
"#,
    )
    .unwrap();
    assert!(
        test.run(&["pull", "inkling", "--no-drafter", "--no-lora"])
            .status
            .success()
    );
    assert!(!cache.join("before.incomplete").exists() && !cache.join("after.incomplete").exists());
    assert!(cache.join("keep.metadata").exists());
}

#[test]
fn hf_failure_shows_bounded_redacted_diagnostics() {
    let test = Sandbox::new();
    test.stage(REPOS[0], 4);
    fs::write(
        test.0.path().join("hf"),
        r#"#!/bin/sh
echo discard-first-line >&2
i=1
while test "$i" -lt 20; do echo "detail $i" >&2; i=$((i + 1)); done
echo "403 gated repository, hf_fakeToken and Authorization: Bearer opaque-value and $HF_TOKEN" >&2
exit 1
"#,
    )
    .unwrap();
    let result = test
        .command(&["pull", "inkling", "--no-drafter", "--no-lora"])
        .env("HF_TOKEN", "env-test-value")
        .output()
        .unwrap();
    assert!(!result.status.success());
    let err = String::from_utf8(result.stderr).unwrap();
    assert!(err.contains("403 gated repository") && err.contains("detail 1\n"));
    for secret in [
        "discard-first-line",
        "fakeToken",
        "opaque-value",
        "env-test-value",
    ] {
        assert!(!err.contains(secret));
    }
}

#[test]
fn run_continues_with_ready_checkpoint_when_companions_are_offline_or_too_large() {
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    fs::write(dir.join("weights.safetensors"), b"1234").unwrap();
    fs::rename(
        dir.join(".m3tis-download.pending.json"),
        dir.join(".m3tis-download.json"),
    )
    .unwrap();
    for marker in ["HF_HUB_OFFLINE", "not enough space"] {
        if marker == "not enough space" {
            for repo in &REPOS[1..] {
                test.stage(repo, 1 << 60);
            }
        }
        let output = test.run(&["run", "inkling"]);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            err.contains("Skipped optional drafter")
                && err.contains("Skipped optional LoRA")
                && err.contains(marker),
            "{err}"
        );
        // The tiny fixture deliberately lacks a pack or native config. Reaching
        // the loader's pack lookup proves optional acquisition let launch proceed.
        assert!(err.contains("no *.m3tis file found"), "{err}");
    }
    assert_eq!(test.calls(), 0);
}

#[test]
fn hf_child_exits_with_parent_and_releases_the_directory() {
    use std::time::{Duration, Instant};
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    fs::write(
        test.0.path().join("hf"),
        "#!/bin/sh\necho $$ > \"$HOME/hf-pid\"\nexec /bin/sleep 12\n",
    )
    .unwrap();
    let mut metis = test
        .command(&["pull", "inkling", "--no-drafter", "--no-lora"])
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let pid_file = test.0.path().join("hf-pid");
    let until = Instant::now() + Duration::from_secs(3);
    while !pid_file.is_file() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(10));
    }
    let pid: i32 = fs::read_to_string(pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let busy = test.run(&["rm", "inkling", "--yes"]);
    assert!(!busy.status.success() && String::from_utf8_lossy(&busy.stderr).contains("busy"));
    metis.kill().unwrap();
    metis.wait().unwrap();
    while fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|s| !s.contains(") Z ")) {
        assert!(Instant::now() < until, "hf still running");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(test.run(&["rm", "inkling", "--yes"]).status.success());
    assert!(!dir.exists());
}

#[test]
fn rm_companions_preserves_every_directory_when_another_model_uses_the_drafter() {
    use std::os::unix::fs::symlink;
    let test = Sandbox::new();
    let dirs = REPOS.map(|r| test.stage(r, 4));
    // Without a manifest this is an existing user-installed shared drafter.
    fs::remove_file(dirs[1].join(".m3tis-download.pending.json")).unwrap();
    fs::write(dirs[1].join("weights.safetensors"), b"1234").unwrap();
    symlink(&dirs[1], dirs[1].with_file_name("Qwen3.8-27B-DFlash2")).unwrap();
    let result = test.run(&["rm", "inkling", "--companions", "--yes"]);
    assert!(!result.status.success());
    let err = String::from_utf8_lossy(&result.stderr);
    assert!(err.contains("used by qwen3.8-27b"), "{err}");
    assert!(dirs.iter().all(|d| d.exists()));
}

// Serve only these responses to one CLI invocation. No real token or model root is used.
fn with_hub(mut cmd: Command, responses: &[serde_json::Value], token: &str) -> Output {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut child = cmd
        .env(
            "HF_ENDPOINT",
            format!("http://{}", listener.local_addr().unwrap()),
        )
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(4);
    let mut count = 0;
    loop {
        match listener.accept() {
            Ok((mut socket, _)) => {
                socket.set_nonblocking(false).unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut headers = BufReader::new(&socket)
                    .lines()
                    .map(Result::unwrap)
                    .take_while(|s| !s.is_empty())
                    .collect::<Vec<_>>();
                assert!(headers.remove(0).starts_with("GET /api/models/"));
                let auth = headers.iter().find_map(|h| {
                    let (name, value) = h.split_once(':')?;
                    name.eq_ignore_ascii_case("authorization")
                        .then_some(value.trim())
                });
                assert_eq!(auth, Some(format!("Bearer {token}").as_str()));
                let body = responses
                    .get(count)
                    .expect("unexpected API call")
                    .to_string();
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
                count += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if child.try_wait().unwrap().is_some() {
                    break;
                }
                if Instant::now() > deadline {
                    child.kill().unwrap();
                    panic!("Hub fixture timed out");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(count, responses.len());
    child.wait_with_output().unwrap()
}

#[test]
fn token_precedence_endpoint_offline_and_reserved_manifest_exclusion() {
    let test = Sandbox::new();
    let home = test.0.path();
    fs::write(
        home.join("hf"),
        r#"#!/bin/sh
set -eu
read -r expected < "$HOME/expected-token"
test "$HF_TOKEN" = "$expected"
printf 1234 > weights.safetensors
"#,
    )
    .unwrap();
    let paths = [
        home.join("custom-token"),
        home.join("hub-home/token"),
        home.join(".cache/huggingface/token"),
    ];
    let tokens = ["explicit-path", "hub-home", "default-home"];
    for (p, val) in paths.iter().zip(tokens) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, format!(" {val}\n")).unwrap();
    }
    for (index, token) in ["env-value", tokens[0], tokens[1], tokens[2]]
        .into_iter()
        .enumerate()
    {
        fs::write(home.join("expected-token"), format!("{token}\n")).unwrap();
        let name = format!("new-{index}");
        let repo = format!("test/{name}");
        let mut cmd = test.command(&["pull", &repo]);
        cmd.env_remove("HF_HUB_OFFLINE")
            .env("HF_TOKEN_PATH", &paths[0])
            .env("HF_HOME", paths[1].parent().unwrap());
        if index == 0 {
            cmd.env("HF_TOKEN", token);
        }
        if index >= 2 {
            fs::write(&paths[index - 2], " \n").unwrap();
        }
        let responses = [
            json!({"sha":SHA}),
            json!([{"type":"file","oid":"x","size":4,"path":"weights.safetensors"},
                   {"type":"file","oid":"y","size":300,"path":".m3tis-download.json"}]),
        ];
        let output = with_hub(cmd, &responses, token);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let saved: serde_json::Value = serde_json::from_slice(
            &fs::read(
                home.join("weights")
                    .join(format!("test--{name}/.m3tis-download.json")),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(saved["files"].as_array().unwrap().len(), 1);
    }
    let offline = with_hub(test.command(&["pull", "test/offline"]), &[], "");
    assert!(
        !offline.status.success()
            && String::from_utf8_lossy(&offline.stderr).contains("HF_HUB_OFFLINE=1")
    );
}

#[test]
fn force_keeps_verified_bytes_even_when_the_whole_model_exceeds_free_space() {
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    let large = dir.join("large.safetensors");
    let stat = rustix::fs::statvfs(&dir).unwrap();
    let size = stat.f_bavail * stat.f_frsize + 8192;
    fs::File::create(&large).unwrap().set_len(size).unwrap(); // sparse test fixture
    let stamp = fs::metadata(&large).unwrap().modified().unwrap();
    let old = json!({"repo":REPOS[0],"revision":"main","commit":SHA,"files":[
        {"path":"large.safetensors","size":size,"etag":"large-object","modified":stamp}
    ]});
    fs::remove_file(dir.join(".m3tis-download.pending.json")).unwrap();
    fs::write(dir.join(".m3tis-download.json"), old.to_string()).unwrap();
    let mut cmd = test.command(&["pull", "--force", "inkling", "--no-drafter", "--no-lora"]);
    cmd.env_remove("HF_HUB_OFFLINE")
        .env("HF_TOKEN", "test-value");
    let output = with_hub(
        cmd,
        &[
            json!({"sha":SHA}),
            json!([
                {"type":"file","path":"large.safetensors","size":size,"oid":"large-object"},
                {"type":"file","path":"weights.safetensors","size":4,"oid":"new-object"}
            ]),
        ],
        "test-value",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(fs::metadata(large).unwrap().modified().unwrap(), stamp);
    assert_eq!(fs::read(dir.join("weights.safetensors")).unwrap(), b"1234");
}

#[test]
fn force_refuses_a_foreign_repo_or_revision_even_in_its_flat_destination() {
    let test = Sandbox::new();
    let root = test.0.path().join("weights");
    for (owner, rev) in [("elsewhere/store", "main"), ("example/store", "old-branch")] {
        let dir = root.join("example--store");
        fs::create_dir_all(&dir).unwrap();
        let manifest = json!({"repo":owner,"revision":rev,"commit":SHA,"files":[{"path":"weights.safetensors","size":4}]});
        fs::write(dir.join(".m3tis-download.json"), manifest.to_string()).unwrap();
        fs::write(dir.join("weights.safetensors"), b"keep").unwrap();
        let output = test.run(&["pull", "example/store", "--force"]);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && err.contains("belongs to"),
            "{err}"
        );
        assert_eq!(fs::read(dir.join("weights.safetensors")).unwrap(), b"keep");
    }
}

#[test]
fn same_size_local_edit_requires_force_and_force_restores_the_file() {
    use std::fs::FileTimes;
    use std::time::{Duration, SystemTime};
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    let args = ["pull", "inkling", "--no-drafter", "--no-lora"];
    assert!(test.run(&args).status.success());
    let file = dir.join("weights.safetensors");
    fs::write(&file, b"edit").unwrap();
    fs::File::open(&file)
        .unwrap()
        .set_times(FileTimes::new().set_modified(SystemTime::now() + Duration::from_secs(3)))
        .unwrap();
    let denied = test.run(&args);
    assert!(!denied.status.success());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("weights.safetensors"));
    let mut force = test.command(&args);
    force
        .arg("--force")
        .env_remove("HF_HUB_OFFLINE")
        .env("HF_TOKEN", "test-value");
    let output = with_hub(
        force,
        &[
            json!({"sha":SHA}),
            json!([{"type":"file","oid":"new-object","size":4,"path":"weights.safetensors"}]),
        ],
        "test-value",
    );
    assert!(output.status.success());
    assert_eq!(fs::read(file).unwrap(), b"1234");
}

#[test]
fn two_owners_can_pull_same_name_including_through_explicit_run_lora() {
    let test = Sandbox::new();
    let responses = [
        json!({"sha":SHA}),
        json!([{"type":"file","path":"weights.safetensors","size":4,"oid":"test-object"}]),
    ];
    let pull = |args: &[&str]| {
        let mut cmd = test.command(args);
        cmd.env_remove("HF_HUB_OFFLINE")
            .env("HF_TOKEN", "test-value");
        with_hub(cmd, &responses, "test-value")
    };
    assert!(pull(&["pull", "alice/adapter"]).status.success());
    let models = test.0.path().join("weights");
    let first = models.join("alice--adapter");
    // Include the layout used by an earlier CLI.
    fs::rename(&first, models.join("adapter")).unwrap();
    let checkpoint = test.0.path().join("checkpoint");
    fs::create_dir(&checkpoint).unwrap();
    fs::write(checkpoint.join("experts.m3tis"), []).unwrap();
    // Stops at the missing tokenizer, after explicit LoRA resolution and before CUDA.
    let output = pull(&["run", checkpoint.to_str().unwrap(), "--lora", "bob/adapter"]);
    assert!(!output.status.success());
    let original = fs::read_to_string(models.join("adapter/.m3tis-download.json")).unwrap();
    assert!(original.contains("alice/adapter"));
    let second = fs::read_to_string(models.join("bob--adapter/.m3tis-download.json")).unwrap();
    assert!(second.contains("bob/adapter"));
    assert_eq!(test.calls(), 2);
}

#[test]
fn force_reuses_unmanaged_hub_objects_by_content() {
    let test = Sandbox::new();
    let dir = test.0.path().join("weights/Inkling-2-Mini-M3TiS-v2");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("model.safetensors"), b"1234").unwrap();
    fs::write(dir.join("config.json"), b"{}").unwrap();
    let mut cmd = test.command(&["pull", "--force", "inkling", "--no-drafter", "--no-lora"]);
    cmd.env_remove("HF_HUB_OFFLINE")
        .env("HF_TOKEN", "test-value");
    let output = with_hub(
        cmd,
        &[
            json!({"sha":SHA}),
            json!([
                {"type":"file","path":"model.safetensors","size":4,"oid":"blob","lfs":{"oid":"03ac674216f3e15c761ee1a5e255f067953623c8b388b4459e13f978d7c846f4"}},
                {"type":"file","path":"config.json","size":2,"oid":"9e26dfeeb6e641a33dae4961196235bdb965b21b"}
            ]),
        ],
        "test-value",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(ready(&dir));
    assert_eq!(test.calls(), 0);
}

#[test]
fn rm_through_a_linked_parent_deletes_only_the_selected_directory() {
    use std::os::unix::fs::symlink;
    let test = Sandbox::new();
    let dir = test.stage(REPOS[0], 4);
    let parent = test.0.path().join("link-to-home");
    symlink(test.0.path(), &parent).unwrap();
    let result = test
        .command(&["rm", "inkling", "--yes"])
        .env("M3TIS_MODELS_DIR", parent.join("weights"))
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(!dir.exists() && parent.is_symlink() && parent.join("weights").is_dir());
}
