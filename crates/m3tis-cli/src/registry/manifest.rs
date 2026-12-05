//! The pinned Hugging Face tree shared by status, preflight and transfer verification.

use super::{Repo, encode_revision_segment};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

pub(super) const COMPLETE: &str = ".m3tis-download.json";
pub(super) const PENDING: &str = ".m3tis-download.pending.json";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Manifest {
    pub repo: String,
    pub revision: String,
    pub commit: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub refresh: bool,
    pub files: Vec<RepoFile>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RepoFile {
    pub path: String,
    pub size: u64,
    #[serde(default)]
    pub etag: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified: Option<std::time::SystemTime>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stamp: Option<FileStamp>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct FileStamp {
    dev: u64,
    ino: u64,
    ctime: (i64, i64),
}

impl From<&fs::Metadata> for FileStamp {
    fn from(meta: &fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            ctime: (meta.ctime(), meta.ctime_nsec()),
        }
    }
}

impl RepoFile {
    pub fn unchanged_since(&self, meta: &fs::Metadata, marker: &fs::Metadata) -> bool {
        if let Some(stamp) = self.stamp {
            return stamp == FileStamp::from(meta)
                && self
                    .modified
                    .is_none_or(|mtime| meta.modified().ok() == Some(mtime));
        }
        // Markers from older versions only carry the modification time.
        let sealed = (marker.ctime(), marker.ctime_nsec());
        let time_matches = self.modified.map_or_else(
            || (meta.mtime(), meta.mtime_nsec()) <= sealed,
            |mtime| Some(mtime) == meta.modified().ok(),
        );
        time_matches && (meta.ctime(), meta.ctime_nsec()) <= sealed
    }

    pub fn matches_object(&self, path: &Path) -> io::Result<bool> {
        use ring::digest::{Context, SHA1_FOR_LEGACY_USE_ONLY, SHA256};
        let mut digest = match self.etag.len() {
            64 => Context::new(&SHA256),
            40 => {
                let mut ctx = Context::new(&SHA1_FOR_LEGACY_USE_ONLY);
                ctx.update(format!("blob {}\0", self.size).as_bytes());
                ctx
            }
            _ => return Ok(false),
        };
        let mut input = fs::File::open(path)?;
        let mut buf = vec![0; 256 * 1024];
        loop {
            let n = input.read(&mut buf)?;
            if n == 0 {
                break;
            }
            digest.update(&buf[..n]);
        }
        let hex: String = digest
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Ok(hex.eq_ignore_ascii_case(&self.etag))
    }
}

impl Manifest {
    pub fn total(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Whether the download brings its own expert pack, so m3tis builds none after it.
    pub fn ships_pack(&self) -> bool {
        self.files.iter().any(|f| f.path.ends_with(".m3tis"))
    }

    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if !valid_sha(&self.commit) || self.files.is_empty() {
            return Err("invalid commit or empty file list in download manifest".into());
        }
        let mut paths = HashSet::new();
        for file in &self.files {
            let path = Path::new(&file.path);
            if path.as_os_str().is_empty()
                || file.path.chars().any(char::is_control)
                || !path.components().all(|c| matches!(c, Component::Normal(_)))
                || file.path.starts_with(".m3tis-download")
                || path.starts_with(".cache/huggingface")
                || !paths.insert(path)
            {
                return Err("invalid or duplicate file path in download manifest".into());
            }
        }
        self.files
            .iter()
            .try_fold(0u64, |sum, f| sum.checked_add(f.size))
            .ok_or("invalid total in download manifest")?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(format!("expected a regular manifest at {}", path.display()).into());
        }
        let mut manifest: Self = serde_json::from_reader(fs::File::open(path)?)?;
        manifest.files.retain(|f| f.path != COMPLETE);
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn matches(&self, repo: Repo<'_>) -> bool {
        self.repo.eq_ignore_ascii_case(repo.name) && self.revision == repo.rev()
    }

    pub fn read(path: &Path, repo: Repo<'_>) -> Result<Self, Box<dyn Error>> {
        let manifest = Self::load(path)?;
        if !manifest.matches(repo) {
            return Err(format!(
                "{} belongs to {}@{}",
                path.display(),
                manifest.repo,
                manifest.revision
            )
            .into());
        }
        Ok(manifest)
    }

    pub fn stage(&self, dir: &Path) -> Result<(), Box<dyn Error>> {
        replace_marker(dir, PENDING, &serde_json::to_vec(self)?)?;
        Ok(())
    }

    pub fn publish(&self, dir: &Path) -> Result<(), Box<dyn Error>> {
        replace_marker(dir, COMPLETE, &serde_json::to_vec(self)?)?;
        match fs::remove_file(dir.join(PENDING)) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            result => result?,
        }
        Ok(())
    }
}

pub(super) fn replace_marker(dir: &Path, name: &str, contents: &[u8]) -> io::Result<()> {
    let tmp = dir.join(".m3tis-download.tmp");
    // The directory is exclusively locked. A crash may have left the temp file.
    match fs::remove_file(&tmp) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        result => result?,
    }
    let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
    file.write_all(contents)?;
    file.sync_all()?;
    fs::rename(tmp, dir.join(name))
}

fn valid_sha(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Deserialize)]
struct TreeItem {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    size: u64,
    oid: String,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    oid: String,
}

fn parse_tree(body: &[u8]) -> serde_json::Result<Vec<RepoFile>> {
    let tree: Vec<TreeItem> = serde_json::from_slice(body)?;
    Ok(tree
        .into_iter()
        .filter(|item| item.kind == "file" && item.path != COMPLETE)
        .map(|item| RepoFile {
            path: item.path,
            size: item.size,
            etag: item.lfs.map_or(item.oid, |lfs| lfs.oid),
            modified: None,
            stamp: None,
        })
        .collect())
}

fn env_enabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_uppercase().as_str(),
            "1" | "ON" | "YES" | "TRUE"
        )
    })
}

pub(super) fn implicit_token() -> Option<String> {
    if env_enabled("HF_HUB_DISABLE_IMPLICIT_TOKEN") {
        None
    } else {
        hub_token()
    }
}

pub(super) fn hub_token() -> Option<String> {
    let token = std::env::var("HF_TOKEN").unwrap_or_default();
    if !token.trim().is_empty() {
        return Some(token.trim().to_owned());
    }
    [
        std::env::var_os("HF_TOKEN_PATH").map(std::path::PathBuf::from),
        std::env::var_os("HF_HOME")
            .filter(|s| !s.is_empty())
            .map(|p| Path::new(&p).join("token")),
        std::env::var_os("XDG_CACHE_HOME")
            .filter(|p| !p.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| super::absolute_home().map(|p| p.join(".cache")))
            .map(|p| p.join("huggingface/token")),
    ]
    .into_iter()
    .flatten()
    .find_map(|p| {
        let token = fs::read_to_string(p).ok()?;
        let token = token.trim();
        (!token.is_empty()).then(|| token.to_owned())
    })
}

fn fetch(repo: Repo<'_>) -> Result<Manifest, Box<dyn Error>> {
    for name in ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"] {
        if env_enabled(name) {
            return Err(format!("{name}={}; Hub access is disabled", std::env::var(name)?).into());
        }
    }
    let token = implicit_token();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(12)))
        .build()
        .into();
    let get = |url: &str| {
        let mut request = agent.get(url);
        if let Some(token) = &token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        request.call()
    };
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let base = format!(
        "{}/api/models/{}",
        endpoint.trim_end_matches('/'),
        repo.name
    );
    let rev = encode_revision_segment(repo.rev());
    #[derive(Deserialize)]
    struct Revision {
        sha: String,
    }
    let revision: Revision = serde_json::from_slice(
        &get(&format!("{base}/revision/{rev}?expand%5B%5D=sha"))?
            .body_mut()
            .read_to_vec()?,
    )?;
    if !valid_sha(&revision.sha) {
        return Err("Hugging Face returned an invalid commit".into());
    }
    let tree = format!("{base}/tree/{}?", revision.sha);
    let mut url = format!("{tree}recursive=1");
    let mut files = Vec::new();
    loop {
        let mut response = get(&url)?;
        let next = response
            .headers()
            .get("link")
            .and_then(|v| v.to_str().ok())
            .and_then(|links| links.split(',').find(|l| l.contains("rel=\"next\"")))
            .and_then(|link| link.split_once('<')?.1.split_once('>'))
            .map(|(url, _)| url.to_owned());
        files.extend(parse_tree(&response.body_mut().read_to_vec()?)?);
        match next {
            Some(next) if next.starts_with(&tree) && next != url => url = next,
            Some(_) => return Err("unexpected Hugging Face pagination link".into()),
            None => break,
        }
    }
    let manifest = Manifest {
        repo: repo.name.into(),
        revision: repo.rev().into(),
        commit: revision.sha,
        refresh: false,
        files,
    };
    manifest.validate()?;
    Ok(manifest)
}

type Fetch = Arc<Mutex<Option<Arc<Manifest>>>>;
static TREES: LazyLock<Mutex<HashMap<(String, String), Fetch>>> = LazyLock::new(Default::default);

fn slot(repo: Repo<'_>) -> Fetch {
    TREES
        .lock()
        .unwrap()
        .entry((repo.name.into(), repo.rev().into()))
        .or_default()
        .clone()
}

pub(super) fn remote(repo: Repo<'_>) -> Result<Arc<Manifest>, String> {
    cached_tree(repo, || fetch(repo))
}

pub(super) fn cached_tree(
    repo: Repo<'_>,
    load: impl FnOnce() -> Result<Manifest, Box<dyn Error>>,
) -> Result<Arc<Manifest>, String> {
    let slot = slot(repo);
    let mut cached = slot.lock().unwrap();
    if let Some(m) = cached.as_ref() {
        return Ok(m.clone());
    }
    let manifest = Arc::new(load().map_err(|e| {
        format!(
            "could not read {}@{} from Hugging Face: {e}",
            repo.name,
            repo.rev()
        )
    })?);
    *cached = Some(manifest.clone());
    Ok(manifest)
}

pub(super) fn cached_size(repo: Repo<'_>) -> Option<u64> {
    slot(repo).try_lock().ok()?.as_ref().map(|m| m.total())
}

pub(super) fn cached_ships_pack(repo: Repo<'_>) -> Option<bool> {
    slot(repo).try_lock().ok()?.as_ref().map(|m| m.ships_pack())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_background_tree_lookup_retries_and_only_caches_success() {
        let repo = Repo {
            name: "test/retry",
            revision: None,
        };
        assert!(cached_tree(repo, || Err("temporary failure".into())).is_err());
        assert_eq!(cached_size(repo), None);
        let tree = cached_tree(repo, || {
            Ok(Manifest {
                repo: repo.name.into(),
                revision: "main".into(),
                commit: "a".repeat(40),
                refresh: false,
                files: parse_tree(include_bytes!("../../testdata/inkling-adapter-tree.json"))?,
            })
        })
        .unwrap();
        assert_eq!(cached_size(repo), Some(116_906_019));
        assert!(Arc::ptr_eq(
            &tree,
            &cached_tree(repo, || panic!("unexpected refetch")).unwrap()
        ));
    }

    #[test]
    fn recorded_recursive_inkling_tree_includes_nested_files_and_lfs_sizes() {
        let files = parse_tree(include_bytes!("../../testdata/inkling-adapter-tree.json")).unwrap();
        assert_eq!(files.len(), 18);
        let adapter = files
            .iter()
            .find(|f| f.path == "vllm/adapter_model.safetensors")
            .unwrap();
        assert_eq!(adapter.size, 53_504_520);
        assert_eq!(adapter.etag.len(), 64);
        assert_eq!(files.iter().map(|f| f.size).sum::<u64>(), 116_906_019);
    }
}
