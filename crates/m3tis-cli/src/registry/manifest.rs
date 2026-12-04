//! The pinned Hugging Face tree shared by status, preflight and transfer verification.

use super::{Repo, encode_revision_segment};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::path::{Component, Path};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Duration;

pub(super) const COMPLETE: &str = ".m3tis-download.json";
pub(super) const PENDING: &str = ".m3tis-download.pending.json";

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Manifest {
    pub repo: String,
    pub revision: String,
    pub commit: String,
    pub files: Vec<RepoFile>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct RepoFile {
    pub path: String,
    pub size: u64,
    #[serde(default)]
    pub etag: String,
}

impl Manifest {
    pub fn total(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    fn validate(&self, repo: Repo<'_>) -> Result<(), Box<dyn Error>> {
        if !self.repo.eq_ignore_ascii_case(repo.name) || self.revision != repo.rev() {
            return Err("download manifest belongs to another repository or revision".into());
        }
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

    pub fn read(path: &Path, repo: Repo<'_>) -> Result<Self, Box<dyn Error>> {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(format!("expected a regular manifest at {}", path.display()).into());
        }
        let manifest: Self = serde_json::from_reader(fs::File::open(path)?)?;
        manifest.validate(repo)?;
        Ok(manifest)
    }

    pub fn stage(&self, dir: &Path) -> Result<(), Box<dyn Error>> {
        let tmp = dir.join(".m3tis-download.tmp");
        // The directory is exclusively locked. A crash may have left the temp file.
        match fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        serde_json::to_writer(&file, self)?;
        file.sync_all()?;
        fs::rename(tmp, dir.join(PENDING))?;
        Ok(())
    }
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
        .filter(|item| item.kind == "file")
        .map(|item| RepoFile {
            path: item.path,
            size: item.size,
            etag: item.lfs.map_or(item.oid, |lfs| lfs.oid),
        })
        .collect())
}

fn fetch(repo: Repo<'_>) -> Result<Manifest, Box<dyn Error>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(12)))
        .build()
        .into();
    let get = |url: &str| {
        let mut request = agent.get(url);
        if let Ok(token) = std::env::var("HF_TOKEN")
            && !token.is_empty()
        {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        request.call()
    };
    let base = format!("https://huggingface.co/api/models/{}", repo.name);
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
        files,
    };
    manifest.validate(repo)?;
    Ok(manifest)
}

type Fetch = Arc<OnceLock<Result<Arc<Manifest>, String>>>;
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
    slot(repo)
        .get_or_init(|| {
            fetch(repo).map(Arc::new).map_err(|e| {
                format!(
                    "could not read {}@{} from Hugging Face: {e}",
                    repo.name,
                    repo.rev()
                )
            })
        })
        .clone()
}

pub(super) fn cached_size(repo: Repo<'_>) -> Option<u64> {
    slot(repo).get()?.as_ref().ok().map(|m| m.total())
}

#[cfg(test)]
mod tests {
    use super::*;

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
