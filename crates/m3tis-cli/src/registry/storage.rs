use super::manifest::{self, COMPLETE, Manifest, PENDING};
use super::{
    Repo, default_download_dir_rev, dir_looks_populated, local_repo_candidates_rev, models_roots,
};
use rustix::fs::{AtFlags, CWD, Dir, Mode, OFlags, ResolveFlags, openat2, statvfs, unlinkat};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    OnDisk(u64),
    Partial { present: u64, total: Option<u64> },
    Remote(Option<u64>),
}

impl Status {
    pub fn present(self) -> u64 {
        match self {
            Self::OnDisk(size) => size,
            Self::Partial { present, .. } => present,
            Self::Remote(_) => 0,
        }
    }

    pub fn total(self) -> Option<u64> {
        match self {
            Self::OnDisk(size) => Some(size),
            Self::Partial { total, .. } | Self::Remote(total) => total,
        }
    }

    pub fn badge(self) -> String {
        match self {
            Self::OnDisk(_) => "on disk".into(),
            Self::Partial {
                present,
                total: Some(total),
            } if total > 0 => format!(
                "partial {:.0}%",
                (present as f64 / total as f64 * 100.).floor().min(99.)
            ),
            Self::Partial { .. } => "partial".into(),
            Self::Remote(_) => "download".into(),
        }
    }

    pub fn size_label(self) -> String {
        let total = self
            .total()
            .map(bytes)
            .unwrap_or_else(|| "size unknown".into());
        match self {
            Self::Partial { present, .. } => format!("{} / {total}", bytes(present)),
            _ => total,
        }
    }
}

pub(crate) fn bytes(size: u64) -> String {
    for (unit, divisor) in [("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)] {
        if size as f64 >= divisor {
            return format!("{:.1} {unit}", size as f64 / divisor);
        }
    }
    format!("{size} B")
}

// Do not follow symlinks inside a weights directory.
fn walk(dir: &Path, visit: &mut impl FnMut(&Path, &fs::Metadata)) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            result => result?,
        };
        visit(&path, &meta);
        if meta.is_dir() {
            walk(&path, visit)?;
        }
    }
    Ok(())
}

pub(super) fn check_download_directory(dir: &Path) -> Result<(), Box<dyn Error>> {
    let mut link = None;
    walk(dir, &mut |p, m| {
        if m.is_symlink() {
            link = Some(p.to_owned());
        }
    })?;
    if let Some(path) = link {
        return Err(format!(
            "refusing to write through a download directory containing a symlink: {}",
            path.display()
        )
        .into());
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct DiskUsage {
    links: HashMap<(u64, u64), u64>,
}

impl DiskUsage {
    pub fn measure(&mut self, dir: &Path, removing: bool) -> io::Result<u64> {
        let mut bytes = 0;
        let mut count = |_: &Path, m: &fs::Metadata| {
            let links = self.links.entry((m.dev(), m.ino())).or_default();
            *links += 1;
            let required = if removing && !m.is_dir() {
                m.nlink()
            } else {
                1
            };
            if *links == required {
                bytes += m.blocks() * 512;
            }
        };
        count(dir, &fs::metadata(dir)?);
        walk(dir, &mut count)?;
        Ok(bytes)
    }
}

pub(super) struct Progress {
    pub present: u64,
    pub reusable: u64,
    pub complete: bool,
    pub current: Option<String>,
}

pub(super) fn progress(dir: &Path, manifest: &Manifest) -> Progress {
    measure_progress(dir, manifest, false)
}

// During a refresh, an old file can have the new file's size. HF writes the
// resolved etag to line two of its per-file metadata after the replacement.
pub(super) fn measure_progress(dir: &Path, manifest: &Manifest, refreshing: bool) -> Progress {
    let cache = dir.join(".cache/huggingface/download");
    let mut partials = HashMap::new();
    let _ = walk(&cache, &mut |p, m| {
        if m.is_file()
            && p.extension().is_some_and(|s| s == "incomplete")
            && let Some(etag) = p.file_stem().and_then(|f| Path::new(f).extension())
            && let Ok(parent) = p.parent().unwrap().strip_prefix(&cache)
        {
            partials.insert(
                (parent.to_owned(), etag.to_owned()),
                (m.len().min(m.blocks() * 512), m.modified().ok()),
            );
        }
    });
    let mut state = Progress {
        present: 0,
        reusable: 0,
        complete: true,
        current: None,
    };
    let mut latest = None::<SystemTime>;
    for f in &manifest.files {
        let file = Path::new(&f.path);
        let size = fs::symlink_metadata(dir.join(file))
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        let size = size.filter(|&len| {
            if !refreshing || len != f.size {
                return true;
            }
            let mut name = file.as_os_str().to_owned();
            name.push(".metadata");
            fs::read_to_string(cache.join(name))
                .is_ok_and(|data| data.lines().nth(1) == Some(&f.etag))
        });
        if size == Some(f.size) {
            state.present += f.size;
            state.reusable += f.size;
            continue;
        }
        state.complete = false;
        let partial = partials.remove(&(file.parent().unwrap().to_owned(), f.etag.as_str().into()));
        let (resumed, modified) = partial.unwrap_or_default();
        let resumed = resumed.min(f.size);
        state.reusable += resumed;
        state.present += size.unwrap_or_default().max(resumed).min(f.size);
        if state.current.is_none() || modified > latest {
            state.current = Some(f.path.clone());
            latest = modified;
        }
    }
    state
}

#[derive(Debug)]
pub(crate) struct Located<'a> {
    pub repo: Repo<'a>,
    pub dir: PathBuf,
    status: Status,
}

impl Located<'_> {
    pub fn status(&self) -> Status {
        match self.status {
            Status::Remote(None) => Status::Remote(manifest::cached_size(self.repo)),
            Status::Partial {
                present,
                total: None,
            } => Status::Partial {
                present,
                total: manifest::cached_size(self.repo),
            },
            status => status,
        }
    }

    pub fn ready(&self) -> bool {
        matches!(self.status, Status::OnDisk(_))
    }

    pub fn needs_tree(&self) -> bool {
        self.status.total().is_none()
    }
}

fn status_at(repo: Repo<'_>, dir: &Path) -> Status {
    for (name, finished) in [(PENDING, false), (COMPLETE, true)] {
        let path = dir.join(name);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Ok(m) if m.is_file() => {
                if let Ok(manifest) = Manifest::read(&path, repo) {
                    let p = progress(dir, &manifest);
                    let total = manifest.total();
                    if finished && p.complete {
                        return Status::OnDisk(total);
                    }
                    return Status::Partial {
                        present: p.present,
                        total: Some(total),
                    };
                }
            }
            _ => {}
        }
        return Status::Partial {
            present: 0,
            total: None,
        };
    }
    if dir_looks_populated(dir) {
        let mut size = 0;
        let _ = walk(dir, &mut |_, m| {
            if m.is_file() {
                size += m.len();
            }
        });
        return Status::OnDisk(size);
    }
    let mut incomplete = None;
    let _ = walk(&dir.join(".cache/huggingface/download"), &mut |p, m| {
        if m.is_file() && p.extension().is_some_and(|s| s == "incomplete") {
            *incomplete.get_or_insert(0) += m.len().min(m.blocks() * 512);
        }
    });
    match incomplete {
        Some(present) => Status::Partial {
            present,
            total: None,
        },
        None => Status::Remote(None),
    }
}

pub(super) fn locate(repo: Repo<'_>) -> Located<'_> {
    let mut partial = None;
    for dir in local_repo_candidates_rev(repo.name, repo.revision) {
        let status = status_at(repo, &dir);
        match status {
            Status::OnDisk(_) => return Located { repo, dir, status },
            Status::Partial { .. } if partial.is_none() => {
                partial = Some(Located { repo, dir, status })
            }
            _ => {}
        }
    }
    partial.unwrap_or_else(|| Located {
        repo,
        dir: default_download_dir_rev(repo.name, repo.revision),
        status: Status::Remote(None),
    })
}

pub(super) fn filesystem(path: &Path) -> io::Result<(u64, u64)> {
    let mut path = std::path::absolute(path)?;
    loop {
        match fs::metadata(&path) {
            Ok(m) => {
                let stat = statvfs(&path)?;
                return Ok((m.dev(), stat.f_bavail * stat.f_frsize));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound && path.pop() => {}
            Err(e) => return Err(e),
        }
    }
}

pub(crate) fn free_space(path: &Path) -> Option<u64> {
    filesystem(path).ok().map(|(_, free)| free)
}

pub(super) fn confirm(question: &str) -> io::Result<bool> {
    print!("{question} [y/N] ");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

// Keep the root descriptor alive across confirmation and recursive deletion.
// The kernel rejects symlinks in every component of the root and in the target.
struct Removal {
    root: File,
    directory: File,
    path: PathBuf,
}

impl Removal {
    fn open(path: PathBuf, roots: &[PathBuf]) -> Result<Self, Box<dyn Error>> {
        let parent = path.parent().ok_or("refusing to remove a models root")?;
        if !roots.iter().any(|root| root == parent)
            || roots.iter().any(|root| root.starts_with(&path))
            || path.file_name().is_none()
            || path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(format!("outside models roots: {}", path.display()).into());
        }
        let flags = OFlags::DIRECTORY | OFlags::RDONLY | OFlags::CLOEXEC;
        let root = File::from(
            openat2(CWD, parent, flags, Mode::empty(), ResolveFlags::NO_SYMLINKS)
                .map_err(|e| format!("refusing models root {}: {e}", parent.display()))?,
        );
        let directory = File::from(
            openat2(
                &root,
                path.file_name().unwrap(),
                flags,
                Mode::empty(),
                ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_XDEV,
            )
            .map_err(|e| format!("refusing removal of {}: {e}", path.display()))?,
        );
        directory
            .try_lock()
            .map_err(|e| format!("{} is busy: {e}", path.display()))?;
        Ok(Self {
            root,
            directory,
            path,
        })
    }

    fn approved_dir(&self) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.directory.as_raw_fd()))
    }

    fn remove(self) -> Result<(), Box<dyn Error>> {
        let name = self.path.file_name().unwrap();
        let now = rustix::fs::statat(&self.root, name, AtFlags::SYMLINK_NOFOLLOW)?;
        let approved = self.directory.metadata()?;
        if (now.st_dev, now.st_ino) != (approved.dev(), approved.ino()) {
            return Err(format!("{} changed during confirmation", self.path.display()).into());
        }
        // Keep the pending marker until the last unlink. After an interrupted rm,
        // surviving legacy shards must never qualify the directory for launch.
        match File::options()
            .write(true)
            .create_new(true)
            .open(self.approved_dir().join(PENDING))
        {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        remove_contents(&self.directory, true)?;
        unlinkat(&self.directory, PENDING, AtFlags::empty())?;
        unlinkat(&self.root, name, AtFlags::REMOVEDIR)?;
        Ok(())
    }
}

// Descend by directory descriptor. A nested symlink is unlinked as a leaf,
// and a nested mount (including a bind mount on the same device) is refused.
fn remove_contents(dir: &File, preserve_pending: bool) -> io::Result<()> {
    for entry in Dir::read_from(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if matches!(name.to_bytes(), b"." | b"..")
            || (preserve_pending && name.to_bytes() == PENDING.as_bytes())
        {
            continue;
        }
        match openat2(
            dir,
            name,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
            ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_XDEV,
        ) {
            Ok(child) => {
                remove_contents(&File::from(child), false)?;
                unlinkat(dir, name, AtFlags::REMOVEDIR)?;
            }
            Err(rustix::io::Errno::NOTDIR | rustix::io::Errno::LOOP) => {
                unlinkat(dir, name, AtFlags::empty())?;
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

pub(crate) fn remove_model(
    target: &str,
    companions: bool,
    yes: bool,
) -> Result<(), Box<dyn Error>> {
    let (_, _, catalog) = super::resolve_pull_spec(target, None)?;
    let entry = catalog.ok_or("rm requires a catalog model")?;
    let roots = models_roots();
    let mut removals = Vec::new();
    let mut usage = DiskUsage::default();
    let mut seen = HashSet::new();
    let mut total = 0;
    for repo in entry.repos(companions, companions) {
        for dir in local_repo_candidates_rev(repo.name, repo.revision) {
            match fs::symlink_metadata(&dir) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
                Ok(_) => {}
            }
            let canonical = fs::canonicalize(&dir)?;
            if seen.contains(&canonical) {
                continue;
            }
            let removal = Removal::open(dir, &roots)?;
            let approved = removal.approved_dir();
            if matches!(status_at(repo, &approved), Status::Remote(_))
                && fs::read_dir(&approved)?.next().is_some()
            {
                return Err(format!(
                    "{} contains no recognized weights or partial download",
                    removal.path.display()
                )
                .into());
            }
            let used = usage.measure(&approved, true)?;
            println!("  {}  {}", bytes(used), removal.path.display());
            seen.insert(canonical);
            total += used;
            removals.push(removal);
        }
    }
    if removals.is_empty() {
        println!("{} has no local weights to remove.", entry.id);
        return Ok(());
    }
    println!("Estimated space to free: {}", bytes(total));
    if yes || confirm("Remove these directories?")? {
        for removal in removals {
            removal.remove()?;
        }
        println!("Removed local weights for {}.", entry.id);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::manifest::RepoFile;
    use super::*;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    const REPO: Repo<'static> = Repo {
        name: "example/weights",
        revision: None,
    };
    fn manifest() -> Manifest {
        Manifest {
            repo: REPO.name.into(),
            revision: "main".into(),
            commit: "a".repeat(40),
            files: vec![
                RepoFile {
                    path: "weights.safetensors".into(),
                    size: 10,
                    etag: "abc".into(),
                },
                RepoFile {
                    path: "nested/config.json".into(),
                    size: 2,
                    etag: "def".into(),
                },
            ],
        }
    }

    #[test]
    fn manifest_verifies_every_file_and_counts_resumable_incomplete_bytes() {
        let root = tempdir().unwrap();
        let dir = root.path();
        assert_eq!(status_at(REPO, dir), Status::Remote(None));
        manifest().stage(dir).unwrap();
        let cache = dir.join(".cache/huggingface/download");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join("hash.abc.incomplete"), [1; 4]).unwrap();
        fs::write(cache.join("other.unrelated.incomplete"), [0; 99]).unwrap();
        fs::write(cache.join("other.metadata"), [0; 75]).unwrap();
        assert_eq!(
            status_at(REPO, dir),
            Status::Partial {
                present: 4,
                total: Some(12)
            }
        );
        fs::write(dir.join("weights.safetensors"), [1; 10]).unwrap();
        fs::create_dir(dir.join("nested")).unwrap();
        fs::write(dir.join("nested/config.json"), "{}").unwrap();
        assert_eq!(
            status_at(REPO, dir),
            Status::Partial {
                present: 12,
                total: Some(12)
            }
        );
        fs::rename(dir.join(PENDING), dir.join(COMPLETE)).unwrap();
        assert_eq!(status_at(REPO, dir), Status::OnDisk(12));
        fs::write(dir.join("nested/config.json"), "{").unwrap();
        assert_eq!(
            status_at(REPO, dir),
            Status::Partial {
                present: 11,
                total: Some(12)
            }
        );
        assert_eq!(progress(dir, &manifest()).reusable, 10);
        fs::remove_file(dir.join("nested/config.json")).unwrap();
        assert_eq!(
            status_at(REPO, dir),
            Status::Partial {
                present: 10,
                total: Some(12)
            }
        );
    }

    #[test]
    fn legacy_weights_are_ready_offline_but_a_broken_manifest_is_partial() {
        let root = tempdir().unwrap();
        fs::write(root.path().join("legacy.m3tis"), [0; 11]).unwrap();
        assert_eq!(status_at(REPO, root.path()), Status::OnDisk(11));
        fs::write(root.path().join(COMPLETE), "invalid").unwrap();
        assert_eq!(
            status_at(REPO, root.path()),
            Status::Partial {
                present: 0,
                total: None
            }
        );
    }

    #[test]
    fn removal_refuses_outside_paths_root_and_symlink_escapes() {
        let temp = tempdir().unwrap();
        let root = temp.path().join("models");
        let outside = temp.path().join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        let roots = [root.clone()];
        let sentinel = outside.join("keep");
        fs::write(&sentinel, "data").unwrap();
        assert!(Removal::open(outside.clone(), &roots).is_err());
        assert!(Removal::open(root.clone(), &roots).is_err());
        let link = root.join("model");
        symlink(&outside, &link).unwrap();
        assert!(Removal::open(link.clone(), &roots).is_err());
        fs::remove_file(&link).unwrap();
        let root_link = temp.path().join("linked-root");
        symlink(&root, &root_link).unwrap();
        fs::create_dir(&link).unwrap();
        assert!(Removal::open(root_link.join("model"), &[root_link]).is_err());
        symlink(&outside, link.join("nested")).unwrap();
        Removal::open(link.clone(), &roots)
            .unwrap()
            .remove()
            .unwrap();
        assert!(!link.exists());
        assert_eq!(fs::read_to_string(sentinel).unwrap(), "data");
    }

    #[test]
    fn removal_only_reclaims_the_last_link_to_shared_weights() {
        let temp = tempdir().unwrap();
        let dir = temp.path().join("model");
        fs::create_dir(&dir).unwrap();
        let weight = dir.join("weight.m3tis");
        fs::write(&weight, [5; 32 * 1024]).unwrap();
        let allocated = fs::metadata(&weight).unwrap().blocks() * 512;
        fs::hard_link(&weight, temp.path().join("other")).unwrap();
        let before = DiskUsage::default().measure(&dir, true).unwrap();
        fs::remove_file(temp.path().join("other")).unwrap();
        assert_eq!(
            DiskUsage::default().measure(&dir, true).unwrap(),
            before + allocated
        );
    }

    #[test]
    fn removal_rechecks_the_approved_directory_and_respects_active_transfer() {
        let temp = tempdir().unwrap();
        let root = temp.path().to_owned();
        let dir = root.join("model");
        fs::create_dir(&dir).unwrap();
        let roots = [root.clone()];
        let approved = Removal::open(dir.clone(), &roots).unwrap();
        assert!(Removal::open(dir.clone(), &roots).is_err());
        fs::rename(&dir, root.join("moved")).unwrap();
        fs::create_dir(&dir).unwrap();
        assert!(approved.remove().is_err());
        assert!(dir.is_dir());
    }
}
