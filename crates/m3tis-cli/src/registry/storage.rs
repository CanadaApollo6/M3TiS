use super::manifest::{self, COMPLETE, Manifest, PENDING};
use super::{Repo, default_download_dir_rev, has_weights, local_repo_candidates_rev, models_roots};
use rustix::fs::{AtFlags, CWD, Dir, Mode, OFlags, ResolveFlags, openat2, statvfs, unlinkat};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Write};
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
    measure_progress(dir, manifest, |_| false)
}

// During a refresh, an old file can have the new file's size. HF writes the
// resolved etag to line two of its per-file metadata after the replacement.
pub(super) fn measure_progress(
    dir: &Path,
    manifest: &Manifest,
    needs_etag: impl Fn(&str) -> bool,
) -> Progress {
    let cache = dir.join(".cache/huggingface/download");
    let mut partials = HashMap::new();
    let _ = walk(&cache, &mut |p, m| {
        if m.is_file()
            && p.extension().is_some_and(|s| s == "incomplete")
            && let Some((hash, suffix)) = p
                .file_name()
                .and_then(|f| f.to_str())
                .and_then(|name| name.strip_suffix(".incomplete")?.split_once('.'))
            && let Ok(parent) = p.parent().unwrap().strip_prefix(&cache)
        {
            let etag = suffix.split('.').next().unwrap();
            let sample = (m.len().min(m.blocks() * 512), m.modified().ok());
            let copies = partials
                .entry((parent.to_owned(), etag.to_owned()))
                .or_insert_with(HashMap::new);
            let largest = copies.entry(hash.to_owned()).or_default();
            *largest = sample.max(*largest);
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
            if !needs_etag(&f.path) || len != f.size {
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
        // Separate filenames can share an etag. Consume one filename hash per file.
        let partial = partials
            .get_mut(&(file.parent().unwrap().to_owned(), f.etag.clone()))
            .and_then(|copies| {
                let hash = copies.iter().max_by_key(|(_, sample)| *sample)?.0.clone();
                copies.remove(&hash)
            });
        let (resumed, modified) = partial.unwrap_or_default();
        let resumed = resumed.min(f.size);
        state.present += size.unwrap_or_default().max(resumed).min(f.size);
        if state.current.is_none() || modified > latest {
            state.current = Some(f.path.clone());
            latest = modified;
        }
    }
    state
}

pub(super) fn incomplete_files(dir: &Path) -> io::Result<Vec<(PathBuf, u64)>> {
    let cache = dir.join(".cache/huggingface/download");
    let mut stale = Vec::new();
    match walk(&cache, &mut |p, m| {
        if m.is_file() && p.extension().is_some_and(|s| s == "incomplete") {
            let reclaimable = if m.nlink() == 1 { m.blocks() * 512 } else { 0 };
            stale.push((p.to_owned(), reclaimable));
        }
    }) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        result => result?,
    }
    Ok(stale)
}

pub(super) fn clean_incomplete(dir: &Path) -> io::Result<()> {
    for (file, _) in incomplete_files(dir)? {
        fs::remove_file(file)?;
    }
    Ok(())
}

pub(super) fn check_owner(dir: &Path, repo: Repo<'_>) -> Result<(), Box<dyn Error>> {
    for name in [PENDING, COMPLETE] {
        if let Ok(m) = Manifest::load(&dir.join(name))
            && !m.matches(repo)
        {
            return Err(format!(
                "{} belongs to {}@{}; refusing {}@{}",
                dir.display(),
                m.repo,
                m.revision,
                repo.name,
                repo.rev()
            )
            .into());
        }
    }
    Ok(())
}

fn runtime_file(file: &Path) -> bool {
    let name = file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    matches!(
        file.extension().and_then(|s| s.to_str()),
        Some("safetensors" | "m3tis" | "bin")
    ) || matches!(
        name,
        "config.json"
            | "merges.txt"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "spiece.model"
            | "sentencepiece.bpe.model"
    ) || name.ends_with("_config.json")
        || name.ends_with(".safetensors.index.json")
        || name.ends_with(".bin.index.json")
        || name.starts_with("tokenizer.")
        || name.starts_with("vocab.")
        || name.starts_with("chat_template.")
        || file.starts_with("chat_templates")
}

enum TrackedChange {
    Missing,
    Edited,
}

fn tracked_change(
    dir: &Path,
    file: &manifest::RepoFile,
    marker: &fs::Metadata,
) -> Option<TrackedChange> {
    match fs::symlink_metadata(dir.join(&file.path)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Some(TrackedChange::Missing),
        Ok(meta)
            if meta.is_file() && meta.len() == file.size && file.unchanged_since(&meta, marker) =>
        {
            None
        }
        _ => Some(TrackedChange::Edited),
    }
}

fn repair_message(dir: &Path, file: &str, m: &Manifest, change: TrackedChange) -> String {
    let path = dir.join(file);
    let pull = format!(
        "metis pull {}@{} --no-drafter --no-lora",
        m.repo, m.revision
    );
    match change {
        TrackedChange::Missing => {
            format!("{} is missing. Run '{pull}' to restore it.", path.display())
        }
        TrackedChange::Edited => format!(
            "{} differs from the download manifest. Run '{pull} --force' to verify its contents and replace local edits.",
            path.display()
        ),
    }
}

/// Remove the files that the completed download recorded in `dir` and `new`, the revision
/// replacing it, no longer lists, printing one line per file. Only files m3tis downloaded and
/// nobody changed since go: a file the record does not name (an adopted directory, a file the
/// user added, a pack built here) is never touched, and a changed one stays with a note.
pub(super) fn remove_dropped(dir: &Path, new: &Manifest, label: &Path) -> io::Result<()> {
    let repo = Repo {
        name: &new.repo,
        revision: Some(&new.revision),
    };
    let Ok(old) = Manifest::read(&dir.join(COMPLETE), repo) else {
        return Ok(());
    };
    let marker = fs::metadata(dir.join(COMPLETE))?;
    let listed: HashSet<&str> = new.files.iter().map(|f| f.path.as_str()).collect();
    for file in old
        .files
        .iter()
        .filter(|f| !listed.contains(f.path.as_str()))
    {
        let shown = label.join(&file.path);
        match tracked_change(dir, file, &marker) {
            None => match fs::remove_file(dir.join(&file.path)) {
                Ok(()) => println!(
                    "Removed {}: {}@{} no longer has it",
                    shown.display(),
                    new.repo,
                    new.revision
                ),
                Err(e) => eprintln!(
                    "warning: cannot remove {}, which {}@{} no longer has: {e}",
                    shown.display(),
                    new.repo,
                    new.revision
                ),
            },
            Some(TrackedChange::Missing) => {}
            Some(TrackedChange::Edited) => println!(
                "Kept {}: {}@{} no longer has it, but it changed after m3tis downloaded it",
                shown.display(),
                new.repo,
                new.revision
            ),
        }
    }
    Ok(())
}

pub(super) fn check_edits(dir: &Path, repo: Repo<'_>) -> Result<(), Box<dyn Error>> {
    if let Ok(m) = Manifest::read(&dir.join(COMPLETE), repo) {
        let marker = fs::metadata(dir.join(COMPLETE))?;
        for file in &m.files {
            if let Some(change @ TrackedChange::Edited) = tracked_change(dir, file, &marker) {
                return Err(repair_message(dir, &file.path, &m, change).into());
            }
        }
    }
    Ok(())
}

pub(super) fn check_launch_files(dir: &Path, m: &Manifest) -> Result<(), Box<dyn Error>> {
    let marker = fs::metadata(dir.join(COMPLETE))?;
    let mut advisory = Vec::new();
    for file in &m.files {
        if let Some(change) = tracked_change(dir, file, &marker) {
            if runtime_file(Path::new(&file.path)) {
                return Err(repair_message(dir, &file.path, m, change).into());
            }
            advisory.push(file.path.as_str());
        }
    }
    if !advisory.is_empty() {
        use std::sync::{LazyLock, Mutex};
        static WARNED: LazyLock<Mutex<HashSet<PathBuf>>> = LazyLock::new(Default::default);
        if WARNED.lock().unwrap().insert(dir.canonicalize()?) {
            eprintln!(
                "warning: {} has changed or missing non-runtime files: {}",
                dir.display(),
                advisory.join(", ")
            );
        }
    }
    Ok(())
}

#[derive(Debug)]
pub(crate) struct Located<'a> {
    pub repo: Repo<'a>,
    pub dir: Option<PathBuf>,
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

    /// Whether the download's file list includes an expert pack: the local download record's
    /// if there is one, else the Hub file list fetched for the picker.
    pub fn ships_pack(&self) -> bool {
        let local = self.dir.as_deref().and_then(|dir| {
            [PENDING, COMPLETE]
                .iter()
                .find_map(|name| Manifest::read(&dir.join(name), self.repo).ok())
        });
        local
            .map(|m| m.ships_pack())
            .or_else(|| manifest::cached_ships_pack(self.repo))
            .unwrap_or(false)
    }
}

/// Bytes of expert packs built next to a download (`m3tis pack`, or the automatic Flash-Next
/// build), including an unfinished `.partial`: the manifest does not track them.
fn local_packs(dir: &Path, m: &Manifest) -> u64 {
    let tracked: HashSet<&str> = m.files.iter().map(|f| f.path.as_str()).collect();
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            (name.ends_with(".m3tis") || name.ends_with(".m3tis.partial"))
                && !tracked.contains(&*name)
        })
        .filter_map(|e| e.metadata().ok().filter(fs::Metadata::is_file))
        .map(|m| m.len())
        .sum()
}

fn status_at(repo: Repo<'_>, dir: &Path) -> Status {
    for (name, finished) in [(PENDING, false), (COMPLETE, true)] {
        let path = dir.join(name);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Ok(marker) if marker.is_file() => {
                if let Ok(manifest) = Manifest::read(&path, repo) {
                    let total = manifest.total();
                    if finished && check_launch_files(dir, &manifest).is_ok() {
                        return Status::OnDisk(total + local_packs(dir, &manifest));
                    }
                    return Status::Partial {
                        present: progress(dir, &manifest).present,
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
    if has_weights(dir, true) {
        let mut size = 0;
        let _ = walk(dir, &mut |path, m| {
            if m.is_file() {
                size += m.len();
            } else if m.is_symlink()
                && let Ok(target) = fs::metadata(path)
                && target.is_file()
            {
                size += target.len();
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
        if check_owner(&dir, repo).is_err() {
            continue;
        }
        let status = status_at(repo, &dir);
        match status {
            Status::OnDisk(_) => {
                return Located {
                    repo,
                    dir: Some(dir),
                    status,
                };
            }
            Status::Partial { .. } if partial.is_none() => {
                partial = Some(Located {
                    repo,
                    dir: Some(dir),
                    status,
                })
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

fn refuse_model_link(parent: &Path, path: &Path) -> Result<(), Box<dyn Error>> {
    if let Ok(target) = fs::read_link(path) {
        return Err(format!(
            "refusing model symlink {} -> {}; remove the link manually",
            path.display(),
            parent.join(target).display()
        )
        .into());
    }
    Ok(())
}

// Keep the root descriptor alive across confirmation and recursive deletion.
// Resolve configured root aliases first, then reject links and mount crossings below them.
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
        refuse_model_link(parent, &path)?;
        let parent = parent.canonicalize()?;
        let canonical = parent.join(path.file_name().unwrap());
        if roots
            .iter()
            .filter_map(|r| r.canonicalize().ok())
            .any(|r| r.starts_with(&canonical))
        {
            return Err(format!("{} contains a models root", path.display()).into());
        }
        let flags = OFlags::DIRECTORY | OFlags::RDONLY | OFlags::CLOEXEC;
        let root = File::from(
            openat2(
                CWD,
                &parent,
                flags,
                Mode::empty(),
                ResolveFlags::NO_SYMLINKS,
            )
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

fn catalog_paths(entry: &super::CatalogEntry) -> impl Iterator<Item = PathBuf> {
    entry.repos(true, true).into_iter().flat_map(|repo| {
        local_repo_candidates_rev(repo.name, repo.revision)
            .into_iter()
            .filter(move |dir| check_owner(dir, repo).is_ok())
    })
}

pub(super) fn legacy_dirs(roots: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let known: HashSet<_> = super::CATALOG
        .iter()
        .flat_map(catalog_paths)
        .filter_map(|p| p.canonicalize().ok())
        .collect();
    let mut found = Vec::new();
    let mut visited = HashSet::new();
    for root in roots {
        let entries = match fs::read_dir(root) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            result => result?,
        };
        if !visited.insert(root.canonicalize()?) {
            continue;
        }
        for entry in entries {
            let entry = entry?;
            if !entry.file_type()?.is_dir()
                || entry.file_name().as_encoded_bytes().starts_with(b".")
            {
                continue;
            }
            let path = entry.path();
            if !known.contains(&path.canonicalize()?) && is_legacy(&path) {
                found.push(path);
            }
        }
    }
    found.sort();
    Ok(found)
}

fn is_legacy(path: &Path) -> bool {
    if fs::symlink_metadata(path.join(".git")).is_ok() {
        return false;
    }
    (fs::symlink_metadata(path.join("config.json")).is_ok_and(|m| m.is_file())
        && has_weights(path, false))
        || [PENDING, COMPLETE]
            .iter()
            .any(|n| Manifest::load(&path.join(n)).is_ok())
        || fs::symlink_metadata(path.join(PENDING)).is_ok_and(|m| m.is_file() && m.len() == 0)
}

fn same_repo(a: Repo<'_>, b: Repo<'_>) -> bool {
    a.name.eq_ignore_ascii_case(b.name) && a.rev() == b.rev()
}

fn checkpoint_present(entry: &super::CatalogEntry) -> bool {
    !matches!(
        locate(entry.repos(false, false)[0]).status,
        Status::Remote(_)
    )
}

fn shared_with<'a>(
    dir: &Path,
    repo: Repo<'_>,
    entry: &super::CatalogEntry,
    catalog: &'a [super::CatalogEntry],
    installed: impl Fn(&super::CatalogEntry) -> bool,
) -> Option<&'a str> {
    catalog
        .iter()
        .filter(|e| e.id != entry.id)
        .find(|other| {
            let shares_repo = other.repos(true, true).iter().any(|&r| same_repo(r, repo));
            (shares_repo && installed(other))
                || other.repos(true, true).into_iter().any(|r| {
                    !same_repo(r, repo)
                        && local_repo_candidates_rev(r.name, r.revision)
                            .into_iter()
                            .filter(|p| check_owner(p, r).is_ok())
                            .any(|p| p.canonicalize().is_ok_and(|p| p == dir))
                })
        })
        .map(|e| e.id)
}

pub(crate) fn remove_model(
    target: &str,
    companions: bool,
    yes: bool,
) -> Result<(), Box<dyn Error>> {
    let roots = models_roots();
    let catalog = super::resolve_pull_spec(target, None)
        .ok()
        .and_then(|(_, _, e)| e);
    let mut candidates = Vec::new();
    if let Some(entry) = catalog {
        if !target.contains('/')
            && target != entry.id
            && roots.iter().any(|r| {
                let dir = r.join(target);
                dir.is_dir() && !catalog_paths(entry).any(|p| p == dir) && is_legacy(&dir)
            })
        {
            return Err(format!("ambiguous model name '{target}'; use '{}' for the catalog model or the legacy path printed by 'metis ls'", entry.id).into());
        }
        for (i, repo) in entry.repos(companions, companions).into_iter().enumerate() {
            for dir in local_repo_candidates_rev(repo.name, repo.revision) {
                match fs::symlink_metadata(&dir) {
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    result => {
                        result?;
                    }
                }
                if check_owner(&dir, repo).is_ok() {
                    candidates.push((dir, Some(repo), i != 0));
                }
            }
        }
    } else {
        for root in &roots {
            let path = root.join(target);
            if path.parent() == Some(root) {
                refuse_model_link(root, &path)?;
            }
        }
        let paths = legacy_dirs(&roots)?;
        let matches: Vec<_> = paths
            .into_iter()
            .filter(|p| p == Path::new(target) || p.file_name().is_some_and(|n| n == target))
            .collect();
        if matches.len() != 1 {
            return Err("specify the exact legacy directory shown by 'metis ls'".into());
        }
        candidates.push((matches.into_iter().next().unwrap(), None, false));
    }

    let mut removals = Vec::new();
    let mut usage = DiskUsage::default();
    let mut seen = HashSet::new();
    let mut total = 0;
    for (dir, repo, companion) in candidates {
        let canonical = dir.canonicalize();
        if companion
            && let (Some(repo), Ok(path)) = (repo, &canonical)
            && let Some(other) = shared_with(
                path,
                repo,
                catalog.unwrap(),
                super::CATALOG,
                checkpoint_present,
            )
        {
            return Err(format!(
                "{} is also used by {other}; keeping shared companion",
                dir.display()
            )
            .into());
        }
        if !fs::symlink_metadata(&dir)?.is_symlink() && !seen.insert(canonical?) {
            continue;
        }
        let removal = Removal::open(dir, &roots)?;
        let approved = removal.approved_dir();
        if fs::symlink_metadata(approved.join(".git")).is_ok() {
            return Err(format!(
                "refusing to remove a Git checkout: {}",
                removal.path.display()
            )
            .into());
        }
        if let Some(repo) = repo {
            check_owner(&approved, repo)?;
            let has_marker = [PENDING, COMPLETE]
                .iter()
                .any(|n| fs::symlink_metadata(approved.join(n)).is_ok_and(|m| m.is_file()));
            if !has_marker
                && !has_weights(&approved, false)
                && incomplete_files(&approved)?.is_empty()
                && fs::read_dir(&approved)?.next().is_some()
            {
                return Err(format!(
                    "{} contains no recognized weights or partial download",
                    removal.path.display()
                )
                .into());
            }
        } else if !is_legacy(&approved) {
            return Err(format!(
                "{} contains no recognized weights or manifest",
                removal.path.display()
            )
            .into());
        }
        let used = usage.measure(&approved, true)?;
        println!("  {}  {}", bytes(used), removal.path.display());
        total += used;
        removals.push(removal);
    }
    if removals.is_empty() {
        println!("{target} has no local weights to remove.");
        return Ok(());
    }
    println!("Estimated space to free: {}", bytes(total));
    if !yes && !io::stdin().is_terminal() {
        return Err("removal requires a terminal or --yes".into());
    }
    if yes || confirm("Remove these directories?")? {
        for removal in removals {
            removal.remove()?;
        }
        println!("Removed local weights for {target}.");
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
            refresh: false,
            files: vec![
                RepoFile {
                    path: "weights.safetensors".into(),
                    size: 10,
                    etag: "abc".into(),
                    modified: None,
                    stamp: None,
                },
                RepoFile {
                    path: "nested/config.json".into(),
                    size: 2,
                    etag: "def".into(),
                    modified: None,
                    stamp: None,
                },
            ],
        }
    }

    #[test]
    fn manifest_verifies_every_file_and_counts_largest_active_incomplete_file() {
        let root = tempdir().unwrap();
        let dir = root.path();
        assert_eq!(status_at(REPO, dir), Status::Remote(None));
        manifest().stage(dir).unwrap();
        let cache = dir.join(".cache/huggingface/download");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join("hash.abc.incomplete"), [1; 2]).unwrap();
        assert_eq!(progress(dir, &manifest()).present, 2);
        fs::write(cache.join("hash.abc.1234abcd.incomplete"), [1; 4]).unwrap();
        fs::write(cache.join("other.unrelated.incomplete"), [0; 99]).unwrap();
        fs::write(cache.join("other.metadata"), [0; 75]).unwrap();
        assert_eq!(
            status_at(REPO, dir),
            Status::Partial {
                present: 4,
                total: Some(12)
            }
        );
        assert_eq!(progress(dir, &manifest()).reusable, 0);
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
        // A pack built from the shards counts toward the model's size.
        fs::write(dir.join("experts.m3tis.partial"), [0; 5]).unwrap();
        assert_eq!(status_at(REPO, dir), Status::OnDisk(17));
        fs::rename(dir.join("experts.m3tis.partial"), dir.join("experts.m3tis")).unwrap();
        assert_eq!(status_at(REPO, dir), Status::OnDisk(17));
        fs::remove_file(dir.join("experts.m3tis")).unwrap();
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
        fs::create_dir(root.join("other")).unwrap();
        let linked = Removal::open(root_link.join("other"), &[root_link]).unwrap();
        for fd in [&linked.root, &linked.directory] {
            assert!(
                rustix::io::fcntl_getfd(fd)
                    .unwrap()
                    .contains(rustix::io::FdFlags::CLOEXEC)
            );
        }
        symlink(&outside, link.join("nested")).unwrap();
        Removal::open(link.clone(), &roots)
            .unwrap()
            .remove()
            .unwrap();
        assert!(!link.exists());
        assert_eq!(fs::read_to_string(sentinel).unwrap(), "data");
    }

    #[test]
    fn picker_accepts_ready_checkpoint_even_if_companion_wont_fit() {
        use super::super::{CATALOG, CatalogModel};
        let part = |status| Located {
            repo: REPO,
            dir: None,
            status,
        };
        let mut model = CatalogModel {
            entry: &CATALOG[0],
            parts: vec![part(Status::OnDisk(4)), part(Status::Remote(Some(100)))],
            checkpoint_free: Some(0),
        };
        assert!(model.fits());
        model.parts[0] = part(Status::Remote(Some(4)));
        assert!(!model.fits());
    }

    /// A checkpoint that ships without its expert pack fits only with room for the pack and the
    /// build's 1 GiB headroom too, less an interrupted build's partial, unless its directory
    /// already holds a pack.
    #[test]
    fn pack_less_checkpoint_needs_room_for_its_pack() {
        use super::super::{CatalogModel, lookup_catalog, pack_build_bytes, pack_demand};
        let flash = lookup_catalog("qwen3.8-flash-next").unwrap();
        let pack = flash.pack_build_bytes;
        assert_eq!(pack, 39_008_604_160);
        assert_eq!(pack_build_bytes(flash.hf_repo, None), pack);
        let need = pack + crate::exl3_pack::DISK_MARGIN;
        assert_eq!(pack_demand(flash.hf_repo, None), need);
        let glm = lookup_catalog("glm-5.3-flash").unwrap();
        assert_eq!(pack_build_bytes(glm.hf_repo, None), 0);
        assert_eq!(pack_demand(glm.hf_repo, None), 0);
        assert_eq!(pack_build_bytes("someone/else", None), 0);

        let temp = tempdir().unwrap();
        let mut model = CatalogModel {
            entry: flash,
            parts: vec![Located {
                repo: REPO,
                dir: Some(temp.path().to_path_buf()),
                status: Status::Remote(Some(100)),
            }],
            checkpoint_free: Some(100 + need - 1),
        };
        assert!(!model.fits());
        model.checkpoint_free = Some(100 + need);
        assert!(model.fits());
        // The build reuses an interrupted build's partial, whose space is already taken.
        fs::write(temp.path().join("experts.m3tis.partial"), [0; 10]).unwrap();
        assert_eq!(pack_demand(flash.hf_repo, Some(temp.path())), need - 10);
        model.checkpoint_free = Some(100 + need - 10);
        assert!(model.fits());
        model.checkpoint_free = Some(100);
        fs::write(temp.path().join("experts.m3tis"), []).unwrap();
        assert_eq!(pack_build_bytes(flash.hf_repo, Some(temp.path())), 0);
        assert_eq!(pack_demand(flash.hf_repo, Some(temp.path())), 0);
        assert!(model.fits());
    }

    /// A download whose file list includes a pack (the slim bundle) is not charged for a
    /// build, as on the transfer path: the picker offers it when only the download fits.
    #[test]
    fn a_download_that_ships_its_pack_reserves_no_build_space() {
        use super::super::{CatalogModel, lookup_catalog};
        let flash = lookup_catalog("qwen3.8-flash-next").unwrap();
        let temp = tempdir().unwrap();
        let mut slim = manifest();
        slim.files.push(RepoFile {
            path: "experts.m3tis".into(),
            size: 20,
            etag: "0123".into(),
            modified: None,
            stamp: None,
        });
        let model = |status| CatalogModel {
            entry: flash,
            parts: vec![Located {
                repo: REPO,
                dir: Some(temp.path().to_path_buf()),
                status,
            }],
            checkpoint_free: Some(32),
        };
        let pending = Status::Partial {
            present: 0,
            total: Some(slim.total()),
        };
        manifest().stage(temp.path()).unwrap();
        assert!(!model(pending).parts[0].ships_pack());
        assert!(!model(pending).fits());
        slim.stage(temp.path()).unwrap();
        assert!(model(pending).parts[0].ships_pack());
        assert!(model(pending).fits());
        // The Hub file list the picker fetched gives the same answer before any download.
        let remote = Repo {
            name: "example/slim-remote",
            revision: None,
        };
        let empty = tempdir().unwrap();
        let located = Located {
            repo: remote,
            dir: Some(empty.path().to_path_buf()),
            status: Status::Remote(None),
        };
        assert!(!located.ships_pack());
        slim.repo = remote.name.into();
        manifest::cached_tree(remote, || Ok(slim)).unwrap();
        assert!(located.ships_pack());
    }

    #[test]
    fn shared_repo_reference_protects_only_installed_catalog_entries() {
        let entry = super::super::CATALOG[0];
        let other = super::super::CatalogEntry {
            id: "also-uses-drafter",
            ..entry
        };
        let catalog = [entry, other];
        let repo = Repo {
            name: entry.drafter_hf_repo.unwrap(),
            revision: None,
        };
        assert_eq!(
            shared_with(Path::new("/unused"), repo, &entry, &catalog, |_| false),
            None
        );
        assert_eq!(
            shared_with(Path::new("/unused"), repo, &entry, &catalog, |_| true),
            Some(other.id)
        );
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
