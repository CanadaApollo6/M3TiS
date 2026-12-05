use super::manifest::{self, COMPLETE, FileStamp, Manifest, PENDING};
use super::storage::{
    bytes, check_download_directory, check_edits, check_owner, clean_incomplete, confirm,
    filesystem, incomplete_files, locate, measure_progress, progress, remove_dropped,
};
use super::{Located, Repo};
use crate::style;
use rustix::fs::{CWD, Mode, OFlags, ResolveFlags, mkdirat, openat2};
use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::{fs::PermissionsExt, process::CommandExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

pub(super) fn check_space<'a>(
    destinations: impl Iterator<Item = (&'a Path, u64)>,
) -> Result<(), Box<dyn Error>> {
    let mut devices = HashMap::new();
    for (dir, needed) in destinations {
        let (dev, free) = filesystem(dir)?;
        let demand = devices.entry(dev).or_insert(0u64);
        *demand = demand.saturating_add(needed);
        if *demand > free {
            return Err(format!(
                "not enough space on {} ({} needed, {} free)",
                dir.display(),
                bytes(*demand),
                bytes(free)
            )
            .into());
        }
    }
    Ok(())
}

struct Download {
    manifest: Arc<Manifest>,
    dir: PathBuf,
    needed: u64,
    reclaimable: u64,
    force: bool,
    refreshing: bool,
    kept: HashMap<String, FileStamp>,
}

impl Download {
    fn prepare(local: &Located<'_>, force: bool) -> Result<Self, Box<dyn Error>> {
        let repo = local.repo;
        let dir = local
            .dir
            .as_deref()
            .ok_or("set M3TIS_MODELS_DIR or an absolute HOME to download weights")?;
        if let Ok(target) = fs::read_link(dir)
            && fs::metadata(dir).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
        {
            return Err(format!(
                "model symlink {} points to missing target {}",
                dir.display(),
                dir.parent().unwrap().join(target).display()
            )
            .into());
        }
        check_owner(dir, repo)?;
        let previous = [PENDING, COMPLETE]
            .into_iter()
            .find_map(|name| Manifest::read(&dir.join(name), repo).ok());
        let refreshing = force || previous.as_ref().is_some_and(|m| m.refresh);
        if !refreshing {
            check_edits(dir, repo)?;
        }
        let manifest = match previous {
            Some(m) if !force => Arc::new(m),
            _ => manifest::remote(repo)?,
        };
        let mut kept = HashMap::new();
        let mut reusable = 0;
        if refreshing {
            let marker = fs::metadata(dir.join(COMPLETE)).ok();
            let old: HashMap<_, _> = Manifest::read(&dir.join(COMPLETE), repo)
                .into_iter()
                .flat_map(|m| m.files)
                .map(|f| (f.path.clone(), f))
                .collect();
            for file in &manifest.files {
                let path = dir.join(&file.path);
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.is_file() || meta.len() != file.size {
                    continue;
                }
                let tracked =
                    old.get(&file.path)
                        .zip(marker.as_ref())
                        .is_some_and(|(f, marker)| {
                            !f.etag.is_empty()
                                && f.etag == file.etag
                                && f.unchanged_since(&meta, marker)
                        });
                if tracked || (force && file.matches_object(&path)?) {
                    kept.insert(file.path.clone(), FileStamp::from(&meta));
                    reusable += file.size;
                }
            }
        } else {
            reusable = progress(dir, &manifest).reusable;
        }
        Ok(Self {
            needed: manifest.total() - reusable,
            reclaimable: incomplete_files(dir)?.iter().map(|(_, n)| n).sum(),
            manifest,
            dir: dir.to_owned(),
            refreshing,
            force,
            kept,
        })
    }

    fn run(&mut self, plain: bool) -> Result<(), Box<dyn Error>> {
        let label = self.dir.clone();
        let parent = label.parent().ok_or("missing models root")?;
        fs::create_dir_all(parent)?;
        let root = parent.canonicalize()?;
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
        let root_fd = openat2(CWD, &root, flags, Mode::empty(), ResolveFlags::NO_SYMLINKS)?;
        let name = label.file_name().ok_or("missing model directory name")?;
        match mkdirat(&root_fd, name, Mode::from_raw_mode(0o777)) {
            Err(rustix::io::Errno::EXIST) => (),
            result => result?,
        }
        let target = PathBuf::from(format!("/proc/self/fd/{}", root_fd.as_raw_fd()))
            .join(name)
            .canonicalize()?;
        if target == root || !target.starts_with(&root) {
            return Err(format!(
                "refusing download through {} -> {} outside its models root",
                label.display(),
                target.display()
            )
            .into());
        }
        let lock = File::from(openat2(
            &root_fd,
            target.strip_prefix(&root)?,
            flags,
            Mode::empty(),
            ResolveFlags::BENEATH | ResolveFlags::NO_SYMLINKS,
        )?);
        lock.try_lock()
            .map_err(|e| format!("{} is busy: {e}", label.display()))?;
        self.dir = PathBuf::from(format!("/proc/self/fd/{}", lock.as_raw_fd()));
        let m = &self.manifest;
        let repo = Repo {
            name: &m.repo,
            revision: Some(&m.revision),
        };
        check_owner(&self.dir, repo)?;
        if !self.force {
            let current = [PENDING, COMPLETE]
                .into_iter()
                .find_map(|name| Manifest::read(&self.dir.join(name), repo).ok());
            if current.as_ref().is_some_and(|c| c.commit != m.commit)
                || self.refreshing != current.is_some_and(|c| c.refresh)
            {
                return Err(format!(
                    "{} changed since preflight. Retry the pull.",
                    label.display()
                )
                .into());
            }
            if !self.refreshing {
                check_edits(&self.dir, repo)?;
            }
        }
        check_download_directory(&self.dir)?;
        self.kept.retain(|path, saved| {
            fs::symlink_metadata(self.dir.join(path))
                .is_ok_and(|now| FileStamp::from(&now) == *saved)
        });
        let files: Vec<_> = m
            .files
            .iter()
            .filter(|f| !self.kept.contains_key(&f.path))
            .collect();
        let needed = if self.refreshing {
            files.iter().map(|f| f.size).sum()
        } else {
            m.total() - progress(&self.dir, m).reusable
        };
        check_space(std::iter::once((self.dir.as_path(), needed)))?;
        let mut staged = (**m).clone();
        staged.refresh = self.refreshing;
        let hf = if files.is_empty() {
            None
        } else {
            Some(hf_command()?)
        };
        let token = manifest::implicit_token();
        clean_incomplete(&self.dir)?;
        println!(
            "Downloading {}@{} to {}",
            m.repo,
            m.revision,
            label.display()
        );
        if let Some(hf) = hf {
            let pending = self.dir.join(PENDING);
            let previous = match fs::read(&pending) {
                Ok(data) => Some(data),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e.into()),
            };
            // A transfer can exit on authentication before writing a payload.
            let stamps = || {
                files
                    .iter()
                    .map(|f| match fs::symlink_metadata(self.dir.join(&f.path)) {
                        Ok(meta) => Ok(Some(FileStamp::from(&meta))),
                        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                        Err(e) => Err(e),
                    })
                    .collect::<io::Result<Vec<_>>>()
            };
            let original = if previous.is_none() && self.dir.join(COMPLETE).is_file() {
                Some(stamps()?)
            } else {
                None
            };
            staged.stage(&self.dir)?;
            let mut started = false;
            let mut download =
                |paths: &[&manifest::RepoFile], repair: bool| -> Result<(), Box<dyn Error>> {
                    for batch in paths.chunks(64) {
                        let mut invocation = Command::new(&hf);
                        invocation
                            .arg("download")
                            .arg("--revision")
                            .arg(&m.commit)
                            .arg("--local-dir")
                            .arg(".")
                            .current_dir(&self.dir)
                            .env_remove("HF_TOKEN")
                            .env("HF_XET_HIGH_PERFORMANCE", "1")
                            .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                            .stdin(Stdio::null())
                            .stdout(Stdio::null())
                            .stderr(Stdio::piped());
                        if let Some(token) = &token {
                            invocation.env("HF_TOKEN", token);
                        }
                        if self.refreshing || repair {
                            invocation.arg("--force-download");
                        }
                        invocation
                            .arg("--")
                            .arg(&m.repo)
                            .args(batch.iter().map(|f| &f.path));
                        self.monitor(
                            &mut invocation,
                            plain,
                            &lock,
                            &mut started,
                            token.as_deref(),
                        )?;
                    }
                    Ok(())
                };
            if let Err(error) = download(&files, false) {
                // Restore a ready install only while all target files are untouched.
                if !started || original.is_some_and(|old| stamps().is_ok_and(|now| now == old)) {
                    match previous {
                        Some(data) => manifest::replace_marker(&self.dir, PENDING, &data)?,
                        None => fs::remove_file(pending)?,
                    }
                }
                return Err(error);
            }
            let bad: Vec<_> = files
                .into_iter()
                .filter(|f| {
                    !fs::symlink_metadata(self.dir.join(&f.path))
                        .is_ok_and(|v| v.is_file() && v.len() == f.size)
                })
                .collect();
            if !bad.is_empty() {
                download(&bad, true)?;
            }
        }
        if !progress(&self.dir, m).complete {
            return Err(format!("{} is incomplete; rerun the pull to resume", m.repo).into());
        }
        clean_incomplete(&self.dir)?;
        staged.refresh = false;
        for f in &mut staged.files {
            let meta = fs::symlink_metadata(self.dir.join(&f.path))?;
            let stamp = FileStamp::from(&meta);
            if !meta.is_file()
                || meta.len() != f.size
                || self.kept.get(&f.path).is_some_and(|old| *old != stamp)
            {
                return Err(
                    format!("{} changed during verification. Retry the pull.", f.path).into(),
                );
            }
            f.modified = Some(meta.modified()?);
            f.stamp = Some(stamp);
        }
        // A revision that dropped files (the slim Flash-Next bundle drops the full shards)
        // leaves them behind, where the loader refuses them. Remove those the previous download
        // recorded, with this revision staged as the transfer staged it (a pull that downloaded
        // nothing staged none), so an interrupted removal resumes as this revision.
        let mut pending = staged.clone();
        pending.refresh = self.refreshing;
        pending.stage(&self.dir)?;
        remove_dropped(&self.dir, &staged, &label)?;
        staged.publish(&self.dir)?;
        println!("Verified {} ({})", m.repo, bytes(m.total()));
        Ok(())
    }

    fn monitor(
        &self,
        cmd: &mut Command,
        plain: bool,
        lock: &File,
        started: &mut bool,
        token: Option<&str>,
    ) -> Result<(), Box<dyn Error>> {
        use rustix::process::{Signal, getpid, getppid, set_parent_process_death_signal};
        let parent = getpid();
        let guard = lock.try_clone()?;
        // Only async-signal-safe syscalls run between fork and exec. The fd keeps
        // the lock held until hf exits, including the interval after parent death.
        unsafe {
            cmd.pre_exec(move || {
                set_parent_process_death_signal(Some(Signal::KILL))?;
                if getppid() != Some(parent) {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                rustix::io::fcntl_setfd(&guard, rustix::io::FdFlags::empty())?;
                Ok(())
            });
        }
        let mut child = cmd.spawn()?;
        *started = true;
        let stderr = child.stderr.take().unwrap();
        let token = token.map(str::to_owned);
        let reader = std::thread::spawn(move || stderr_tail(stderr, token.as_deref()));
        let total = self.manifest.total();
        let start = Instant::now();
        let mut last = start;
        let mut last_bytes = measure_progress(&self.dir, &self.manifest, |path| {
            self.refreshing && !self.kept.contains_key(path)
        })
        .present;
        let mut rate = 0.;
        let mut next_line = start;
        let mut output = io::stdout().lock();
        loop {
            let status = child.try_wait()?;
            let p = measure_progress(&self.dir, &self.manifest, |path| {
                self.refreshing && status.is_none() && !self.kept.contains_key(path)
            });
            let now = Instant::now();
            let delta = now.duration_since(last).as_secs_f64();
            if delta >= 0.4 || (status.is_some() && delta > 0.) {
                let sample = p.present.saturating_sub(last_bytes) as f64 / delta;
                rate = if rate == 0. {
                    sample
                } else {
                    0.6 * rate + 0.4 * sample
                };
                last = now;
                last_bytes = p.present;
            }
            let current = p.current.as_deref().unwrap_or("verifying");
            let eta = if p.present == total {
                "0s".into()
            } else if rate >= 1. {
                let s = ((total - p.present) as f64 / rate).ceil() as u64;
                if s >= 60 {
                    format!("{}m{:02}s", s / 60, s % 60)
                } else {
                    format!("{s}s")
                }
            } else {
                "…".into()
            };
            let metrics = format!(
                "{} / {}  {}/s  ETA {eta}",
                bytes(p.present),
                bytes(total),
                bytes(rate as u64)
            );
            if plain {
                if now >= next_line || status.is_some() {
                    let _ = writeln!(output, "{metrics}  {current}");
                    next_line = now + Duration::from_secs(3);
                }
            } else {
                let width = crate::picker::terminal_size().1;
                let bar_width = (width / 6).clamp(4, 24);
                let done = ((p.present as f64 / total.max(1) as f64) * bar_width as f64) as usize;
                let bar = format!(
                    "{}{}",
                    style::accent(&"━".repeat(done)),
                    style::fg(style::DEEP, &"─".repeat(bar_width - done))
                );
                // The filename can be long. Clip before adding terminal escapes.
                let room = width.saturating_sub(metrics.chars().count() + bar_width + 7);
                let filename: String = current.chars().take(room).collect();
                let _ = write!(
                    output,
                    "\r\x1b[2K {} {bar}  {metrics}  {}",
                    style::accent("∞"),
                    style::fg(style::ICE, &filename)
                );
                let _ = output.flush();
            }
            if let Some(status) = status {
                if !plain {
                    let _ = writeln!(output);
                }
                let tail = reader.join().unwrap_or_default();
                if !status.success() {
                    return Err(format!(
                        "hf download failed for {} ({status}); rerun the pull to resume\n{tail}",
                        self.manifest.repo
                    )
                    .into());
                }
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(150));
        }
    }
}

fn executable(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find_map(|p| {
            let p = std::path::absolute(p).ok()?;
            fs::metadata(&p)
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                .then_some(p)
        })
}

fn hf_command() -> Result<PathBuf, Box<dyn Error>> {
    if let Some(path) = executable("hf") {
        return Ok(path);
    }
    if let Some(uvx) = executable("uvx") {
        // Resolve the executable before starting the transfer so hf is our direct child.
        let output = Command::new(uvx)
            .args([
                "--from",
                "huggingface_hub",
                "python",
                "-c",
                "import shutil; print(shutil.which('hf'))",
            ])
            .output()?;
        if !output.status.success() {
            return Err(stderr_tail(&output.stderr[..], manifest::hub_token().as_deref()).into());
        }
        let path = PathBuf::from(std::str::from_utf8(&output.stdout)?.trim());
        if path.is_absolute() && path.is_file() {
            return Ok(path);
        }
    }
    Err("install hf or uv to download model weights".into())
}

fn stderr_tail(reader: impl Read, secret: Option<&str>) -> String {
    static TOKEN: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r#"(?i:bearer)[ \t]+["']?[^\s,;"']+|hf_[A-Za-z0-9]{20,}"#).unwrap()
    });
    let mut tail = VecDeque::new();
    for line in BufReader::new(reader).split(b'\n').map_while(Result::ok) {
        let mut line = String::from_utf8_lossy(&line).into_owned();
        if let Some(token) = secret {
            line = line.replace(token, "[redacted]");
        }
        let line = TOKEN.replace_all(&line, "[redacted]");
        if tail.len() == 20 {
            tail.pop_front();
        }
        tail.push_back(
            line.chars()
                .filter(|c| !c.is_control())
                .take(2048)
                .collect::<String>(),
        );
    }
    tail.into_iter().collect::<Vec<_>>().join("\n")
}

pub(super) enum Prompt {
    None,
    Checkpoint,
    Companion(&'static str),
}

pub(super) fn acquire(
    repos: &[Repo<'_>],
    force: bool,
    plain: bool,
    prompt: Prompt,
    pack_plan: super::PackPlan,
) -> Result<Option<Vec<PathBuf>>, Box<dyn Error>> {
    let locals: Vec<_> = repos.iter().copied().map(locate).collect();
    let mut jobs = Vec::new();
    let mut errors = Vec::new();
    if !matches!(prompt, Prompt::None) && locals.iter().any(|l| !l.ready()) {
        println!("Checking download size…");
    }
    for (i, local) in locals.iter().enumerate() {
        let named = i == 0;
        let force = force && named;
        if force || !local.ready() {
            match Download::prepare(local, force) {
                Ok(job) => jobs.push((named, job)),
                Err(e) if named => return Err(e),
                Err(e) => errors.push(format!("{}: {e}", local.repo.name)),
            }
        }
    }
    // A checkpoint that ships without its expert pack gets one built next to it after the
    // download: count that disk too, with the build's headroom.
    // A download that brings its own pack (the slim Flash-Next bundle) needs no build.
    let builds = |named: bool, job: &Download| {
        named && !matches!(pack_plan, super::PackPlan::Skip) && !job.manifest.ships_pack()
    };
    let pack = |named: bool, job: &Download| {
        if builds(named, job) {
            super::pack_build_bytes(&job.manifest.repo, Some(&job.dir))
        } else {
            0
        }
    };
    let demand = |with_pack: bool| {
        jobs.iter().map(move |(named, job)| {
            let pack = if with_pack && builds(*named, job) {
                super::pack_demand(&job.manifest.repo, Some(&job.dir))
            } else {
                0
            };
            (
                job.dir.as_path(),
                job.needed.saturating_sub(job.reclaimable) + pack,
            )
        })
    };
    if let Err(e) = check_space(demand(true)) {
        // Without the pack the download alone may not fit: that error says it all.
        check_space(demand(false))?;
        // A launch builds the pack, so both must fit before the first byte. A plain
        // `m3tis pull` may still fetch a checkpoint whose pack the user builds on another disk.
        if !matches!(pack_plan, super::PackPlan::Warn) {
            return Err(format!(
                "{e} for the download plus the expert pack built from it. Free some space, or \
                 download it with 'm3tis pull', build the pack on another disk with 'm3tis pack \
                 <model dir> <dir>/' and pass the pack path after the model."
            )
            .into());
        }
        eprintln!(
            "[m3tis pull] warning: {e} for the download plus its expert pack. The download fits: \
             build the pack on another disk with 'm3tis pack <model dir> <dir>/' and pass its path after the model."
        );
    }
    for (named, mut job) in jobs {
        let size = match pack(named, &job) {
            0 => bytes(job.needed),
            p => format!(
                "{}, then a {} expert pack built from it",
                bytes(job.needed),
                bytes(p)
            ),
        };
        let question = match prompt {
            Prompt::Companion(kind) => Some(format!(
                "Download {kind} {} ({size})? The model launches either way.",
                job.manifest.repo
            )),
            Prompt::Checkpoint => Some(format!(
                "Download {} ({size}) and launch?",
                job.manifest.repo
            )),
            Prompt::None => None,
        };
        if let Some(question) = question
            && !confirm(&question)?
        {
            return Ok(None);
        }
        if let Err(e) = job.run(plain || !io::stdout().is_terminal()) {
            if named {
                return Err(e);
            }
            errors.push(format!("{}: {e}", job.manifest.repo));
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n").into());
    }
    Ok(Some(locals.into_iter().filter_map(|l| l.dir).collect()))
}
