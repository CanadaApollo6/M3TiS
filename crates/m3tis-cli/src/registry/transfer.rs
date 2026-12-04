use super::manifest::{self, COMPLETE, Manifest, PENDING};
use super::storage::{
    bytes, check_download_directory, confirm, filesystem, locate, measure_progress, progress,
};
use super::{Located, Repo, command_exists};
use crate::style;
use rustix::fs::{Mode, OFlags, open};
use std::collections::HashMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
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
    refreshing: bool,
}

impl Download {
    fn prepare(local: &Located<'_>, force: bool) -> Result<Self, Box<dyn Error>> {
        let repo = local.repo;
        // Resume the interrupted commit even if the branch has advanced.
        let previous = (!force)
            .then(|| {
                [PENDING, COMPLETE]
                    .into_iter()
                    .find_map(|name| Manifest::read(&local.dir.join(name), repo).ok())
            })
            .flatten();
        let manifest = match previous {
            Some(m) => Arc::new(m),
            None => manifest::remote(repo)?,
        };
        let reusable = measure_progress(&local.dir, &manifest, force).reusable;
        Ok(Self {
            needed: manifest.total() - reusable,
            manifest,
            dir: local.dir.clone(),
            refreshing: force,
        })
    }

    fn run(&self, plain: bool) -> Result<(), Box<dyn Error>> {
        let m = &self.manifest;
        fs::create_dir_all(&self.dir)?;
        let lock = File::from(open(
            &self.dir,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::DIRECTORY,
            Mode::empty(),
        )?);
        lock.try_lock()
            .map_err(|e| format!("{} is busy: {e}", self.dir.display()))?;
        check_download_directory(&self.dir)?;
        check_space(std::iter::once((
            self.dir.as_path(),
            m.total() - measure_progress(&self.dir, m, self.refreshing).reusable,
        )))?;
        let mut cmd = if command_exists("hf") {
            Command::new("hf")
        } else if command_exists("uvx") {
            let mut cmd = Command::new("uvx");
            cmd.args(["--from", "huggingface_hub", "hf"]);
            cmd
        } else {
            return Err("install hf or uv to download model weights".into());
        };
        m.stage(&self.dir)?;
        println!(
            "Downloading {}@{} to {}",
            m.repo,
            m.revision,
            self.dir.display()
        );
        cmd.arg("download")
            .arg("--revision")
            .arg(&m.commit)
            .arg("--local-dir")
            .arg(&self.dir)
            .env("HF_XET_HIGH_PERFORMANCE", "1")
            .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        self.monitor(cmd.arg(&m.repo), plain)?;
        // hf trusts its local metadata. Repair only files it skipped despite a bad size.
        let bad: Vec<_> = m
            .files
            .iter()
            .filter(|f| {
                !fs::symlink_metadata(self.dir.join(&f.path))
                    .is_ok_and(|v| v.is_file() && v.len() == f.size)
            })
            .map(|f| &f.path)
            .collect();
        if !bad.is_empty() {
            self.monitor(cmd.arg("--force-download").arg("--").args(bad), plain)?;
        }
        if !progress(&self.dir, m).complete {
            return Err(format!("{} is incomplete; rerun the pull to resume", m.repo).into());
        }
        fs::rename(self.dir.join(PENDING), self.dir.join(COMPLETE))?;
        println!("Verified {} ({})", m.repo, bytes(m.total()));
        Ok(())
    }

    fn monitor(&self, cmd: &mut Command, plain: bool) -> Result<(), Box<dyn Error>> {
        let mut child = cmd.spawn()?;
        let total = self.manifest.total();
        let start = Instant::now();
        let mut last = start;
        let mut last_bytes = measure_progress(&self.dir, &self.manifest, self.refreshing).present;
        let mut rate = 0.;
        let mut next_line = start;
        let mut output = io::stdout().lock();
        loop {
            let status = child.try_wait()?;
            let p = measure_progress(
                &self.dir,
                &self.manifest,
                self.refreshing && status.is_none(),
            );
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
                if !status.success() {
                    return Err(format!(
                        "hf download failed for {} ({status}); rerun the pull to resume",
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

pub(super) fn acquire(
    repos: &[Repo<'_>],
    force: bool,
    plain: bool,
    ask: bool,
) -> Result<Option<Vec<PathBuf>>, Box<dyn Error>> {
    let locals: Vec<_> = repos.iter().copied().map(locate).collect();
    let pending: Vec<_> = locals.iter().filter(|l| force || !l.ready()).collect();
    if ask && !pending.is_empty() {
        println!("Checking download size…");
    }
    let jobs: Vec<_> = pending
        .into_iter()
        .map(|l| Download::prepare(l, force))
        .collect::<Result<_, _>>()?;
    check_space(jobs.iter().map(|job| (job.dir.as_path(), job.needed)))?;
    if ask && !jobs.is_empty() {
        for job in &jobs {
            println!("  {}  {}", job.manifest.repo, bytes(job.needed));
        }
        let size = bytes(jobs.iter().map(|j| j.needed).sum());
        if !confirm(&format!("Download {size} and launch?"))? {
            return Ok(None);
        }
    }
    for job in jobs {
        job.run(plain || !io::stdout().is_terminal())?;
    }
    Ok(Some(locals.into_iter().map(|l| l.dir).collect()))
}
