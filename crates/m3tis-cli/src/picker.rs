//! Interactive model picker for bare `m3tis` and `m3tis pick` on a Linux terminal.

use crate::registry::{self, CatalogEntry};
use std::ffi::{c_int, c_ulong, c_void};
use std::io::Write;

/// glibc's x86_64 and aarch64 `struct termios`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Termios {
    iflag: u32,
    oflag: u32,
    cflag: u32,
    lflag: u32,
    line: u8,
    cc: [u8; 32],
    ispeed: u32,
    ospeed: u32,
}

#[repr(C)]
#[derive(Default)]
struct Winsize {
    rows: u16,
    cols: u16,
    xpixel: u16,
    ypixel: u16,
}

unsafe extern "C" {
    fn isatty(fd: c_int) -> c_int;
    fn tcgetattr(fd: c_int, t: *mut Termios) -> c_int;
    fn tcsetattr(fd: c_int, action: c_int, t: *const Termios) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, n: usize) -> isize;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

const TCSANOW: c_int = 0;
const TCSAFLUSH: c_int = 2;
const TIOCGWINSZ: c_ulong = 0x5413;
const ISIG: u32 = 0o1;
const ICANON: u32 = 0o2;
const ECHO: u32 = 0o10;
const IEXTEN: u32 = 0o100000;
const IXON: u32 = 0o2000;
const ICRNL: u32 = 0o400;
const VTIME: usize = 5;
const VMIN: usize = 6;

pub enum Choice {
    /// A catalog ID, such as `qwen3.8-27b`.
    Model(String),
    /// A checkpoint directory typed by the user.
    Path(String),
}

/// True when stdin and stdout are terminals that can draw the picker.
pub fn interactive() -> bool {
    let dumb = std::env::var("TERM").map_or(true, |t| t.is_empty() || t == "dumb");
    !dumb && unsafe { isatty(0) == 1 && isatty(1) == 1 }
}

/// A downloaded catalog model, as the picker shows it.
pub struct LocalModel {
    pub entry: &'static CatalogEntry,
    pub bytes: u64,
    pub drafter: bool,
    pub lora: bool,
}

fn dir_bytes(dir: &std::path::Path, depth: u32) -> u64 {
    let Ok(items) = std::fs::read_dir(dir) else {
        return 0;
    };
    items
        .flatten()
        .map(|item| match item.metadata() {
            Ok(m) if m.is_dir() && depth > 0 => dir_bytes(&item.path(), depth - 1),
            Ok(m) if m.is_file() => m.len(),
            _ => 0,
        })
        .sum()
}

/// Catalog entries whose checkpoint is on disk.
pub fn local_models() -> Vec<LocalModel> {
    registry::CATALOG
        .iter()
        .filter_map(|e| {
            let dir = registry::find_local_repo_dir_rev(e.hf_repo, e.hf_revision)?;
            Some(LocalModel {
                bytes: dir_bytes(&dir, 2),
                drafter: e
                    .drafter_hf_repo
                    .and_then(registry::find_local_repo_dir)
                    .is_some(),
                lora: e
                    .default_lora_hf_repo
                    .and_then(registry::find_local_repo_dir)
                    .is_some(),
                entry: e,
            })
        })
        .collect()
}

/// Rows and columns of the terminal on stdout, or 24x80.
pub fn terminal_size() -> (usize, usize) {
    let mut ws = Winsize::default();
    let ok = unsafe { ioctl(1, TIOCGWINSZ, &mut ws as *mut Winsize) } == 0;
    if ok && ws.rows > 0 && ws.cols > 0 {
        (ws.rows as usize, ws.cols as usize)
    } else {
        (24, 80)
    }
}

/// Cuts a string with escape sequences to `width` visible characters.
fn clip(line: &str, width: usize) -> String {
    let mut out = String::new();
    let mut seen = 0;
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            out.push(c);
            for n in chars.by_ref() {
                out.push(n);
                if n.is_ascii_alphabetic() {
                    break;
                }
            }
        } else if seen < width {
            out.push(c);
            seen += 1;
        }
    }
    out + "\x1b[0m"
}

/// Restores the saved terminal mode and leaves the alternate screen when dropped.
struct RawMode(Termios);

impl RawMode {
    fn enter() -> std::io::Result<Self> {
        let mut saved: Termios = unsafe { std::mem::zeroed() };
        if unsafe { tcgetattr(0, &mut saved) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut raw = saved;
        raw.lflag &= !(ICANON | ECHO | ISIG | IEXTEN);
        raw.iflag &= !(IXON | ICRNL);
        // Wake every 100 ms without input so the header can animate.
        raw.cc[VMIN] = 0;
        raw.cc[VTIME] = 1;
        if unsafe { tcsetattr(0, TCSANOW, &raw) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        print!("\x1b[?1049h\x1b[?25l");
        let _ = std::io::stdout().flush();
        Ok(RawMode(saved))
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        print!("\x1b[?25h\x1b[?1049l");
        let _ = std::io::stdout().flush();
        unsafe { tcsetattr(0, TCSAFLUSH, &self.0) };
    }
}

enum Key {
    Up,
    Down,
    Enter,
    Esc,
    Quit,
    Backspace,
    Char(char),
    /// No input within 100 ms.
    Tick,
    Other,
}

fn read_key() -> Key {
    let mut buf = [0u8; 16];
    let n = unsafe { read(0, buf.as_mut_ptr().cast(), buf.len()) };
    if n == 0 {
        return Key::Tick;
    }
    if n < 0 {
        return Key::Quit; // a closed terminal
    }
    match &buf[..n as usize] {
        [0x1b, b'[', b'A'] | [0x1b, b'O', b'A'] => Key::Up,
        [0x1b, b'[', b'B'] | [0x1b, b'O', b'B'] => Key::Down,
        [0x1b] => Key::Esc,
        [b'\r'] | [b'\n'] => Key::Enter,
        [0x03] | [0x04] => Key::Quit,
        [0x7f] | [0x08] => Key::Backspace,
        bytes => match std::str::from_utf8(bytes) {
            Ok(s) if !s.starts_with('\x1b') && s.chars().all(|c| !c.is_control()) => {
                s.chars().next().map_or(Key::Other, Key::Char)
            }
            _ => Key::Other,
        },
    }
}

/// Draws the picker until the user chooses. Quit, Ctrl-C and EOF return `None`.
pub fn pick() -> std::io::Result<Option<Choice>> {
    use crate::style::{self, accent, bg, bold, dim, fg};
    let models = local_models();
    let missing = registry::CATALOG.len() - models.len();
    let id_w = models
        .iter()
        .map(|m| m.entry.id.len())
        .max()
        .unwrap_or(0)
        .max(12);
    let name_w = models
        .iter()
        .map(|m| m.entry.display_name.chars().count())
        .max()
        .unwrap_or(0);

    let _raw = RawMode::enter()?;
    let mut out = std::io::stdout();
    let total = models.len() + 1; // the last row is "Enter checkpoint path"
    let mut sel = 0usize;
    let mut top = 0usize;
    let mut frame = 0usize;
    loop {
        frame += 1;
        let (rows, cols) = terminal_size();
        let subtitle = format!("{} models on disk", models.len());
        let mut lines = style::banner(frame, cols, rows, &subtitle);
        let visible = rows.saturating_sub(lines.len() + 4).max(1);
        if sel < top {
            top = sel;
        } else if sel >= top + visible {
            top = sel + 1 - visible;
        }
        let bar_w = cols.saturating_sub(4);
        for i in top..(top + visible).min(total) {
            let here = i == sel;
            let line = match models.get(i) {
                Some(m) => {
                    let mut badges = Vec::new();
                    if m.drafter {
                        badges.push("draft");
                    }
                    if m.lora {
                        badges.push("pi-lora");
                    }
                    if m.entry.supports_vision {
                        badges.push("vision");
                    }
                    let id = format!("{:<id_w$}", m.entry.id);
                    let name = format!("{:<name_w$}", m.entry.display_name);
                    let gb = format!("{:>6.1} GB", m.bytes as f64 / 1e9);
                    if here {
                        let badges = badges
                            .iter()
                            .map(|b| format!("[{b}]"))
                            .collect::<Vec<_>>()
                            .join(" ");
                        let plain = format!(" ∞ {id}  {name}  {gb}  {badges}");
                        let pad = bar_w.saturating_sub(plain.chars().count());
                        bg(
                            style::BLUE,
                            &bold(&fg(style::WHITE, &format!("{plain}{}", " ".repeat(pad)))),
                        )
                    } else {
                        let badges = badges
                            .iter()
                            .map(|b| dim(&accent(&format!("[{b}]"))))
                            .collect::<Vec<_>>()
                            .join(" ");
                        format!(
                            "   {}  {}  {}  {badges}",
                            fg(style::WHITE, &id),
                            dim(&name),
                            fg(style::ICE, &gb)
                        )
                    }
                }
                None => {
                    let text = "Enter a checkpoint path…";
                    if here {
                        let plain = format!(" ∞ {text}");
                        let pad = bar_w.saturating_sub(plain.chars().count());
                        bg(
                            style::BLUE,
                            &bold(&fg(style::WHITE, &format!("{plain}{}", " ".repeat(pad)))),
                        )
                    } else {
                        format!("   {}", dim(text))
                    }
                }
            };
            lines.push(format!("  {line}"));
        }
        lines.push(String::new());
        let more = if missing > 0 {
            format!("  ·  {missing} more in m3tis models")
        } else {
            String::new()
        };
        lines.push(format!(
            "  {}  {}  {}{}",
            accent("↑↓"),
            dim("move"),
            format!(
                "{} {}  {} {}",
                accent("⏎"),
                dim("start"),
                accent("q"),
                dim("quit")
            ),
            dim(&more)
        ));
        // Overwrite in place and clear only what is left over, so redraws do not flicker.
        let mut screen = String::from("\x1b[H");
        for l in &lines {
            screen.push_str(&clip(l, cols));
            screen.push_str("\x1b[K\r\n");
        }
        screen.push_str("\x1b[J");
        out.write_all(screen.as_bytes())?;
        out.flush()?;

        match read_key() {
            Key::Up | Key::Char('k') => sel = sel.checked_sub(1).unwrap_or(total - 1),
            Key::Down | Key::Char('j') => sel = (sel + 1) % total,
            Key::Quit | Key::Esc | Key::Char('q') => return Ok(None),
            Key::Enter => match models.get(sel) {
                Some(m) => return Ok(Some(Choice::Model(m.entry.id.to_owned()))),
                None => match read_path(&mut out)? {
                    PathInput::Done(p) => return Ok(Some(Choice::Path(p))),
                    PathInput::Back => {}
                    PathInput::Quit => return Ok(None),
                },
            },
            _ => {}
        }
    }
}

enum PathInput {
    Done(String),
    Back,
    Quit,
}

fn read_path(out: &mut std::io::Stdout) -> std::io::Result<PathInput> {
    let mut path = String::new();
    print!("\x1b[?25h");
    let mut dirty = true;
    loop {
        if dirty {
            let screen = format!(
                "\x1b[H\x1b[J\r\n  {}  {}\r\n\r\n  Checkpoint directory\r\n\r\n  {} {path}",
                crate::style::wordmark(),
                crate::style::dim("⏎ start  esc back  ctrl-c quit"),
                crate::style::accent("∞")
            );
            out.write_all(screen.as_bytes())?;
            out.flush()?;
        }
        let key = read_key();
        dirty = !matches!(key, Key::Tick);
        match key {
            Key::Enter if !path.trim().is_empty() => {
                print!("\x1b[?25l");
                return Ok(PathInput::Done(expand_home(path.trim())));
            }
            Key::Esc => {
                print!("\x1b[?25l");
                return Ok(PathInput::Back);
            }
            Key::Quit => return Ok(PathInput::Quit),
            Key::Backspace => {
                path.pop();
            }
            Key::Char(c) => path.push(c),
            _ => {}
        }
    }
}

fn expand_home(path: &str) -> String {
    match path.strip_prefix("~/") {
        Some(rest) => registry::home_dir().join(rest).display().to_string(),
        None if path == "~" => registry::home_dir().display().to_string(),
        None => path.to_owned(),
    }
}
