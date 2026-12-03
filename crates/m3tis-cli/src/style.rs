//! The `metis` look: Métis-flag blue and white, and an infinity with a comet circling it.

/// Métis flag blue.
pub const BLUE: (u8, u8, u8) = (14, 104, 196);
/// Bright blue for text on a dark terminal.
pub const SKY: (u8, u8, u8) = (112, 182, 255);
/// Pale blue for secondary text.
pub const ICE: (u8, u8, u8) = (196, 224, 255);
pub const WHITE: (u8, u8, u8) = (255, 255, 255);
/// Dark blue for the unlit part of the loading infinity.
pub const DEEP: (u8, u8, u8) = (38, 70, 120);

pub fn fg((r, g, b): (u8, u8, u8), text: &str) -> String {
    format!("\x1b[38;2;{r};{g};{b}m{text}\x1b[39m")
}

pub fn bg((r, g, b): (u8, u8, u8), text: &str) -> String {
    format!("\x1b[48;2;{r};{g};{b}m{text}\x1b[49m")
}

pub fn bold(text: &str) -> String {
    format!("\x1b[1m{text}\x1b[22m")
}

pub fn accent(text: &str) -> String {
    fg(SKY, text)
}

pub fn dim(text: &str) -> String {
    format!("\x1b[2m{text}\x1b[22m")
}

pub fn ok(text: &str) -> String {
    fg((166, 227, 161), text)
}

pub fn err(text: &str) -> String {
    fg((243, 139, 168), text)
}

/// "∞ M3TiS": a blue infinity and a white-to-blue wordmark.
pub fn wordmark() -> String {
    let stops = [
        (255, 255, 255),
        (226, 240, 255),
        (196, 224, 255),
        (154, 203, 255),
        (112, 182, 255),
    ];
    let mut out = format!("{} \x1b[1m", fg(SKY, "∞"));
    for (ch, c) in "M3TiS".chars().zip(stops) {
        out.push_str(&fg(c, &ch.to_string()));
    }
    out + "\x1b[22m"
}

/// Size of the animated infinity in the picker header, in cells.
pub const LOGO_COLS: usize = 18;
pub const LOGO_ROWS: usize = 4;

/// The picker header: the animated infinity with the wordmark beside it, or one line on a small terminal.
pub fn banner(frame: usize, cols: usize, rows: usize, subtitle: &str) -> Vec<String> {
    if cols < LOGO_COLS + 50 || rows < 18 {
        return vec![
            String::new(),
            format!("  {}  {}", wordmark(), dim(subtitle)),
            String::new(),
        ];
    }
    let side = [
        bold(&fg(WHITE, "M 3 T i S")),
        fg(ICE, "Métis-built inference for one RTX 3090"),
        String::new(),
        dim(subtitle),
    ];
    let mut out = vec![String::new()];
    for (logo, text) in infinity_frame(frame, LOGO_COLS, LOGO_ROWS)
        .into_iter()
        .zip(side)
    {
        out.push(format!("   {logo}    {text}"));
    }
    out.push(String::new());
    out
}

/// Path of a lemniscate in braille dot coordinates, in drawing order, with no repeated dots.
fn lemniscate_dots(w: usize, h: usize) -> Vec<(usize, usize)> {
    let (cx, cy) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0);
    let a = cx.min(cy / 0.3536);
    let mut dots: Vec<(usize, usize)> = Vec::new();
    for i in 0..720 {
        let t = std::f64::consts::TAU * i as f64 / 720.0;
        let d = 1.0 + t.sin().powi(2);
        let x = (cx + a * t.cos() / d).round() as usize;
        let y = (cy + a * t.sin() * t.cos() / d).round() as usize;
        if dots.last() != Some(&(x, y)) && dots.first() != Some(&(x, y)) {
            dots.push((x, y));
        }
    }
    dots
}

/// One frame of the loading animation: a white comet circling a blue infinity, `cols` x `rows` cells.
pub fn infinity_frame(frame: usize, cols: usize, rows: usize) -> Vec<String> {
    let dots = lemniscate_dots(cols * 2, rows * 4);
    let n = dots.len();
    let head = (frame * 2) % n;
    let tail = n / 5;
    // Per cell: braille bits and how close its brightest dot is to the comet head (0 = head).
    let mut bits = vec![vec![0u8; cols]; rows];
    let mut near = vec![vec![usize::MAX; cols]; rows];
    const BIT: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
    for (i, &(x, y)) in dots.iter().enumerate() {
        let (c, r) = (x / 2, y / 4);
        bits[r][c] |= BIT[y % 4][x % 2];
        let behind = (head + n - i) % n;
        near[r][c] = near[r][c].min(behind);
    }
    (0..rows)
        .map(|r| {
            (0..cols)
                .map(|c| {
                    let ch = char::from_u32(0x2800 + bits[r][c] as u32).unwrap_or(' ');
                    let color = match near[r][c] {
                        d if d < tail / 4 => WHITE,
                        d if d < tail / 2 => ICE,
                        d if d < tail => SKY,
                        _ => DEEP,
                    };
                    fg(color, &ch.to_string())
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comet_moves_and_path_closes() {
        let dots = lemniscate_dots(16, 8);
        assert!(dots.len() > 20);
        assert_ne!(infinity_frame(0, 8, 2), infinity_frame(5, 8, 2));
    }
}
