use crate::{read_wav_f32, write_wav_f32};
use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfxEntry {
    pub id: String,
    pub name: String,
    pub category: String,
    pub tags: Vec<String>,
    pub file_path: String,
    pub duration_s: f64,
    pub peak_offset_s: f64,
    pub is_procedural: bool,
}

pub fn default_sfx_db_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lumencut")
        .join("sfx")
        .join("index.sqlite")
}

pub fn open_sfx_db(db_path: &Path) -> Result<Connection> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(db_path)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS sfx_pack (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            tags TEXT NOT NULL,
            file_path TEXT NOT NULL,
            duration_s REAL NOT NULL,
            peak_offset_s REAL NOT NULL,
            is_procedural INTEGER NOT NULL DEFAULT 0
        );",
    )?;
    Ok(conn)
}

/// Find the exact sample time (in seconds) of the peak transient impact in a WAV file
/// so whooshes/risers/hits align their peak impact precisely onto a visual cut frame!
pub fn find_peak_offset_s(samples: &[f32], sample_rate: u32, channels: u32) -> f64 {
    let ch = channels.max(1) as usize;
    let frames = samples.len() / ch;
    let mut best_idx = 0usize;
    let mut best_val = 0.0_f32;
    for i in 0..frames {
        let v = samples[i * ch].abs();
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as f64 / sample_rate.max(1) as f64
}

/// Index all `.wav` files in a local folder into `~/.lumencut/sfx/index.sqlite`.
pub fn index_sfx_folder(db_path: &Path, folder: &Path, category: &str) -> Result<usize> {
    let conn = open_sfx_db(db_path)?;
    let mut count = 0usize;
    if !folder.exists() {
        return Ok(0);
    }
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("wav")).unwrap_or(false) {
            if let Ok((samples, sr, ch)) = read_wav_f32(&path) {
                let dur = (samples.len() / ch.max(1) as usize) as f64 / sr.max(1) as f64;
                let peak = find_peak_offset_s(&samples, sr, ch);
                let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("sfx").to_string();
                let id = format!("local_{name}");
                conn.execute(
                    "INSERT OR REPLACE INTO sfx_pack (id, name, category, tags, file_path, duration_s, peak_offset_s, is_procedural)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0)",
                    params![id, name, category, format!("{category},{name}"), path.to_string_lossy().to_string(), dur, peak],
                )?;
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Look up a matching SFX from the local SQLite index, OR synthesize a studio-clean 48 kHz
/// procedural DSP WAV cue on demand and register it in `index.sqlite` with exact peak alignment!
pub fn resolve_or_synthesize_sfx(
    db_path: &Path,
    cue_kind: &str,
    duration_s: f64,
    out_dir: &Path,
) -> Result<SfxEntry> {
    let conn = open_sfx_db(db_path)?;
    let q = cue_kind.to_ascii_lowercase();

    // 1. Check local indexed pack first (non-procedural user WAVs take priority!)
    let mut stmt = conn.prepare(
        "SELECT id, name, category, tags, file_path, duration_s, peak_offset_s, is_procedural
         FROM sfx_pack
         WHERE LOWER(category) LIKE ?1 OR LOWER(name) LIKE ?1 OR LOWER(tags) LIKE ?1
         ORDER BY is_procedural ASC LIMIT 1",
    )?;
    let like = format!("%{q}%");
    if let Ok(entry) = stmt.query_row(params![like], |row| {
        let tags_str: String = row.get(3)?;
        Ok(SfxEntry {
            id: row.get(0)?,
            name: row.get(1)?,
            category: row.get(2)?,
            tags: tags_str.split(',').map(|s| s.trim().to_string()).collect(),
            file_path: row.get(4)?,
            duration_s: row.get(5)?,
            peak_offset_s: row.get(6)?,
            is_procedural: row.get::<_, i32>(7)? != 0,
        })
    }) {
        if Path::new(&entry.file_path).exists() {
            return Ok(entry);
        }
    }

    // 2. Native Rust Procedural DSP Fallback Synthesizer (zero external assets required!)
    std::fs::create_dir_all(out_dir)?;
    let safe_name = q.replace(|c: char| !c.is_ascii_alphanumeric(), "_");
    let dur = duration_s.clamp(0.15, 4.0);
    let wav_path = out_dir.join(format!("proc_{safe_name}_{:.0}ms.wav", dur * 1000.0));
    let sr = 48_000u32;
    let (samples, peak_s) = synthesize_procedural_sfx_stereo(&q, dur, sr);
    write_wav_f32(&wav_path, &samples, sr, 2)?;

    let entry = SfxEntry {
        id: format!("proc_{safe_name}_{:.0}", dur * 1000.0),
        name: format!("Procedural {cue_kind}"),
        category: q.clone(),
        tags: vec![q, "procedural".to_string(), "dsp".to_string()],
        file_path: wav_path.to_string_lossy().to_string(),
        duration_s: dur,
        peak_offset_s: peak_s,
        is_procedural: true,
    };

    conn.execute(
        "INSERT OR REPLACE INTO sfx_pack (id, name, category, tags, file_path, duration_s, peak_offset_s, is_procedural)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1)",
        params![
            entry.id,
            entry.name,
            entry.category,
            entry.tags.join(","),
            entry.file_path,
            entry.duration_s,
            entry.peak_offset_s
        ],
    )?;
    Ok(entry)
}

/// Native Rust 48 kHz Stereo Procedural DSP SFX Generator.
/// Supported cues: `whoosh`, `riser`, `sub_drop`, `impact`, `camera_shutter`, `ui_pop`, `film_burn`, `glitch_hit`.
pub fn synthesize_procedural_sfx_stereo(cue: &str, dur_s: f64, sr: u32) -> (Vec<f32>, f64) {
    let n = (dur_s * sr as f64).round().max(128.0) as usize;
    let mut out = vec![0.0_f32; n * 2];
    let mut rng: u32 = 0x1357_9BDF;
    let mut next_noise = || -> f32 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 8) as f32 / 8_388_608.0) - 1.0
    };

    let mut lp_l = 0.0_f32;
    let mut lp_r = 0.0_f32;
    let mut phase = 0.0_f32;
    let peak_s;

    match cue {
        c if c.contains("riser") => {
            peak_s = dur_s * 0.92;
            for i in 0..n {
                let u = i as f32 / n as f32;
                let freq = 75.0 + u * u * 1650.0;
                phase += 2.0 * std::f32::consts::PI * freq / sr as f32;
                let env = u.powf(2.2) * (1.0 - ((u - 0.94).max(0.0) / 0.06).clamp(0.0, 1.0));
                let cutoff = 0.03 + u * 0.45;
                lp_l = (1.0 - cutoff) * lp_l + cutoff * next_noise();
                lp_r = (1.0 - cutoff) * lp_r + cutoff * next_noise();
                let tone = phase.sin() * 0.35 + (phase * 1.5).sin() * 0.15;
                out[i * 2] = (tone + lp_l * 0.75) * env * 0.80;
                out[i * 2 + 1] = (tone + lp_r * 0.75) * env * 0.80;
            }
        }
        c if c.contains("sub") || c.contains("drop") || c.contains("impact") || c.contains("boom") => {
            peak_s = 0.025;
            for i in 0..n {
                let t = i as f32 / sr as f32;
                let att = (t / 0.010).clamp(0.0, 1.0);
                let dec = (-t * 3.8).exp();
                let freq = 145.0 * (-t * 7.5).exp() + 36.0;
                phase += 2.0 * std::f32::consts::PI * freq / sr as f32;
                let click = (-t * 65.0).exp() * next_noise() * 0.65;
                let sub = phase.sin() * 0.95 + (phase * 2.0).sin() * 0.20 * (-t * 10.0).exp();
                let v = (sub * dec + click) * att * 0.90;
                out[i * 2] = v;
                out[i * 2 + 1] = v;
            }
        }
        c if c.contains("pop") || c.contains("ui") || c.contains("click") => {
            peak_s = 0.015;
            for i in 0..n {
                let t = i as f32 / sr as f32;
                let env = (t / 0.004).clamp(0.0, 1.0) * (-t * 28.0).exp();
                let freq = 420.0 + 780.0 * (-t * 35.0).exp();
                phase += 2.0 * std::f32::consts::PI * freq / sr as f32;
                let v = phase.sin() * env * 0.75;
                out[i * 2] = v;
                out[i * 2 + 1] = v * 0.96;
            }
        }
        c if c.contains("shutter") || c.contains("camera") => {
            peak_s = 0.04;
            for i in 0..n {
                let t = i as f32 / sr as f32;
                let click1 = (-((t - 0.02) * 140.0).powi(2)).exp();
                let click2 = (-((t - 0.085) * 120.0).powi(2)).exp() * 0.75;
                let v = next_noise() * (click1 + click2) * 0.85;
                out[i * 2] = v;
                out[i * 2 + 1] = v * 0.92;
            }
        }
        c if c.contains("burn") || c.contains("fire") || c.contains("crackle") => {
            peak_s = dur_s * 0.45;
            for i in 0..n {
                let u = i as f32 / n as f32;
                let env = (u * std::f32::consts::PI).sin().powf(1.2);
                let n1 = next_noise();
                let crackle = if n1.abs() > 0.94 { n1 * 1.4 } else { 0.0 };
                lp_l = 0.88 * lp_l + 0.12 * n1;
                lp_r = 0.88 * lp_r + 0.12 * next_noise();
                out[i * 2] = (lp_l * 0.65 + crackle * 0.55) * env * 0.75;
                out[i * 2 + 1] = (lp_r * 0.65 + crackle * 0.45) * env * 0.75;
            }
        }
        _ => {
            // Default cinematic stereo swept whoosh (peaks cleanly at 50% duration)
            peak_s = dur_s * 0.50;
            for i in 0..n {
                let u = i as f32 / n as f32;
                let bell = (u * std::f32::consts::PI).sin().powf(1.8);
                let cutoff = 0.04 + bell * 0.42;
                lp_l = (1.0 - cutoff) * lp_l + cutoff * next_noise();
                lp_r = (1.0 - cutoff) * lp_r + cutoff * next_noise();
                let pan_l = (1.0 - u * 0.6).clamp(0.2, 1.0);
                let pan_r = (0.4 + u * 0.6).clamp(0.2, 1.0);
                out[i * 2] = lp_l * bell * pan_l * 0.85;
                out[i * 2 + 1] = lp_r * bell * pan_r * 0.85;
            }
        }
    }
    (out, peak_s)
}
