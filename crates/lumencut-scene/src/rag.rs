use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintAudioProfile {
    pub bpm: f64,
    pub beat_sync_offset_ms: f64,
    pub drop_timestamps_s: Vec<f64>,
    #[serde(default = "default_lufs")]
    pub target_lufs: f64,
    #[serde(default)]
    pub has_dialogue: bool,
}
fn default_lufs() -> f64 { -14.0 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintShot {
    pub shot_index: usize,
    pub start_s: f64,
    pub duration_s: f64,
    pub camera_motion: String,
    #[serde(default)]
    pub speed_ramp_preset: Option<String>,
    pub transition_in: String,
    #[serde(default)]
    pub sfx_cue: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintColorDna {
    pub contrast_ratio: f32,
    #[serde(default)]
    pub shadow_lift: f32,
    pub estimated_temp_k: f32,
    pub avg_saturation: f32,
    pub subject_bg_stop_delta: f32,
    #[serde(default)]
    pub film_grain: f32,
    #[serde(default)]
    pub halation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintCaptionGrammar {
    pub enabled: bool,
    pub words_per_chunk: usize,
    pub y_safe_zone_pct: f32,
    pub template_id: String,
    pub accent_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViralEditBlueprint {
    pub blueprint_id: String,
    #[serde(default)]
    pub source_sha256: String,
    pub title: String,
    pub niche_tags: Vec<String>,
    pub energy_score: f32,
    pub duration_s: f64,
    pub aspect_ratio: String,
    #[serde(default)]
    pub hook_duration_s: f64,
    pub audio_profile: BlueprintAudioProfile,
    pub pacing_timeline: Vec<BlueprintShot>,
    pub color_dna: BlueprintColorDna,
    pub caption_grammar: BlueprintCaptionGrammar,
    #[serde(default)]
    pub embedding_model: String,
    #[serde(default)]
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintSearchHit {
    pub score: f32,
    pub blueprint: ViralEditBlueprint,
}

pub fn default_rag_db_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lumencut")
        .join("rag")
        .join("blueprints.db")
}

/// Deterministic 64-dim hybrid semantic + numeric feature embedding (zero network/model dependency,
/// < 1 ms per query, cosine-similarity searchable in local SQLite).
pub fn embed_blueprint_features(
    text: &str,
    bpm: f64,
    energy: f32,
    shot_count: usize,
) -> Vec<f32> {
    let mut vec = vec![0.0_f32; 64];
    // First 48 dims: character/word n-gram signed hashing (LSH bag-of-trigrams)
    let lower = text.to_ascii_lowercase();
    for token in lower.split(|c: char| !c.is_ascii_alphanumeric()).filter(|t| !t.is_empty()) {
        let mut h: u64 = 14695981039346656037;
        for b in token.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        let idx = (h as usize) % 48;
        let sign = if (h >> 8) & 1 == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign * 1.2;

        // Also hash 3-char subgrams for fuzzy match ("car"/"cars", "phonk"/"automotive")
        let bytes = token.as_bytes();
        if bytes.len() >= 3 {
            for win in bytes.windows(3) {
                let mut g: u64 = 2166136261;
                for &b in win {
                    g ^= b as u64;
                    g = g.wrapping_mul(16777619);
                }
                let gi = (g as usize) % 48;
                let gs = if (g >> 7) & 1 == 0 { 0.45 } else { -0.45 };
                vec[gi] += gs;
            }
        }
    }
    // Last 16 dims: normalized musical/pacing telemetry
    vec[48] = ((bpm / 160.0) as f32).clamp(0.0, 1.5);
    vec[49] = (energy / 10.0).clamp(0.0, 1.0);
    vec[50] = ((shot_count as f32) / 20.0).clamp(0.0, 1.5);
    vec[51] = if bpm >= 118.0 { 1.0 } else { 0.2 };
    vec[52] = if energy >= 7.0 { 1.0 } else { 0.2 };

    // L2 normalize
    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-6 { dot / denom } else { 0.0 }
}

pub fn open_rag_db(db_path: &Path) -> Result<Connection> {
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(db_path)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS edit_blueprints (
            blueprint_id TEXT PRIMARY KEY,
            source_sha256 TEXT,
            title TEXT NOT NULL,
            niche_tags TEXT NOT NULL,
            energy_score REAL NOT NULL,
            bpm REAL NOT NULL,
            shot_count INTEGER NOT NULL,
            duration_s REAL NOT NULL,
            aspect_ratio TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            blueprint_json TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );",
    )?;

    // Auto-seed starter curated viral blueprints if DB is empty so RAG works immediately out-of-the-box!
    let count: i64 = conn.query_row("SELECT COUNT(*) FROM edit_blueprints", [], |r| r.get(0))?;
    if count == 0 {
        for bp in starter_viral_blueprints() {
            upsert_blueprint_conn(&conn, &bp)?;
        }
    }
    Ok(conn)
}

pub fn upsert_blueprint(db_path: &Path, bp: &ViralEditBlueprint) -> Result<()> {
    let conn = open_rag_db(db_path)?;
    upsert_blueprint_conn(&conn, bp)
}

fn upsert_blueprint_conn(conn: &Connection, bp: &ViralEditBlueprint) -> Result<()> {
    let mut item = bp.clone();
    if item.embedding.is_empty() {
        let txt = format!("{} {}", item.title, item.niche_tags.join(" "));
        item.embedding = embed_blueprint_features(
            &txt,
            item.audio_profile.bpm,
            item.energy_score,
            item.pacing_timeline.len(),
        );
    }
    let emb_json = serde_json::to_string(&item.embedding)?;
    let bp_json = serde_json::to_string(&item)?;
    conn.execute(
        "INSERT OR REPLACE INTO edit_blueprints
         (blueprint_id, source_sha256, title, niche_tags, energy_score, bpm, shot_count, duration_s, aspect_ratio, embedding_json, blueprint_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            item.blueprint_id,
            item.source_sha256,
            item.title,
            item.niche_tags.join(","),
            item.energy_score,
            item.audio_profile.bpm,
            item.pacing_timeline.len() as i64,
            item.duration_s,
            item.aspect_ratio,
            emb_json,
            bp_json
        ],
    )?;
    Ok(())
}

pub fn get_blueprint_by_id(db_path: &Path, blueprint_id: &str) -> Result<Option<ViralEditBlueprint>> {
    let conn = open_rag_db(db_path)?;
    let mut stmt = conn.prepare("SELECT blueprint_json FROM edit_blueprints WHERE blueprint_id = ?1")?;
    let mut rows = stmt.query(params![blueprint_id])?;
    if let Some(row) = rows.next()? {
        let raw: String = row.get(0)?;
        let bp: ViralEditBlueprint = serde_json::from_str(&raw)?;
        return Ok(Some(bp));
    }
    Ok(None)
}

pub fn search_blueprints(
    db_path: &Path,
    query: &str,
    clip_count: Option<usize>,
    target_bpm: Option<f64>,
    top_k: usize,
) -> Result<Vec<BlueprintSearchHit>> {
    let conn = open_rag_db(db_path)?;
    let q_emb_64 = embed_blueprint_features(
        query,
        target_bpm.unwrap_or(120.0),
        7.0,
        clip_count.unwrap_or(8),
    );
    let q_lower = query.to_ascii_lowercase();
    let q_tokens: Vec<&str> = q_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 2)
        .collect();

    // Optional local neural query embedding when DB contains 384-dim sentence-transformers rows
    let mut stmt = conn.prepare("SELECT embedding_json, blueprint_json FROM edit_blueprints")?;
    let rows: Vec<(String, String)> = stmt
        .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let has_384 = rows.iter().any(|(e, _)| {
        serde_json::from_str::<Vec<f32>>(e)
            .map(|v| v.len() == 384)
            .unwrap_or(false)
    });
    let q_emb_384 = if has_384 {
        try_local_minilm_embed(query)
    } else {
        None
    };

    let mut hits = Vec::new();
    for (emb_s, bp_s) in rows {
        let emb: Vec<f32> = serde_json::from_str(&emb_s).unwrap_or_default();
        let bp: ViralEditBlueprint = serde_json::from_str(&bp_s)?;

        // Match embedding space cleanly (384-dim neural MiniLM OR 64-dim hybrid — never cross-dim!)
        let mut score = if emb.len() == 384 {
            if let Some(q384) = &q_emb_384 {
                cosine_similarity(q384, &emb) * 1.35
            } else {
                // Re-project blueprint text into 64-dim hybrid space when local Python MiniLM isn't loaded
                let bp_txt = format!("{} {}", bp.title, bp.niche_tags.join(" "));
                let bp64 = embed_blueprint_features(
                    &bp_txt,
                    bp.audio_profile.bpm,
                    bp.energy_score,
                    bp.pacing_timeline.len(),
                );
                cosine_similarity(&q_emb_64, &bp64)
            }
        } else {
            cosine_similarity(&q_emb_64, &emb)
        };

        // Semantic tag + title token bonus
        let title_l = bp.title.to_ascii_lowercase();
        for tok in &q_tokens {
            if title_l.contains(tok)
                || bp.niche_tags.iter().any(|t| t.to_ascii_lowercase().contains(tok))
            {
                score += 0.24;
            }
        }
        // BPM proximity bonus
        if let Some(tbpm) = target_bpm {
            if bp.audio_profile.bpm > 1.0 {
                let diff = (bp.audio_profile.bpm - tbpm).abs();
                score += ((25.0 - diff).max(0.0) / 25.0) as f32 * 0.25;
            }
        }
        // Clip-count compatibility bonus
        if let Some(cc) = clip_count {
            let diff = (bp.pacing_timeline.len() as isize - cc as isize).abs() as f32;
            score += (1.0 - (diff / 12.0).min(1.0)) * 0.12;
        }
        hits.push(BlueprintSearchHit { score, blueprint: bp });
    }

    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    hits.truncate(top_k.max(1));
    Ok(hits)
}

/// Optional helper: computes 384-dim `sentence-transformers/all-MiniLM-L6-v2` query vector if installed locally.
fn try_local_minilm_embed(query: &str) -> Option<Vec<f32>> {
    let out = std::process::Command::new("python3")
        .args([
            "-c",
            "import json, sys; from sentence_transformers import SentenceTransformer; m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); print(json.dumps(m.encode([sys.argv[1]], normalize_embeddings=True)[0].tolist()))",
            query,
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice::<Vec<f32>>(&out.stdout).ok().filter(|v| v.len() == 384)
}

pub fn starter_viral_blueprints() -> Vec<ViralEditBlueprint> {
    vec![
        ViralEditBlueprint {
            blueprint_id: "bp_automotive_phonk_131".into(),
            source_sha256: "seed_auto_phonk".into(),
            title: "Automotive Phonk Speed-Ramp Drop (131 BPM)".into(),
            niche_tags: vec!["automotive".into(), "car".into(), "phonk".into(), "bmw".into(), "speed_ramp".into(), "montage".into()],
            energy_score: 9.5,
            duration_s: 17.5,
            aspect_ratio: "9:16".into(),
            hook_duration_s: 2.2,
            audio_profile: BlueprintAudioProfile {
                bpm: 131.0,
                beat_sync_offset_ms: 12.0,
                drop_timestamps_s: vec![9.5],
                target_lufs: -14.0,
                has_dialogue: false,
            },
            pacing_timeline: vec![
                BlueprintShot { shot_index: 0, start_s: 0.0, duration_s: 2.2, camera_motion: "slow_push_in".into(), speed_ramp_preset: Some("flash_in_out".into()), transition_in: "cut".into(), sfx_cue: Some("riser".into()) },
                BlueprintShot { shot_index: 1, start_s: 2.2, duration_s: 2.0, camera_motion: "spring_zoom_punch".into(), speed_ramp_preset: Some("montage_drop_dip".into()), transition_in: "zoom_punch".into(), sfx_cue: Some("sub_drop".into()) },
                BlueprintShot { shot_index: 2, start_s: 4.2, duration_s: 1.5, camera_motion: "handheld_drift".into(), speed_ramp_preset: None, transition_in: "whip_pan".into(), sfx_cue: Some("whoosh".into()) },
                BlueprintShot { shot_index: 3, start_s: 5.7, duration_s: 1.8, camera_motion: "spring_zoom_punch".into(), speed_ramp_preset: Some("hero_bullet_time".into()), transition_in: "film_burn".into(), sfx_cue: Some("film_burn".into()) },
                BlueprintShot { shot_index: 4, start_s: 7.5, duration_s: 2.0, camera_motion: "spring_zoom_punch".into(), speed_ramp_preset: Some("smooth_whip_accel".into()), transition_in: "paper_rip".into(), sfx_cue: Some("impact".into()) },
            ],
            color_dna: BlueprintColorDna { contrast_ratio: 6.2, shadow_lift: -0.032, estimated_temp_k: 7400.0, avg_saturation: 1.15, subject_bg_stop_delta: 0.35, film_grain: 0.11, halation: 0.14 },
            caption_grammar: BlueprintCaptionGrammar { enabled: true, words_per_chunk: 3, y_safe_zone_pct: 0.78, template_id: "viral-hook-pill".into(), accent_hex: "#DC2626".into() },
            embedding_model: "hybrid_64_lsh_seed".into(),
            embedding: Vec::new(),
        },
        ViralEditBlueprint {
            blueprint_id: "bp_netflix_story_ad_60".into(),
            source_sha256: "seed_netflix_ad".into(),
            title: "Moody Netflix Narrative Commercial & Product UI (60s)".into(),
            niche_tags: vec!["commercial".into(), "story".into(), "ad".into(), "fintech".into(), "netflix".into(), "dialogue".into(), "drama".into()],
            energy_score: 6.2,
            duration_s: 60.0,
            aspect_ratio: "9:16".into(),
            hook_duration_s: 2.0,
            audio_profile: BlueprintAudioProfile {
                bpm: 84.0,
                beat_sync_offset_ms: 0.0,
                drop_timestamps_s: vec![26.0],
                target_lufs: -14.0,
                has_dialogue: true,
            },
            pacing_timeline: vec![
                BlueprintShot { shot_index: 0, start_s: 0.0, duration_s: 2.0, camera_motion: "handheld_drift".into(), speed_ramp_preset: None, transition_in: "cut".into(), sfx_cue: None },
                BlueprintShot { shot_index: 1, start_s: 2.0, duration_s: 2.5, camera_motion: "punch_in_hold".into(), speed_ramp_preset: None, transition_in: "cut".into(), sfx_cue: None },
                BlueprintShot { shot_index: 2, start_s: 4.5, duration_s: 4.0, camera_motion: "handheld_drift".into(), speed_ramp_preset: None, transition_in: "cross_dissolve".into(), sfx_cue: Some("ui_pop".into()) },
                BlueprintShot { shot_index: 3, start_s: 8.5, duration_s: 4.5, camera_motion: "punch_in_hold".into(), speed_ramp_preset: None, transition_in: "cut".into(), sfx_cue: Some("ui_pop".into()) },
            ],
            color_dna: BlueprintColorDna { contrast_ratio: 5.4, shadow_lift: -0.028, estimated_temp_k: 6000.0, avg_saturation: 1.06, subject_bg_stop_delta: 0.44, film_grain: 0.16, halation: 0.12 },
            caption_grammar: BlueprintCaptionGrammar { enabled: false, words_per_chunk: 4, y_safe_zone_pct: 0.80, template_id: "kinetic-karaoke-captions".into(), accent_hex: "#E85A34".into() },
            embedding_model: "hybrid_64_lsh_seed".into(),
            embedding: Vec::new(),
        },
        ViralEditBlueprint {
            blueprint_id: "bp_fintech_saas_fast_30".into(),
            source_sha256: "seed_fintech_fast".into(),
            title: "High-Retention SaaS / Fintech UI Hook Reel (30s, 118 BPM)".into(),
            niche_tags: vec!["saas".into(), "fintech".into(), "tech".into(), "startup".into(), "product".into(), "reels".into()],
            energy_score: 8.0,
            duration_s: 30.0,
            aspect_ratio: "9:16".into(),
            hook_duration_s: 1.6,
            audio_profile: BlueprintAudioProfile {
                bpm: 118.0,
                beat_sync_offset_ms: 8.0,
                drop_timestamps_s: vec![4.0, 16.0],
                target_lufs: -14.0,
                has_dialogue: true,
            },
            pacing_timeline: vec![
                BlueprintShot { shot_index: 0, start_s: 0.0, duration_s: 1.6, camera_motion: "spring_zoom_punch".into(), speed_ramp_preset: None, transition_in: "cut".into(), sfx_cue: Some("whoosh".into()) },
                BlueprintShot { shot_index: 1, start_s: 1.6, duration_s: 2.4, camera_motion: "handheld_drift".into(), speed_ramp_preset: None, transition_in: "whip_pan".into(), sfx_cue: Some("ui_pop".into()) },
                BlueprintShot { shot_index: 2, start_s: 4.0, duration_s: 3.0, camera_motion: "punch_in_hold".into(), speed_ramp_preset: Some("flash_in_out".into()), transition_in: "zoom_punch".into(), sfx_cue: Some("sub_drop".into()) },
            ],
            color_dna: BlueprintColorDna { contrast_ratio: 4.8, shadow_lift: -0.010, estimated_temp_k: 6350.0, avg_saturation: 1.08, subject_bg_stop_delta: 0.25, film_grain: 0.06, halation: 0.05 },
            caption_grammar: BlueprintCaptionGrammar { enabled: true, words_per_chunk: 3, y_safe_zone_pct: 0.76, template_id: "kinetic-karaoke-captions".into(), accent_hex: "#E85A34".into() },
            embedding_model: "hybrid_64_lsh_seed".into(),
            embedding: Vec::new(),
        },
        ViralEditBlueprint {
            blueprint_id: "bp_luxury_fashion_editorial".into(),
            source_sha256: "seed_fashion".into(),
            title: "Luxury Fashion / Editorial 35mm Film Cut (105 BPM)".into(),
            niche_tags: vec!["fashion".into(), "luxury".into(), "editorial".into(), "35mm".into(), "aesthetic".into(), "film".into()],
            energy_score: 7.2,
            duration_s: 22.0,
            aspect_ratio: "9:16".into(),
            hook_duration_s: 1.8,
            audio_profile: BlueprintAudioProfile {
                bpm: 105.0,
                beat_sync_offset_ms: 15.0,
                drop_timestamps_s: vec![8.0],
                target_lufs: -14.0,
                has_dialogue: false,
            },
            pacing_timeline: vec![
                BlueprintShot { shot_index: 0, start_s: 0.0, duration_s: 1.8, camera_motion: "slow_push_in".into(), speed_ramp_preset: Some("hero_bullet_time".into()), transition_in: "cut".into(), sfx_cue: Some("camera_shutter".into()) },
                BlueprintShot { shot_index: 1, start_s: 1.8, duration_s: 2.2, camera_motion: "handheld_drift".into(), speed_ramp_preset: None, transition_in: "film_burn".into(), sfx_cue: Some("film_burn".into()) },
                BlueprintShot { shot_index: 2, start_s: 4.0, duration_s: 2.0, camera_motion: "spring_zoom_punch".into(), speed_ramp_preset: Some("montage_drop_dip".into()), transition_in: "paper_rip".into(), sfx_cue: Some("whoosh".into()) },
            ],
            color_dna: BlueprintColorDna { contrast_ratio: 5.8, shadow_lift: -0.022, estimated_temp_k: 5600.0, avg_saturation: 0.96, subject_bg_stop_delta: 0.30, film_grain: 0.18, halation: 0.22 },
            caption_grammar: BlueprintCaptionGrammar { enabled: true, words_per_chunk: 2, y_safe_zone_pct: 0.72, template_id: "viral-hook-pill".into(), accent_hex: "#F59E0B".into() },
            embedding_model: "hybrid_64_lsh_seed".into(),
            embedding: Vec::new(),
        },
    ]
}
