use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PacingProfile {
    pub hook_duration_s: f64,
    pub hook_avg_shot_s: f64,
    pub body_avg_shot_s: f64,
    pub min_shot_s: f64,
    pub max_shot_s: f64,
    pub cut_timestamps_s: Vec<f64>,
    pub avg_cut_to_beat_offset_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorTargetProfile {
    pub shadow_rgb_p10: [f32; 3],
    pub midtone_rgb_p50: [f32; 3],
    pub highlight_rgb_p90: [f32; 3],
    pub avg_saturation: f32,
    pub contrast_ratio: f32,
    pub estimated_temp_k: f32,
    pub suggested_cdl_slope: [f32; 3],
    pub suggested_cdl_offset: [f32; 3],
    pub suggested_cdl_power: [f32; 3],
    pub look_notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionProfile {
    pub has_zoom_punches: bool,
    pub avg_zoom_punch_scale: f32,
    pub has_speed_ramps: bool,
    pub camera_motion_energy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptionStyleProfile {
    pub detected_captions: bool,
    pub position_y_norm: f32,
    pub estimated_words_per_chunk: u8,
    pub primary_color_hex: String,
    pub accent_color_hex: String,
    pub behind_subject_recommended: bool,
    pub animation_preset: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTargetProfile {
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
    pub bpm: Option<f64>,
    pub dialogue_to_music_snr_db: f32,
    pub sfx_hit_timestamps_s: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyShotSample {
    pub index: usize,
    pub start_s: f64,
    pub duration_s: f64,
    pub luma_mean: f32,
    pub motion_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleBlueprint {
    pub id: String,
    pub name: String,
    pub source_video_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
    pub pacing: PacingProfile,
    pub color: ColorTargetProfile,
    pub motion: MotionProfile,
    pub captions: CaptionStyleProfile,
    pub audio: AudioTargetProfile,
    pub key_shots: Vec<KeyShotSample>,
    pub contact_sheet_path: Option<String>,
    pub recommended_skills: Vec<String>,
}
