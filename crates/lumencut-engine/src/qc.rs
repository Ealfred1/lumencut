use lumencut_audio::AudioMetrics;
use lumencut_scene::{Project, SafeZonePreset, TimelineItem, TrackKind};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QcSeverity {
    Pass,
    Warning,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QcCheck {
    pub code: String,
    pub severity: QcSeverity,
    pub message: String,
    pub timestamp_s: Option<f64>,
    pub clip_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QcReport {
    pub passed: bool,
    pub branch: String,
    pub checks: Vec<QcCheck>,
    pub summary: String,
}

/// Fail-closed deterministic production QC gate preventing "silent damage",
/// flash cuts, black gaps, loudness/true-peak violations, highlight crush, and 9:16 safe-zone collisions.
pub fn run_qc_gate(
    branch: &str,
    project: &Project,
    audio_metrics: Option<&AudioMetrics>,
    scopes_highlight_clip_pct: Option<f32>,
    scopes_shadow_clip_pct: Option<f32>,
) -> QcReport {
    let mut checks = Vec::new();
    let min_clip_s = 3.0 / project.fps.max(1.0); // 3-frame flash cut threshold

    let mut video_intervals: Vec<(f64, f64, String)> = Vec::new();
    let mut has_any_video = false;
    let mut all_audio_muted = true;
    let mut has_audio_clips = false;

    for track in &project.timeline.tracks {
        for item in &track.items {
            let TimelineItem::Clip(clip) = item else {
                continue;
            };
            if !clip.enabled {
                continue;
            }
            let start = clip.timeline_start.to_seconds();
            let dur = clip.source_range.duration.to_seconds();
            let end = start + dur;

            // 1. Flash-cut detector (< 3 frames)
            if dur < min_clip_s {
                checks.push(QcCheck {
                    code: "FLASH_CUT".to_string(),
                    severity: QcSeverity::Fail,
                    message: format!(
                        "Clip '{}' is {:.3}s (< 3 frames at {:.1} fps)",
                        clip.name, dur, project.fps
                    ),
                    timestamp_s: Some(start),
                    clip_id: Some(clip.id.clone()),
                });
            }

            if track.kind == TrackKind::Video {
                has_any_video = true;
                video_intervals.push((start, end, clip.id.clone()));
            }

            if track.kind == TrackKind::Audio || track.kind == TrackKind::MusicStem || track.kind == TrackKind::Video {
                has_audio_clips = true;
                let bus_muted = project
                    .audio_buses
                    .get(&clip.bus_id)
                    .map(|b| b.muted || b.gain_db <= -60.0)
                    .unwrap_or(false);
                if !track.muted && !clip.muted && clip.audio_gain_db > -60.0 && !bus_muted {
                    all_audio_muted = false;
                }
            }

            // 2. 9:16 TikTok / Reels Safe-Zone Collision Check for Captions & Graphics
            for layer in &clip.vfx_dag.graphic_layers {
                if !layer.enabled {
                    continue;
                }
                let sz = match layer.safe_zone {
                    SafeZonePreset::None => project.safe_zone,
                    other => other,
                };
                if sz == SafeZonePreset::TikTok9x16 || sz == SafeZonePreset::Reels9x16 {
                    if layer.y_norm < 0.14 || layer.y_norm > 0.78 || layer.x_norm > 0.85 {
                        checks.push(QcCheck {
                            code: "SAFE_ZONE_COLLISION".to_string(),
                            severity: QcSeverity::Fail,
                            message: format!(
                                "Graphic '{}' at ({:.2}, {:.2}) overlaps 9:16 platform UI safe zone",
                                layer.label, layer.x_norm, layer.y_norm
                            ),
                            timestamp_s: Some(layer.start_s),
                            clip_id: Some(clip.id.clone()),
                        });
                    }
                }
            }
        }
    }

    // 3. Unintended black-frame gap detector on V1
    if has_any_video {
        video_intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut cursor_end = video_intervals[0].1;
        if video_intervals[0].0 > min_clip_s {
            checks.push(QcCheck {
                code: "LEADING_BLACK_GAP".to_string(),
                severity: QcSeverity::Fail,
                message: format!("Unintended {:.2}s black gap before first video clip", video_intervals[0].0),
                timestamp_s: Some(0.0),
                clip_id: None,
            });
        }
        for (s, e, cid) in video_intervals.iter().skip(1) {
            if *s > cursor_end + min_clip_s {
                checks.push(QcCheck {
                    code: "BLACK_FRAME_GAP".to_string(),
                    severity: QcSeverity::Fail,
                    message: format!(
                        "Unintended {:.2}s black gap between {:.2}s and {:.2}s",
                        *s - cursor_end,
                        cursor_end,
                        *s
                    ),
                    timestamp_s: Some(cursor_end),
                    clip_id: Some(cid.clone()),
                });
            }
            cursor_end = cursor_end.max(*e);
        }
    }

    // 4. Silent-damage detector (bus/track muted OR measured audio silent)
    if has_audio_clips && all_audio_muted {
        checks.push(QcCheck {
            code: "SILENT_DAMAGE_MUTED".to_string(),
            severity: QcSeverity::Fail,
            message: "All audio tracks or buses are muted or <= -60 dB (silent delivery prevented)".to_string(),
            timestamp_s: Some(0.0),
            clip_id: None,
        });
    }

    if let Some(am) = audio_metrics {
        if am.is_effectively_silent {
            checks.push(QcCheck {
                code: "SILENT_DAMAGE_RENDERED".to_string(),
                severity: QcSeverity::Fail,
                message: format!(
                    "Rendered audio is effectively silent ({:.1} LUFS, {:.1} dB RMS)",
                    am.integrated_lufs, am.rms_db
                ),
                timestamp_s: Some(0.0),
                clip_id: None,
            });
        }
        if am.true_peak_dbtp > -1.0 {
            checks.push(QcCheck {
                code: "TRUE_PEAK_CLIP".to_string(),
                severity: QcSeverity::Fail,
                message: format!(
                    "Audio true peak {:.2} dBTP exceeds -1.0 dBTP broadcast/social ceiling",
                    am.true_peak_dbtp
                ),
                timestamp_s: None,
                clip_id: None,
            });
        }
        let lufs_delta = (am.integrated_lufs - project.target_lufs as f64).abs();
        if !am.is_effectively_silent && lufs_delta > 2.5 {
            checks.push(QcCheck {
                code: "LOUDNESS_DRIFT".to_string(),
                severity: QcSeverity::Warning,
                message: format!(
                    "Integrated loudness {:.1} LUFS drifts {:.1} LU from target {:.1} LUFS",
                    am.integrated_lufs, lufs_delta, project.target_lufs
                ),
                timestamp_s: None,
                clip_id: None,
            });
        }
    }

    // 5. Color gamut / clipping check from GPU scopes
    if let Some(hc) = scopes_highlight_clip_pct {
        if hc > 5.0 {
            checks.push(QcCheck {
                code: "HIGHLIGHT_CLIP".to_string(),
                severity: QcSeverity::Warning,
                message: format!("Highlight clipping at {:.2}% (>5% threshold); increase highlight_rolloff or lower gain", hc),
                timestamp_s: None,
                clip_id: None,
            });
        }
    }
    if let Some(sc) = scopes_shadow_clip_pct {
        if sc > 18.0 {
            checks.push(QcCheck {
                code: "SHADOW_CRUSH".to_string(),
                severity: QcSeverity::Warning,
                message: format!("Shadow crush at {:.2}% (>18% threshold); raise lift slightly", sc),
                timestamp_s: None,
                clip_id: None,
            });
        }
    }

    let fail_count = checks.iter().filter(|c| c.severity == QcSeverity::Fail).count();
    let warn_count = checks.iter().filter(|c| c.severity == QcSeverity::Warning).count();
    let passed = fail_count == 0;

    if checks.is_empty() {
        checks.push(QcCheck {
            code: "ALL_GATES_CLEAN".to_string(),
            severity: QcSeverity::Pass,
            message: "Zero flash cuts, black gaps, silent tracks, safe-zone collisions, or clipping detected.".to_string(),
            timestamp_s: None,
            clip_id: None,
        });
    }

    let summary = if passed {
        format!("QC PASSED ({warn_count} warnings)")
    } else {
        format!("QC FAILED ({fail_count} blocking issues, {warn_count} warnings)")
    };

    QcReport {
        passed,
        branch: branch.to_string(),
        checks,
        summary,
    }
}
