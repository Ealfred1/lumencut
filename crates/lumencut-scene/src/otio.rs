use crate::ir::{Clip, Gap, Project, RationalTime, TimeRange, TimelineItem, Track, TrackKind, Transition};
use anyhow::{Context, Result};
use serde_json::{json, Value};

/// Export the Project editorial spine + LumenCut typed DAG namespaces into OpenTimelineIO (.otio) JSON.
pub fn export_otio_json(project: &Project) -> Result<Value> {
    let tracks_json: Vec<Value> = project
        .timeline
        .tracks
        .iter()
        .map(|track| {
            let kind = match track.kind {
                TrackKind::Video | TrackKind::Graphics | TrackKind::Captions => "Video",
                TrackKind::Audio | TrackKind::MusicStem => "Audio",
            };
            let children: Vec<Value> = track
                .items
                .iter()
                .map(|item| match item {
                    TimelineItem::Clip(clip) => {
                        let target_url = project
                            .media_assets
                            .get(&clip.media_asset_id)
                            .map(|a| a.source_path.clone())
                            .unwrap_or_default();
                        json!({
                            "OTIO_SCHEMA": "Clip.2",
                            "name": clip.name,
                            "enabled": clip.enabled,
                            "source_range": time_range_json(clip.source_range),
                            "media_reference": {
                                "OTIO_SCHEMA": "ExternalReference.1",
                                "target_url": target_url,
                                "metadata": {
                                    "lumencut_asset_id": clip.media_asset_id
                                }
                            },
                            "metadata": {
                                "lumencut": {
                                    "id": clip.id,
                                    "timeline_start": rational_time_json(clip.timeline_start),
                                    "transform": clip.transform,
                                    "speed_ramp": clip.speed_ramp,
                                    "color_dag": clip.color_dag,
                                    "vfx_dag": clip.vfx_dag,
                                    "audio_gain_db": clip.audio_gain_db,
                                    "muted": clip.muted,
                                    "bus_id": clip.bus_id,
                                }
                            }
                        })
                    }
                    TimelineItem::Gap(gap) => json!({
                        "OTIO_SCHEMA": "Gap.1",
                        "name": gap.id,
                        "source_range": time_range_json(TimeRange {
                            start_time: RationalTime::new(0.0, gap.duration.rate),
                            duration: gap.duration,
                        })
                    }),
                    TimelineItem::Transition(tr) => json!({
                        "OTIO_SCHEMA": "Transition.1",
                        "name": tr.id,
                        "transition_type": tr.kind,
                        "in_offset": rational_time_json(tr.in_offset),
                        "out_offset": rational_time_json(tr.out_offset),
                    }),
                })
                .collect();

            json!({
                "OTIO_SCHEMA": "Track.1",
                "name": track.name,
                "kind": kind,
                "children": children,
                "metadata": {
                    "lumencut": {
                        "id": track.id,
                        "track_kind": track.kind,
                        "muted": track.muted,
                        "locked": track.locked,
                    }
                }
            })
        })
        .collect();

    Ok(json!({
        "OTIO_SCHEMA": "Timeline.1",
        "name": project.timeline.name,
        "global_start_time": rational_time_json(RationalTime::new(0.0, project.fps)),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks_json
        },
        "metadata": {
            "lumencut": {
                "project_id": project.id,
                "project_name": project.name,
                "width": project.width,
                "height": project.height,
                "fps": project.fps,
                "working_color_space": project.working_color_space,
                "delivery_color_space": project.delivery_color_space,
                "target_lufs": project.target_lufs,
                "audio_buses": project.audio_buses,
            }
        }
    }))
}

/// Import an OTIO JSON document back into Tracks (preserving LumenCut metadata if present).
pub fn import_otio_tracks(doc: &Value, default_fps: f64) -> Result<Vec<Track>> {
    let stack = doc
        .get("tracks")
        .and_then(|t| t.get("children"))
        .and_then(|c| c.as_array())
        .context("OTIO missing tracks.children array")?;

    let mut tracks = Vec::new();
    for tval in stack {
        let name = tval
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Track")
            .to_string();
        let kind_str = tval.get("kind").and_then(|v| v.as_str()).unwrap_or("Video");
        let kind = tval
            .pointer("/metadata/lumencut/track_kind")
            .and_then(|v| serde_json::from_value::<TrackKind>(v.clone()).ok())
            .unwrap_or(if kind_str == "Audio" {
                TrackKind::Audio
            } else {
                TrackKind::Video
            });

        let mut track = Track::new(name, kind);
        if let Some(id) = tval.pointer("/metadata/lumencut/id").and_then(|v| v.as_str()) {
            track.id = id.to_string();
        }
        let mut cursor_s = 0.0_f64;
        if let Some(children) = tval.get("children").and_then(|v| v.as_array()) {
            for child in children {
                let schema = child
                    .get("OTIO_SCHEMA")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if schema.starts_with("Clip") {
                    let sr = parse_time_range(child.get("source_range"), default_fps);
                    let clip_name = child
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Clip");
                    let asset_id = child
                        .pointer("/media_reference/metadata/lumencut_asset_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("imported_asset");
                    let timeline_start = child
                        .pointer("/metadata/lumencut/timeline_start")
                        .map(|v| parse_rational_time(v, default_fps))
                        .unwrap_or_else(|| RationalTime::from_seconds(cursor_s, default_fps));
                    let mut clip = Clip::new(clip_name, asset_id, sr, timeline_start, "bus_dialogue");
                    if let Some(lc) = child.pointer("/metadata/lumencut") {
                        if let Some(id) = lc.get("id").and_then(|v| v.as_str()) {
                            clip.id = id.to_string();
                        }
                        if let Some(cd) = lc.get("color_dag") {
                            if let Ok(parsed) = serde_json::from_value(cd.clone()) {
                                clip.color_dag = parsed;
                            }
                        }
                        if let Some(vd) = lc.get("vfx_dag") {
                            if let Ok(parsed) = serde_json::from_value(vd.clone()) {
                                clip.vfx_dag = parsed;
                            }
                        }
                        if let Some(g) = lc.get("audio_gain_db").and_then(|v| v.as_f64()) {
                            clip.audio_gain_db = g as f32;
                        }
                        if let Some(m) = lc.get("muted").and_then(|v| v.as_bool()) {
                            clip.muted = m;
                        }
                    }
                    cursor_s = timeline_start.to_seconds() + sr.duration.to_seconds();
                    track.items.push(TimelineItem::Clip(clip));
                } else if schema.starts_with("Gap") {
                    let sr = parse_time_range(child.get("source_range"), default_fps);
                    cursor_s += sr.duration.to_seconds();
                    track.items.push(TimelineItem::Gap(Gap {
                        id: child
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("gap")
                            .to_string(),
                        duration: sr.duration,
                    }));
                } else if schema.starts_with("Transition") {
                    track.items.push(TimelineItem::Transition(Transition {
                        id: child
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("transition")
                            .to_string(),
                        kind: child
                            .get("transition_type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("SMPTE_Dissolve")
                            .to_string(),
                        in_offset: child
                            .get("in_offset")
                            .map(|v| parse_rational_time(v, default_fps))
                            .unwrap_or_else(|| RationalTime::new(6.0, default_fps)),
                        out_offset: child
                            .get("out_offset")
                            .map(|v| parse_rational_time(v, default_fps))
                            .unwrap_or_else(|| RationalTime::new(6.0, default_fps)),
                    }));
                }
            }
        }
        tracks.push(track);
    }
    Ok(tracks)
}

fn rational_time_json(rt: RationalTime) -> Value {
    json!({
        "OTIO_SCHEMA": "RationalTime.1",
        "value": rt.value,
        "rate": rt.rate
    })
}

fn time_range_json(tr: TimeRange) -> Value {
    json!({
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": rational_time_json(tr.start_time),
        "duration": rational_time_json(tr.duration)
    })
}

fn parse_rational_time(val: &Value, default_fps: f64) -> RationalTime {
    let value = val.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let rate = val.get("rate").and_then(|v| v.as_f64()).unwrap_or(default_fps);
    RationalTime::new(value, rate)
}

fn parse_time_range(val: Option<&Value>, default_fps: f64) -> TimeRange {
    let Some(v) = val else {
        return TimeRange::from_seconds(0.0, 0.0, default_fps);
    };
    let start_time = v
        .get("start_time")
        .map(|s| parse_rational_time(s, default_fps))
        .unwrap_or_else(|| RationalTime::new(0.0, default_fps));
    let duration = v
        .get("duration")
        .map(|d| parse_rational_time(d, default_fps))
        .unwrap_or_else(|| RationalTime::new(0.0, default_fps));
    TimeRange {
        start_time,
        duration,
    }
}
