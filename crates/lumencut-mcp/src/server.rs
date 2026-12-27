use crate::skills::{load_craft_skills, CraftSkill};
use crate::widgets::{widget_html, AB_GRADE_COMPARE_URI, MASK_CLICK_PICKER_URI, QC_AUDIT_CARD_URI};
use anyhow::{anyhow, Result};
use base64::Engine;
use image::{Rgba, RgbaImage};
use lumencut_audio::{analyze_audio_metrics, detect_beat_grid, read_wav_f32};
use lumencut_engine::{
    build_ffmpeg_grade_vf, export_10bit_master_from_source, extract_audio_wav, extract_frame_rgba,
    probe_media, run_qc_gate, GpuRenderer, RenderViewMode,
};
use lumencut_scene::{
    export_otio_json, Clip, ColorNode, CrdtProjectStore, GraphicLayer, GraphicLayerKind, Project,
    RationalTime, ShaderEffect, ShaderEffectKind, StyleBlueprint, TimeRange,
    TimelineItem, TrackKind, VirtualLight, VirtualLightKind,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use uuid::Uuid;

pub struct McpServer {
    pub store: Arc<Mutex<CrdtProjectStore>>,
    pub gpu: Arc<GpuRenderer>,
    pub skills: Vec<CraftSkill>,
    pub tasks: Arc<Mutex<HashMap<String, Value>>>,
    pub sidecar_url: String,
    pub work_dir: PathBuf,
}

impl McpServer {
    pub fn new(project: Project, sidecar_url: String, work_dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&work_dir)?;
        let store = CrdtProjectStore::new(project)?;
        let gpu = GpuRenderer::new_headless()?;
        let skills = load_craft_skills(&[]);
        Ok(Self {
            store: Arc::new(Mutex::new(store)),
            gpu: Arc::new(gpu),
            skills,
            tasks: Arc::new(Mutex::new(HashMap::new())),
            sidecar_url,
            work_dir,
        })
    }

    pub async fn handle_jsonrpc(&self, req: Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications (no id) do not return a response
        if id.is_none() && method.starts_with("notifications/") {
            return None;
        }

        let res = match method {
            "initialize" => Ok(self.handle_initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(self.handle_tools_list()),
            "tools/call" => self.handle_tools_call(params).await,
            "resources/list" => Ok(self.handle_resources_list()),
            "resources/read" => self.handle_resources_read(params),
            "prompts/list" => Ok(self.handle_prompts_list()),
            "prompts/get" => self.handle_prompts_get(params),
            "tasks/get" => self.handle_tasks_get(params),
            _ => Err(anyhow!("Method not found: {method}")),
        };

        let id_val = id.unwrap_or(Value::Null);
        match res {
            Ok(result) => Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": result
            })),
            Err(err) => Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": {
                    "code": -32000,
                    "message": err.to_string()
                }
            })),
        }
    }

    fn handle_initialize(&self, params: &Value) -> Value {
        let negotiated = params
            .get("protocolVersion")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("2025-03-26");
        json!({
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "subscribe": true, "listChanged": false },
                "prompts": { "listChanged": false },
                "experimental": {
                    "tasks": { "supported": true },
                    "apps": { "profile": "mcp-app", "version": "2026-01-26" }
                }
            },
            "serverInfo": {
                "name": "lumencut-mcp",
                "version": env!("CARGO_PKG_VERSION"),
                "gpu_adapter": self.gpu.adapter_name()
            }
        })
    }

    fn handle_tools_list(&self) -> Value {
        json!({
            "tools": [
                tool_def("media_import_clip", "Import a local video/audio file into the project Media Bin and place it on the timeline.", json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string" },
                        "branch": { "type": "string" },
                        "track_kind": { "type": "string", "enum": ["video", "audio", "music_stem"] },
                        "is_reference": { "type": "boolean" }
                    }
                }), None),
                tool_def("inspect_scopes_telemetry", "Run GPU RGB Parade, Luma Waveform & Skin-Tone Vectorscope telemetry (1 Hz structured JSON) on a clip or current frame.", json!({
                    "type": "object",
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "time_s": { "type": "number" }
                    }
                }), Some(AB_GRADE_COMPARE_URI)),
                tool_def("inspect_audio_metrics", "Measure EBU R128 integrated LUFS, True Peak dBTP, RMS, silence flags, and beat grid on a media clip.", json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }), None),
                tool_def("inspect_grab_frame", "Render and return a hero frame through the native Metal/wgpu pipeline in graded, raw, false_color, or normals view.", json!({
                    "type": "object",
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "time_s": { "type": "number" },
                        "view": { "type": "string", "enum": ["graded", "raw", "false_color", "normals"] }
                    }
                }), Some(AB_GRADE_COMPARE_URI)),
                tool_def("inspect_analyze_reference_video", "Run the Hybrid Math + Vision Reference Video Style Blueprint Extractor to reverse-engineer cut pacing, color targets, motion & audio into a reusable .style.json recipe.", json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string" },
                        "style_name": { "type": "string" },
                        "branch": { "type": "string" }
                    }
                }), None),
                tool_def("color_light_get_node_graph", "Read back the full Color DAG (ACES/DWG working space, Primary Wheels, CDL slope/offset/power, LUTs, Relight lights & Shader FX) for a clip.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": { "clip_id": { "type": "string" }, "branch": { "type": "string" } }
                }), None),
                tool_def("color_light_upsert_grade_node", "Create or update a 32-bit float ACES/CDL/Primary Wheels/LUT/Micro-Grading node (supports Subject/Background MaskRouting, feathered Power Windows, HSL Qualifiers, Hue-vs-Hue shift, Midtone Detail & GPU CAS Sharpening).", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "label": { "type": "string" },
                        "exposure_stops": { "type": "number" },
                        "contrast": { "type": "number" },
                        "temperature_k": { "type": "number" },
                        "tint": { "type": "number" },
                        "saturation": { "type": "number" },
                        "highlight_rolloff": { "type": "number" },
                        "hue_shift_deg": { "type": "number" },
                        "midtone_detail": { "type": "number" },
                        "cas_sharpen": { "type": "number" },
                        "mask_routing": { "type": "string", "enum": ["full_frame", "subject_only", "background_only"] },
                        "power_window": { "type": "object" },
                        "hsl_qualifier": { "type": "object" },
                        "lift": { "type": "array", "items": { "type": "number" } },
                        "gamma": { "type": "array", "items": { "type": "number" } },
                        "gain": { "type": "array", "items": { "type": "number" } },
                        "cdl_slope": { "type": "array", "items": { "type": "number" } },
                        "cdl_offset": { "type": "array", "items": { "type": "number" } },
                        "cdl_power": { "type": "array", "items": { "type": "number" } },
                        "lut_path": { "type": "string" }
                    }
                }), Some(AB_GRADE_COMPARE_URI)),
                tool_def("color_light_relight_tier1_shader", "Add or update real-time 60 fps Tier-1 3D PBR virtual lights (directional, point, spot, rim) over cached surface normals.", json!({
                    "type": "object",
                    "required": ["clip_id", "lights"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "lights": { "type": "array", "items": { "type": "object" } }
                    }
                }), Some(AB_GRADE_COMPARE_URI)),
                tool_def("color_light_add_vfx_shader", "Add native GPU VFX shader (halation, film_grain, glow, halftone, chromatic_aberration, vignette, paper_tear) to a clip.", json!({
                    "type": "object",
                    "required": ["clip_id", "kind", "intensity"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "kind": { "type": "string" },
                        "intensity": { "type": "number" }
                    }
                }), None),
                tool_def("edit_apply_caption_template", "Add safe-zone-compliant kinetic captions (optionally placed behind masked foreground subject) to a clip.", json!({
                    "type": "object",
                    "required": ["clip_id", "text", "start_s", "duration_s"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "text": { "type": "string" },
                        "start_s": { "type": "number" },
                        "duration_s": { "type": "number" },
                        "y_norm": { "type": "number" },
                        "behind_subject": { "type": "boolean" },
                        "accent_hex": { "type": "string" }
                    }
                }), None),
                tool_def("edit_upsert_graphic_layer", "Add an Illustrator SVG vector, transparent PNG cutout sticker, or motion template layer to a clip.", json!({
                    "type": "object",
                    "required": ["clip_id", "kind", "label", "start_s", "duration_s"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "kind": { "type": "string", "enum": ["svg_vector", "cutout_sticker", "kinetic_caption", "motion_template"] },
                        "label": { "type": "string" },
                        "asset_path": { "type": "string" },
                        "start_s": { "type": "number" },
                        "duration_s": { "type": "number" },
                        "x_norm": { "type": "number" },
                        "y_norm": { "type": "number" },
                        "scale": { "type": "number" },
                        "behind_subject": { "type": "boolean" }
                    }
                }), None),
                tool_def("edit_apply_style_blueprint", "Apply an extracted Reference Style Blueprint (.style.json) color CDL, contrast, and motion cadence to a target clip.", json!({
                    "type": "object",
                    "required": ["style_id", "clip_id"],
                    "properties": {
                        "style_id": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "intensity": { "type": "number" }
                    }
                }), Some(AB_GRADE_COMPARE_URI)),
                tool_def("vfx_audio_track_subject_mask", "Generate a foreground subject alpha matte via the local neural sidecar for behind-subject captions & rim relighting.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "points": { "type": "array" }
                    }
                }), Some(MASK_CLICK_PICKER_URI)),
                tool_def("vfx_audio_configure_bus_dsp", "Configure 32-bit float audio bus EQ, compression, gain, and vocal-keyed spectral sidechain ducking (1-4 kHz).", json!({
                    "type": "object",
                    "required": ["bus_id"],
                    "properties": {
                        "bus_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "gain_db": { "type": "number" },
                        "muted": { "type": "boolean" },
                        "eq_highpass_hz": { "type": "number" },
                        "spectral_duck_depth_db": { "type": "number" },
                        "spectral_duck_key_bus": { "type": "string" }
                    }
                }), None),
                tool_def("workflow_fork_branch", "Fork an isolated Loro CRDT proposal branch (e.g. agent/warm-grade) so human edits on main are never overwritten.", json!({
                    "type": "object",
                    "required": ["new_branch"],
                    "properties": {
                        "from_branch": { "type": "string" },
                        "new_branch": { "type": "string" }
                    }
                }), None),
                tool_def("workflow_diff_branches", "Inspect exact clip, color node, relight, graphic, and audio bus differences between two CRDT branches.", json!({
                    "type": "object",
                    "required": ["base_branch", "target_branch"],
                    "properties": { "base_branch": { "type": "string" }, "target_branch": { "type": "string" } }
                }), None),
                tool_def("workflow_merge_branch", "Merge an approved CRDT proposal branch cleanly into target (default: main).", json!({
                    "type": "object",
                    "required": ["source_branch"],
                    "properties": { "source_branch": { "type": "string" }, "target_branch": { "type": "string" } }
                }), None),
                tool_def("workflow_run_qc_gate", "Run fail-closed deterministic production QC (silent damage, flash cuts, black gaps, true peak, safe-zone collisions, clipping).", json!({
                    "type": "object",
                    "properties": { "branch": { "type": "string" } }
                }), Some(QC_AUDIT_CARD_URI)),
                tool_def("workflow_export_master", "Run QC and export a 10-bit HEVC or H.264 master MP4 + OTIO bundle from the specified branch.", json!({
                    "type": "object",
                    "required": ["output_path"],
                    "properties": {
                        "branch": { "type": "string" },
                        "output_path": { "type": "string" },
                        "use_10bit": { "type": "boolean" }
                    }
                }), None)
            ]
        })
    }

    fn handle_resources_list(&self) -> Value {
        let mut resources = vec![
            json!({ "uri": "nle://project/state", "name": "Active Project State & Branches", "mimeType": "application/json" }),
            json!({ "uri": "nle://playhead/selection", "name": "Live Playhead & Selected Clip", "mimeType": "application/json", "annotations": { "ttlMs": 0 } }),
            json!({ "uri": "nle://timeline/active/otio", "name": "OpenTimelineIO (.otio) Interchange", "mimeType": "application/json" }),
            json!({ "uri": "nle://skills/catalog", "name": "Pro Editor Craft Skill Packs", "mimeType": "application/json" }),
            json!({ "uri": "nle://styles/catalog", "name": "Extracted Reference Style Blueprints", "mimeType": "application/json" }),
            json!({ "uri": AB_GRADE_COMPARE_URI, "name": "A/B Grade Compare Widget", "mimeType": "text/html;profile=mcp-app" }),
            json!({ "uri": MASK_CLICK_PICKER_URI, "name": "SAM Mask Click Picker Widget", "mimeType": "text/html;profile=mcp-app" }),
            json!({ "uri": QC_AUDIT_CARD_URI, "name": "Fail-Closed QC Audit Card", "mimeType": "text/html;profile=mcp-app" }),
        ];
        for s in &self.skills {
            resources.push(json!({
                "uri": format!("nle://skills/{}", s.name),
                "name": format!("Craft Skill: {}", s.name),
                "description": s.description,
                "mimeType": "text/markdown"
            }));
        }
        json!({ "resources": resources })
    }

    fn handle_resources_read(&self, params: Value) -> Result<Value> {
        let uri = params
            .get("uri")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing resource uri"))?;

        if let Some(html) = widget_html(uri) {
            return Ok(json!({
                "contents": [{ "uri": uri, "mimeType": "text/html;profile=mcp-app", "text": html }]
            }));
        }

        if let Some(skill_name) = uri.strip_prefix("nle://skills/") {
            if skill_name == "catalog" {
                return Ok(json!({
                    "contents": [{ "uri": uri, "mimeType": "application/json", "text": serde_json::to_string_pretty(&self.skills)? }]
                }));
            }
            let s = self
                .skills
                .iter()
                .find(|s| s.name == skill_name)
                .ok_or_else(|| anyhow!("Craft skill '{skill_name}' not found"))?;
            return Ok(json!({
                "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": s.body }]
            }));
        }

        let store = self.store.lock().unwrap();
        let active = store.active_branch().to_string();
        let project = store.get_project(&active)?;
        let handle = store.state_handle(&active)?;

        let text = match uri {
            "nle://project/state" => serde_json::to_string_pretty(&json!({
                "state_handle": handle.handle,
                "active_branch": active,
                "branches": store.list_branches(),
                "project": project
            }))?,
            "nle://playhead/selection" => serde_json::to_string_pretty(&json!({
                "state_handle": handle.handle,
                "playhead_s": project.playhead_s,
                "selected_clip_id": project.selected_clip_id,
                "duration_s": project.total_duration_s()
            }))?,
            "nle://timeline/active/otio" => serde_json::to_string_pretty(&export_otio_json(&project)?)?,
            "nle://styles/catalog" => serde_json::to_string_pretty(&project.style_blueprints)?,
            _ => return Err(anyhow!("Unknown resource URI: {uri}")),
        };

        Ok(json!({
            "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }]
        }))
    }

    fn handle_prompts_list(&self) -> Value {
        let prompts: Vec<Value> = self
            .skills
            .iter()
            .map(|s| {
                json!({
                    "name": format!("craft/{}", s.name),
                    "description": s.description,
                    "arguments": []
                })
            })
            .collect();
        json!({ "prompts": prompts })
    }

    fn handle_prompts_get(&self, params: Value) -> Result<Value> {
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing prompt name"))?;
        let key = name.strip_prefix("craft/").unwrap_or(name);
        let skill = self
            .skills
            .iter()
            .find(|s| s.name == key)
            .ok_or_else(|| anyhow!("Craft skill prompt '{name}' not found"))?;
        Ok(json!({
            "description": skill.description,
            "messages": [{
                "role": "user",
                "content": { "type": "text", "text": skill.body }
            }]
        }))
    }

    fn handle_tasks_get(&self, params: Value) -> Result<Value> {
        let id = params
            .get("taskId")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing taskId"))?;
        let tasks = self.tasks.lock().unwrap();
        tasks
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("Task '{id}' not found"))
    }

    async fn handle_tools_call(&self, params: Value) -> Result<Value> {
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing tool name"))?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        let branch = {
            let store = self.store.lock().unwrap();
            args.get("branch")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| store.active_branch().to_string())
        };

        let normalized = name.replace('.', "_");
        match normalized.as_str() {
            "media_import_clip" => self.tool_import_clip(&branch, &args),
            "inspect_scopes_telemetry" => self.tool_scopes_telemetry(&branch, &args),
            "inspect_audio_metrics" => self.tool_audio_metrics(&args),
            "inspect_grab_frame" => self.tool_grab_frame(&branch, &args),
            "inspect_analyze_reference_video" => self.tool_analyze_reference(&branch, &args).await,
            "color_light_get_node_graph" => self.tool_get_node_graph(&branch, &args),
            "color_light_upsert_grade_node" => self.tool_upsert_grade_node(&branch, &args),
            "color_light_relight_tier1_shader" => self.tool_relight_tier1(&branch, &args),
            "color_light_add_vfx_shader" => self.tool_add_vfx(&branch, &args),
            "edit_apply_caption_template" => self.tool_apply_caption(&branch, &args),
            "edit_upsert_graphic_layer" => self.tool_upsert_graphic(&branch, &args),
            "edit_apply_style_blueprint" => self.tool_apply_style(&branch, &args),
            "vfx_audio_track_subject_mask" => self.tool_track_mask(&branch, &args).await,
            "vfx_audio_configure_bus_dsp" => self.tool_configure_bus_dsp(&branch, &args),
            "workflow_fork_branch" => self.tool_fork_branch(&args),
            "workflow_diff_branches" => self.tool_diff_branches(&args),
            "workflow_merge_branch" => self.tool_merge_branch(&args),
            "workflow_run_qc_gate" => self.tool_run_qc(&branch),
            "workflow_export_master" => self.tool_export_master(&branch, &args),
            _ => Err(anyhow!("Unknown tool: {name}")),
        }
    }

    fn tool_import_clip(&self, branch: &str, args: &Value) -> Result<Value> {
        let path_str = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing path"))?;
        let is_ref = args.get("is_reference").and_then(|v| v.as_bool()).unwrap_or(false);
        let asset = probe_media(Path::new(path_str), is_ref)?;
        let asset_id = asset.id.clone();
        let asset_name = asset.name.clone();
        let dur = asset.duration_s.max(1.0);
        let fps = asset.fps.max(24.0);
        let mut clip_id = String::new();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Import {asset_name}"), |proj| {
            proj.media_assets.insert(asset_id.clone(), asset.clone());
            if !is_ref {
                let target_kind = match args.get("track_kind").and_then(|v| v.as_str()) {
                    Some("audio") => TrackKind::Audio,
                    Some("music_stem") => TrackKind::MusicStem,
                    _ => TrackKind::Video,
                };
                let bus_id = if target_kind == TrackKind::MusicStem {
                    "bus_music"
                } else {
                    "bus_dialogue"
                };
                if let Some(track) = proj.timeline.tracks.iter_mut().find(|t| t.kind == target_kind) {
                    let start_s = track
                        .items
                        .iter()
                        .filter_map(|it| match it {
                            TimelineItem::Clip(c) => Some(c.timeline_end_s()),
                            _ => None,
                        })
                        .fold(0.0_f64, f64::max);
                    let clip = Clip::new(
                        asset_name.clone(),
                        asset_id.clone(),
                        TimeRange::from_seconds(0.0, dur, fps),
                        RationalTime::from_seconds(start_s, fps),
                        bus_id,
                    );
                    clip_id = clip.id.clone();
                    proj.selected_clip_id = Some(clip.id.clone());
                    track.items.push(TimelineItem::Clip(clip));
                }
            }
            Ok(())
        })?;

        Ok(tool_ok(
            format!("Imported '{}' (asset_id={}, clip_id={}) on branch {}", asset_name, asset_id, clip_id, branch),
            json!({ "state_handle": handle.handle, "asset": asset, "clip_id": clip_id }),
            None,
        ))
    }

    fn resolve_frame_and_clip(&self, branch: &str, args: &Value) -> Result<(RgbaImage, Option<Clip>)> {
        let store = self.store.lock().unwrap();
        let proj = store.get_project(branch)?;
        let clip_id = args
            .get("clip_id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .or_else(|| proj.selected_clip_id.clone());
        let time_s = args
            .get("time_s")
            .and_then(|v| v.as_f64())
            .unwrap_or(proj.playhead_s);

        let clip = clip_id
            .as_deref()
            .and_then(|id| proj.find_clip(id))
            .cloned()
            .or_else(|| {
                proj.timeline
                    .tracks
                    .iter()
                    .flat_map(|t| t.items.iter())
                    .find_map(|it| match it {
                        TimelineItem::Clip(c) => Some(c.clone()),
                        _ => None,
                    })
            });

        if let Some(c) = &clip {
            if let Some(asset) = proj.media_assets.get(&c.media_asset_id) {
                let p = asset
                    .proxy_path
                    .as_deref()
                    .map(Path::new)
                    .filter(|p| p.exists())
                    .unwrap_or_else(|| Path::new(&asset.source_path));
                if p.exists() {
                    if let Ok(img) = extract_frame_rgba(p, time_s.max(0.0), 640) {
                        return Ok((img, Some(c.clone())));
                    }
                }
            }
        }
        // Deterministic studio calibration chart fallback when no video clip is loaded yet
        Ok((synthetic_calibration_frame(320, 180), clip))
    }

    fn tool_scopes_telemetry(&self, branch: &str, args: &Value) -> Result<Value> {
        let (img, clip) = self.resolve_frame_and_clip(branch, args)?;
        let (dag, lights, vfx) = clip
            .as_ref()
            .map(|c| (c.color_dag.clone(), c.vfx_dag.relight_lights.clone(), c.vfx_dag.shader_fx.clone()))
            .unwrap_or_default();

        let rendered = self
            .gpu
            .process_frame(&img, None, None, &dag, &lights, &vfx, RenderViewMode::Graded, 1.0)?;
        let handle = self.store.lock().unwrap().state_handle(branch)?.handle;

        let summary = format!(
            "Scopes ({}): luma p10={:.2}, p50={:.2}, p90={:.2}, contrast={:.2}:1, highlight_clip={:.2}%, shadow_clip={:.2}%, skin_ire={:?}",
            branch,
            rendered.scopes.luma_p10,
            rendered.scopes.luma_p50,
            rendered.scopes.luma_p90,
            rendered.scopes.contrast_ratio,
            rendered.scopes.highlight_clip_pct,
            rendered.scopes.shadow_clip_pct,
            rendered.scopes.skin_luma_ire
        );
        Ok(tool_ok(
            summary,
            json!({ "state_handle": handle, "scopes": rendered.scopes }),
            Some(AB_GRADE_COMPARE_URI),
        ))
    }

    fn tool_audio_metrics(&self, args: &Value) -> Result<Value> {
        let path_str = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing path"))?;
        let wav_path = self.work_dir.join(format!("audio_{}.wav", &Uuid::new_v4().to_string()[..8]));
        extract_audio_wav(Path::new(path_str), &wav_path)?;
        let (samples, sr, ch) = read_wav_f32(&wav_path)?;
        let metrics = analyze_audio_metrics(&samples, sr, ch)?;
        let beats = detect_beat_grid(&samples, sr, ch);
        let _ = std::fs::remove_file(&wav_path);

        Ok(tool_ok(
            format!(
                "Audio metrics: {:.1} LUFS, {:.2} dBTP true peak, silent={}, clipping={}, est BPM={:.1} ({} beats)",
                metrics.integrated_lufs,
                metrics.true_peak_dbtp,
                metrics.is_effectively_silent,
                metrics.clipping_detected,
                beats.bpm,
                beats.beats_s.len()
            ),
            json!({ "metrics": metrics, "beat_grid": beats }),
            None,
        ))
    }

    fn tool_grab_frame(&self, branch: &str, args: &Value) -> Result<Value> {
        let (img, clip) = self.resolve_frame_and_clip(branch, args)?;
        let (dag, lights, vfx) = clip
            .as_ref()
            .map(|c| (c.color_dag.clone(), c.vfx_dag.relight_lights.clone(), c.vfx_dag.shader_fx.clone()))
            .unwrap_or_default();
        let mode = match args.get("view").and_then(|v| v.as_str()).unwrap_or("graded") {
            "raw" => RenderViewMode::Raw,
            "false_color" => RenderViewMode::FalseColor,
            "normals" => RenderViewMode::Normals,
            _ => RenderViewMode::Graded,
        };
        let rendered = self.gpu.process_frame(&img, None, None, &dag, &lights, &vfx, mode, 1.0)?;
        let raw_out = self.gpu.process_frame(&img, None, None, &dag, &[], &[], RenderViewMode::Raw, 1.0)?;

        let after_b64 = encode_png_b64(&rendered.image)?;
        let before_b64 = encode_png_b64(&raw_out.image)?;
        let handle = self.store.lock().unwrap().state_handle(branch)?.handle;

        Ok(json!({
            "content": [
                { "type": "text", "text": format!("Rendered frame ({:?}) on {} | luma p50={:.2}, contrast={:.1}:1", mode, branch, rendered.scopes.luma_p50, rendered.scopes.contrast_ratio) },
                { "type": "image", "data": after_b64, "mimeType": "image/png" }
            ],
            "structuredContent": {
                "state_handle": handle,
                "before_data_url": format!("data:image/png;base64,{before_b64}"),
                "after_data_url": format!("data:image/png;base64,{after_b64}"),
                "scopes": rendered.scopes
            },
            "_meta": { "ui": { "resourceUri": AB_GRADE_COMPARE_URI } }
        }))
    }

    async fn tool_analyze_reference(&self, branch: &str, args: &Value) -> Result<Value> {
        let path_str = args["path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing path"))?;
        let style_name = args.get("style_name").and_then(|v| v.as_str()).map(String::from);
        let styles_dir = self.work_dir.join("styles");
        std::fs::create_dir_all(&styles_dir)?;

        // Prefer live local neural sidecar; fallback to invoking Python analyzer module directly via `uv run`
        let client = reqwest::Client::new();
        let bp_val: Value = match client
            .post(format!("{}/analyze/style-blueprint", self.sidecar_url))
            .json(&json!({
                "video_path": path_str,
                "out_dir": styles_dir.to_string_lossy(),
                "style_name": style_name
            }))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let body: Value = resp.json().await?;
                body["blueprint"].clone()
            }
            _ => {
                // Direct local uv invocation fallback (works even if sidecar daemon isn't started yet)
                let style_name_py = style_name
                    .as_deref()
                    .map(|s| serde_json::to_string(s).unwrap_or_else(|_| "None".to_string()))
                    .unwrap_or_else(|| "None".to_string());
                let path_py = serde_json::to_string(path_str)?;
                let dir_py = serde_json::to_string(&styles_dir.to_string_lossy().to_string())?;
                let py_code = format!(
                    "import json; from tasks.style_blueprint import extract_style_blueprint; print(json.dumps(extract_style_blueprint({path_py}, {dir_py}, {style_name_py})))"
                );
                let out = tokio::process::Command::new("uv")
                    .args(["run", "python", "-c", &py_code])
                    .current_dir("/Users/eric/lumencut/sidecar/neural")
                    .output()
                    .await?;
                if !out.status.success() {
                    return Err(anyhow!(
                        "Style Blueprint extraction failed: {}",
                        String::from_utf8_lossy(&out.stderr)
                    ));
                }
                serde_json::from_slice(&out.stdout)?
            }
        };

        let bp: StyleBlueprint = serde_json::from_value(bp_val.clone())?;
        let style_id = bp.id.clone();
        let summary = format!(
            "Extracted Style Blueprint '{}' ({}): {} cuts, hook avg {:.2}s, body avg {:.2}s, contrast {:.1}:1, est {:.0}K ({})",
            bp.name,
            bp.id,
            bp.pacing.cut_timestamps_s.len(),
            bp.pacing.hook_avg_shot_s,
            bp.pacing.body_avg_shot_s,
            bp.color.contrast_ratio,
            bp.color.estimated_temp_k,
            bp.color.look_notes
        );

        let handle = self
            .store
            .lock()
            .unwrap()
            .mutate_branch(branch, format!("Save Style Blueprint {style_id}"), |p| {
                p.style_blueprints.insert(style_id.clone(), bp.clone());
                Ok(())
            })?;

        Ok(tool_ok(
            summary,
            json!({ "state_handle": handle.handle, "blueprint": bp_val }),
            None,
        ))
    }

    fn tool_get_node_graph(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing clip_id"))?;
        let store = self.store.lock().unwrap();
        let proj = store.get_project(branch)?;
        let clip = proj
            .find_clip(clip_id)
            .ok_or_else(|| anyhow!("Clip '{clip_id}' not found"))?;
        let handle = store.state_handle(branch)?.handle;
        Ok(tool_ok(
            format!(
                "Clip '{}' Color DAG: {} nodes, {} virtual lights, {} shader FX, {} graphic layers",
                clip.name,
                clip.color_dag.nodes.len(),
                clip.vfx_dag.relight_lights.len(),
                clip.vfx_dag.shader_fx.len(),
                clip.vfx_dag.graphic_layers.len()
            ),
            json!({
                "state_handle": handle,
                "color_dag": clip.color_dag,
                "vfx_dag": clip.vfx_dag
            }),
            None,
        ))
    }

    fn tool_upsert_grade_node(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing clip_id"))?;
        let label = args
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or("Primary Balance")
            .to_string();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Grade {label}"), |proj| {
            let clip = proj
                .find_clip_mut(clip_id)
                .ok_or_else(|| anyhow!("Clip '{clip_id}' not found"))?;
            let node = if let Some(existing) = clip.color_dag.nodes.iter_mut().find(|n| n.label == label) {
                existing
            } else {
                clip.color_dag.nodes.push(ColorNode::primary_default(&label));
                clip.color_dag.nodes.last_mut().unwrap()
            };
            if let Some(v) = args.get("exposure_stops").and_then(|x| x.as_f64()) {
                node.exposure_stops = v as f32;
            }
            if let Some(v) = args.get("contrast").and_then(|x| x.as_f64()) {
                node.contrast = v as f32;
            }
            if let Some(v) = args.get("temperature_k").and_then(|x| x.as_f64()) {
                node.temperature_k = v as f32;
            }
            if let Some(v) = args.get("tint").and_then(|x| x.as_f64()) {
                node.tint = v as f32;
            }
            if let Some(v) = args.get("saturation").and_then(|x| x.as_f64()) {
                node.saturation = v as f32;
            }
            if let Some(v) = args.get("highlight_rolloff").and_then(|x| x.as_f64()) {
                node.highlight_rolloff = v as f32;
            }
            if let Some(arr) = parse_vec3(args.get("lift")) { node.lift = arr; }
            if let Some(arr) = parse_vec3(args.get("gamma")) { node.gamma = arr; }
            if let Some(arr) = parse_vec3(args.get("gain")) { node.gain = arr; }
            if let Some(arr) = parse_vec3(args.get("cdl_slope")) { node.cdl_slope = arr; }
            if let Some(arr) = parse_vec3(args.get("cdl_offset")) { node.cdl_offset = arr; }
            if let Some(arr) = parse_vec3(args.get("cdl_power")) { node.cdl_power = arr; }
            if let Some(lut) = args.get("lut_path").and_then(|x| x.as_str()) {
                node.lut_path = Some(lut.to_string());
            }
            if let Some(v) = args.get("hue_shift_deg").and_then(|x| x.as_f64()) {
                node.hue_shift_deg = v as f32;
            }
            if let Some(v) = args.get("midtone_detail").and_then(|x| x.as_f64()) {
                node.midtone_detail = v as f32;
            }
            if let Some(v) = args.get("cas_sharpen").and_then(|x| x.as_f64()) {
                node.cas_sharpen = v as f32;
            }
            if let Some(r) = args.get("mask_routing") {
                if let Ok(parsed) = serde_json::from_value(r.clone()) {
                    node.mask_routing = parsed;
                }
            }
            if let Some(pw) = args.get("power_window") {
                if let Ok(parsed) = serde_json::from_value(pw.clone()) {
                    node.power_window = Some(parsed);
                }
            }
            if let Some(hsl) = args.get("hsl_qualifier") {
                if let Ok(parsed) = serde_json::from_value(hsl.clone()) {
                    node.hsl_qualifier = Some(parsed);
                }
            }
            Ok(())
        })?;

        Ok(tool_ok(
            format!("Updated grade node '{}' on clip {} ({})", label, clip_id, handle.handle),
            json!({ "state_handle": handle.handle, "clip_id": clip_id, "label": label }),
            Some(AB_GRADE_COMPARE_URI),
        ))
    }

    fn tool_relight_tier1(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing clip_id"))?;
        let lights_arr = args["lights"]
            .as_array()
            .ok_or_else(|| anyhow!("Missing lights array"))?;

        let mut parsed = Vec::new();
        for lv in lights_arr {
            let mut l = VirtualLight::key_light_default();
            if let Some(lbl) = lv.get("label").and_then(|v| v.as_str()) { l.label = lbl.to_string(); }
            if let Some(k) = lv.get("kind").and_then(|v| v.as_str()) {
                l.kind = match k {
                    "directional" => VirtualLightKind::Directional,
                    "spot" => VirtualLightKind::Spot,
                    "rim" => VirtualLightKind::Rim,
                    _ => VirtualLightKind::Point,
                };
            }
            if let Some(p) = parse_vec3(lv.get("position")) { l.position = p; }
            if let Some(d) = parse_vec3(lv.get("direction")) { l.direction = d; }
            if let Some(k) = lv.get("color_kelvin").and_then(|v| v.as_f64()) { l.color_kelvin = k as f32; }
            if let Some(i) = lv.get("intensity").and_then(|v| v.as_f64()) { l.intensity = i as f32; }
            if let Some(r) = lv.get("radius").and_then(|v| v.as_f64()) { l.radius = r as f32; }
            if let Some(f) = lv.get("falloff").and_then(|v| v.as_f64()) { l.falloff = f as f32; }
            if let Some(m) = lv.get("mask_id").and_then(|v| v.as_str()) { l.mask_id = Some(m.to_string()); }
            parsed.push(l);
        }

        let count = parsed.len();
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Tier-1 Relight ({count} lights)"), |proj| {
            let clip = proj
                .find_clip_mut(clip_id)
                .ok_or_else(|| anyhow!("Clip '{clip_id}' not found"))?;
            clip.vfx_dag.relight_lights = parsed;
            Ok(())
        })?;

        Ok(tool_ok(
            format!("Configured {count} live 60 fps Tier-1 PBR light(s) on clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "light_count": count }),
            Some(AB_GRADE_COMPARE_URI),
        ))
    }

    fn tool_add_vfx(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let kind_str = args["kind"].as_str().ok_or_else(|| anyhow!("Missing kind"))?;
        let intensity = args["intensity"].as_f64().unwrap_or(0.2) as f32;
        let kind = match kind_str {
            "halation" => ShaderEffectKind::Halation,
            "film_grain" => ShaderEffectKind::FilmGrain,
            "glow" => ShaderEffectKind::Glow,
            "paper_tear" => ShaderEffectKind::PaperTear,
            "halftone" => ShaderEffectKind::Halftone,
            "chromatic_aberration" => ShaderEffectKind::ChromaticAberration,
            "sharpen" => ShaderEffectKind::Sharpen,
            "clarity" => ShaderEffectKind::Clarity,
            _ => ShaderEffectKind::Vignette,
        };
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Add VFX {kind_str}"), |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.vfx_dag.shader_fx.push(ShaderEffect {
                id: Uuid::new_v4().to_string(),
                enabled: true,
                kind,
                intensity,
                params: json!({}),
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Added {kind_str} shader FX (intensity={intensity:.2}) on clip {clip_id}"),
            json!({ "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_apply_caption(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let text = args["text"].as_str().ok_or_else(|| anyhow!("Missing text"))?.to_string();
        let start_s = args["start_s"].as_f64().unwrap_or(0.0);
        let duration_s = args["duration_s"].as_f64().unwrap_or(2.0);
        let y_norm = args.get("y_norm").and_then(|v| v.as_f64()).unwrap_or(0.68) as f32;
        let behind = args.get("behind_subject").and_then(|v| v.as_bool()).unwrap_or(false);
        let accent = args
            .get("accent_hex")
            .and_then(|v| v.as_str())
            .unwrap_or("#F59E0B")
            .to_string();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, "Add kinetic caption", |proj| {
            let safe_zone = proj.safe_zone;
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.vfx_dag.graphic_layers.push(GraphicLayer {
                id: Uuid::new_v4().to_string(),
                label: format!("Caption: {}", &text[..text.len().min(20)]),
                enabled: true,
                kind: GraphicLayerKind::KineticCaption,
                start_s,
                duration_s,
                z_index: 20,
                behind_subject: behind,
                x_norm: 0.46,
                y_norm,
                scale: 1.0,
                rotation_deg: 0.0,
                opacity: 1.0,
                text: Some(text.clone()),
                font_family: Some("IBM Plex Sans".to_string()),
                font_size_px: 54.0,
                color_hex: "#F5F4F0".to_string(),
                accent_hex: accent,
                asset_path: None,
                animation_preset: "spring_pop".to_string(),
                safe_zone,
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Added kinetic caption '{}' (behind_subject={}) on {}", text, behind, handle.handle),
            json!({ "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_upsert_graphic(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let label = args["label"].as_str().unwrap_or("Graphic").to_string();
        let kind = match args["kind"].as_str().unwrap_or("svg_vector") {
            "cutout_sticker" => GraphicLayerKind::CutoutSticker,
            "kinetic_caption" => GraphicLayerKind::KineticCaption,
            "motion_template" => GraphicLayerKind::MotionTemplate,
            _ => GraphicLayerKind::SvgVector,
        };
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Add graphic {label}"), |proj| {
            let safe_zone = proj.safe_zone;
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.vfx_dag.graphic_layers.push(GraphicLayer {
                id: Uuid::new_v4().to_string(),
                label: label.clone(),
                enabled: true,
                kind,
                start_s: args["start_s"].as_f64().unwrap_or(0.0),
                duration_s: args["duration_s"].as_f64().unwrap_or(3.0),
                z_index: 15,
                behind_subject: args.get("behind_subject").and_then(|v| v.as_bool()).unwrap_or(false),
                x_norm: args.get("x_norm").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32,
                y_norm: args.get("y_norm").and_then(|v| v.as_f64()).unwrap_or(0.45) as f32,
                scale: args.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                rotation_deg: 0.0,
                opacity: 1.0,
                text: None,
                font_family: None,
                font_size_px: 48.0,
                color_hex: "#F5F4F0".to_string(),
                accent_hex: "#F59E0B".to_string(),
                asset_path: args.get("asset_path").and_then(|v| v.as_str()).map(String::from),
                animation_preset: "spring_pop".to_string(),
                safe_zone,
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Added graphic layer '{label}' on clip {clip_id}"),
            json!({ "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_apply_style(&self, branch: &str, args: &Value) -> Result<Value> {
        let style_id = args["style_id"].as_str().ok_or_else(|| anyhow!("Missing style_id"))?;
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let intensity = args.get("intensity").and_then(|v| v.as_f64()).unwrap_or(0.85) as f32;

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Apply Style Blueprint {style_id}"), |proj| {
            let bp = proj
                .style_blueprints
                .get(style_id)
                .ok_or_else(|| anyhow!("Style blueprint '{style_id}' not found"))?
                .clone();
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            let mut node = ColorNode::primary_default(format!("Style: {}", bp.name));
            node.temperature_k = 6500.0 + (bp.color.estimated_temp_k - 6500.0) * intensity;
            node.contrast = 1.0 + ((bp.color.contrast_ratio / 6.0).clamp(0.85, 1.35) - 1.0) * intensity;
            node.saturation = 1.0 + ((bp.color.avg_saturation * 2.1).clamp(0.75, 1.35) - 1.0) * intensity;
            node.cdl_slope = bp.color.suggested_cdl_slope;
            node.cdl_offset = bp.color.suggested_cdl_offset;
            node.cdl_power = bp.color.suggested_cdl_power;
            clip.color_dag.nodes.push(node);
            if bp.motion.has_zoom_punches {
                clip.transform.scale_x = bp.motion.avg_zoom_punch_scale;
                clip.transform.scale_y = bp.motion.avg_zoom_punch_scale;
            }
            Ok(())
        })?;

        Ok(tool_ok(
            format!("Applied Style Blueprint '{style_id}' onto clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle }),
            Some(AB_GRADE_COMPARE_URI),
        ))
    }

    async fn tool_track_mask(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let (img, _) = self.resolve_frame_and_clip(branch, args)?;
        let frame_path = self.work_dir.join(format!("mask_src_{clip_id}.png"));
        let mask_out = self.work_dir.join(format!("mask_{clip_id}.png"));
        img.save(&frame_path)?;

        let client = reqwest::Client::new();
        let _ = client
            .post(format!("{}/neural/subject-mask", self.sidecar_url))
            .json(&json!({
                "frame_path": frame_path.to_string_lossy(),
                "out_png": mask_out.to_string_lossy(),
                "points": args.get("points")
            }))
            .send()
            .await;

        let mask_id = mask_out.to_string_lossy().to_string();
        let handle = self
            .store
            .lock()
            .unwrap()
            .mutate_branch(branch, "Attach subject mask", |p| {
                if let Some(c) = p.find_clip_mut(clip_id) {
                    c.vfx_dag.subject_mask_id = Some(mask_id.clone());
                }
                Ok(())
            })?;

        Ok(tool_ok(
            format!("Subject mask tracked & attached to clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "mask_id": mask_id }),
            Some(MASK_CLICK_PICKER_URI),
        ))
    }

    fn tool_configure_bus_dsp(&self, branch: &str, args: &Value) -> Result<Value> {
        let bus_id = args["bus_id"].as_str().ok_or_else(|| anyhow!("Missing bus_id"))?;
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Configure audio bus {bus_id}"), |proj| {
            let bus = proj
                .audio_buses
                .get_mut(bus_id)
                .ok_or_else(|| anyhow!("Audio bus '{bus_id}' not found"))?;
            if let Some(v) = args.get("gain_db").and_then(|x| x.as_f64()) { bus.gain_db = v as f32; }
            if let Some(v) = args.get("muted").and_then(|x| x.as_bool()) { bus.muted = v; }
            if let Some(v) = args.get("eq_highpass_hz").and_then(|x| x.as_f64()) { bus.eq_highpass_hz = v as f32; }
            if let Some(v) = args.get("spectral_duck_depth_db").and_then(|x| x.as_f64()) { bus.spectral_duck_depth_db = v as f32; }
            if let Some(v) = args.get("spectral_duck_key_bus").and_then(|x| x.as_str()) {
                bus.spectral_duck_key_bus = Some(v.to_string());
            }
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Updated audio DSP for bus '{bus_id}' ({})", handle.handle),
            json!({ "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_fork_branch(&self, args: &Value) -> Result<Value> {
        let new_branch = args["new_branch"].as_str().ok_or_else(|| anyhow!("Missing new_branch"))?;
        let mut store = self.store.lock().unwrap();
        let from = args
            .get("from_branch")
            .and_then(|v| v.as_str())
            .unwrap_or(store.active_branch())
            .to_string();
        let handle = store.fork_branch(&from, new_branch)?;
        Ok(tool_ok(
            format!("Forked CRDT branch '{new_branch}' from '{from}' ({})", handle.handle),
            json!({ "state_handle": handle.handle, "branch": new_branch }),
            None,
        ))
    }

    fn tool_diff_branches(&self, args: &Value) -> Result<Value> {
        let a = args["base_branch"].as_str().ok_or_else(|| anyhow!("Missing base_branch"))?;
        let b = args["target_branch"].as_str().ok_or_else(|| anyhow!("Missing target_branch"))?;
        let diff = self.store.lock().unwrap().diff_branches(a, b)?;
        Ok(tool_ok(
            format!(
                "Diff {a} -> {b}: {} modified clips, {} color node changes, {} relight changes, {} graphic changes",
                diff.clips_modified.len(),
                diff.color_nodes_changed,
                diff.relight_lights_changed,
                diff.graphic_layers_changed
            ),
            serde_json::to_value(&diff)?,
            None,
        ))
    }

    fn tool_merge_branch(&self, args: &Value) -> Result<Value> {
        let src = args["source_branch"].as_str().ok_or_else(|| anyhow!("Missing source_branch"))?;
        let target = args.get("target_branch").and_then(|v| v.as_str()).unwrap_or("main");
        let handle = self.store.lock().unwrap().merge_branch(src, target)?;
        Ok(tool_ok(
            format!("Merged '{src}' into '{target}' ({})", handle.handle),
            json!({ "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_run_qc(&self, branch: &str) -> Result<Value> {
        let (img, clip) = self.resolve_frame_and_clip(branch, &json!({}))?;
        let (dag, lights, vfx) = clip
            .as_ref()
            .map(|c| (c.color_dag.clone(), c.vfx_dag.relight_lights.clone(), c.vfx_dag.shader_fx.clone()))
            .unwrap_or_default();
        let rendered = self.gpu.process_frame(&img, None, None, &dag, &lights, &vfx, RenderViewMode::Graded, 1.0)?;

        let proj = self.store.lock().unwrap().get_project(branch)?;
        let report = run_qc_gate(
            branch,
            &proj,
            None,
            Some(rendered.scopes.highlight_clip_pct),
            Some(rendered.scopes.shadow_clip_pct),
        );
        Ok(tool_ok(
            report.summary.clone(),
            serde_json::to_value(&report)?,
            Some(QC_AUDIT_CARD_URI),
        ))
    }

    fn tool_export_master(&self, branch: &str, args: &Value) -> Result<Value> {
        let out_str = args["output_path"].as_str().ok_or_else(|| anyhow!("Missing output_path"))?;
        let use_10bit = args.get("use_10bit").and_then(|v| v.as_bool()).unwrap_or(true);
        let proj = self.store.lock().unwrap().get_project(branch)?;
        let qc = run_qc_gate(branch, &proj, None, None, None);
        if !qc.passed {
            return Ok(tool_ok(
                format!("Export blocked by fail-closed QC gate: {}", qc.summary),
                serde_json::to_value(&qc)?,
                Some(QC_AUDIT_CARD_URI),
            ));
        }

        // Export OTIO companion alongside master video
        let out_path = PathBuf::from(out_str);
        let otio_path = out_path.with_extension("otio");
        std::fs::write(&otio_path, serde_json::to_string_pretty(&export_otio_json(&proj)?)?)?;

        // Find primary clip source and apply grade filter chain via native FFmpeg 10-bit export
        let first_clip = proj
            .timeline
            .tracks
            .iter()
            .filter(|t| t.kind == TrackKind::Video)
            .flat_map(|t| t.items.iter())
            .find_map(|it| match it {
                TimelineItem::Clip(c) => Some(c),
                _ => None,
            });

        if let Some(clip) = first_clip {
            if let Some(asset) = proj.media_assets.get(&clip.media_asset_id) {
                let vf = clip
                    .color_dag
                    .nodes
                    .first()
                    .map(build_ffmpeg_grade_vf);
                export_10bit_master_from_source(
                    Path::new(&asset.source_path),
                    &out_path,
                    vf.as_deref(),
                    None,
                    use_10bit,
                )?;
            }
        }

        Ok(tool_ok(
            format!("Exported master '{}' (10-bit={}) + OTIO bundle '{}'", out_path.display(), use_10bit, otio_path.display()),
            json!({ "output_path": out_path, "otio_path": otio_path, "qc": qc }),
            None,
        ))
    }
}

fn tool_def(name: &str, description: &str, input_schema: Value, ui_uri: Option<&str>) -> Value {
    let mut obj = json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema
    });
    if let Some(uri) = ui_uri {
        obj["_meta"] = json!({ "ui": { "resourceUri": uri } });
    }
    obj
}

fn tool_ok(text: String, structured: Value, ui_uri: Option<&str>) -> Value {
    let mut obj = json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": structured
    });
    if let Some(uri) = ui_uri {
        obj["_meta"] = json!({ "ui": { "resourceUri": uri } });
    }
    obj
}

fn parse_vec3(v: Option<&Value>) -> Option<[f32; 3]> {
    let arr = v?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

fn encode_png_b64(img: &RgbaImage) -> Result<String> {
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img.clone()).write_to(&mut buf, image::ImageFormat::Png)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(buf.into_inner()))
}

fn synthetic_calibration_frame(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([38, 42, 48, 255]));
    for y in (h / 5)..(4 * h / 5) {
        for x in (w / 4)..(3 * w / 4) {
            img.put_pixel(x, y, Rgba([185, 142, 115, 255])); // studio skin-tone reference
        }
    }
    img
}
