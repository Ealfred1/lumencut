use crate::skills::{load_craft_skills, CraftSkill};
use crate::widgets::{widget_html, AB_GRADE_COMPARE_URI, MASK_CLICK_PICKER_URI, QC_AUDIT_CARD_URI};
use anyhow::{anyhow, Result};
use base64::Engine;
use image::{Rgba, RgbaImage};
use lumencut_audio::{
    analyze_audio_metrics, default_sfx_db_path, detect_beat_grid, read_wav_f32,
    resolve_or_synthesize_sfx,
};
use lumencut_engine::{
    analyze_and_stabilize_clip, detect_hand_and_face_landmarks, extract_audio_wav,
    extract_foreground_matte, extract_frame_rgba, generate_image_person_mask,
    generate_video_person_mask, probe_media, render_timeline_to_mp4, run_qc_gate, GpuRenderer,
    RenderViewMode, TimelineExportOptions,
};
use lumencut_scene::{
    builtin_templates, default_rag_db_path, export_otio_json, get_blueprint_by_id,
    instantiate_motion_template, search_blueprints, AlignedWord, AnimatedTransform, ArShaderFxKind,
    ArShaderFxSpec, BlendMode, Clip, ClipTransition, ColorNode, CrdtProjectStore, EasingKind,
    FxBurst, FxEmitterEffect, FxEmitterKind, FxNozzle, GpuTransitionKind, GraphicLayer,
    GraphicLayerKind, Keyframe, KeyframeTrack, Layer3DTransform, LensBokehEffect, LensBokehZone,
    PlanarOverlay, Project, RationalTime, ShaderEffect, ShaderEffectKind, StyleBlueprint,
    TimeRange, TimeRemapPoint, TimeRemapTrack, TimelineItem, TrackKind, Transform3DKeyframe,
    VideoLayerSpec, VirtualLight, VirtualLightKind,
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
                tool_def("edit_cut_by_transcript", "Transcribe a clip locally (Whisper/VAD), cut out dead silences (>0.35s) and verbal fillers while preserving 100ms breath margins, ripple clips tightly, and optionally generate word-synced kinetic captions.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "min_silence_s": { "type": "number" },
                        "breath_margin_s": { "type": "number" },
                        "remove_fillers": { "type": "boolean" },
                        "auto_captions": { "type": "boolean" }
                    }
                }), None),
                tool_def("edit_beat_sync_sequence", "Analyze a music track's BPM & beat grid, then cut and assemble multiple video clips cleanly onto exact beats/downbeats with optional spring zoom punches and Metal GPU transitions (film_burn, whip_pan, zoom_punch, paper_rip).", json!({
                    "type": "object",
                    "required": ["music_path"],
                    "properties": {
                        "branch": { "type": "string" },
                        "music_path": { "type": "string" },
                        "clip_ids": { "type": "array", "items": { "type": "string" } },
                        "beats_per_cut": { "type": "integer" },
                        "transition_kind": { "type": "string", "enum": ["film_burn", "whip_pan", "zoom_punch", "cross_dissolve", "paper_rip"] },
                        "add_zoom_punches": { "type": "boolean" }
                    }
                }), None),
                tool_def("edit_animate_clip", "Apply smooth spring or cubic keyframe animations (zoom punch, slow push-in, slide-in, tilt, or custom keyframes) to any clip.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "preset": { "type": "string", "enum": ["spring_zoom_punch", "slow_push_in", "slide_in_left", "gentle_tilt"] },
                        "peak_scale": { "type": "number" },
                        "duration_s": { "type": "number" }
                    }
                }), None),
                tool_def("edit_set_transition", "Attach a native Metal GPU transition shader (film_burn, whip_pan, zoom_punch, cross_dissolve, paper_rip) to the start of a clip.", json!({
                    "type": "object",
                    "required": ["clip_id", "kind"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "kind": { "type": "string", "enum": ["film_burn", "whip_pan", "zoom_punch", "cross_dissolve", "paper_rip"] },
                        "duration_s": { "type": "number" }
                    }
                }), None),
                tool_def("edit_apply_motion_template", "Instantiate a CapCut-style replaceable-slot Motion Template (viral-hook-pill, kinetic-karaoke-captions, behind-subject-hero-title, magazine-collage-callout) onto a clip.", json!({
                    "type": "object",
                    "required": ["clip_id", "template_id", "text"],
                    "properties": {
                        "clip_id": { "type": "string" },
                        "branch": { "type": "string" },
                        "template_id": { "type": "string" },
                        "text": { "type": "string" },
                        "start_s": { "type": "number" },
                        "duration_s": { "type": "number" },
                        "accent_hex": { "type": "string" }
                    }
                }), None),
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
                }), None),
                tool_def("color_light_add_fx_emitter", "Attach a native Metal GPU procedural HDR flame/plasma emitter (up to 4 synchronized tracked nozzles, e.g. simultaneous twin-bank BMW M4 blue turbo exhaust backfire flames with physical bounce light & optional warm-spark suppression).", json!({
                    "type": "object",
                    "required": ["clip_id", "nozzles", "bursts"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "label": { "type": "string" },
                        "kind": { "type": "string", "enum": ["blue_turbo_flame", "amber_fire", "plasma_jet"] },
                        "nozzles": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_xy": { "type": "array", "items": { "type": "number" } },
                                    "end_xy": { "type": "array", "items": { "type": "number" } },
                                    "dir_xy": { "type": "array", "items": { "type": "number" } },
                                    "start_scale": { "type": "number" },
                                    "end_scale": { "type": "number" }
                                }
                            }
                        },
                        "bursts": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "start_s": { "type": "number" },
                                    "duration_s": { "type": "number" },
                                    "intensity": { "type": "number" }
                                }
                            }
                        },
                        "bounce_intensity": { "type": "number" },
                        "suppress_warm_sparks": { "type": "boolean" },
                        "suppress_y_min": { "type": "number" }
                    }
                }), None),
                tool_def("color_light_add_lens_bokeh", "Attach a native Metal GPU 48-tap Occlusion-Aware Optical Shallow-DOF Lens Bokeh shader that melts distracting/CG backgrounds into f/1.4 circular bokeh while keeping protected foreground subjects 100% tack-sharp.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "radius_px": { "type": "number" },
                        "bokeh_gain": { "type": "number" },
                        "use_subject_mask": { "type": "boolean" },
                        "min_sharp_y": { "type": "number" },
                        "keep_sharp_zones": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "cx": { "type": "number" },
                                    "cy": { "type": "number" },
                                    "rx": { "type": "number" },
                                    "ry": { "type": "number" },
                                    "feather": { "type": "number" }
                                }
                            }
                        }
                    }
                }), None),
                tool_def("vfx_track_points", "Track 2D query points across all frames (CoTracker3 / optical-flow tracker) -> cached .track.json and optional fx_emitter binding.", json!({
                    "type": "object",
                    "required": ["clip_id", "query_points"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "query_points": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                        "mode": { "type": "string", "enum": ["online", "offline"] },
                        "bind_fx_emitter": { "type": "boolean" }
                    }
                }), None),
                tool_def("vfx_track_planar_surface", "Track a 4-corner planar quad with RANSAC 3x3 homography -> cached .planar.json and attach GPU planar_warp.wgsl screen/billboard replacement.", json!({
                    "type": "object",
                    "required": ["clip_id", "quad_corners", "replacement_media_path"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "quad_corners": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                        "replacement_media_path": { "type": "string" },
                        "feather": { "type": "number" },
                        "opacity": { "type": "number" }
                    }
                }), None),
                tool_def("vfx_solve_3d_camera", "Solve 6-DoF camera trajectory for a clip -> emits .cam3d.json and a ready-to-run Blender bpy camera import script (.py).", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "focal_guess_mm": { "type": "number" }
                    }
                }), None),
                tool_def("edit_apply_speed_ramp", "Apply Bezier velocity speed ramps (0.15x-8.0x) with presets (montage_drop_dip, hero_bullet_time, flash_in_out, smooth_whip_accel) + automatic GPU motion_blur.wgsl when speed > 1.5x.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "preset": { "type": "string", "enum": ["montage_drop_dip", "hero_bullet_time", "flash_in_out", "smooth_whip_accel"] },
                        "keyframes": { "type": "array", "items": { "type": "object" } },
                        "optical_flow": { "type": "boolean" },
                        "motion_blur_strength": { "type": "number" }
                    }
                }), None),
                tool_def("vfx_audio_isolate_voice", "Enable native Rust full-band 48 kHz Voice Isolation (Fairlight/DeepFilterNet parity) with configurable noise attenuation, pause gate, and dry/wet mix.", json!({
                    "type": "object",
                    "properties": {
                        "branch": { "type": "string" },
                        "bus_id": { "type": "string" },
                        "attenuation_db": { "type": "number" },
                        "pause_gate_db": { "type": "number" },
                        "dry_wet_mix": { "type": "number" }
                    }
                }), None),
                tool_def("vfx_audio_match_dialogue", "Enable 32-band LTAS Dialogue Matching EQ + silent-frame room-tone continuity fill across multi-location/AI dialogue clips.", json!({
                    "type": "object",
                    "properties": {
                        "branch": { "type": "string" },
                        "bus_id": { "type": "string" },
                        "reference_clip_id": { "type": "string" },
                        "strength": { "type": "number" },
                        "fill_room_tone": { "type": "boolean" }
                    }
                }), None),
                tool_def("edit_insert_sfx_cue", "Resolve a tagged SFX from ~/.lumencut/sfx/index.sqlite OR synthesize a native Rust procedural DSP SFX (whoosh, riser, sub_drop, impact, camera_shutter, ui_pop, film_burn) peak-aligned onto target_time_s.", json!({
                    "type": "object",
                    "required": ["cue_kind", "target_time_s"],
                    "properties": {
                        "branch": { "type": "string" },
                        "cue_kind": { "type": "string" },
                        "target_time_s": { "type": "number" },
                        "duration_s": { "type": "number" },
                        "gain_db": { "type": "number" }
                    }
                }), None),
                tool_def("edit_stabilize_clip", "Stabilize shaky handheld footage via Gaussian camera-path smoothing with adaptive overscan crop (<= max_crop_pct) and optional pre-ACES temporal_denoise.wgsl.", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "smoothness": { "type": "number" },
                        "max_crop_pct": { "type": "number" },
                        "temporal_denoise_strength": { "type": "number" }
                    }
                }), None),
                tool_def("rag_ingest_reference_batch", "Harvest URLs, files, or a directory of viral Reels/TikToks/Shorts via tools/reel_harvester/harvester.py -> extract .edit_blueprint.json DNA into ~/.lumencut/rag/blueprints.db and purge raw downloads.", json!({
                    "type": "object",
                    "required": ["sources"],
                    "properties": {
                        "sources": { "type": "array", "items": { "type": "string" } },
                        "niche_tag": { "type": "string" }
                    }
                }), None),
                tool_def("rag_search_edit_blueprints", "Search ~/.lumencut/rag/blueprints.db using hybrid 64-dim cosine similarity + BPM/clip-count filters to retrieve ranked .edit_blueprint.json pacing & color recipes.", json!({
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": { "type": "string" },
                        "clip_count": { "type": "integer" },
                        "target_bpm": { "type": "number" },
                        "top_k": { "type": "integer" }
                    }
                }), None),
                tool_def("edit_apply_rag_blueprint", "Apply a retrieved Viral Edit Brain blueprint_id onto clips in a branch: auto-applies pacing cuts, speed ramps, handheld/spring camera motion, GPU transitions, color DNA, and peak-aligned SFX cues.", json!({
                    "type": "object",
                    "required": ["blueprint_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "blueprint_id": { "type": "string" },
                        "clip_ids": { "type": "array", "items": { "type": "string" } },
                        "audio_clip_id": { "type": "string" }
                    }
                }), None),
                tool_def("vfx_insert_generative_object", "Tier-3 Hybrid Colab Object Insertion (Wan2.1-VACE / Wan2.2 VACE Lightning / DBL-Insert / OmniInsert / VideoAnydoor): trims interaction slice [in_s, out_s], invokes Colab GPU worker (or local preview fallback), boundary-matches exposure/grain, and splices onto branch.", json!({
                    "type": "object",
                    "required": ["clip_id", "in_s", "out_s", "reference_image", "prompt"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "in_s": { "type": "number" },
                        "out_s": { "type": "number" },
                        "reference_image": { "type": "string" },
                        "mask_spec": { "type": "object" },
                        "prompt": { "type": "string" },
                        "adapter": { "type": "string", "enum": ["wan21_vace", "wan22_vace_lightning", "dbl_insert", "omni_insert", "video_anydoor"] },
                        "model_tier": { "type": "string", "enum": ["1.3b_t4_fast", "14b_a100_hero", "dbl_layered_rgba"] },
                        "worker_endpoint": { "type": "string" }
                    }
                }), None),
                tool_def("vfx_detect_hand_and_face_landmarks", "Run native Apple Neural Engine single-pass 21-point hand pose + face/pupil landmark tracking with One-Euro smoothing and automatic tap/swipe gesture event detection (.landmarks.json).", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "detect_hands": { "type": "boolean" },
                        "detect_face": { "type": "boolean" },
                        "smoothing_beta": { "type": "number" }
                    }
                }), None),
                tool_def("vfx_extract_foreground_matte", "Extract per-frame foreground/person/hand-gated segmentation matte on Apple Neural Engine (`person_accurate`, `foreground_instance` macOS 14+, or `hand_gated` intersecting 21-pt hand+forearm hull for tabletop HUD occlusion).", json!({
                    "type": "object",
                    "required": ["clip_id"],
                    "properties": {
                        "branch": { "type": "string" },
                        "clip_id": { "type": "string" },
                        "mode": { "type": "string", "enum": ["person_accurate", "foreground_instance", "hand_gated"] },
                        "attach_to_clip": { "type": "boolean" }
                    }
                }), None),
                tool_def("edit_upsert_video_layer", "Upsert an ordered multi-track video/sequence compositing layer (`V1..Vn`) with GPU blend mode (`normal`, `screen`, `add`, `multiply`, `overlay`), opacity, optional matte, and 4-8px edge light-wrap.", json!({
                    "type": "object",
                    "required": ["media_path", "in_s", "out_s"],
                    "properties": {
                        "branch": { "type": "string" },
                        "layer_id": { "type": "string" },
                        "track_index": { "type": "integer" },
                        "z_index": { "type": "integer" },
                        "media_path": { "type": "string" },
                        "in_s": { "type": "number" },
                        "out_s": { "type": "number" },
                        "blend_mode": { "type": "string", "enum": ["normal", "screen", "add", "multiply", "overlay"] },
                        "opacity": { "type": "number" },
                        "matte_path": { "type": "string" },
                        "invert_matte": { "type": "boolean" },
                        "light_wrap_strength": { "type": "number" }
                    }
                }), None),
                tool_def("edit_set_layer_3d_transform", "Attach 2.5D/3D perspective keyframes, live 4-level Dual-Kawase frosted glass optics (chromatic refraction + Fresnel specular rim), and 7-tap per-pixel velocity motion blur to a video/UI layer.", json!({
                    "type": "object",
                    "required": ["layer_id", "keyframes_3d"],
                    "properties": {
                        "branch": { "type": "string" },
                        "layer_id": { "type": "string" },
                        "fov_deg": { "type": "number" },
                        "frosted_glass": { "type": "boolean" },
                        "glass_tint": { "type": "array", "items": { "type": "number" } },
                        "glass_radius_px": { "type": "number" },
                        "refraction_px": { "type": "number" },
                        "motion_blur_shutter": { "type": "number" },
                        "keyframes_3d": { "type": "array", "items": { "type": "object" } }
                    }
                }), None),
                tool_def("graphics_render_html_ui_sequence", "Render a transparent HTML5/CSS3/SVG motion-UI template (visionOS frosted cards, swipe sliders, carousels, NLE panels, lid typography) deterministically via Chrome CDP into a content-hash cached RGBA PNG sequence.", json!({
                    "type": "object",
                    "required": ["html_template_or_path"],
                    "properties": {
                        "html_template_or_path": { "type": "string" },
                        "width": { "type": "integer" },
                        "height": { "type": "integer" },
                        "fps": { "type": "number" },
                        "duration_s": { "type": "number" },
                        "params_json": { "type": "object" }
                    }
                }), None),
                tool_def("vfx_add_ar_shader_fx", "Attach a v1.4.0 Pro AR/VFX Metal GPU shader pass (`saber_outline`, `fractal_lightning`, `radial_zoom_blur`, `emissive_bloom`, `pupil_glow`, `timeline_tunnel`) with optional `.landmarks.json` / `.planar.json` bindings.", json!({
                    "type": "object",
                    "required": ["fx_type", "in_s", "out_s"],
                    "properties": {
                        "branch": { "type": "string" },
                        "target_id": { "type": "string" },
                        "fx_type": { "type": "string", "enum": ["saber_outline", "fractal_lightning", "radial_zoom_blur", "emissive_bloom", "pupil_glow", "timeline_tunnel"] },
                        "in_s": { "type": "number" },
                        "out_s": { "type": "number" },
                        "params_json": { "type": "object" },
                        "bindings": { "type": "object" }
                    }
                }), None),
                tool_def("edit_trigger_sfx_from_events", "Ingest tap/swipe timestamps from `.landmarks.json` or explicit event lists and place peak-aligned tactile foley SFX cues (`ui_tap_glass`, `glass_whoosh`, `electric_zap`, `power_hum_bloom`, `whip_pan_whoosh`, `sub_drop`) on `bus_sfx`.", json!({
                    "type": "object",
                    "required": ["events_source"],
                    "properties": {
                        "branch": { "type": "string" },
                        "events_source": { "description": "Path to .landmarks.json OR inline array of {type, time_s} event objects" },
                        "event_to_sfx_map": { "type": "object" },
                        "gain_db": { "type": "number" },
                        "time_offset_s": { "type": "number" }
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
            json!({ "uri": "nle://templates/catalog", "name": "Built-in CapCut-Style Motion Templates", "mimeType": "application/json" }),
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
            "nle://templates/catalog" => serde_json::to_string_pretty(&builtin_templates())?,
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
            "color_light_add_fx_emitter" => self.tool_add_fx_emitter(&branch, &args),
            "color_light_add_lens_bokeh" => self.tool_add_lens_bokeh(&branch, &args),
            "vfx_track_points" => self.tool_track_points(&branch, &args),
            "vfx_track_planar_surface" => self.tool_track_planar_surface(&branch, &args),
            "vfx_solve_3d_camera" => self.tool_solve_3d_camera(&branch, &args),
            "edit_apply_speed_ramp" => self.tool_apply_speed_ramp(&branch, &args),
            "vfx_audio_isolate_voice" => self.tool_isolate_voice(&branch, &args),
            "vfx_audio_match_dialogue" => self.tool_match_dialogue(&branch, &args),
            "edit_insert_sfx_cue" => self.tool_insert_sfx_cue(&branch, &args),
            "edit_stabilize_clip" => self.tool_stabilize_clip(&branch, &args),
            "rag_ingest_reference_batch" => self.tool_rag_ingest(&args),
            "rag_search_edit_blueprints" => self.tool_rag_search(&args),
            "edit_apply_rag_blueprint" => self.tool_apply_rag_blueprint(&branch, &args),
            "vfx_insert_generative_object" => self.tool_insert_generative_object(&branch, &args),
            "vfx_detect_hand_and_face_landmarks" => self.tool_detect_hand_and_face_landmarks(&branch, &args),
            "vfx_extract_foreground_matte" => self.tool_extract_foreground_matte(&branch, &args),
            "edit_upsert_video_layer" => self.tool_upsert_video_layer(&branch, &args),
            "edit_set_layer_3d_transform" => self.tool_set_layer_3d_transform(&branch, &args),
            "graphics_render_html_ui_sequence" => self.tool_render_html_ui_sequence(&args),
            "vfx_add_ar_shader_fx" => self.tool_add_ar_shader_fx(&branch, &args),
            "edit_trigger_sfx_from_events" => self.tool_trigger_sfx_from_events(&branch, &args),
            "edit_apply_caption_template" => self.tool_apply_caption(&branch, &args),
            "edit_upsert_graphic_layer" => self.tool_upsert_graphic(&branch, &args),
            "edit_apply_style_blueprint" => self.tool_apply_style(&branch, &args),
            "edit_cut_by_transcript" => self.tool_cut_by_transcript(&branch, &args).await,
            "edit_beat_sync_sequence" => self.tool_beat_sync_sequence(&branch, &args),
            "edit_animate_clip" => self.tool_animate_clip(&branch, &args),
            "edit_set_transition" => self.tool_set_transition(&branch, &args),
            "edit_apply_motion_template" => self.tool_apply_motion_template(&branch, &args),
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
        let fps = asset.fps.max(24.0);
        let in_s = args.get("in_s").and_then(|v| v.as_f64()).unwrap_or(0.0).max(0.0);
        let max_avail = (asset.duration_s - in_s).max(1.0 / fps);
        let dur = args
            .get("duration_s")
            .and_then(|v| v.as_f64())
            .map(|d| d.clamp(1.0 / fps, max_avail))
            .unwrap_or(max_avail);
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
                    if target_kind == TrackKind::Video && track.items.is_empty() && asset.width >= 64 && asset.height >= 64 {
                        proj.width = asset.width;
                        proj.height = asset.height;
                        proj.fps = fps;
                    }
                    let start_s = args
                        .get("timeline_start_s")
                        .and_then(|v| v.as_f64())
                        .unwrap_or_else(|| {
                            track
                                .items
                                .iter()
                                .filter_map(|it| match it {
                                    TimelineItem::Clip(c) => Some(c.timeline_end_s()),
                                    _ => None,
                                })
                                .fold(0.0_f64, f64::max)
                        });
                    let clip = Clip::new(
                        asset_name.clone(),
                        asset_id.clone(),
                        TimeRange::from_seconds(in_s, dur, fps),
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
                rotation_deg: args.get("rotation_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                opacity: args.get("opacity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                text: args.get("text").and_then(|v| v.as_str()).map(String::from),
                font_family: None,
                font_size_px: args.get("font_size_px").and_then(|v| v.as_f64()).unwrap_or(48.0) as f32,
                color_hex: args.get("color_hex").and_then(|v| v.as_str()).unwrap_or("#F5F4F0").to_string(),
                accent_hex: args.get("accent_hex").and_then(|v| v.as_str()).unwrap_or("#E85A34").to_string(),
                asset_path: args.get("asset_path").and_then(|v| v.as_str()).map(String::from),
                animation_preset: args
                    .get("animation_preset")
                    .and_then(|v| v.as_str())
                    .unwrap_or("spring_pop")
                    .to_string(),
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

    async fn tool_cut_by_transcript(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let min_silence_s = args.get("min_silence_s").and_then(|v| v.as_f64()).unwrap_or(0.35);
        let breath_margin_s = args.get("breath_margin_s").and_then(|v| v.as_f64()).unwrap_or(0.10);
        let remove_fillers = args.get("remove_fillers").and_then(|v| v.as_bool()).unwrap_or(true);
        let auto_captions = args.get("auto_captions").and_then(|v| v.as_bool()).unwrap_or(true);

        let (source_path, asset_id, clip_template) = {
            let store = self.store.lock().unwrap();
            let proj = store.get_project(branch)?;
            let clip = proj.find_clip(clip_id).ok_or_else(|| anyhow!("Clip not found"))?.clone();
            let asset = proj
                .media_assets
                .get(&clip.media_asset_id)
                .ok_or_else(|| anyhow!("Media asset not found"))?;
            (asset.source_path.clone(), asset.id.clone(), clip)
        };

        let path_py = serde_json::to_string(&source_path)?;
        let py_code = format!(
            "import json; from tasks.transcribe import transcribe_media; print(json.dumps(transcribe_media({path_py})))"
        );
        let out = tokio::process::Command::new("uv")
            .args(["run", "python", "-c", &py_code])
            .current_dir("/Users/eric/lumencut/sidecar/neural")
            .output()
            .await?;
        if !out.status.success() {
            return Err(anyhow!("Transcription failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let tr_val: Value = serde_json::from_slice(&out.stdout)?;
        let words: Vec<AlignedWord> = serde_json::from_value(tr_val["words"].clone()).unwrap_or_default();
        if words.is_empty() {
            return Ok(tool_ok(
                "No speech segments detected to trim; clip preserved unchanged.".to_string(),
                json!({ "words": 0, "segments_created": 1 }),
                None,
            ));
        }

        let kept_words: Vec<&AlignedWord> = words
            .iter()
            .filter(|w| !(remove_fillers && w.is_filler))
            .collect();
        let mut ranges: Vec<(f64, f64, Vec<String>)> = Vec::new();
        for w in kept_words {
            let ws = (w.start_s - breath_margin_s).max(0.0);
            let we = w.end_s + breath_margin_s;
            if let Some(last) = ranges.last_mut() {
                if ws - last.1 <= min_silence_s {
                    last.1 = last.1.max(we);
                    last.2.push(w.word.clone());
                    continue;
                }
            }
            ranges.push((ws, we, vec![w.word.clone()]));
        }

        let seg_count = ranges.len();
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Transcript cut ({seg_count} segments)"), |proj| {
            proj.semantic_index.transcripts.insert(asset_id.clone(), words.clone());
            let fps = proj.fps.max(24.0);
            let safe_zone = proj.safe_zone;
            if let Some(track) = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::Video) {
                track.items.retain(|it| !matches!(it, TimelineItem::Clip(c) if c.id == clip_id));
                let mut cursor_s = 0.0_f64;
                for (idx, (s, e, seg_words)) in ranges.iter().enumerate() {
                    let dur = (e - s).max(0.2);
                    let mut seg = clip_template.clone();
                    seg.id = Uuid::new_v4().to_string();
                    seg.name = format!("{} [cut {}]", clip_template.name, idx + 1);
                    seg.source_range = TimeRange::from_seconds(*s, dur, fps);
                    seg.timeline_start = RationalTime::from_seconds(cursor_s, fps);
                    if auto_captions && !seg_words.is_empty() {
                        let caption_text = seg_words.iter().take(4).cloned().collect::<Vec<_>>().join(" ");
                        if let Some(cap) = instantiate_motion_template(
                            "kinetic-karaoke-captions",
                            &caption_text,
                            cursor_s,
                            dur,
                            Some("#F59E0B"),
                            safe_zone,
                        ) {
                            seg.vfx_dag.graphic_layers.push(cap);
                        }
                    }
                    cursor_s += dur;
                    track.items.push(TimelineItem::Clip(seg));
                }
            }
            Ok(())
        })?;

        Ok(tool_ok(
            format!("Transcript-cut clip into {seg_count} tight segments (breath_margin={breath_margin_s}s, auto_captions={auto_captions}) on {}", handle.handle),
            json!({ "state_handle": handle.handle, "segments_created": seg_count, "backend": tr_val["backend"] }),
            None,
        ))
    }

    fn tool_beat_sync_sequence(&self, branch: &str, args: &Value) -> Result<Value> {
        let music_path_str = args["music_path"].as_str().ok_or_else(|| anyhow!("Missing music_path"))?;
        let beats_per_cut = args.get("beats_per_cut").and_then(|v| v.as_u64()).unwrap_or(2).max(1) as usize;
        let add_zooms = args.get("add_zoom_punches").and_then(|v| v.as_bool()).unwrap_or(true);
        let tr_kind = parse_transition_kind(args.get("transition_kind").and_then(|v| v.as_str()).unwrap_or("film_burn"));

        let wav_path = self.work_dir.join(format!("beat_{}.wav", &Uuid::new_v4().to_string()[..8]));
        extract_audio_wav(Path::new(music_path_str), &wav_path)?;
        let (samples, sr, ch) = read_wav_f32(&wav_path)?;
        let grid = detect_beat_grid(&samples, sr, ch);
        let _ = std::fs::remove_file(&wav_path);

        let music_asset = probe_media(Path::new(music_path_str), false)?;
        let beat_step_s = (60.0 / grid.bpm.max(60.0)) * beats_per_cut as f64;
        let mut cut_points: Vec<f64> = grid.beats_s.iter().step_by(beats_per_cut).copied().collect();
        if cut_points.len() < 2 {
            cut_points = (0..8).map(|i| i as f64 * beat_step_s).collect();
        }
        if cut_points[0] > 0.05 {
            cut_points.insert(0, 0.0);
        }

        let requested_ids: Vec<String> = args
            .get("clip_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();

        let mut cuts_placed = 0usize;
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Beat-sync montage ({:.1} BPM)", grid.bpm), |proj| {
            let fps = proj.fps.max(24.0);
            proj.media_assets.insert(music_asset.id.clone(), music_asset.clone());
            proj.semantic_index.beat_grids.insert(music_asset.id.clone(), grid.clone());

            let pool: Vec<Clip> = proj
                .timeline
                .tracks
                .iter()
                .filter(|t| t.kind == TrackKind::Video)
                .flat_map(|t| t.items.iter())
                .filter_map(|it| match it {
                    TimelineItem::Clip(c) if requested_ids.is_empty() || requested_ids.contains(&c.id) => Some(c.clone()),
                    _ => None,
                })
                .collect();
            if pool.is_empty() {
                return Err(anyhow!("No video clips available to beat-sync"));
            }

            if let Some(v1) = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::Video) {
                v1.items.clear();
                let mut cursor_s = 0.0_f64;
                for (i, win) in cut_points.windows(2).enumerate() {
                    let dur = (win[1] - win[0]).clamp(0.3, 4.0);
                    let src_clip = &pool[i % pool.len()];
                    let src_max = src_clip.source_range.duration.to_seconds().max(dur);
                    let src_in = ((i as f64 * 0.4) % (src_max - dur + 0.01).max(0.01)).max(0.0);
                    let mut placed = src_clip.clone();
                    placed.id = Uuid::new_v4().to_string();
                    placed.name = format!("{} [beat {}]", src_clip.name, i + 1);
                    placed.source_range = TimeRange::from_seconds(src_in, dur, fps);
                    placed.timeline_start = RationalTime::from_seconds(cursor_s, fps);
                    if i > 0 {
                        placed.transition_in = Some(ClipTransition {
                            kind: tr_kind,
                            duration_s: (dur * 0.35).min(0.35),
                        });
                    }
                    if add_zooms && i % 2 == 1 {
                        placed.animated_transform = AnimatedTransform::spring_zoom_punch(1.09, (dur * 0.5).min(0.45));
                    }
                    cursor_s += dur;
                    v1.items.push(TimelineItem::Clip(placed));
                    cuts_placed += 1;
                }
            }

            let total_v = proj.total_duration_s().max(music_asset.duration_s.min(15.0));
            if let Some(a2) = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::MusicStem) {
                a2.items.clear();
                let mclip = Clip::new(
                    music_asset.name.clone(),
                    music_asset.id.clone(),
                    TimeRange::from_seconds(0.0, total_v.min(music_asset.duration_s.max(1.0)), fps),
                    RationalTime::from_seconds(0.0, fps),
                    "bus_music",
                );
                a2.items.push(TimelineItem::Clip(mclip));
            }
            Ok(())
        })?;

        Ok(tool_ok(
            format!("Built beat-synced montage: {cuts_placed} cuts snapped to {:.1} BPM (every {beats_per_cut} beats) with {:?} transitions ({})", grid.bpm, tr_kind, handle.handle),
            json!({ "state_handle": handle.handle, "bpm": grid.bpm, "cuts_placed": cuts_placed }),
            None,
        ))
    }

    fn tool_animate_clip(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let preset = args.get("preset").and_then(|v| v.as_str()).unwrap_or("spring_zoom_punch");
        let peak_scale = args.get("peak_scale").and_then(|v| v.as_f64()).unwrap_or(1.10) as f32;
        let dur = args.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.6);

        let anim = match preset {
            "slow_push_in" => AnimatedTransform {
                scale: KeyframeTrack {
                    keyframes: vec![
                        Keyframe { time_s: 0.0, value: 1.0, easing: EasingKind::Linear },
                        Keyframe { time_s: dur.max(1.0), value: peak_scale, easing: EasingKind::EaseInOut },
                    ],
                },
                ..Default::default()
            },
            "slide_in_left" => AnimatedTransform {
                x: KeyframeTrack {
                    keyframes: vec![
                        Keyframe { time_s: 0.0, value: -140.0, easing: EasingKind::Linear },
                        Keyframe { time_s: dur, value: 0.0, easing: EasingKind::Spring { stiffness: 16.0, damping: 4.5 } },
                    ],
                },
                ..Default::default()
            },
            "gentle_tilt" => AnimatedTransform {
                rotation_deg: KeyframeTrack {
                    keyframes: vec![
                        Keyframe { time_s: 0.0, value: -2.0, easing: EasingKind::Linear },
                        Keyframe { time_s: dur.max(1.0), value: 2.0, easing: EasingKind::EaseInOut },
                    ],
                },
                scale: KeyframeTrack {
                    keyframes: vec![Keyframe { time_s: 0.0, value: 1.06, easing: EasingKind::Hold }],
                },
                ..Default::default()
            },
            "handheld_drift" => {
                let amp = args.get("amplitude").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                AnimatedTransform::handheld_drift(peak_scale.max(1.05), amp, dur.max(2.0))
            }
            "punch_in_hold" => {
                let amp = args.get("amplitude").and_then(|v| v.as_f64()).unwrap_or(0.8) as f32;
                AnimatedTransform::handheld_drift(peak_scale.max(1.13), amp, dur.max(2.0))
            }
            _ => AnimatedTransform::spring_zoom_punch(peak_scale, dur),
        };

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Animate clip ({preset})"), |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.animated_transform = anim;
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Applied '{preset}' keyframe animation to clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "preset": preset }),
            None,
        ))
    }

    fn tool_set_transition(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let kind_str = args["kind"].as_str().unwrap_or("film_burn");
        let dur = args.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.35);
        let kind = parse_transition_kind(kind_str);

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Set {kind_str} transition"), |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.transition_in = Some(ClipTransition { kind, duration_s: dur });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Set GPU '{kind_str}' transition ({dur:.2}s) on clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "kind": kind_str, "duration_s": dur }),
            None,
        ))
    }

    fn tool_apply_motion_template(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let template_id = args["template_id"].as_str().ok_or_else(|| anyhow!("Missing template_id"))?;
        let text = args["text"].as_str().ok_or_else(|| anyhow!("Missing text"))?;
        let accent = args.get("accent_hex").and_then(|v| v.as_str());

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Apply template {template_id}"), |proj| {
            let safe_zone = proj.safe_zone;
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            let start_s = args.get("start_s").and_then(|v| v.as_f64()).unwrap_or_else(|| clip.timeline_start.to_seconds());
            let dur_s = args.get("duration_s").and_then(|v| v.as_f64()).unwrap_or_else(|| clip.source_range.duration.to_seconds().min(3.5));
            let layer = instantiate_motion_template(template_id, text, start_s, dur_s, accent, safe_zone)
                .ok_or_else(|| anyhow!("Unknown motion template '{template_id}'"))?;
            clip.vfx_dag.graphic_layers.push(layer);
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Applied Motion Template '{template_id}' with text '{text}' on clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "template_id": template_id }),
            None,
        ))
    }

    fn tool_add_fx_emitter(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let label = args.get("label").and_then(|v| v.as_str()).unwrap_or("GPU FX Emitter").to_string();
        let kind_str = args.get("kind").and_then(|v| v.as_str()).unwrap_or("blue_turbo_flame");
        let kind = match kind_str {
            "amber_fire" => FxEmitterKind::AmberFire,
            "plasma_jet" => FxEmitterKind::PlasmaJet,
            _ => FxEmitterKind::BlueTurboFlame,
        };
        let bounce_intensity = args.get("bounce_intensity").and_then(|v| v.as_f64()).unwrap_or(0.85) as f32;
        let suppress_warm_sparks = args.get("suppress_warm_sparks").and_then(|v| v.as_bool()).unwrap_or(false);
        let suppress_y_min = args.get("suppress_y_min").and_then(|v| v.as_f64()).unwrap_or(0.42) as f32;

        let parse_v2 = |val: Option<&Value>, def: [f32; 2]| -> [f32; 2] {
            val.and_then(|a| a.as_array())
                .map(|arr| [
                    arr.first().and_then(|v| v.as_f64()).unwrap_or(def[0] as f64) as f32,
                    arr.get(1).and_then(|v| v.as_f64()).unwrap_or(def[1] as f64) as f32,
                ])
                .unwrap_or(def)
        };

        let mut nozzles = Vec::new();
        if let Some(arr) = args.get("nozzles").and_then(|v| v.as_array()) {
            for item in arr.iter().take(4) {
                let start_xy = parse_v2(item.get("start_xy"), [0.5, 0.5]);
                let end_xy = parse_v2(item.get("end_xy"), start_xy);
                let dir_xy = parse_v2(item.get("dir_xy"), [0.0, 1.0]);
                let start_scale = item.get("start_scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let end_scale = item.get("end_scale").and_then(|v| v.as_f64()).unwrap_or(start_scale as f64) as f32;
                nozzles.push(FxNozzle { start_xy, end_xy, dir_xy, start_scale, end_scale });
            }
        }
        let mut bursts = Vec::new();
        if let Some(arr) = args.get("bursts").and_then(|v| v.as_array()) {
            for item in arr {
                bursts.push(FxBurst {
                    start_s: item.get("start_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    duration_s: item.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.45),
                    intensity: item.get("intensity").and_then(|v| v.as_f64()).unwrap_or(1.2) as f32,
                });
            }
        }

        let nozzle_count = nozzles.len();
        let burst_count = bursts.len();
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Add FX Emitter {label}"), |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            let clip_dur = clip.source_range.duration.to_seconds().max(0.1);
            clip.vfx_dag.fx_emitters.push(FxEmitterEffect {
                id: Uuid::new_v4().to_string(),
                label: label.clone(),
                enabled: true,
                kind,
                nozzles,
                bursts,
                bounce_intensity,
                suppress_warm_sparks,
                suppress_y_min,
                clip_duration_s: clip_dur,
                track_path: args.get("track_path").and_then(|v| v.as_str()).map(String::from),
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Attached GPU '{kind_str}' FX emitter '{label}' ({nozzle_count} synced nozzles, {burst_count} bursts) on clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "kind": kind_str, "nozzles": nozzle_count, "bursts": burst_count }),
            None,
        ))
    }

    fn tool_add_lens_bokeh(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let radius_px = args.get("radius_px").and_then(|v| v.as_f64()).unwrap_or(22.0) as f32;
        let bokeh_gain = args.get("bokeh_gain").and_then(|v| v.as_f64()).unwrap_or(1.35) as f32;
        let use_subject_mask = args.get("use_subject_mask").and_then(|v| v.as_bool()).unwrap_or(false);
        let min_sharp_y = args.get("min_sharp_y").and_then(|v| v.as_f64()).unwrap_or(1.2) as f32;

        let mut keep_sharp_zones = Vec::new();
        if let Some(arr) = args.get("keep_sharp_zones").and_then(|v| v.as_array()) {
            for z in arr.iter().take(4) {
                keep_sharp_zones.push(LensBokehZone {
                    cx: z.get("cx").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32,
                    cy: z.get("cy").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32,
                    rx: z.get("rx").and_then(|v| v.as_f64()).unwrap_or(0.25) as f32,
                    ry: z.get("ry").and_then(|v| v.as_f64()).unwrap_or(0.25) as f32,
                    feather: z.get("feather").and_then(|v| v.as_f64()).unwrap_or(0.10) as f32,
                });
            }
        }
        let zcount = keep_sharp_zones.len();
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, "Add Optical Lens Bokeh", |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.vfx_dag.lens_bokeh = Some(LensBokehEffect {
                enabled: true,
                radius_px,
                bokeh_gain,
                use_subject_mask,
                keep_sharp_zones,
                min_sharp_y,
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Attached 48-tap Occlusion-Aware Optical Lens Bokeh (radius={radius_px:.1}px, {zcount} sharp zones) on clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "radius_px": radius_px, "zones": zcount }),
            None,
        ))
    }

    fn resolve_clip_source_path(&self, branch: &str, clip_id: &str) -> Result<PathBuf> {
        let store = self.store.lock().unwrap();
        let proj = store.get_project(branch)?;
        let clip = proj.find_clip(clip_id).ok_or_else(|| anyhow!("Clip '{clip_id}' not found"))?;
        let asset = proj
            .media_assets
            .get(&clip.media_asset_id)
            .ok_or_else(|| anyhow!("Media asset for clip '{clip_id}' not found"))?;
        let p = PathBuf::from(&asset.source_path);
        if !p.exists() {
            return Err(anyhow!("Source video not found: {}", p.display()));
        }
        Ok(p)
    }

    fn repo_root_dir() -> PathBuf {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if cwd.join("sidecar/neural/tasks/tracking.py").exists() {
            return cwd;
        }
        PathBuf::from("/Users/eric/lumencut")
    }

    fn tool_track_points(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let src_vid = self.resolve_clip_source_path(branch, clip_id)?;
        let qpts = args.get("query_points").cloned().unwrap_or_else(|| json!([[0.5, 0.5]]));
        let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("online");
        let bind_fx = args.get("bind_fx_emitter").and_then(|v| v.as_bool()).unwrap_or(true);
        let out_json = self.work_dir.join(format!("track_{}.track.json", &clip_id[..clip_id.len().min(8)]));
        let py_dir = Self::repo_root_dir().join("sidecar/neural/tasks");

        let py_code = format!(
            "import sys, json; sys.path.insert(0, {}); from tracking import track_points_2d; res = track_points_2d({}, {}, {}, {}, {}); print(json.dumps(res))",
            serde_json::to_string(&py_dir.to_string_lossy().to_string())?,
            serde_json::to_string(&src_vid.to_string_lossy().to_string())?,
            serde_json::to_string(clip_id)?,
            serde_json::to_string(&qpts)?,
            serde_json::to_string(&out_json.to_string_lossy().to_string())?,
            serde_json::to_string(mode)?,
        );
        let out = std::process::Command::new("python3").args(["-c", &py_code]).output()?;
        if !out.status.success() {
            return Err(anyhow!("tracking.py failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let parsed: Value = serde_json::from_slice(&out.stdout)?;
        let track_path_str = out_json.to_string_lossy().to_string();

        if bind_fx {
            let mut store = self.store.lock().unwrap();
            let _ = store.mutate_branch(branch, "Bind point track to FX emitters", |proj| {
                if let Some(c) = proj.find_clip_mut(clip_id) {
                    for em in &mut c.vfx_dag.fx_emitters {
                        em.track_path = Some(track_path_str.clone());
                    }
                }
                Ok(())
            });
        }
        Ok(tool_ok(
            format!("Tracked {} points across {} frames -> {}", qpts.as_array().map(|a| a.len()).unwrap_or(0), parsed["frame_count"], track_path_str),
            json!({ "track_path": track_path_str, "track_id": parsed["track_id"], "frame_count": parsed["frame_count"], "backend": parsed["backend"] }),
            None,
        ))
    }

    fn tool_track_planar_surface(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let src_vid = self.resolve_clip_source_path(branch, clip_id)?;
        let quad = args["quad_corners"].clone();
        let replacement = args["replacement_media_path"].as_str().ok_or_else(|| anyhow!("Missing replacement_media_path"))?.to_string();
        let feather = args.get("feather").and_then(|v| v.as_f64()).unwrap_or(0.025) as f32;
        let opacity = args.get("opacity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let out_json = self.work_dir.join(format!("planar_{}.planar.json", &clip_id[..clip_id.len().min(8)]));
        let py_dir = Self::repo_root_dir().join("sidecar/neural/tasks");

        let py_code = format!(
            "import sys, json; sys.path.insert(0, {}); from tracking import track_planar_surface; res = track_planar_surface({}, {}, {}, {}); print(json.dumps(res))",
            serde_json::to_string(&py_dir.to_string_lossy().to_string())?,
            serde_json::to_string(&src_vid.to_string_lossy().to_string())?,
            serde_json::to_string(clip_id)?,
            serde_json::to_string(&quad)?,
            serde_json::to_string(&out_json.to_string_lossy().to_string())?,
        );
        let out = std::process::Command::new("python3").args(["-c", &py_code]).output()?;
        if !out.status.success() {
            return Err(anyhow!("planar tracking failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let parsed: Value = serde_json::from_slice(&out.stdout)?;
        let track_path_str = out_json.to_string_lossy().to_string();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, "Attach planar surface overlay", |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.vfx_dag.planar_overlays.push(PlanarOverlay {
                id: Uuid::new_v4().to_string(),
                enabled: true,
                track_path: track_path_str.clone(),
                replacement_media_path: replacement.clone(),
                feather,
                opacity,
                sequence_fps: args.get("sequence_fps").and_then(|v| v.as_f64()),
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Tracked planar surface ({} frames) & attached GPU planar_warp overlay -> {} ({})", parsed["frame_count"], track_path_str, handle.handle),
            json!({ "state_handle": handle.handle, "planar_path": track_path_str, "frame_count": parsed["frame_count"] }),
            None,
        ))
    }

    fn tool_solve_3d_camera(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let src_vid = self.resolve_clip_source_path(branch, clip_id)?;
        let focal_mm = args.get("focal_guess_mm").and_then(|v| v.as_f64()).unwrap_or(35.0);
        let out_json = self.work_dir.join(format!("cam3d_{}.cam3d.json", &clip_id[..clip_id.len().min(8)]));
        let blender_py = self.work_dir.join(format!("cam3d_{}_blender.py", &clip_id[..clip_id.len().min(8)]));
        let py_dir = Self::repo_root_dir().join("sidecar/neural/tasks");

        let py_code = format!(
            "import sys, json; sys.path.insert(0, {}); from tracking import solve_3d_camera; res = solve_3d_camera({}, {}, {:.3}, {}, {}); print(json.dumps(res))",
            serde_json::to_string(&py_dir.to_string_lossy().to_string())?,
            serde_json::to_string(&src_vid.to_string_lossy().to_string())?,
            serde_json::to_string(clip_id)?,
            focal_mm,
            serde_json::to_string(&out_json.to_string_lossy().to_string())?,
            serde_json::to_string(&blender_py.to_string_lossy().to_string())?,
        );
        let out = std::process::Command::new("python3").args(["-c", &py_code]).output()?;
        if !out.status.success() {
            return Err(anyhow!("3D camera solve failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let parsed: Value = serde_json::from_slice(&out.stdout)?;
        Ok(tool_ok(
            format!("Solved 3D camera ({} frames, {:.1}mm) -> {} + Blender script {}", parsed["frame_count"], focal_mm, out_json.display(), blender_py.display()),
            json!({ "cam3d_path": out_json.to_string_lossy(), "blender_script_path": blender_py.to_string_lossy(), "frame_count": parsed["frame_count"] }),
            None,
        ))
    }

    fn tool_apply_speed_ramp(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let preset = args.get("preset").and_then(|v| v.as_str()).unwrap_or("montage_drop_dip");
        let optical_flow = args.get("optical_flow").and_then(|v| v.as_bool()).unwrap_or(true);
        let mb_strength = args.get("motion_blur_strength").and_then(|v| v.as_f64()).unwrap_or(0.65) as f32;

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Apply speed ramp {preset}"), |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            let dur = clip.source_range.duration.to_seconds().max(0.5);
            let mut remap = if let Some(kfs) = args.get("keyframes").and_then(|v| v.as_array()) {
                let pts: Vec<TimeRemapPoint> = kfs
                    .iter()
                    .map(|k| TimeRemapPoint {
                        time_s: k.get("time_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        speed: k.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                    })
                    .collect();
                TimeRemapTrack {
                    enabled: true,
                    optical_flow,
                    motion_blur_strength: mb_strength,
                    preset: "custom".to_string(),
                    points: pts,
                }
            } else {
                TimeRemapTrack::from_preset(preset, dur, optical_flow)
            };
            remap.motion_blur_strength = mb_strength;
            clip.time_remap = Some(remap);
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Applied '{preset}' speed ramp (optical_flow={optical_flow}, motion_blur={mb_strength:.2}) on clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "preset": preset, "optical_flow": optical_flow }),
            None,
        ))
    }

    fn tool_isolate_voice(&self, branch: &str, args: &Value) -> Result<Value> {
        let bus_id = args.get("bus_id").and_then(|v| v.as_str()).unwrap_or("bus_dialogue");
        let att_db = args.get("attenuation_db").and_then(|v| v.as_f64()).unwrap_or(25.0) as f32;
        let gate_db = args.get("pause_gate_db").and_then(|v| v.as_f64()).unwrap_or(20.0) as f32;
        let mix = args.get("dry_wet_mix").and_then(|v| v.as_f64()).unwrap_or(0.92) as f32;

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Enable voice isolation on {bus_id}"), |proj| {
            let bus = proj.audio_buses.get_mut(bus_id).ok_or_else(|| anyhow!("Bus '{bus_id}' not found"))?;
            bus.voice_iso_enabled = true;
            bus.voice_iso_attenuation_db = att_db;
            bus.voice_iso_pause_gate_db = gate_db;
            bus.voice_iso_dry_wet = mix;
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Enabled native Rust 48 kHz Voice Isolation on '{bus_id}' (att={att_db:.1}dB, pause_gate={gate_db:.1}dB, mix={mix:.2}) ({})", handle.handle),
            json!({ "state_handle": handle.handle, "bus_id": bus_id, "attenuation_db": att_db }),
            None,
        ))
    }

    fn tool_match_dialogue(&self, branch: &str, args: &Value) -> Result<Value> {
        let bus_id = args.get("bus_id").and_then(|v| v.as_str()).unwrap_or("bus_dialogue");
        let ref_clip = args.get("reference_clip_id").and_then(|v| v.as_str()).map(String::from);
        let strength = args.get("strength").and_then(|v| v.as_f64()).unwrap_or(0.75) as f32;
        let room_tone = args.get("fill_room_tone").and_then(|v| v.as_bool()).unwrap_or(true);

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Enable 32-band dialogue match on {bus_id}"), |proj| {
            let bus = proj.audio_buses.get_mut(bus_id).ok_or_else(|| anyhow!("Bus '{bus_id}' not found"))?;
            bus.dialogue_match_ref_clip_id = ref_clip.clone();
            bus.dialogue_match_strength = strength;
            bus.dialogue_match_room_tone = room_tone;
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Enabled 32-band LTAS Dialogue Match + room-tone continuity on '{bus_id}' (strength={strength:.2}, room_tone={room_tone}) ({})", handle.handle),
            json!({ "state_handle": handle.handle, "bus_id": bus_id, "strength": strength, "fill_room_tone": room_tone }),
            None,
        ))
    }

    fn tool_insert_sfx_cue(&self, branch: &str, args: &Value) -> Result<Value> {
        let cue_kind = args["cue_kind"].as_str().ok_or_else(|| anyhow!("Missing cue_kind"))?;
        let target_time_s = args["target_time_s"].as_f64().ok_or_else(|| anyhow!("Missing target_time_s"))?;
        let dur_s = args.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.65);
        let gain_db = args.get("gain_db").and_then(|v| v.as_f64()).unwrap_or(-4.0) as f32;

        let db_path = default_sfx_db_path();
        let sfx_out = self.work_dir.join("sfx_cache");
        let entry = resolve_or_synthesize_sfx(&db_path, cue_kind, dur_s, &sfx_out)?;
        // Peak-frame alignment: place clip start so its peak transient lands EXACTLY on target_time_s!
        let aligned_start_s = (target_time_s - entry.peak_offset_s).max(0.0);
        let asset = probe_media(Path::new(&entry.file_path), false)?;
        let asset_id = asset.id.clone();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Insert SFX {cue_kind} @ {target_time_s:.2}s"), |proj| {
            let fps = proj.fps.max(24.0);
            proj.media_assets.insert(asset_id.clone(), asset.clone());
            if let Some(track) = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::MusicStem || t.kind == TrackKind::Audio) {
                let mut clip = Clip::new(
                    format!("SFX: {}", entry.name),
                    asset_id.clone(),
                    TimeRange::from_seconds(0.0, entry.duration_s, fps),
                    RationalTime::from_seconds(aligned_start_s, fps),
                    "bus_music",
                );
                clip.audio_gain_db = gain_db;
                track.items.push(TimelineItem::Clip(clip));
            }
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Inserted peak-aligned SFX '{}' (procedural={}) @ {:.3}s (peak={:.3}s -> target={:.3}s) ({})", entry.name, entry.is_procedural, aligned_start_s, entry.peak_offset_s, target_time_s, handle.handle),
            json!({ "state_handle": handle.handle, "sfx": entry, "aligned_start_s": aligned_start_s }),
            None,
        ))
    }

    fn tool_stabilize_clip(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let smoothness = args.get("smoothness").and_then(|v| v.as_f64()).unwrap_or(0.70) as f32;
        let max_crop = args.get("max_crop_pct").and_then(|v| v.as_f64()).unwrap_or(0.12) as f32;
        let td_strength = args.get("temporal_denoise_strength").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;

        let (src_vid, in_s, dur_s, w, h) = {
            let store = self.store.lock().unwrap();
            let proj = store.get_project(branch)?;
            let clip = proj.find_clip(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            let asset = proj.media_assets.get(&clip.media_asset_id).ok_or_else(|| anyhow!("Asset not found"))?;
            (
                PathBuf::from(&asset.source_path),
                clip.source_range.start_time.to_seconds(),
                clip.source_range.duration.to_seconds(),
                proj.width,
                proj.height,
            )
        };

        let rep = analyze_and_stabilize_clip(&src_vid, in_s, dur_s, smoothness, max_crop, w, h)?;
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Stabilize clip {clip_id}"), |proj| {
            let clip = proj.find_clip_mut(clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            clip.animated_transform = rep.transform.clone();
            if td_strength > 0.005 {
                clip.vfx_dag.temporal_denoise_strength = td_strength;
            }
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Stabilized clip {clip_id} ({} proxy frames, max_jitter={:.1}px, adaptive_scale={:.3}x, temporal_denoise={:.2}) ({})", rep.frames_analyzed, rep.max_jitter_px, rep.adaptive_scale, td_strength, handle.handle),
            json!({ "state_handle": handle.handle, "frames_analyzed": rep.frames_analyzed, "max_jitter_px": rep.max_jitter_px, "adaptive_scale": rep.adaptive_scale }),
            None,
        ))
    }

    fn tool_rag_ingest(&self, args: &Value) -> Result<Value> {
        let sources: Vec<String> = args["sources"]
            .as_array()
            .ok_or_else(|| anyhow!("Missing sources array"))?
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        let niche = args.get("niche_tag").and_then(|v| v.as_str()).unwrap_or("viral_reel");
        let db_path = default_rag_db_path();
        let script = Self::repo_root_dir().join("tools/reel_harvester/harvester.py");

        let mut cmd = std::process::Command::new("python3");
        cmd.arg(&script)
            .arg("--niche")
            .arg(niche)
            .arg("--db")
            .arg(&db_path);
        for s in &sources {
            cmd.arg(s);
        }
        let out = cmd.output()?;
        if !out.status.success() {
            return Err(anyhow!("harvester.py failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let parsed: Value = serde_json::from_slice(&out.stdout)?;
        Ok(tool_ok(
            format!("Ingested {} viral edit blueprints into {} (skipped {} duplicates)", parsed["ingested_count"], db_path.display(), parsed["skipped_duplicates"]),
            parsed,
            None,
        ))
    }

    fn tool_rag_search(&self, args: &Value) -> Result<Value> {
        let query = args["query"].as_str().ok_or_else(|| anyhow!("Missing query"))?;
        let clip_count = args.get("clip_count").and_then(|v| v.as_u64()).map(|v| v as usize);
        let target_bpm = args.get("target_bpm").and_then(|v| v.as_f64());
        let top_k = args.get("top_k").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
        let db_path = default_rag_db_path();
        let hits = search_blueprints(&db_path, query, clip_count, target_bpm, top_k)?;
        let summary = hits
            .iter()
            .map(|h| format!("{} (score={:.2}, {:.0} BPM, {} cuts)", h.blueprint.blueprint_id, h.score, h.blueprint.audio_profile.bpm, h.blueprint.pacing_timeline.len()))
            .collect::<Vec<_>>()
            .join("; ");
        Ok(tool_ok(
            format!("Top {} Viral Edit RAG matches for '{}': {}", hits.len(), query, summary),
            json!({ "db_path": db_path.to_string_lossy(), "hits": hits }),
            None,
        ))
    }

    fn tool_apply_rag_blueprint(&self, branch: &str, args: &Value) -> Result<Value> {
        let bp_id = args["blueprint_id"].as_str().ok_or_else(|| anyhow!("Missing blueprint_id"))?;
        let db_path = default_rag_db_path();
        let bp = get_blueprint_by_id(&db_path, bp_id)?
            .ok_or_else(|| anyhow!("Blueprint '{bp_id}' not found in {}", db_path.display()))?;

        let requested_ids: Vec<String> = args
            .get("clip_ids")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();

        let mut shots_applied = 0usize;
        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Apply Viral RAG Blueprint {bp_id}"), |proj| {
            let fps = proj.fps.max(24.0);
            if let Some(v1) = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::Video) {
                let mut cursor_s = 0.0_f64;
                let mut shot_idx = 0usize;
                for item in &mut v1.items {
                    let TimelineItem::Clip(clip) = item else { continue; };
                    if !requested_ids.is_empty() && !requested_ids.contains(&clip.id) {
                        continue;
                    }
                    let shot = &bp.pacing_timeline[shot_idx % bp.pacing_timeline.len().max(1)];
                    let dur = shot.duration_s.min(clip.source_range.duration.to_seconds()).max(0.4);
                    clip.source_range.duration = RationalTime::from_seconds(dur, fps);
                    clip.timeline_start = RationalTime::from_seconds(cursor_s, fps);

                    // Apply blueprint camera motion
                    clip.animated_transform = match shot.camera_motion.as_str() {
                        "spring_zoom_punch" => AnimatedTransform::spring_zoom_punch(1.11, (dur * 0.6).min(0.6)),
                        "punch_in_hold" => AnimatedTransform::handheld_drift(1.13, 0.8, dur),
                        _ => AnimatedTransform::handheld_drift(1.05, 0.85, dur),
                    };

                    // Apply blueprint speed ramp if specified
                    if let Some(sr_preset) = &shot.speed_ramp_preset {
                        clip.time_remap = Some(TimeRemapTrack::from_preset(sr_preset, dur, true));
                    }

                    // Apply blueprint GPU transition
                    if shot.transition_in != "cut" {
                        clip.transition_in = Some(ClipTransition {
                            kind: parse_transition_kind(&shot.transition_in),
                            duration_s: (dur * 0.30).min(0.32),
                        });
                    }

                    // Apply blueprint Color DNA node
                    let mut node = ColorNode::primary_default(format!("RAG DNA: {}", bp.title));
                    node.temperature_k = bp.color_dna.estimated_temp_k;
                    node.contrast = (bp.color_dna.contrast_ratio / 4.5).clamp(1.02, 1.34);
                    node.saturation = bp.color_dna.avg_saturation.clamp(0.8, 1.35);
                    node.lift = [bp.color_dna.shadow_lift; 3];
                    clip.color_dag.nodes.push(node);

                    cursor_s += dur;
                    shot_idx += 1;
                    shots_applied += 1;
                }
            }
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Applied Viral Edit RAG Blueprint '{}' ({:.0} BPM) across {} clips ({})", bp.title, bp.audio_profile.bpm, shots_applied, handle.handle),
            json!({ "state_handle": handle.handle, "blueprint_id": bp_id, "shots_applied": shots_applied }),
            None,
        ))
    }

    fn tool_insert_generative_object(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let src_vid = self.resolve_clip_source_path(branch, clip_id)?;
        let in_s = args["in_s"].as_f64().unwrap_or(0.0);
        let out_s = args["out_s"].as_f64().unwrap_or(in_s + 2.5);
        let ref_img = args["reference_image"].as_str().ok_or_else(|| anyhow!("Missing reference_image"))?;
        let prompt = args["prompt"].as_str().ok_or_else(|| anyhow!("Missing prompt"))?;
        let mask_spec = args.get("mask_spec").cloned().unwrap_or_else(|| json!({ "mode": "bbox_norm", "bbox_norm": [0.35, 0.35, 0.30, 0.30] }));
        let adapter = args.get("adapter").and_then(|v| v.as_str()).unwrap_or("wan21_vace");
        let model_tier = args.get("model_tier").and_then(|v| v.as_str()).unwrap_or("1.3b_t4_fast");
        let endpoint = args.get("worker_endpoint").and_then(|v| v.as_str()).unwrap_or("");

        let py_dir = Self::repo_root_dir().join("sidecar/neural/tasks");
        let vace_work = self.work_dir.join("vace");
        let py_code = format!(
            "import sys, json; sys.path.insert(0, {}); from vace_client import run_vace_insertion; res = run_vace_insertion({}, {}, {:.3}, {:.3}, {}, {}, {}, {}, {}, {}, {}); print(json.dumps(res))",
            serde_json::to_string(&py_dir.to_string_lossy().to_string())?,
            serde_json::to_string(&src_vid.to_string_lossy().to_string())?,
            serde_json::to_string(clip_id)?,
            in_s,
            out_s,
            serde_json::to_string(ref_img)?,
            serde_json::to_string(&mask_spec)?,
            serde_json::to_string(prompt)?,
            serde_json::to_string(adapter)?,
            serde_json::to_string(model_tier)?,
            serde_json::to_string(endpoint)?,
            serde_json::to_string(&vace_work.to_string_lossy().to_string())?,
        );
        let out = std::process::Command::new("python3").args(["-c", &py_code]).output()?;
        if !out.status.success() {
            return Err(anyhow!("vace_client.py failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let job: Value = serde_json::from_slice(&out.stdout)?;
        let out_mp4 = job["output_layers"]["composited_mp4"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing composited_mp4 in VACE job result"))?
            .to_string();
        let exp_comp = job["boundary_match"]["exposure_comp_stops"].as_f64().unwrap_or(0.0) as f32;
        let asset = probe_media(Path::new(&out_mp4), false)?;
        let asset_id = asset.id.clone();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Splice Tier-3 {adapter} insertion"), |proj| {
            let fps = proj.fps.max(24.0);
            proj.media_assets.insert(asset_id.clone(), asset.clone());
            if let Some(clip) = proj.find_clip_mut(clip_id) {
                clip.media_asset_id = asset_id.clone();
                clip.source_range = TimeRange::from_seconds(0.0, (out_s - in_s).max(0.3), fps);
                if exp_comp.abs() > 0.01 {
                    let mut bn = ColorNode::primary_default("VACE Boundary Exposure Match");
                    bn.exposure_stops = exp_comp;
                    clip.color_dag.nodes.push(bn);
                }
            }
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Completed Tier-3 '{adapter}' object insertion [{in_s:.2}s..{out_s:.2}s] (remote_gpu={}, boundary_exp={exp_comp:+.2} stops) -> {} ({})", job["used_remote_gpu"], out_mp4, handle.handle),
            json!({ "state_handle": handle.handle, "job": job }),
            None,
        ))
    }

    async fn tool_track_mask(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("video");

        // Resolve source video path for native Apple Neural Engine per-frame video matting
        let src_video_opt: Option<PathBuf> = {
            let store = self.store.lock().unwrap();
            let proj = store.get_project(branch)?;
            proj.find_clip(clip_id)
                .and_then(|c| proj.media_assets.get(&c.media_asset_id))
                .map(|a| PathBuf::from(&a.source_path))
                .filter(|p| p.exists())
        };

        let mut backend_used = "sidecar";
        let mask_id: String = if mode == "video" && cfg!(target_os = "macos") {
            if let Some(src_vid) = src_video_opt {
                // Content-addressed cache key by source path + file size so shared clips reuse masks instantly
                let meta_len = std::fs::metadata(&src_vid).map(|m| m.len()).unwrap_or(0);
                let mut hash: u64 = 14695981039346656037;
                for b in format!("{}:{meta_len}", src_vid.display()).bytes() {
                    hash ^= b as u64;
                    hash = hash.wrapping_mul(1099511628211);
                }
                let mask_mp4 = self.work_dir.join(format!("ane_mask_{hash:016x}.mp4"));
                if mask_mp4.exists() {
                    backend_used = "apple_neural_engine_cached";
                    mask_mp4.to_string_lossy().to_string()
                } else {
                    match generate_video_person_mask(&src_vid, &mask_mp4) {
                        Ok(p) => {
                            backend_used = "apple_neural_engine_video";
                            p.to_string_lossy().to_string()
                        }
                        Err(_) => {
                            // Fallback to single-frame image matte on ANE
                            let (img, _) = self.resolve_frame_and_clip(branch, args)?;
                            let frame_path = self.work_dir.join(format!("mask_src_{clip_id}.png"));
                            let mask_out = self.work_dir.join(format!("mask_{clip_id}.png"));
                            img.save(&frame_path)?;
                            if generate_image_person_mask(&frame_path, &mask_out).is_ok() {
                                backend_used = "apple_neural_engine_image";
                            }
                            mask_out.to_string_lossy().to_string()
                        }
                    }
                }
            } else {
                let (img, _) = self.resolve_frame_and_clip(branch, args)?;
                let frame_path = self.work_dir.join(format!("mask_src_{clip_id}.png"));
                let mask_out = self.work_dir.join(format!("mask_{clip_id}.png"));
                img.save(&frame_path)?;
                let _ = generate_image_person_mask(&frame_path, &mask_out);
                backend_used = "apple_neural_engine_image";
                mask_out.to_string_lossy().to_string()
            }
        } else {
            let (img, _) = self.resolve_frame_and_clip(branch, args)?;
            let frame_path = self.work_dir.join(format!("mask_src_{clip_id}.png"));
            let mask_out = self.work_dir.join(format!("mask_{clip_id}.png"));
            img.save(&frame_path)?;
            if cfg!(target_os = "macos") && generate_image_person_mask(&frame_path, &mask_out).is_ok() {
                backend_used = "apple_neural_engine_image";
            } else {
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
            }
            mask_out.to_string_lossy().to_string()
        };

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
            format!("Subject mask tracked via {backend_used} & attached to clip {clip_id} ({})", handle.handle),
            json!({ "state_handle": handle.handle, "mask_id": mask_id, "backend": backend_used }),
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

        // Full WYSIWYG Metal/wgpu frame-by-frame multi-track render + spectral-ducked audio mix
        let opts = TimelineExportOptions::from_project(&proj, use_10bit);
        let stats = render_timeline_to_mp4(&proj, &self.gpu, &out_path, &opts)?;

        Ok(tool_ok(
            format!(
                "Exported WYSIWYG GPU master '{}' ({}x{}, {} frames, encoder={}, 10-bit={}) + OTIO bundle '{}'",
                out_path.display(),
                stats.width,
                stats.height,
                stats.total_frames,
                stats.encoder_used,
                use_10bit,
                otio_path.display()
            ),
            json!({
                "output_path": out_path,
                "otio_path": otio_path,
                "frames": stats.total_frames,
                "encoder": stats.encoder_used,
                "audio_gain_applied_db": stats.audio_gain_applied_db,
                "stage_timings": stats.stage_timings,
                "qc": qc
            }),
            None,
        ))
    }

    // -------------------------------------------------------------------------
    // v1.4.0 AR/HUD Compositor & Pro VFX MCP Tools (38 -> 45 Live Tools)
    // -------------------------------------------------------------------------

    fn tool_detect_hand_and_face_landmarks(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let src_vid = self.resolve_clip_source_path(branch, clip_id)?;
        let detect_hands = args.get("detect_hands").and_then(|v| v.as_bool()).unwrap_or(true);
        let detect_face = args.get("detect_face").and_then(|v| v.as_bool()).unwrap_or(true);
        let beta = args.get("smoothing_beta").and_then(|v| v.as_f64()).unwrap_or(0.05) as f32;
        let out_json = self.work_dir.join(format!(
            "landmarks_{}.landmarks.json",
            &clip_id[..clip_id.len().min(8)]
        ));
        let parsed = detect_hand_and_face_landmarks(&src_vid, &out_json, detect_hands, detect_face, beta)?;
        Ok(tool_ok(
            format!(
                "Detected Apple Vision ANE hand/face landmarks ({} frames, {} events) -> {}",
                parsed["frame_count"],
                parsed["events"].as_array().map(|a| a.len()).unwrap_or(0),
                out_json.display()
            ),
            json!({
                "landmarks_path": out_json.to_string_lossy(),
                "frame_count": parsed["frame_count"],
                "active_hand_frames": parsed["active_hand_frames"],
                "hand_confidence_ge_070_ratio": parsed["hand_confidence_ge_070_ratio"],
                "events": parsed["events"]
            }),
            None,
        ))
    }

    fn tool_extract_foreground_matte(&self, branch: &str, args: &Value) -> Result<Value> {
        let clip_id = args["clip_id"].as_str().ok_or_else(|| anyhow!("Missing clip_id"))?;
        let src_vid = self.resolve_clip_source_path(branch, clip_id)?;
        let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("person_accurate");
        let attach = args.get("attach_to_clip").and_then(|v| v.as_bool()).unwrap_or(true);
        let out_mp4 = self.work_dir.join(format!(
            "matte_{}_{}.mp4",
            mode,
            &clip_id[..clip_id.len().min(8)]
        ));
        let summary = extract_foreground_matte(&src_vid, &out_mp4, mode)?;
        let mask_path_str = out_mp4.to_string_lossy().to_string();
        if attach {
            let mut store = self.store.lock().unwrap();
            let _ = store.mutate_branch(branch, format!("Attach {mode} foreground matte"), |proj| {
                if let Some(c) = proj.find_clip_mut(clip_id) {
                    c.vfx_dag.subject_mask_id = Some(mask_path_str.clone());
                }
                Ok(())
            });
        }
        Ok(tool_ok(
            format!("Extracted Apple Neural Engine '{mode}' matte -> {mask_path_str} ({summary})"),
            json!({ "matte_path": mask_path_str, "mode": mode, "telemetry": summary }),
            None,
        ))
    }

    fn tool_upsert_video_layer(&self, branch: &str, args: &Value) -> Result<Value> {
        let media_path = args["media_path"].as_str().ok_or_else(|| anyhow!("Missing media_path"))?.to_string();
        let in_s = args["in_s"].as_f64().ok_or_else(|| anyhow!("Missing in_s"))?;
        let out_s = args["out_s"].as_f64().ok_or_else(|| anyhow!("Missing out_s"))?;
        let track_index = args.get("track_index").and_then(|v| v.as_i64()).unwrap_or(2) as i32;
        let z_index = args.get("z_index").and_then(|v| v.as_i64()).unwrap_or(track_index as i64) as i32;
        let opacity = args.get("opacity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let invert_matte = args.get("invert_matte").and_then(|v| v.as_bool()).unwrap_or(false);
        let light_wrap_strength = args.get("light_wrap_strength").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let matte_path = args.get("matte_path").and_then(|v| v.as_str()).map(String::from);
        let blend_mode = match args.get("blend_mode").and_then(|v| v.as_str()).unwrap_or("normal") {
            "screen" => BlendMode::Screen,
            "add" => BlendMode::Add,
            "multiply" => BlendMode::Multiply,
            "overlay" => BlendMode::Overlay,
            _ => BlendMode::Normal,
        };
        let layer_id = args
            .get("layer_id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("layer_{}", &Uuid::new_v4().to_string()[..8]));

        let mut store = self.store.lock().unwrap();
        let lid_ret = layer_id.clone();
        let handle = store.mutate_branch(branch, format!("Upsert video layer {layer_id}"), |proj| {
            let existing_3d = proj
                .video_layers
                .iter()
                .find(|l| l.id == layer_id)
                .and_then(|l| l.transform_3d.clone());
            proj.video_layers.retain(|l| l.id != layer_id);
            proj.video_layers.push(VideoLayerSpec {
                id: layer_id.clone(),
                track_index,
                z_index,
                media_path: media_path.clone(),
                in_s,
                out_s,
                blend_mode,
                opacity,
                matte_path: matte_path.clone(),
                invert_matte,
                light_wrap_strength,
                transform_3d: existing_3d,
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Upserted multi-track layer '{lid_ret}' (z={z_index}, {in_s:.2}s..{out_s:.2}s, mode={blend_mode:?}) ({})", handle.handle),
            json!({ "layer_id": lid_ret, "state_handle": handle.handle, "z_index": z_index }),
            None,
        ))
    }

    fn tool_set_layer_3d_transform(&self, branch: &str, args: &Value) -> Result<Value> {
        let layer_id = args["layer_id"].as_str().ok_or_else(|| anyhow!("Missing layer_id"))?;
        let fov_deg = args.get("fov_deg").and_then(|v| v.as_f64()).unwrap_or(50.0) as f32;
        let frosted_glass = args.get("frosted_glass").and_then(|v| v.as_bool()).unwrap_or(false);
        let glass_radius_px = args.get("glass_radius_px").and_then(|v| v.as_f64()).unwrap_or(28.0) as f32;
        let refraction_px = args.get("refraction_px").and_then(|v| v.as_f64()).unwrap_or(1.5) as f32;
        let motion_blur_shutter = args.get("motion_blur_shutter").and_then(|v| v.as_f64()).unwrap_or(0.5) as f32;
        let glass_tint = args
            .get("glass_tint")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 4)
            .map(|a| [
                a[0].as_f64().unwrap_or(0.82) as f32,
                a[1].as_f64().unwrap_or(0.90) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
                a[3].as_f64().unwrap_or(0.18) as f32,
            ])
            .unwrap_or([0.82, 0.90, 1.0, 0.18]);

        let mut keyframes = Vec::new();
        if let Some(arr) = args.get("keyframes_3d").and_then(|v| v.as_array()) {
            for k in arr {
                keyframes.push(Transform3DKeyframe {
                    time_s: k.get("time_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    x: k.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    y: k.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    z: k.get("z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    rx_deg: k.get("rx_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    ry_deg: k.get("ry_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    rz_deg: k.get("rz_deg").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    sx: k.get("sx").and_then(|v| v.as_f64()).unwrap_or(0.6) as f32,
                    sy: k.get("sy").and_then(|v| v.as_f64()).unwrap_or(0.6) as f32,
                    opacity: k.get("opacity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                });
            }
        }
        keyframes.sort_by(|a, b| a.time_s.partial_cmp(&b.time_s).unwrap_or(std::cmp::Ordering::Equal));
        let kf_count = keyframes.len();

        let mut store = self.store.lock().unwrap();
        let handle = store.mutate_branch(branch, format!("Set 3D transform on {layer_id}"), |proj| {
            let layer = proj
                .video_layers
                .iter_mut()
                .find(|l| l.id == layer_id)
                .ok_or_else(|| anyhow!("Video layer '{layer_id}' not found"))?;
            layer.transform_3d = Some(Layer3DTransform {
                enabled: true,
                fov_deg,
                frosted_glass,
                glass_tint,
                glass_radius_px,
                refraction_px,
                motion_blur_shutter,
                keyframes,
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Configured 3D perspective transform ({kf_count} keyframes, frosted_glass={frosted_glass}, fov={fov_deg}°) on layer '{layer_id}' ({})", handle.handle),
            json!({ "layer_id": layer_id, "keyframes": kf_count, "frosted_glass": frosted_glass, "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_render_html_ui_sequence(&self, args: &Value) -> Result<Value> {
        let tpl = args["html_template_or_path"]
            .as_str()
            .ok_or_else(|| anyhow!("Missing html_template_or_path"))?;
        let w = args.get("width").and_then(|v| v.as_u64()).unwrap_or(960);
        let h = args.get("height").and_then(|v| v.as_u64()).unwrap_or(540);
        let fps = args.get("fps").and_then(|v| v.as_f64()).unwrap_or(30.0);
        let dur = args.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(2.0);
        let params = args.get("params_json").cloned().unwrap_or_else(|| json!({}));
        let script = Self::repo_root_dir().join("sidecar/graphics/html_ui_renderer.py");

        let out = std::process::Command::new("python3")
            .args([
                script.to_str().unwrap_or(""),
                "--template", tpl,
                "--width", &w.to_string(),
                "--height", &h.to_string(),
                "--fps", &format!("{fps:.3}"),
                "--duration", &format!("{dur:.3}"),
                "--params", &serde_json::to_string(&params)?,
            ])
            .output()?;
        if !out.status.success() {
            return Err(anyhow!("html_ui_renderer.py failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        let parsed: Value = serde_json::from_slice(&out.stdout)?;
        Ok(tool_ok(
            format!(
                "Rendered transparent HTML5/CSS3/SVG UI sequence ({} frames @ {}x{}, status={}) -> {}",
                parsed["frame_count"], w, h, parsed["status"], parsed["sequence_dir"]
            ),
            parsed,
            None,
        ))
    }

    fn tool_add_ar_shader_fx(&self, branch: &str, args: &Value) -> Result<Value> {
        let fx_str = args["fx_type"].as_str().ok_or_else(|| anyhow!("Missing fx_type"))?;
        let kind = match fx_str {
            "saber_outline" => ArShaderFxKind::SaberOutline,
            "fractal_lightning" => ArShaderFxKind::FractalLightning,
            "radial_zoom_blur" => ArShaderFxKind::RadialZoomBlur,
            "emissive_bloom" => ArShaderFxKind::EmissiveBloom,
            "pupil_glow" => ArShaderFxKind::PupilGlow,
            "timeline_tunnel" => ArShaderFxKind::TimelineTunnel,
            other => return Err(anyhow!("Unsupported fx_type: {other}")),
        };
        let in_s = args["in_s"].as_f64().ok_or_else(|| anyhow!("Missing in_s"))?;
        let out_s = args["out_s"].as_f64().ok_or_else(|| anyhow!("Missing out_s"))?;
        let target_id = args.get("target_id").and_then(|v| v.as_str()).unwrap_or("main").to_string();
        let params = args.get("params_json").cloned().unwrap_or_else(|| json!({}));
        let bindings = args.get("bindings").cloned().unwrap_or_else(|| json!({}));
        let fx_id = format!("arfx_{}", &Uuid::new_v4().to_string()[..8]);

        let mut store = self.store.lock().unwrap();
        let ret_id = fx_id.clone();
        let handle = store.mutate_branch(branch, format!("Add AR VFX shader {fx_str}"), |proj| {
            proj.ar_shader_fx.push(ArShaderFxSpec {
                id: fx_id.clone(),
                enabled: true,
                target_id: target_id.clone(),
                kind,
                in_s,
                out_s,
                params: params.clone(),
                bindings: bindings.clone(),
            });
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Attached Pro AR/VFX GPU shader '{fx_str}' ({in_s:.2}s..{out_s:.2}s) -> {ret_id} ({})", handle.handle),
            json!({ "fx_id": ret_id, "fx_type": fx_str, "state_handle": handle.handle }),
            None,
        ))
    }

    fn tool_trigger_sfx_from_events(&self, branch: &str, args: &Value) -> Result<Value> {
        let gain_db = args.get("gain_db").and_then(|v| v.as_f64()).unwrap_or(-6.0) as f32;
        let offset_s = args.get("time_offset_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ev_map = args.get("event_to_sfx_map");

        let events: Vec<Value> = if let Some(path_s) = args["events_source"].as_str() {
            let txt = std::fs::read_to_string(path_s)?;
            let v: Value = serde_json::from_str(&txt)?;
            v.get("events")
                .and_then(|e| e.as_array())
                .cloned()
                .or_else(|| v.as_array().cloned())
                .unwrap_or_default()
        } else if let Some(arr) = args["events_source"].as_array() {
            arr.clone()
        } else {
            return Err(anyhow!("events_source must be a .landmarks.json path or array of events"));
        };

        let db_path = default_sfx_db_path();
        let sfx_out_dir = self.work_dir.join("sfx");
        let mut inserted = Vec::new();
        let mut store = self.store.lock().unwrap();

        let handle = store.mutate_branch(branch, "Trigger tactile SFX from events", |proj| {
            let fps = proj.fps;
            if !proj.audio_buses.contains_key("bus_sfx") {
                let mut bus = lumencut_scene::AudioBus::dialogue_default();
                bus.id = "bus_sfx".to_string();
                bus.name = "Tactile Foley & SFX".to_string();
                bus.gain_db = 0.0;
                proj.audio_buses.insert("bus_sfx".to_string(), bus);
            }
            let sfx_track_idx = if let Some(idx) = proj.timeline.tracks.iter().position(|t| t.name == "A3 SFX & Foley") {
                idx
            } else {
                proj.timeline.tracks.push(lumencut_scene::Track::new("A3 SFX & Foley", TrackKind::Audio));
                proj.timeline.tracks.len() - 1
            };

            for ev in &events {
                let ev_type = ev.get("type").and_then(|v| v.as_str()).unwrap_or("tap");
                let ev_t = ev.get("time_s").and_then(|v| v.as_f64()).unwrap_or(0.0) + offset_s;
                let default_cue = match ev_type {
                    "tap" => "ui_tap_glass",
                    "swipe_left" | "swipe_right" => "glass_whoosh",
                    "lightning" | "zap" => "electric_zap",
                    "saber" | "bloom" => "power_hum_bloom",
                    "whip" | "cut" => "whip_pan_whoosh",
                    _ => "sub_drop",
                };
                let cue_kind = ev_map
                    .and_then(|m| m.get(ev_type))
                    .and_then(|v| v.as_str())
                    .unwrap_or(default_cue);
                let dur = match cue_kind {
                    "ui_tap_glass" => 0.22,
                    "glass_whoosh" | "whip_pan_whoosh" => 0.45,
                    "electric_zap" => 0.85,
                    "power_hum_bloom" => 1.1,
                    _ => 0.55,
                };
                let entry = resolve_or_synthesize_sfx(&db_path, cue_kind, dur, &sfx_out_dir)?;
                let asset_id = format!("sfx_{}", &Uuid::new_v4().to_string()[..8]);
                proj.media_assets.insert(
                    asset_id.clone(),
                    lumencut_scene::MediaAsset {
                        id: asset_id.clone(),
                        name: entry.name.clone(),
                        source_path: entry.file_path.clone(),
                        proxy_path: None,
                        width: 0,
                        height: 0,
                        fps,
                        duration_s: entry.duration_s,
                        bit_depth: 16,
                        codec: "pcm_f32le".to_string(),
                        color_primaries: "none".to_string(),
                        has_audio: true,
                        is_reference: false,
                    },
                );
                let start_s = (ev_t - entry.peak_offset_s).max(0.0);
                let mut clip = Clip::new(
                    format!("SFX:{cue_kind}"),
                    asset_id,
                    TimeRange::from_seconds(0.0, entry.duration_s, fps),
                    RationalTime::from_seconds(start_s, fps),
                    "bus_sfx",
                );
                clip.audio_gain_db = gain_db;
                proj.timeline.tracks[sfx_track_idx].items.push(TimelineItem::Clip(clip));
                inserted.push(json!({ "event": ev_type, "cue": cue_kind, "time_s": ev_t, "start_s": start_s }));
            }
            Ok(())
        })?;
        Ok(tool_ok(
            format!("Triggered {} frame-locked tactile SFX cues on bus_sfx ({})", inserted.len(), handle.handle),
            json!({ "inserted_count": inserted.len(), "cues": inserted, "state_handle": handle.handle }),
            None,
        ))
    }
}

fn parse_transition_kind(s: &str) -> GpuTransitionKind {
    match s {
        "whip_pan" => GpuTransitionKind::WhipPan,
        "zoom_punch" => GpuTransitionKind::ZoomPunch,
        "cross_dissolve" => GpuTransitionKind::CrossDissolve,
        "paper_rip" => GpuTransitionKind::PaperRip,
        _ => GpuTransitionKind::FilmBurn,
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
