#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use anyhow::{anyhow, Result};
use base64::Engine;
use image::{Rgba, RgbaImage};
use lumencut_engine::{
    extract_frame_rgba, probe_media, render_timeline_to_mp4, run_qc_gate, GpuRenderer, QcReport,
    RenderViewMode, ScopesTelemetry, TimelineExportOptions,
};
use lumencut_mcp::{
    install_mcp_for_client, load_craft_skills, resolve_mcp_binary_path, CraftSkill,
    McpInstallResult, McpServer,
};
use lumencut_scene::{
    export_otio_json, BranchInfo, Clip, CrdtProjectStore, Project, RationalTime, TimeRange,
    TimelineItem, TrackKind, VirtualLight, VirtualLightKind,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, State};
use tauri_plugin_dialog::DialogExt;

struct StudioState {
    store: Arc<Mutex<CrdtProjectStore>>,
    gpu: Arc<GpuRenderer>,
    skills: Vec<CraftSkill>,
    _work_dir: PathBuf,
}

#[derive(Serialize)]
struct StudioSnapshot {
    active_branch: String,
    branches: Vec<BranchInfo>,
    project: Project,
    gpu_adapter: String,
    mcp_binary: String,
    mcp_http_url: String,
    skills: Vec<CraftSkill>,
}

#[derive(Serialize)]
struct PreviewFrameResponse {
    branch: String,
    compare_branch: String,
    after_data_url: String,
    before_data_url: String,
    scopes: ScopesTelemetry,
}

#[derive(Deserialize)]
struct GradeUpdateArgs {
    branch: String,
    clip_id: String,
    exposure_stops: f32,
    contrast: f32,
    temperature_k: f32,
    tint: f32,
    saturation: f32,
    highlight_rolloff: f32,
    #[serde(default)]
    cas_sharpen: f32,
    #[serde(default)]
    midtone_detail: f32,
    #[serde(default)]
    hue_shift_deg: f32,
    #[serde(default)]
    pw_enabled: bool,
    #[serde(default)]
    hsl_enabled: bool,
    #[serde(default)]
    hsl_hue_deg: f32,
}

#[derive(Deserialize)]
struct RelightUpdateArgs {
    branch: String,
    clip_id: String,
    enabled: bool,
    kind: String,
    x: f32,
    y: f32,
    z: f32,
    intensity: f32,
    color_kelvin: f32,
}

#[tauri::command]
fn studio_get_state(state: State<'_, StudioState>) -> std::result::Result<StudioSnapshot, String> {
    let store = state.store.lock().map_err(|e| e.to_string())?;
    let active_branch = store.active_branch().to_string();
    let project = store.get_project(&active_branch).map_err(|e| e.to_string())?;
    Ok(StudioSnapshot {
        active_branch,
        branches: store.list_branches(),
        project,
        gpu_adapter: state.gpu.adapter_name().to_string(),
        mcp_binary: resolve_mcp_binary_path().to_string_lossy().to_string(),
        mcp_http_url: "http://127.0.0.1:47290/mcp".to_string(),
        skills: state.skills.clone(),
    })
}

#[tauri::command]
fn studio_pick_and_import_media(
    app: AppHandle,
    state: State<'_, StudioState>,
    is_reference: bool,
) -> std::result::Result<Option<StudioSnapshot>, String> {
    let picked = app
        .dialog()
        .file()
        .set_title(if is_reference {
            "Select Reference Video (Instagram / TikTok / YouTube)"
        } else {
            "Import Video or Audio Footage"
        })
        .add_filter("Video / Audio", &["mp4", "mov", "mkv", "webm", "wav", "mp3", "m4v"])
        .blocking_pick_file();

    let Some(file_path) = picked else {
        return Ok(None);
    };
    let path_str = file_path
        .into_path()
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .to_string();
    let snap = studio_import_media(state, path_str, is_reference)?;
    Ok(Some(snap))
}

#[tauri::command]
fn studio_import_media(
    state: State<'_, StudioState>,
    path: String,
    is_reference: bool,
) -> std::result::Result<StudioSnapshot, String> {
    let asset = probe_media(Path::new(&path), is_reference).map_err(|e| e.to_string())?;

    // If reference video, extract the Style Blueprint (.style.json) immediately via Python analyzer
    let extracted_bp: Option<lumencut_scene::StyleBlueprint> = if is_reference {
        let styles_dir = state._work_dir.join("styles");
        let _ = std::fs::create_dir_all(&styles_dir);
        let path_py = serde_json::to_string(&path).map_err(|e| e.to_string())?;
        let dir_py = serde_json::to_string(&styles_dir.to_string_lossy().to_string())
            .map_err(|e| e.to_string())?;
        let py_code = format!(
            "import json; from tasks.style_blueprint import extract_style_blueprint; print(json.dumps(extract_style_blueprint({path_py}, {dir_py}, None)))"
        );
        let out = std::process::Command::new("uv")
            .args(["run", "python", "-c", &py_code])
            .current_dir("/Users/eric/lumencut/sidecar/neural")
            .output()
            .map_err(|e| format!("Failed to run style blueprint analyzer: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Reference analysis failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let bp: lumencut_scene::StyleBlueprint =
            serde_json::from_slice(&out.stdout).map_err(|e| format!("Parse blueprint error: {e}"))?;
        Some(bp)
    } else {
        None
    };

    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    let branch = store.active_branch().to_string();
    store
        .mutate_branch(&branch, format!("Import {}", asset.name), |proj| {
            let aid = asset.id.clone();
            let aname = asset.name.clone();
            let fps = asset.fps.max(24.0);
            let dur = asset.duration_s.max(1.0 / fps);
            proj.media_assets.insert(aid.clone(), asset.clone());
            if let Some(bp) = extracted_bp.clone() {
                proj.style_blueprints.insert(bp.id.clone(), bp);
            }
            if !is_reference {
                if let Some(track) = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::Video) {
                    let start_s = track
                        .items
                        .iter()
                        .filter_map(|i| match i {
                            TimelineItem::Clip(c) => Some(c.timeline_end_s()),
                            _ => None,
                        })
                        .fold(0.0_f64, f64::max);
                    let clip = Clip::new(
                        aname,
                        aid,
                        TimeRange::from_seconds(0.0, dur, fps),
                        RationalTime::from_seconds(start_s, fps),
                        "bus_dialogue",
                    );
                    proj.selected_clip_id = Some(clip.id.clone());
                    track.items.push(TimelineItem::Clip(clip));
                }
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_add_template(
    state: State<'_, StudioState>,
    branch: String,
    clip_id: String,
    template_id: String,
    text: String,
) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    store
        .mutate_branch(&branch, format!("Add template {template_id}"), |proj| {
            let sz = proj.safe_zone;
            let clip = proj.find_clip_mut(&clip_id).ok_or_else(|| anyhow!("Clip not found"))?;
            let layer = lumencut_scene::instantiate_motion_template(
                &template_id,
                &text,
                clip.timeline_start.to_seconds(),
                clip.source_range.duration.to_seconds().min(8.0),
                None,
                sz,
            )
            .ok_or_else(|| anyhow!("Unknown template {template_id}"))?;
            clip.vfx_dag.graphic_layers.push(layer);
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_apply_style(
    state: State<'_, StudioState>,
    branch: String,
    style_id: String,
    clip_id: String,
) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    store
        .mutate_branch(&branch, format!("Apply style {style_id}"), |proj| {
            let bp = proj
                .style_blueprints
                .get(&style_id)
                .ok_or_else(|| anyhow!("Style blueprint '{style_id}' not found"))?
                .clone();
            let clip = proj
                .find_clip_mut(&clip_id)
                .ok_or_else(|| anyhow!("Clip not found"))?;
            if clip.color_dag.nodes.is_empty() {
                clip.color_dag.nodes.push(lumencut_scene::ColorNode::primary_default("Primary Balance"));
            }
            let n = &mut clip.color_dag.nodes[0];
            n.temperature_k = bp.color.estimated_temp_k;
            n.contrast = (bp.color.contrast_ratio / 6.0).clamp(0.85, 1.35);
            n.saturation = (bp.color.avg_saturation * 2.1).clamp(0.75, 1.35);
            n.cdl_slope = bp.color.suggested_cdl_slope;
            n.cdl_offset = bp.color.suggested_cdl_offset;
            n.cdl_power = bp.color.suggested_cdl_power;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_pick_and_export_master(
    app: AppHandle,
    state: State<'_, StudioState>,
    branch: String,
    use_10bit: bool,
) -> std::result::Result<Option<String>, String> {
    let picked = app
        .dialog()
        .file()
        .set_title("Export 10-bit Master MP4")
        .set_file_name("lumencut_master_10bit.mp4")
        .add_filter("MP4 Video", &["mp4"])
        .blocking_save_file();
    let Some(target) = picked else {
        return Ok(None);
    };
    let out_str = target
        .into_path()
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .to_string();
    let msg = studio_export_master(state, branch, out_str, use_10bit)?;
    Ok(Some(msg))
}

#[tauri::command]
fn studio_render_preview(
    state: State<'_, StudioState>,
    branch: String,
    compare_branch: String,
    time_s: f64,
    view_mode: String,
) -> std::result::Result<PreviewFrameResponse, String> {
    let store = state.store.lock().map_err(|e| e.to_string())?;
    let proj_after = store.get_project(&branch).map_err(|e| e.to_string())?;
    let proj_before = store
        .get_project(&compare_branch)
        .unwrap_or_else(|_| proj_after.clone());
    drop(store);

    let (src_img, clip_after) = load_frame_for_project(&proj_after, time_s);
    let (_, clip_before) = load_frame_for_project(&proj_before, time_s);

    let mode = match view_mode.as_str() {
        "false_color" => RenderViewMode::FalseColor,
        "normals" => RenderViewMode::Normals,
        "raw" => RenderViewMode::Raw,
        _ => RenderViewMode::Graded,
    };

    let (dag_a, lights_a, vfx_a) = clip_after
        .map(|c| (c.color_dag, c.vfx_dag.relight_lights, c.vfx_dag.shader_fx))
        .unwrap_or_default();
    let (dag_b, lights_b, vfx_b) = clip_before
        .map(|c| (c.color_dag, c.vfx_dag.relight_lights, c.vfx_dag.shader_fx))
        .unwrap_or_default();

    let after_out = state
        .gpu
        .process_frame(&src_img, None, None, &dag_a, &lights_a, &vfx_a, mode, time_s as f32)
        .map_err(|e| e.to_string())?;
    let before_mode = if branch == compare_branch {
        RenderViewMode::Raw
    } else {
        RenderViewMode::Graded
    };
    let before_out = state
        .gpu
        .process_frame(&src_img, None, None, &dag_b, &lights_b, &vfx_b, before_mode, time_s as f32)
        .map_err(|e| e.to_string())?;

    let mut after_img = after_out.image;
    if let Some(c) = &proj_after
        .selected_clip_id
        .as_deref()
        .and_then(|id| proj_after.find_clip(id))
    {
        if !c.vfx_dag.graphic_layers.is_empty() {
            let _ = lumencut_engine::composite_graphic_layers(
                &mut after_img,
                None,
                &c.vfx_dag.graphic_layers,
                time_s,
            );
        }
    }

    Ok(PreviewFrameResponse {
        branch,
        compare_branch,
        after_data_url: format!("data:image/png;base64,{}", encode_png(&after_img).map_err(|e| e.to_string())?),
        before_data_url: format!("data:image/png;base64,{}", encode_png(&before_out.image).map_err(|e| e.to_string())?),
        scopes: after_out.scopes,
    })
}

#[tauri::command]
fn studio_update_grade(
    state: State<'_, StudioState>,
    args: GradeUpdateArgs,
) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    store
        .mutate_branch(&args.branch, "Update primary grade", |proj| {
            let clip = proj
                .find_clip_mut(&args.clip_id)
                .ok_or_else(|| anyhow!("Clip not found"))?;
            if clip.color_dag.nodes.is_empty() {
                clip.color_dag.nodes.push(lumencut_scene::ColorNode::primary_default("Primary Balance"));
            }
            let n = &mut clip.color_dag.nodes[0];
            n.exposure_stops = args.exposure_stops;
            n.contrast = args.contrast;
            n.temperature_k = args.temperature_k;
            n.tint = args.tint;
            n.saturation = args.saturation;
            n.highlight_rolloff = args.highlight_rolloff;
            n.cas_sharpen = args.cas_sharpen;
            n.midtone_detail = args.midtone_detail;
            n.hue_shift_deg = args.hue_shift_deg;
            n.power_window = if args.pw_enabled {
                Some(lumencut_scene::PowerWindow {
                    enabled: true,
                    shape: lumencut_scene::PowerWindowShape::Ellipse,
                    center_x: 0.50,
                    center_y: 0.44,
                    radius_x: 0.28,
                    radius_y: 0.34,
                    rotation_deg: 0.0,
                    feather: 0.25,
                    invert: false,
                })
            } else {
                None
            };
            n.hsl_qualifier = if args.hsl_enabled {
                Some(lumencut_scene::HslQualifier {
                    enabled: true,
                    hue_center_deg: args.hsl_hue_deg,
                    hue_width_deg: 32.0,
                    sat_min: 0.18,
                    sat_max: 1.0,
                    luma_min: 0.05,
                    luma_max: 0.95,
                    softness: 0.08,
                    invert: false,
                })
            } else {
                None
            };
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_update_relight(
    state: State<'_, StudioState>,
    args: RelightUpdateArgs,
) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    store
        .mutate_branch(&args.branch, "Update Tier-1 3D Relight", |proj| {
            let clip = proj
                .find_clip_mut(&args.clip_id)
                .ok_or_else(|| anyhow!("Clip not found"))?;
            if clip.vfx_dag.relight_lights.is_empty() {
                clip.vfx_dag.relight_lights.push(VirtualLight::key_light_default());
            }
            let l = &mut clip.vfx_dag.relight_lights[0];
            l.enabled = args.enabled;
            l.kind = match args.kind.as_str() {
                "directional" => VirtualLightKind::Directional,
                "spot" => VirtualLightKind::Spot,
                "rim" => VirtualLightKind::Rim,
                _ => VirtualLightKind::Point,
            };
            l.position = [args.x, args.y, args.z];
            l.intensity = args.intensity;
            l.color_kelvin = args.color_kelvin;
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_fork_branch(state: State<'_, StudioState>, new_branch: String) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    let current = store.active_branch().to_string();
    store.fork_branch(&current, &new_branch).map_err(|e| e.to_string())?;
    store.checkout(&new_branch).map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_checkout_branch(state: State<'_, StudioState>, branch: String) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    store.checkout(&branch).map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_merge_branch(state: State<'_, StudioState>, source_branch: String) -> std::result::Result<StudioSnapshot, String> {
    let mut store = state.store.lock().map_err(|e| e.to_string())?;
    store.merge_branch(&source_branch, "main").map_err(|e| e.to_string())?;
    store.checkout("main").map_err(|e| e.to_string())?;
    drop(store);
    studio_get_state(state)
}

#[tauri::command]
fn studio_run_qc(state: State<'_, StudioState>, branch: String) -> std::result::Result<QcReport, String> {
    let store = state.store.lock().map_err(|e| e.to_string())?;
    let proj = store.get_project(&branch).map_err(|e| e.to_string())?;
    drop(store);
    let (img, clip) = load_frame_for_project(&proj, proj.playhead_s);
    let (dag, lights, vfx) = clip
        .map(|c| (c.color_dag, c.vfx_dag.relight_lights, c.vfx_dag.shader_fx))
        .unwrap_or_default();
    let rendered = state
        .gpu
        .process_frame(&img, None, None, &dag, &lights, &vfx, RenderViewMode::Graded, 1.0)
        .map_err(|e| e.to_string())?;
    Ok(run_qc_gate(
        &branch,
        &proj,
        None,
        Some(rendered.scopes.highlight_clip_pct),
        Some(rendered.scopes.shadow_clip_pct),
    ))
}

#[tauri::command]
fn studio_install_mcp(client: String) -> std::result::Result<McpInstallResult, String> {
    install_mcp_for_client(&client).map_err(|e| e.to_string())
}

#[tauri::command]
fn studio_export_master(
    state: State<'_, StudioState>,
    branch: String,
    output_path: String,
    use_10bit: bool,
) -> std::result::Result<String, String> {
    let store = state.store.lock().map_err(|e| e.to_string())?;
    let proj = store.get_project(&branch).map_err(|e| e.to_string())?;
    drop(store);

    let qc = run_qc_gate(&branch, &proj, None, None, None);
    if !qc.passed {
        return Err(format!("Blocked by QC gate: {}", qc.summary));
    }

    let out = PathBuf::from(&output_path);
    let otio = out.with_extension("otio");
    let otio_json = export_otio_json(&proj).map_err(|e| e.to_string())?;
    std::fs::write(&otio, serde_json::to_string_pretty(&otio_json).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;

    let opts = TimelineExportOptions::from_project(&proj, use_10bit);
    let stats = render_timeline_to_mp4(&proj, &state.gpu, &out, &opts).map_err(|e| e.to_string())?;
    Ok(format!(
        "Exported GPU master {} ({} frames via {}) + {}",
        out.display(),
        stats.total_frames,
        stats.encoder_used,
        otio.display()
    ))
}

fn load_frame_for_project(proj: &Project, time_s: f64) -> (RgbaImage, Option<Clip>) {
    let clip = proj
        .selected_clip_id
        .as_deref()
        .and_then(|id| proj.find_clip(id))
        .cloned()
        .or_else(|| {
            proj.timeline
                .tracks
                .iter()
                .flat_map(|t| t.items.iter())
                .find_map(|i| match i {
                    TimelineItem::Clip(c) => Some(c.clone()),
                    _ => None,
                })
        });
    if let Some(c) = &clip {
        if let Some(asset) = proj.media_assets.get(&c.media_asset_id) {
            let p = Path::new(&asset.source_path);
            if p.exists() {
                if let Ok(img) = extract_frame_rgba(p, time_s.max(0.0), 720) {
                    return (img, Some(c.clone()));
                }
            }
        }
    }
    (make_studio_portrait_chart(640, 360), clip)
}

/// Studio optical reference frame (warm portrait subject against cool architectural backdrop)
/// so users can immediately test ACES grading, scopes, and Tier-1 3D Relighting before importing footage.
fn make_studio_portrait_chart(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.44;
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / w as f32;
            let v = y as f32 / h as f32;
            // Cool moody studio backdrop with soft window gradient
            let bg_r = (26.0 + 30.0 * (1.0 - v) + 18.0 * u).clamp(0.0, 255.0);
            let bg_g = (32.0 + 36.0 * (1.0 - v) + 14.0 * u).clamp(0.0, 255.0);
            let bg_b = (44.0 + 48.0 * (1.0 - v) + 10.0 * (1.0 - u)).clamp(0.0, 255.0);

            // Portrait head + shoulders silhouette with realistic skin luminance gradient
            let dx = (x as f32 - cx) / (h as f32 * 0.22);
            let dy = (y as f32 - cy) / (h as f32 * 0.27);
            let head_d = dx * dx + dy * dy;
            let sdx = (x as f32 - cx) / (h as f32 * 0.44);
            let sdy = (y as f32 - h as f32 * 0.96) / (h as f32 * 0.36);
            let shoulder_d = sdx * sdx + sdy * sdy;

            if head_d < 1.0 {
                let shade = (1.0 - head_d).sqrt() * 0.35 + 0.65;
                img.put_pixel(
                    x,
                    y,
                    Rgba([
                        (196.0 * shade).clamp(0.0, 255.0) as u8,
                        (148.0 * shade).clamp(0.0, 255.0) as u8,
                        (120.0 * shade).clamp(0.0, 255.0) as u8,
                        255,
                    ]),
                );
            } else if shoulder_d < 1.0 {
                let shade = (1.0 - shoulder_d * 0.6).clamp(0.4, 1.0);
                img.put_pixel(
                    x,
                    y,
                    Rgba([(46.0 * shade) as u8, (50.0 * shade) as u8, (58.0 * shade) as u8, 255]),
                );
            } else {
                img.put_pixel(x, y, Rgba([bg_r as u8, bg_g as u8, bg_b as u8, 255]));
            }
        }
    }
    img
}

fn encode_png(img: &RgbaImage) -> Result<String> {
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img.clone()).write_to(&mut buf, image::ImageFormat::Png)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(buf.into_inner()))
}

fn main() {
    let mut project = Project::new("Untitled Reel", 1080, 1920, 30.0);
    // Seed one demo clip on V1 so color wheels, scopes, and relight work immediately on first launch
    let demo_clip = Clip::new(
        "Studio Reference Shot",
        "demo_ref",
        TimeRange::from_seconds(0.0, 8.0, 30.0),
        RationalTime::from_seconds(0.0, 30.0),
        "bus_dialogue",
    );
    project.selected_clip_id = Some(demo_clip.id.clone());
    project.timeline.tracks[0]
        .items
        .push(TimelineItem::Clip(demo_clip));

    let work_dir = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lumencut")
        .join("work");
    let _ = std::fs::create_dir_all(&work_dir);

    let mcp_server = Arc::new(
        McpServer::new(project, "http://127.0.0.1:47291".to_string(), work_dir.clone())
            .expect("Failed to initialize LumenCut GPU + MCP core"),
    );

    let state = StudioState {
        store: Arc::clone(&mcp_server.store),
        gpu: Arc::clone(&mcp_server.gpu),
        skills: load_craft_skills(&[]),
        _work_dir: work_dir,
    };

    // Launch embedded localhost Streamable HTTP MCP endpoint sharing live CRDT state with Studio GUI
    let mcp_bg = Arc::clone(&mcp_server);
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        rt.block_on(async move {
            let app = axum::Router::new()
                .route(
                    "/mcp",
                    axum::routing::post(
                        |axum::extract::State(srv): axum::extract::State<Arc<McpServer>>,
                         axum::Json(req): axum::Json<serde_json::Value>| async move {
                            axum::Json(
                                srv.handle_jsonrpc(req)
                                    .await
                                    .unwrap_or_else(|| serde_json::json!({ "ok": true })),
                            )
                        },
                    ),
                )
                .layer(tower_http::cors::CorsLayer::permissive())
                .with_state(mcp_bg);
            if let Ok(listener) = tokio::net::TcpListener::bind("127.0.0.1:47290").await {
                let _ = axum::serve(listener, app).await;
            }
        });
    });

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            studio_get_state,
            studio_pick_and_import_media,
            studio_import_media,
            studio_add_template,
            studio_apply_style,
            studio_render_preview,
            studio_update_grade,
            studio_update_relight,
            studio_fork_branch,
            studio_checkout_branch,
            studio_merge_branch,
            studio_run_qc,
            studio_install_mcp,
            studio_pick_and_export_master,
            studio_export_master,
        ])
        .run(tauri::generate_context!())
        .expect("error while running LumenCut Studio");
}
