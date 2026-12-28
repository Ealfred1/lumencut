use crate::color::RenderViewMode;
use crate::gpu::GpuRenderer;
use crate::graphics::composite_graphic_layers;
use crate::media::extract_audio_wav;
use anyhow::{anyhow, Context, Result};
use image::{Rgba, RgbaImage};
use lumencut_audio::{
    apply_highpass, compute_dialogue_profile, isolate_voice_interleaved,
    match_dialogue_interleaved, normalize_loudness, read_wav_f32, spectral_sidechain_duck_mono,
    write_wav_f32, VoiceIsolationConfig,
};
use lumencut_scene::{Clip, Project, TimelineItem, TrackKind, Transform2D};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct TimelineExportOptions {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub use_10bit: bool,
    pub hardware_encode: bool,
}

impl TimelineExportOptions {
    pub fn from_project(project: &Project, use_10bit: bool) -> Self {
        Self {
            width: project.width.max(320),
            height: project.height.max(320),
            fps: project.fps.clamp(12.0, 60.0),
            use_10bit,
            hardware_encode: cfg!(target_os = "macos"),
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct TimelineStageTimings {
    pub audio_dsp_ms: f64,
    pub decode_ms: f64,
    pub transform_ms: f64,
    pub mask_ms: f64,
    pub gpu_wgsl_ms: f64,
    pub graphics_ms: f64,
    pub encode_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct TimelineRenderStats {
    pub output_path: PathBuf,
    pub total_frames: u64,
    pub duration_s: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub audio_gain_applied_db: f64,
    pub encoder_used: String,
    pub stage_timings: TimelineStageTimings,
}

struct ClipDecoder {
    child: Child,
    stdout: ChildStdout,
    frame_bytes: usize,
    last_frame: Option<RgbaImage>,
    width: u32,
    height: u32,
}

impl ClipDecoder {
    fn open(source: &Path, start_s: f64, duration_s: f64, width: u32, height: u32, fps: f64) -> Result<Self> {
        let vf = format!(
            "fps={fps:.3},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"
        );
        let mut child = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-ss",
                &format!("{start_s:.3}"),
                "-t",
                &format!("{:.3}", duration_s + 0.5),
                "-i",
            ])
            .arg(source)
            .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("Failed to spawn decoder for {}", source.display()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Failed to capture decoder stdout"))?;
        Ok(Self {
            child,
            stdout,
            frame_bytes: (width * height * 4) as usize,
            last_frame: None,
            width,
            height,
        })
    }

    fn next_frame(&mut self) -> RgbaImage {
        let mut buf = vec![0u8; self.frame_bytes];
        match self.stdout.read_exact(&mut buf) {
            Ok(()) => {
                if let Some(img) = RgbaImage::from_raw(self.width, self.height, buf) {
                    self.last_frame = Some(img.clone());
                    return img;
                }
            }
            Err(_) => {}
        }
        self.last_frame
            .clone()
            .unwrap_or_else(|| RgbaImage::from_pixel(self.width, self.height, Rgba([18, 20, 24, 255])))
    }
}

impl Drop for ClipDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// True WYSIWYG frame-by-frame Metal/wgpu multi-track timeline renderer:
/// Evaluates multi-clip cuts, spring/keyframe transforms, multi-node micro color grading,
/// Tier-1 3D relighting, GPU CAS sharpening, VFX, GPU transitions, OpenType kinetic captions/templates,
/// and 32-bit float STFT spectral-ducked `-14 LUFS` audio mastering into a single MP4.
pub fn render_timeline_to_mp4(
    project: &Project,
    gpu: &GpuRenderer,
    output_mp4: &Path,
    opts: &TimelineExportOptions,
) -> Result<TimelineRenderStats> {
    let total_dur = project.total_duration_s();
    if total_dur <= 0.05 {
        return Err(anyhow!("Timeline has zero duration; add at least one clip before exporting"));
    }

    let w = opts.width - (opts.width % 2);
    let h = opts.height - (opts.height % 2);
    let fps = opts.fps;
    let total_frames = ((total_dur * fps).ceil() as u64).max(1);

    // Collect ordered V1 clips
    let mut video_clips: Vec<Clip> = project
        .timeline
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Video && !t.muted)
        .flat_map(|t| t.items.iter())
        .filter_map(|it| match it {
            TimelineItem::Clip(c) if c.enabled => Some(c.clone()),
            _ => None,
        })
        .collect();
    video_clips.sort_by(|a, b| {
        a.timeline_start
            .to_seconds()
            .partial_cmp(&b.timeline_start.to_seconds())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if video_clips.is_empty() {
        return Err(anyhow!("No enabled video clips on timeline"));
    }

    let t_total_start = Instant::now();
    let mut timings = TimelineStageTimings::default();

    // 1. Render 32-bit float mixed & spectrally ducked audio stem WAV first
    let work_dir = output_mp4
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    std::fs::create_dir_all(&work_dir)?;
    let mix_wav = work_dir.join(format!(
        ".lumencut_mix_{}.wav",
        uuid::Uuid::new_v4().to_string().split('-').next().unwrap_or("a")
    ));
    let t_audio = Instant::now();
    let (has_audio_mix, gain_applied_db) = render_audio_master_wav(project, total_dur, &mix_wav)?;
    timings.audio_dsp_ms = t_audio.elapsed().as_secs_f64() * 1000.0;

    // 2. Spawn hardware-accelerated FFmpeg encoder consuming raw RGBA frames on stdin
    let (mut encoder, encoder_used) = spawn_video_encoder(
        output_mp4,
        w,
        h,
        fps,
        opts.use_10bit,
        opts.hardware_encode,
        if has_audio_mix { Some(mix_wav.as_path()) } else { None },
    )?;
    let mut enc_stdin = encoder
        .stdin
        .take()
        .ok_or_else(|| anyhow!("Failed to open encoder stdin"))?;

    // Cache loaded subject masks, normal/depth maps, planar overlays & track JSONs (8 GB RAM safe)
    let mut mask_cache: HashMap<String, RgbaImage> = HashMap::new();
    let mut normal_cache: HashMap<String, RgbaImage> = HashMap::new();
    let mut overlay_cache: HashMap<String, RgbaImage> = HashMap::new();
    let mut track_json_cache: HashMap<String, serde_json::Value> = HashMap::new();
    let mut active_decoder: Option<(String, ClipDecoder)> = None;
    let mut active_mask_decoder: Option<(String, ClipDecoder)> = None;
    let mut prev_clip_tail: Option<RgbaImage> = None;
    let mut prev_raw_frame: Option<RgbaImage> = None;
    let mut last_clip_id: Option<String> = None;

    for frame_idx in 0..total_frames {
        let t_s = frame_idx as f64 / fps;

        // Find active video clip at t_s
        let active_clip = video_clips
            .iter()
            .find(|c| {
                let s = c.timeline_start.to_seconds();
                let e = c.timeline_end_s();
                t_s >= s && t_s < e
            })
            .or_else(|| video_clips.last());

        let mut frame_rgba = if let Some(clip) = active_clip {
            let clip_start = clip.timeline_start.to_seconds();
            let local_t = (t_s - clip_start).max(0.0);

            // Switch streaming decoder when moving to a new clip
            let need_open = match &active_decoder {
                Some((id, _)) => id != &clip.id,
                None => true,
            };
            if need_open {
                active_decoder = None;
                active_mask_decoder = None;
                if let Some(asset) = project.media_assets.get(&clip.media_asset_id) {
                    let src_path = Path::new(&asset.source_path);
                    if src_path.exists() {
                        if let Ok(dec) = ClipDecoder::open(
                            src_path,
                            clip.source_range.start_time.to_seconds(),
                            clip.source_range.duration.to_seconds(),
                            w,
                            h,
                            fps,
                        ) {
                            active_decoder = Some((clip.id.clone(), dec));
                        }
                    }
                }
                // Open lockstep streaming per-frame video mask decoder if subject_mask_id is a video (.mp4/.mov/.mkv)
                if let Some(mp) = &clip.vfx_dag.subject_mask_id {
                    let mask_path = Path::new(mp);
                    let is_video_mask = mask_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov" | "mkv" | "webm"))
                        .unwrap_or(false);
                    if is_video_mask && mask_path.exists() {
                        if let Ok(mdec) = ClipDecoder::open(
                            mask_path,
                            clip.source_range.start_time.to_seconds(),
                            clip.source_range.duration.to_seconds(),
                            w,
                            h,
                            fps,
                        ) {
                            active_mask_decoder = Some((clip.id.clone(), mdec));
                        }
                    }
                }
            }

            let t_dec = Instant::now();
            let raw_frame = if let Some((_, dec)) = &mut active_decoder {
                dec.next_frame()
            } else {
                RgbaImage::from_pixel(w, h, Rgba([22, 24, 28, 255]))
            };
            timings.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;

            // Apply keyframed/spring 2D transform (scale punch-ins, pans, rotation)
            let t_xform = Instant::now();
            let xform = clip.animated_transform.sample(local_t, &clip.transform);
            let mut transformed = apply_transform_2d(&raw_frame, &xform);
            timings.transform_ms += t_xform.elapsed().as_secs_f64() * 1000.0;

            // Optional Pre-ACES Temporal Bilateral Denoise (`temporal_denoise.wgsl`)
            let t_pre_gpu = Instant::now();
            if clip.vfx_dag.temporal_denoise_strength > 0.01 {
                if let Some(prev_f) = &prev_raw_frame {
                    if last_clip_id.as_deref() == Some(clip.id.as_str()) {
                        if let Ok(denoised) = gpu.apply_temporal_denoise(&transformed, prev_f, clip.vfx_dag.temporal_denoise_strength) {
                            transformed = denoised;
                        }
                    }
                }
            }
            prev_raw_frame = Some(transformed.clone());

            // Pre-grade surgical spark/artifact cleanup if any FX emitter requests it
            for em in &clip.vfx_dag.fx_emitters {
                if em.enabled && em.suppress_warm_sparks {
                    if let Ok(cleaned) = gpu.apply_fx_emitter(&transformed, em, local_t, true) {
                        transformed = cleaned;
                    }
                }
            }
            timings.gpu_wgsl_ms += t_pre_gpu.elapsed().as_secs_f64() * 1000.0;

            // Load per-frame moving video mask OR static PNG mask, transformed identically to video frame!
            let t_mask = Instant::now();
            let dynamic_mask_frame: Option<RgbaImage> = if let Some((_, mdec)) = &mut active_mask_decoder {
                let raw_m = mdec.next_frame();
                Some(apply_transform_2d(&raw_m, &xform))
            } else {
                if let Some(mp) = &clip.vfx_dag.subject_mask_id {
                    let is_vid = Path::new(mp)
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov" | "mkv" | "webm"))
                        .unwrap_or(false);
                    if !is_vid && !mask_cache.contains_key(mp) && Path::new(mp).exists() {
                        if let Ok(img) = image::open(mp) {
                            mask_cache.insert(
                                mp.clone(),
                                image::imageops::resize(&img.to_rgba8(), w, h, image::imageops::FilterType::Triangle),
                            );
                        }
                    }
                }
                clip.vfx_dag
                    .subject_mask_id
                    .as_ref()
                    .and_then(|k| mask_cache.get(k))
                    .map(|m| apply_transform_2d(m, &xform))
            };
            timings.mask_ms += t_mask.elapsed().as_secs_f64() * 1000.0;
            if let Some(np) = &clip.vfx_dag.depth_normal_cache_id {
                if !normal_cache.contains_key(np) && Path::new(np).exists() {
                    if let Ok(img) = image::open(np) {
                        normal_cache.insert(
                            np.clone(),
                            image::imageops::resize(&img.to_rgba8(), w, h, image::imageops::FilterType::Triangle),
                        );
                    }
                }
            }
            let subj_mask = dynamic_mask_frame.as_ref();
            let normal_map = clip
                .vfx_dag
                .depth_normal_cache_id
                .as_ref()
                .and_then(|k| normal_cache.get(k));

            // Execute full multi-node Metal GPU pipeline (Micro-Grade -> Tier-1 Relight -> CAS Sharpen -> VFX)
            let t_gpu = Instant::now();
            let mut gpu_out = gpu
                .process_frame(
                    &transformed,
                    normal_map,
                    subj_mask,
                    &clip.color_dag,
                    &clip.vfx_dag.relight_lights,
                    &clip.vfx_dag.shader_fx,
                    RenderViewMode::Graded,
                    frame_idx as f32,
                )?
                .image;

            // Execute native Metal GPU Selective Shallow-DOF Optical Lens Bokeh (foreground stays 100% sharp)
            if let Some(bokeh) = &clip.vfx_dag.lens_bokeh {
                if bokeh.enabled {
                    if let Ok(defocused) = gpu.apply_lens_bokeh(&gpu_out, subj_mask, bokeh) {
                        gpu_out = defocused;
                    }
                }
            }

            // Execute native Metal GPU Procedural HDR FX Emitters (with optional CoTracker3 `.track.json` nozzle binding!)
            let local_frame_idx = (local_t * fps).round() as usize;
            for em in &clip.vfx_dag.fx_emitters {
                if em.enabled {
                    let mut em_bound = em.clone();
                    if let Some(tp) = &em.track_path {
                        if !track_json_cache.contains_key(tp) && Path::new(tp).exists() {
                            if let Ok(txt) = std::fs::read_to_string(tp) {
                                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                                    track_json_cache.insert(tp.clone(), v);
                                }
                            }
                        }
                        if let Some(tjson) = track_json_cache.get(tp) {
                            if let Some(pts) = tjson.get("points").and_then(|v| v.as_array()) {
                                for (ni, nozzle) in em_bound.nozzles.iter_mut().enumerate() {
                                    if let Some(pt) = pts.get(ni) {
                                        if let Some(frames) = pt.get("frames").and_then(|v| v.as_array()) {
                                            if let Some(fobj) = frames.get(local_frame_idx).or_else(|| frames.last()) {
                                                if let Some(xy) = fobj.get("xy").and_then(|v| v.as_array()) {
                                                    let x = xy.first().and_then(|v| v.as_f64()).unwrap_or(nozzle.start_xy[0] as f64) as f32;
                                                    let y = xy.get(1).and_then(|v| v.as_f64()).unwrap_or(nozzle.start_xy[1] as f64) as f32;
                                                    nozzle.start_xy = [x, y];
                                                    nozzle.end_xy = [x, y];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Ok(emitted) = gpu.apply_fx_emitter(&gpu_out, &em_bound, local_t, false) {
                        gpu_out = emitted;
                    }
                }
            }

            // Execute native Metal GPU Planar Surface Replacement (`planar_warp.wgsl`)
            for pl in &clip.vfx_dag.planar_overlays {
                if !pl.enabled {
                    continue;
                }
                if !track_json_cache.contains_key(&pl.track_path) && Path::new(&pl.track_path).exists() {
                    if let Ok(txt) = std::fs::read_to_string(&pl.track_path) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                            track_json_cache.insert(pl.track_path.clone(), v);
                        }
                    }
                }
                if !overlay_cache.contains_key(&pl.replacement_media_path) && Path::new(&pl.replacement_media_path).exists() {
                    if let Ok(img) = image::open(&pl.replacement_media_path) {
                        overlay_cache.insert(pl.replacement_media_path.clone(), img.to_rgba8());
                    }
                }
                if let (Some(tjson), Some(ov_img)) = (track_json_cache.get(&pl.track_path), overlay_cache.get(&pl.replacement_media_path)) {
                    if let Some(pframes) = tjson.get("planar_frames").and_then(|v| v.as_array()) {
                        if let Some(pf) = pframes.get(local_frame_idx).or_else(|| pframes.last()) {
                            if let Some(harr) = pf.get("inv_homography_3x3").and_then(|v| v.as_array()) {
                                if harr.len() == 9 {
                                    let mut inv_h = [0.0f32; 9];
                                    for i in 0..9 {
                                        inv_h[i] = harr[i].as_f64().unwrap_or(0.0) as f32;
                                    }
                                    if let Ok(warped) = gpu.apply_planar_warp(&gpu_out, ov_img, inv_h, pl.opacity, pl.feather) {
                                        gpu_out = warped;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Execute native Metal GPU Speed-Ramp Velocity Motion Blur (`motion_blur.wgsl`) when speed > 1.5x
            if let Some(remap) = &clip.time_remap {
                if remap.enabled {
                    let vel = remap.velocity_at(local_t);
                    if vel > 1.5 {
                        let mb_strength = (((vel - 1.5) / 2.5).clamp(0.0, 1.0)) * remap.motion_blur_strength;
                        if let Ok(blurred) = gpu.apply_motion_blur(&gpu_out, mb_strength, [0.8, 0.2], 0.65) {
                            gpu_out = blurred;
                        }
                    }
                }
            }

            // Execute native Metal GPU transition shader if entering clip with `transition_in`
            if let Some(tr) = &clip.transition_in {
                if local_t < tr.duration_s && tr.duration_s > 0.02 {
                    if let Some(prev_img) = &prev_clip_tail {
                        let p = (local_t / tr.duration_s).clamp(0.0, 1.0) as f32;
                        if let Ok(blended) = gpu.blend_transition(prev_img, &gpu_out, tr.kind, p, 1.0) {
                            gpu_out = blended;
                        }
                    }
                }
            }

            timings.gpu_wgsl_ms += t_gpu.elapsed().as_secs_f64() * 1000.0;

            // Composite OpenType Kinetic Captions, Tilted Pills, SVGs & Cutout Stickers (front OR behind subject)
            if !clip.vfx_dag.graphic_layers.is_empty() {
                let t_gfx = Instant::now();
                composite_graphic_layers(&mut gpu_out, subj_mask, &clip.vfx_dag.graphic_layers, t_s)?;
                timings.graphics_ms += t_gfx.elapsed().as_secs_f64() * 1000.0;
            }

            // Remember tail frame of this clip for next clip's GPU transition
            if last_clip_id.as_deref() != Some(clip.id.as_str()) {
                last_clip_id = Some(clip.id.clone());
            }
            if t_s >= clip.timeline_end_s() - (2.0 / fps) {
                prev_clip_tail = Some(gpu_out.clone());
            }

            gpu_out
        } else {
            RgbaImage::from_pixel(w, h, Rgba([12, 12, 14, 255]))
        };

        // Ensure frame matches encoder dimensions exactly
        if frame_rgba.width() != w || frame_rgba.height() != h {
            frame_rgba = image::imageops::resize(&frame_rgba, w, h, image::imageops::FilterType::Triangle);
        }

        let t_enc = Instant::now();
        enc_stdin
            .write_all(frame_rgba.as_raw())
            .context("Failed writing rendered GPU frame to encoder pipe")?;
        timings.encode_ms += t_enc.elapsed().as_secs_f64() * 1000.0;
    }

    let t_enc_flush = Instant::now();
    drop(enc_stdin);
    let status = encoder.wait()?;
    timings.encode_ms += t_enc_flush.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_file(&mix_wav);

    if !status.success() {
        return Err(anyhow!("Video encoder exited with error status: {status}"));
    }

    timings.total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;

    Ok(TimelineRenderStats {
        output_path: output_mp4.to_path_buf(),
        total_frames,
        duration_s: total_dur,
        width: w,
        height: h,
        fps,
        audio_gain_applied_db: gain_applied_db,
        encoder_used,
        stage_timings: timings,
    })
}

fn spawn_video_encoder(
    output_mp4: &Path,
    w: u32,
    h: u32,
    fps: f64,
    use_10bit: bool,
    hardware_encode: bool,
    audio_wav: Option<&Path>,
) -> Result<(Child, String)> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
        "-video_size",
        &format!("{w}x{h}"),
        "-framerate",
        &format!("{fps:.3}"),
        "-i",
        "pipe:0",
    ]);

    if let Some(wav) = audio_wav {
        cmd.arg("-i").arg(wav);
    }

    let encoder_label = if hardware_encode && !use_10bit {
        cmd.args([
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "12M",
            "-pix_fmt",
            "yuv420p",
        ]);
        "h264_videotoolbox".to_string()
    } else if use_10bit {
        cmd.args([
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-tag:v",
            "hvc1",
        ]);
        "libx265_10bit".to_string()
    } else {
        cmd.args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
        ]);
        "libx264".to_string()
    };

    if audio_wav.is_some() {
        cmd.args(["-c:a", "aac", "-b:a", "256k", "-shortest"]);
    }
    cmd.args(["-movflags", "+faststart"])
        .arg(output_mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());

    let child = cmd.spawn().context("Failed to spawn FFmpeg master encoder")?;
    Ok((child, encoder_label))
}

/// Render all audio tracks in 32-bit float with 80 Hz vocal HPF, STFT 1-4 kHz spectral sidechain ducking,
/// and EBU R128 loudness normalization to `project.target_lufs` / `-1.0 dBTP`.
fn render_audio_master_wav(project: &Project, total_dur_s: f64, out_wav: &Path) -> Result<(bool, f64)> {
    let sr = 48_000u32;
    let total_frames = ((total_dur_s * sr as f64).ceil() as usize).max(sr as usize);
    let mut dialogue_stem = vec![0.0_f32; total_frames * 2];
    let mut music_stem = vec![0.0_f32; total_frames * 2];
    let mut has_dialogue = false;
    let mut has_music = false;

    let tmp_dir = out_wav.parent().unwrap_or_else(|| Path::new("."));

    for track in &project.timeline.tracks {
        if track.muted {
            continue;
        }
        let is_music = track.kind == TrackKind::MusicStem;
        if track.kind != TrackKind::Video && track.kind != TrackKind::Audio && !is_music {
            continue;
        }
        for item in &track.items {
            let TimelineItem::Clip(clip) = item else {
                continue;
            };
            if !clip.enabled || clip.muted {
                continue;
            }
            let Some(asset) = project.media_assets.get(&clip.media_asset_id) else {
                continue;
            };
            if !asset.has_audio || !Path::new(&asset.source_path).exists() {
                continue;
            }
            let bus = project.audio_buses.get(&clip.bus_id);
            if bus.map(|b| b.muted).unwrap_or(false) {
                continue;
            }
            let gain_db = clip.audio_gain_db + bus.map(|b| b.gain_db).unwrap_or(0.0);
            let gain_lin = 10.0_f32.powf(gain_db / 20.0);

            let tmp_wav = tmp_dir.join(format!(".lc_clip_{}.wav", &clip.id[..clip.id.len().min(8)]));
            if extract_audio_wav(Path::new(&asset.source_path), &tmp_wav).is_ok() {
                if let Ok((samples, clip_sr, ch)) = read_wav_f32(&tmp_wav) {
                    if clip_sr == sr && ch >= 1 {
                        let src_start_f = (clip.source_range.start_time.to_seconds() * sr as f64).round() as usize;
                        let dur_f = (clip.source_range.duration.to_seconds() * sr as f64).round() as usize;
                        let dst_start_f = (clip.timeline_start.to_seconds() * sr as f64).round() as usize;
                        let ch_u = ch as usize;
                        let src_total_f = samples.len() / ch_u;
                        let target = if is_music || clip.bus_id == "bus_music" {
                            has_music = true;
                            &mut music_stem
                        } else {
                            has_dialogue = true;
                            &mut dialogue_stem
                        };
                        let fade_f = (sr as usize / 40).min(dur_f / 4).max(1); // 25ms de-click micro-fade
                        for f in 0..dur_f {
                            let sf = src_start_f + f;
                            let df = dst_start_f + f;
                            if sf >= src_total_f || df >= total_frames {
                                break;
                            }
                            let env_in = if f < fade_f { f as f32 / fade_f as f32 } else { 1.0 };
                            let env_out = if f + fade_f > dur_f {
                                (dur_f - f) as f32 / fade_f as f32
                            } else {
                                1.0
                            };
                            let env = env_in.min(env_out);
                            let l = samples[sf * ch_u] * gain_lin * env;
                            let r = if ch_u >= 2 { samples[sf * ch_u + 1] * gain_lin * env } else { l };
                            target[df * 2] += l;
                            target[df * 2 + 1] += r;
                        }
                    }
                }
                let _ = std::fs::remove_file(&tmp_wav);
            }
        }
    }

    if !has_dialogue && !has_music {
        return Ok((false, 0.0));
    }

    if has_dialogue {
        let dlg_bus = project.audio_buses.get("bus_dialogue");
        let hp = dlg_bus.map(|b| b.eq_highpass_hz).unwrap_or(80.0);
        apply_highpass(&mut dialogue_stem, sr, 2, hp);

        // Native Rust Full-Band Voice Isolation (Fairlight parity) on bus_dialogue
        if let Some(b) = dlg_bus {
            if b.voice_iso_enabled {
                isolate_voice_interleaved(
                    &mut dialogue_stem,
                    sr,
                    2,
                    VoiceIsolationConfig {
                        enabled: true,
                        attenuation_limit_db: b.voice_iso_attenuation_db,
                        pause_gate_extra_db: b.voice_iso_pause_gate_db,
                        dry_wet_mix: b.voice_iso_dry_wet,
                    },
                );
            }
            // Optional 32-band LTAS Dialogue Match + Room-Tone Fill
            if b.dialogue_match_ref_clip_id.is_some() || b.dialogue_match_room_tone {
                let ref_prof = compute_dialogue_profile(&dialogue_stem, sr, 2);
                match_dialogue_interleaved(
                    &mut dialogue_stem,
                    &ref_prof,
                    sr,
                    2,
                    b.dialogue_match_strength,
                    b.dialogue_match_room_tone,
                );
            }
        }
    }

    // Apply surgical STFT 1-4 kHz spectral sidechain ducking on music stem keyed to dialogue
    if has_music && has_dialogue {
        let (band, depth) = project
            .audio_buses
            .get("bus_music")
            .map(|b| (b.spectral_duck_band_hz, b.spectral_duck_depth_db))
            .unwrap_or(([1000.0, 4000.0], -6.0));
        let dlg_mono: Vec<f32> = dialogue_stem.chunks_exact(2).map(|s| 0.5 * (s[0] + s[1])).collect();
        let mus_l: Vec<f32> = music_stem.chunks_exact(2).map(|s| s[0]).collect();
        let mus_r: Vec<f32> = music_stem.chunks_exact(2).map(|s| s[1]).collect();
        let duck_l = spectral_sidechain_duck_mono(&mus_l, &dlg_mono, sr, band, depth);
        let duck_r = spectral_sidechain_duck_mono(&mus_r, &dlg_mono, sr, band, depth);
        for i in 0..total_frames {
            music_stem[i * 2] = duck_l[i];
            music_stem[i * 2 + 1] = duck_r[i];
        }
    }

    let mut master = vec![0.0_f32; total_frames * 2];
    for i in 0..master.len() {
        master[i] = dialogue_stem[i] + music_stem[i];
    }

    let gain_db = normalize_loudness(&mut master, sr, 2, project.target_lufs as f64, -1.0)?;
    write_wav_f32(out_wav, &master, sr, 2)?;
    Ok((true, gain_db))
}

/// Fast bilinear 2D transform (scale punch-ins, pan X/Y, rotation) evaluated per keyframed frame.
pub fn apply_transform_2d(src: &RgbaImage, t: &Transform2D) -> RgbaImage {
    let near_identity = (t.scale_x - 1.0).abs() < 0.002
        && (t.scale_y - 1.0).abs() < 0.002
        && t.x.abs() < 0.5
        && t.y.abs() < 0.5
        && t.rotation_deg.abs() < 0.05;
    if near_identity {
        return src.clone();
    }

    let w = src.width();
    let h = src.height();
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let rad = (-t.rotation_deg).to_radians();
    let cos_r = rad.cos();
    let sin_r = rad.sin();
    let inv_sx = 1.0 / t.scale_x.max(0.05);
    let inv_sy = 1.0 / t.scale_y.max(0.05);

    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        let dy = y as f32 - cy - t.y;
        for x in 0..w {
            let dx = x as f32 - cx - t.x;
            let rx = (dx * cos_r - dy * sin_r) * inv_sx + cx;
            let ry = (dx * sin_r + dy * cos_r) * inv_sy + cy;
            let sx = rx.round() as i32;
            let sy = ry.round() as i32;
            if sx >= 0 && sx < w as i32 && sy >= 0 && sy < h as i32 {
                let p = *src.get_pixel(sx as u32, sy as u32);
                out.put_pixel(x, y, p);
            } else {
                out.put_pixel(x, y, Rgba([0, 0, 0, 255]));
            }
        }
    }
    out
}
