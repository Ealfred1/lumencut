pub mod color;
pub mod gpu;
pub mod graphics;
pub mod media;
pub mod qc;
pub mod stabilize;
pub mod timeline_renderer;
pub mod vision_matte;

pub use color::{build_ffmpeg_grade_vf, kelvin_to_rgb, OcioManager, RenderViewMode};
pub use gpu::{
    validate_all_wgsl_shaders, FrameRenderOutput, GpuRenderer, GuideNetWeights, NeuralLookPayload,
    ScopesTelemetry, TimelineGpuFrameParams, BILATERAL_GRID_VEC4_LEN,
};
pub use graphics::composite_graphic_layers;
pub use media::{
    export_10bit_master_from_source, extract_audio_wav, extract_frame_rgba, generate_scrub_proxy,
    probe_media,
};
pub use qc::{run_qc_gate, QcCheck, QcReport, QcSeverity};
pub use stabilize::{analyze_and_stabilize_clip, StabilizationReport};
pub use timeline_renderer::{
    apply_transform_2d, render_timeline_to_mp4, TimelineExportOptions, TimelineRenderStats,
    TimelineStageTimings,
};
pub use vision_matte::{
    detect_hand_and_face_landmarks, ensure_vision_landmarks_binary, ensure_vision_matte_binary,
    extract_foreground_matte, extract_image_foreground_matte, generate_image_person_mask,
    generate_video_person_mask,
};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use lumencut_scene::{
        Clip, ColorDag, GraphicLayer, GraphicLayerKind, Project, RationalTime, SafeZonePreset,
        ShaderEffect, ShaderEffectKind, TimeRange, TimelineItem, VirtualLight,
    };

    #[test]
    fn all_wgsl_shaders_validate_with_naga() {
        validate_all_wgsl_shaders().expect("All WGSL shaders must validate cleanly");
    }

    #[test]
    fn ocio_aces_2_0_loads_and_transforms() {
        let mgr = OcioManager::aces_2_0().expect("OCIO ACES 2.0 builtin config should load");
        assert_eq!(mgr.ocio_version(), "2.5.2");
        let out = mgr
            .transform_rgb("ACEScg", "sRGB - Display", [0.18, 0.18, 0.18])
            .or_else(|_| mgr.transform_rgb("ACEScg", "ACEScct", [0.18, 0.18, 0.18]))
            .expect("OCIO transform should succeed");
        assert!(out[0] > 0.0 && out[0] < 1.0);
    }

    #[test]
    fn metal_wgpu_grade_relight_vfx_and_scopes_pipeline() {
        let renderer = GpuRenderer::new_headless().expect("Metal/wgpu adapter should initialize");
        // Synthetic 128x128 mid-grey + warm skin patch frame
        let mut img = RgbaImage::from_pixel(128, 128, Rgba([110, 110, 110, 255]));
        for y in 32..96 {
            for x in 32..96 {
                img.put_pixel(x, y, Rgba([190, 145, 118, 255])); // skin-like patch
            }
        }

        let mut dag = ColorDag::default();
        dag.nodes[0].exposure_stops = 0.35;
        dag.nodes[0].temperature_k = 5800.0;
        dag.nodes[0].contrast = 1.12;

        let lights = vec![VirtualLight::key_light_default()];
        let vfx = vec![ShaderEffect {
            id: "fx_1".to_string(),
            enabled: true,
            kind: ShaderEffectKind::Halation,
            intensity: 0.2,
            params: serde_json::json!({}),
        }];

        let graded = renderer
            .process_frame(&img, None, None, &dag, &lights, &vfx, RenderViewMode::Graded, 1.0)
            .expect("GPU pipeline render should succeed");
        let raw = renderer
            .process_frame(&img, None, None, &dag, &[], &[], RenderViewMode::Raw, 1.0)
            .expect("Raw bypass should succeed");

        // Exposure + relight must measurably brighten the image on GPU
        assert!(
            graded.scopes.luma_p50 > raw.scopes.luma_p50 + 0.05,
            "Expected graded+relit luma ({}) > raw luma ({})",
            graded.scopes.luma_p50,
            raw.scopes.luma_p50
        );
        assert!(graded.scopes.skin_pixel_pct > 5.0, "Expected skin detector to find skin patch");
        assert_eq!(graded.scopes.hist_r_64.len(), 64);
    }

    #[test]
    fn micro_color_grading_power_window_hsl_and_cas_sharpen() {
        use lumencut_scene::{ColorNode, HslQualifier, MaskRouting, PowerWindow, PowerWindowShape};
        let renderer = GpuRenderer::new_headless().expect("Metal GPU");

        // Split test image: left half pure red (hue 0 deg), right half pure blue (hue 240 deg)
        let mut img = RgbaImage::new(128, 128);
        for y in 0..128 {
            for x in 0..128 {
                if x < 64 {
                    img.put_pixel(x, y, Rgba([200, 40, 40, 255]));
                } else {
                    img.put_pixel(x, y, Rgba([40, 60, 200, 255]));
                }
            }
        }

        // Node 1: HSL Qualifier isolating ONLY red (0 deg +/- 30 deg) -> shift hue +120 deg (to green)
        let mut hsl_node = ColorNode::primary_default("Red Shirt Qualifier");
        hsl_node.hsl_qualifier = Some(HslQualifier {
            enabled: true,
            hue_center_deg: 0.0,
            hue_width_deg: 30.0,
            sat_min: 0.25,
            sat_max: 1.0,
            luma_min: 0.05,
            luma_max: 0.95,
            softness: 0.05,
            invert: false,
        });
        hsl_node.hue_shift_deg = 120.0;
        hsl_node.cas_sharpen = 0.65;
        hsl_node.midtone_detail = 0.35;

        // Node 2: Power Window ellipse on bottom-right corner boosting exposure
        let mut pw_node = ColorNode::primary_default("Power Window");
        pw_node.power_window = Some(PowerWindow {
            enabled: true,
            shape: PowerWindowShape::Ellipse,
            center_x: 0.85,
            center_y: 0.85,
            radius_x: 0.12,
            radius_y: 0.12,
            rotation_deg: 0.0,
            feather: 0.1,
            invert: false,
        });
        pw_node.exposure_stops = 1.0;
        pw_node.mask_routing = MaskRouting::FullFrame;

        let dag = ColorDag {
            nodes: vec![hsl_node, pw_node],
            ..ColorDag::default()
        };

        let out = renderer
            .process_frame(&img, None, None, &dag, &[], &[], RenderViewMode::Graded, 1.0)
            .expect("Multi-node micro grade + CAS render");

        // Left red region should have shifted predominantly green (g > r)
        let left_px = out.image.get_pixel(24, 64);
        assert!(left_px[1] > left_px[0] + 50, "HSL qualifier should shift red -> green, got {:?}", left_px);

        // Top-right blue region (outside power window & outside red HSL) must stay blue
        let top_right = out.image.get_pixel(96, 16);
        assert!(top_right[2] > 170 && top_right[0] < 65, "Untargeted blue should remain untouched, got {:?}", top_right);

        // Bottom-right blue region (inside power window) must be noticeably brighter than top-right
        let bot_right = out.image.get_pixel(108, 108);
        assert!(bot_right[2] > top_right[2] + 20, "Power window should brighten corner, got {:?} vs {:?}", bot_right, top_right);
    }

    #[test]
    fn gpu_transitions_spring_keyframes_and_opentype_templates_work() {
        use lumencut_scene::{
            instantiate_motion_template, AnimatedTransform, GpuTransitionKind, Transform2D,
        };
        let renderer = GpuRenderer::new_headless().expect("Metal GPU");

        // 1. Spring zoom punch keyframe curve overshoots then settles on peak scale
        let anim = AnimatedTransform::spring_zoom_punch(1.12, 0.4);
        let t0 = anim.sample(0.0, &Transform2D::default());
        let t_end = anim.sample(0.4, &Transform2D::default());
        assert!((t0.scale_x - 1.0).abs() < 0.01);
        assert!((t_end.scale_x - 1.12).abs() < 0.02);

        // 2. GPU Film-Burn light leak transition adds bright golden flare at midpoint
        let dark_a = RgbaImage::from_pixel(128, 128, Rgba([30, 35, 45, 255]));
        let dark_b = RgbaImage::from_pixel(128, 128, Rgba([40, 45, 55, 255]));
        let burned = renderer
            .blend_transition(&dark_a, &dark_b, GpuTransitionKind::FilmBurn, 0.5, 1.0)
            .expect("FilmBurn transition");
        let mid = burned.get_pixel(64, 64);
        assert!(mid[0] > 160 && mid[1] > 110, "FilmBurn should emit warm golden flash at midpoint, got {:?}", mid);

        // 3. OpenType Kinetic Captions + Tilted Brand Pill template composite real pixels
        let mut frame = RgbaImage::from_pixel(360, 640, Rgba([22, 24, 28, 255]));
        let pill = instantiate_motion_template("viral-hook-pill", "LumenCut Pro", 0.0, 4.0, Some("#1D7BF2"), SafeZonePreset::TikTok9x16).unwrap();
        let cap = instantiate_motion_template("kinetic-karaoke-captions", "CINEMATIC AI EDITING", 0.0, 4.0, Some("#F59E0B"), SafeZonePreset::TikTok9x16).unwrap();
        composite_graphic_layers(&mut frame, None, &[pill, cap], 1.2).expect("OpenType composite");
        let changed_px = frame.pixels().filter(|p| p[0] != 22 || p[1] != 24 || p[2] != 28).count();
        assert!(changed_px > 2500, "Expected rich OpenType text & pill pixels, got {changed_px}");
    }

    #[test]
    fn multi_clip_gpu_timeline_render_with_transition_captions_and_ducked_audio() {
        use lumencut_scene::{
            instantiate_motion_template, AnimatedTransform, ClipTransition, GpuTransitionKind,
            TrackKind,
        };
        use std::process::Command;

        let tmp = std::env::temp_dir().join(format!("lc_tl_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let clip_a_path = tmp.join("clip_a.mp4");
        let clip_b_path = tmp.join("clip_b.mp4");
        let out_mp4 = tmp.join("master_gpu.mp4");

        // Synthesize two distinct 1-second video clips with audio via FFmpeg
        assert!(Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x283044:s=320x320:r=24:d=1", "-f", "lavfi", "-i", "sine=f=300:r=48000:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&clip_a_path)
            .status()
            .unwrap()
            .success());
        assert!(Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x884433:s=320x320:r=24:d=1", "-f", "lavfi", "-i", "sine=f=600:r=48000:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
            .arg(&clip_b_path)
            .status()
            .unwrap()
            .success());

        let asset_a = probe_media(&clip_a_path, false).unwrap();
        let asset_b = probe_media(&clip_b_path, false).unwrap();

        let mut proj = Project::new("GPU Multi-Clip E2E", 320, 320, 24.0);
        proj.media_assets.insert(asset_a.id.clone(), asset_a.clone());
        proj.media_assets.insert(asset_b.id.clone(), asset_b.clone());

        let mut c1 = Clip::new("Shot 1", &asset_a.id, TimeRange::from_seconds(0.0, 1.0, 24.0), RationalTime::from_seconds(0.0, 24.0), "bus_dialogue");
        c1.color_dag.nodes[0].contrast = 1.15;
        c1.color_dag.nodes[0].cas_sharpen = 0.5;
        c1.animated_transform = AnimatedTransform::spring_zoom_punch(1.10, 0.5);
        c1.vfx_dag.graphic_layers.push(
            instantiate_motion_template("viral-hook-pill", "LumenCut v1", 0.0, 1.0, Some("#1D7BF2"), SafeZonePreset::None).unwrap()
        );

        let mut c2 = Clip::new("Shot 2", &asset_b.id, TimeRange::from_seconds(0.0, 1.0, 24.0), RationalTime::from_seconds(1.0, 24.0), "bus_dialogue");
        c2.transition_in = Some(ClipTransition { kind: GpuTransitionKind::FilmBurn, duration_s: 0.4 });
        c2.vfx_dag.graphic_layers.push(
            instantiate_motion_template("kinetic-karaoke-captions", "REAL GPU RENDER", 1.0, 1.0, Some("#F59E0B"), SafeZonePreset::None).unwrap()
        );

        let v1 = proj.timeline.tracks.iter_mut().find(|t| t.kind == TrackKind::Video).unwrap();
        v1.items.push(TimelineItem::Clip(c1));
        v1.items.push(TimelineItem::Clip(c2));

        let gpu = GpuRenderer::new_headless().unwrap();
        let opts = TimelineExportOptions {
            width: 320,
            height: 320,
            fps: 24.0,
            use_10bit: false,
            hardware_encode: cfg!(target_os = "macos"),
        };
        let stats = render_timeline_to_mp4(&proj, &gpu, &out_mp4, &opts).expect("Full GPU timeline export");
        assert_eq!(stats.total_frames, 48);
        assert!(out_mp4.exists());

        let probed = probe_media(&out_mp4, false).unwrap();
        assert_eq!(probed.width, 320);
        assert!(probed.has_audio);
        assert!(probed.duration_s >= 1.8);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fail_closed_qc_catches_silent_damage_flash_cut_and_safe_zone_collision() {
        let mut project = Project::new("QC Test", 1080, 1920, 30.0);
        // 1. Muted bus (silent damage)
        project.audio_buses.get_mut("bus_dialogue").unwrap().muted = true;
        // 2. Flash cut (< 3 frames = 0.05s at 30fps) + caption colliding with TikTok bottom bar
        let mut clip = Clip::new(
            "Flash",
            "asset_1",
            TimeRange::from_seconds(0.0, 0.05, 30.0),
            RationalTime::from_seconds(0.5, 30.0), // also causes leading black gap!
            "bus_dialogue",
        );
        clip.vfx_dag.graphic_layers.push(GraphicLayer {
            id: "cap_1".to_string(),
            label: "Bad Caption".to_string(),
            enabled: true,
            kind: GraphicLayerKind::KineticCaption,
            start_s: 0.5,
            duration_s: 1.0,
            z_index: 10,
            behind_subject: false,
            x_norm: 0.5,
            y_norm: 0.90, // collides with TikTok bottom overlay!
            scale: 1.0,
            rotation_deg: 0.0,
            opacity: 1.0,
            text: Some("HELLO".to_string()),
            font_family: None,
            font_size_px: 56.0,
            color_hex: "#FFFFFF".to_string(),
            accent_hex: "#F59E0B".to_string(),
            asset_path: None,
            animation_preset: "pop".to_string(),
            safe_zone: SafeZonePreset::TikTok9x16,
        });
        project.timeline.tracks[0].items.push(TimelineItem::Clip(clip));

        let report = run_qc_gate("agent/bad", &project, None, Some(8.0), None);
        assert!(!report.passed);
        let codes: Vec<&str> = report.checks.iter().map(|c| c.code.as_str()).collect();
        assert!(codes.contains(&"FLASH_CUT"));
        assert!(codes.contains(&"LEADING_BLACK_GAP"));
        assert!(codes.contains(&"SILENT_DAMAGE_MUTED"));
        assert!(codes.contains(&"SAFE_ZONE_COLLISION"));
    }

    #[test]
    fn metal_gpu_fx_emitter_lens_bokeh_motion_blur_planar_warp_and_temporal_denoise() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let mut base = RgbaImage::from_pixel(128, 128, Rgba([80, 75, 70, 255]));
        for y in 40..88 {
            for x in 40..88 {
                base.put_pixel(x, y, Rgba([220, 215, 210, 255]));
            }
        }
        let overlay = RgbaImage::from_pixel(64, 64, Rgba([232, 90, 52, 255]));

        // 1. FX Emitter (BlueTurboFlame) visibly illuminates nozzle pixel
        let em = lumencut_scene::FxEmitterEffect {
            id: "em_1".into(),
            label: "Test Flame".into(),
            enabled: true,
            kind: lumencut_scene::FxEmitterKind::BlueTurboFlame,
            nozzles: vec![lumencut_scene::FxNozzle {
                start_xy: [0.5, 0.5],
                end_xy: [0.5, 0.5],
                dir_xy: [0.0, 1.0],
                start_scale: 1.0,
                end_scale: 1.0,
            }],
            bursts: vec![lumencut_scene::FxBurst { start_s: 0.0, duration_s: 1.0, intensity: 1.2 }],
            bounce_intensity: 0.4,
            suppress_warm_sparks: false,
            suppress_y_min: 0.4,
            clip_duration_s: 1.0,
            track_path: None,
        };
        let flamed = gpu.apply_fx_emitter(&base, &em, 0.25, false).unwrap();
        let px_f = flamed.get_pixel(64, 72);
        assert!(px_f[2] > px_f[0], "Blue turbo flame must raise blue channel over red: {:?}", px_f);

        // 2. Occlusion-Aware Optical Lens Bokeh keeps foreground zone sharp
        let bokeh = lumencut_scene::LensBokehEffect {
            enabled: true,
            radius_px: 12.0,
            bokeh_gain: 1.3,
            use_subject_mask: false,
            keep_sharp_zones: vec![lumencut_scene::LensBokehZone { cx: 0.5, cy: 0.5, rx: 0.2, ry: 0.2, feather: 0.05 }],
            min_sharp_y: 1.2,
        };
        let defocused = gpu.apply_lens_bokeh(&base, None, &bokeh).unwrap();
        assert_eq!(defocused.get_pixel(64, 64), base.get_pixel(64, 64));

        // 3. Velocity Motion Blur runs cleanly on Metal
        let mb = gpu.apply_motion_blur(&base, 0.75, [1.0, 0.0], 0.5).unwrap();
        assert_eq!(mb.dimensions(), (128, 128));

        // 4. Planar 3x3 Homography Warp maps overlay cleanly into center quad [0.25..0.75]^2
        let inv_h = [2.0, 0.0, -0.5, 0.0, 2.0, -0.5, 0.0, 0.0, 1.0];
        let warped = gpu.apply_planar_warp(&base, &overlay, inv_h, 1.0, 0.01).unwrap();
        let center_w = warped.get_pixel(64, 64);
        assert!(center_w[0] > 200 && center_w[2] < 90, "Overlay coral color should land in quad center: {:?}", center_w);

        // 5. Pre-ACES Temporal Bilateral Denoise reduces single-pixel noise without losing dimensions
        let mut noisy = base.clone();
        noisy.put_pixel(10, 10, Rgba([105, 100, 95, 255]));
        let denoised = gpu.apply_temporal_denoise(&noisy, &base, 0.7).unwrap();
        assert!(denoised.get_pixel(10, 10)[0] < 105);
    }

    #[test]
    fn neural_3d_lut_and_bilateral_grid_wgsl_metal_test() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let mut img = RgbaImage::from_pixel(128, 128, Rgba([128, 128, 128, 255]));
        for y in 0..64 {
            for x in 0..128 {
                img.put_pixel(x, y, Rgba([180, 130, 100, 255]));
            }
        }
        let dag = ColorDag::default();

        // 1. Identity 33^3 3D LUT + zero 16x16x8 bilateral grid must match input within <= 1 LSB!
        let id_payload = NeuralLookPayload {
            lut_3d_rgb: Some(NeuralLookPayload::identity_lut_33()),
            lut_strength: 1.0,
            bilateral_grid: Some(vec![[0.0; 4]; BILATERAL_GRID_VEC4_LEN]),
            bilateral_strength: 1.0,
            guide_net: None,
        };
        let out_id = gpu
            .process_frame_with_neural_look(&img, None, None, &dag, Some(&id_payload), &[], &[], RenderViewMode::Graded, 1.0)
            .expect("Identity Neural 3D LUT + bilateral grid render");
        let p_in = img.get_pixel(64, 96);
        let p_id = out_id.image.get_pixel(64, 96);
        for c in 0..3 {
            assert!(
                (p_in[c] as i32 - p_id[c] as i32).abs() <= 2,
                "Identity 3D LUT + bilateral grid drift too high on channel {c}: in={:?} out={:?}",
                p_in,
                p_id
            );
        }

        // 2. Non-identity warm cinema 33^3 LUT (boosts red, cools blue) + spatially varying bilateral grid
        let warm_lut: Vec<[f32; 3]> = NeuralLookPayload::identity_lut_33()
            .into_iter()
            .map(|[r, g, b]| [(r * 1.18).clamp(0.0, 1.0), g, (b * 0.82).clamp(0.0, 1.0)])
            .collect();
        // Bilateral grid: brighten bottom half (y >= 8) via positive bias on all channels
        let mut bg = vec![[0.0f32; 4]; BILATERAL_GRID_VEC4_LEN];
        for z in 0..8 {
            for y in 8..16 {
                for x in 0..16 {
                    let base_idx = ((z * 16 + y) * 16 + x) * 3;
                    bg[base_idx] = [0.0, 0.0, 0.0, 0.45];
                    bg[base_idx + 1] = [0.0, 0.0, 0.0, 0.45];
                    bg[base_idx + 2] = [0.0, 0.0, 0.0, 0.45];
                }
            }
        }
        let styled_payload = NeuralLookPayload {
            lut_3d_rgb: Some(warm_lut),
            lut_strength: 1.0,
            bilateral_grid: Some(bg),
            bilateral_strength: 1.0,
            guide_net: None,
        };
        let out_styled = gpu
            .process_frame_with_neural_look(&img, None, None, &dag, Some(&styled_payload), &[], &[], RenderViewMode::Graded, 1.0)
            .expect("Styled Neural 3D LUT + bilateral grid render");
        let p_bot = out_styled.image.get_pixel(64, 110);
        assert!(p_bot[0] > p_in[0] + 35, "Warm 3D LUT + bottom bilateral boost should lift red strongly: {:?}", p_bot);
        assert!(p_bot[0] > p_bot[2] + 30, "Warm 3D LUT should shift R > B: {:?}", p_bot);
    }

    #[test]
    fn v140_metal_composite_blend_modes_and_edge_light_wrap() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let bg = RgbaImage::from_pixel(128, 128, Rgba([40, 120, 220, 255]));
        let fg = RgbaImage::from_pixel(128, 128, Rgba([20, 20, 20, 255]));
        let mut matte = RgbaImage::from_pixel(128, 128, Rgba([0, 0, 0, 255]));
        for y in 32..96 {
            for x in 32..96 {
                matte.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        // Normal with light-wrap bleeds bright blue background onto dark foreground edge (x=33)
        let wrapped = gpu
            .apply_composite_layer(&bg, &fg, Some(&matte), lumencut_scene::BlendMode::Normal, 1.0, false, 0.85)
            .unwrap();
        let edge_px = wrapped.get_pixel(33, 64);
        let core_px = wrapped.get_pixel(64, 64);
        assert!(edge_px[2] > core_px[2] + 25, "Edge light-wrap must bleed blue bg onto matte rim: edge={:?} core={:?}", edge_px, core_px);

        // Screen & Add blend modes brighten dark base cleanly
        let dark = RgbaImage::from_pixel(128, 128, Rgba([50, 50, 50, 255]));
        let glow = RgbaImage::from_pixel(128, 128, Rgba([120, 80, 40, 255]));
        let screened = gpu.apply_composite_layer(&dark, &glow, None, lumencut_scene::BlendMode::Screen, 1.0, false, 0.0).unwrap();
        let added = gpu.apply_composite_layer(&dark, &glow, None, lumencut_scene::BlendMode::Add, 1.0, false, 0.0).unwrap();
        assert!(screened.get_pixel(64, 64)[0] > 120 && added.get_pixel(64, 64)[0] > 155);
    }

    #[test]
    fn v140_metal_layer_3d_frosted_glass_and_velocity_blur() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        // High-frequency striped background so frosted Dual-Kawase blur visibly smooths it
        let mut bg = RgbaImage::new(160, 120);
        for y in 0..120 {
            for x in 0..160 {
                let c = if ((x / 4) + (y / 4)) % 2 == 0 { 220 } else { 30 };
                bg.put_pixel(x, y, Rgba([c, c / 2, 40, 255]));
            }
        }
        let ui = RgbaImage::from_pixel(128, 96, Rgba([255, 255, 255, 0])); // transparent interior -> pure frosted glass!
        let h_curr = lumencut_scene::compute_plane_inv_homography_3x3(0.0, 0.0, 0.0, 25.0, -10.0, 0.0, 0.55, 0.55, 50.0, 160.0 / 120.0);
        let h_prev = lumencut_scene::compute_plane_inv_homography_3x3(-0.15, 0.0, 0.0, 25.0, -10.0, 0.0, 0.55, 0.55, 50.0, 160.0 / 120.0);
        let out = gpu
            .apply_layer_3d(&bg, &ui, h_curr, h_prev, 1.0, true, [0.75, 0.88, 1.0, 0.25], 0.06, 1.5, 0.6, lumencut_scene::BlendMode::Normal)
            .unwrap();
        // Inside frosted glass slab (center), blue tint + blur must raise blue channel well above raw stripe bg (40)
        assert!(out.get_pixel(80, 60)[2] > 70, "Frosted glass must tint & blur live bg: {:?}", out.get_pixel(80, 60));
    }

    #[test]
    fn v140_metal_jfa_saber_outline_glow_and_particles() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let bg = RgbaImage::from_pixel(160, 160, Rgba([15, 18, 24, 255]));
        let mut mask = RgbaImage::from_pixel(160, 160, Rgba([0, 0, 0, 255]));
        for y in 48..112 {
            for x in 48..112 {
                mask.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        let out = gpu.apply_saber_outline(&bg, &mask, 0.5, 3.0, 24.0, 2.0, 0.8, [0.08, 0.78, 1.0]).unwrap();
        let on_contour = out.get_pixel(48, 80);
        let far_away = out.get_pixel(4, 4);
        assert!(on_contour[2] > far_away[2] + 120, "Saber JFA neon contour must glow brightly on boundary: edge={:?} far={:?}", on_contour, far_away);
    }

    #[test]
    fn v140_metal_screen_clipped_fractal_lightning_and_spill() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let bg = RgbaImage::from_pixel(160, 120, Rgba([18, 20, 26, 255]));
        // Clip lightning strictly inside center screen quad [0.25..0.75]^2
        let clip_h = [2.0, 0.0, -0.5, 0.0, 2.0, -0.5, 0.0, 0.0, 1.0];
        let out = gpu
            .apply_fractal_lightning(&bg, [0.5, 0.5], &[[0.5, 0.25], [0.5, 0.75]], 0.3, 2.0, Some(clip_h), 0.7, 0.22, [0.22, 0.74, 1.0])
            .unwrap();
        let tip = out.get_pixel(80, 60);
        let corner = out.get_pixel(4, 4);
        assert!(tip[2] > 200 && corner[2] < 80, "Lightning origin must ignite brightly while corner stays clean: tip={:?} corner={:?}", tip, corner);
    }

    #[test]
    fn v140_metal_bloom_pupil_glow_radial_blur_and_timeline_tunnel() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let face = RgbaImage::from_pixel(160, 120, Rgba([110, 82, 65, 255]));
        let glow_eyes = gpu
            .apply_emissive_bloom_and_pupils(&face, 0.9, 1.1, Some(([0.40, 0.45], [0.60, 0.45], 0.025, 4.0)), 0.95, [1.0, 1.0, 1.0])
            .unwrap();
        let lp = glow_eyes.get_pixel(64, 54);
        let cheek = glow_eyes.get_pixel(80, 95);
        assert!(lp[0] > 235 && lp[1] > 235 && lp[2] > 235, "Pupil glow must burn pure white: {:?}", lp);
        assert!((cheek[0] as i32 - cheek[2] as i32).abs() <= 12, "B&W face flash should desaturate cheek: {:?}", cheek);

        let tunnel = gpu.render_timeline_tunnel(160, 120, None, 1.2, 6.0, 1.1, [0.18, 0.72, 1.0]).unwrap();
        let rzb = gpu.apply_radial_zoom_blur(&tunnel, [0.5, 0.5], 0.18, 0.03, 0.1).unwrap();
        assert_eq!(rzb.dimensions(), (160, 120));
        let mean_luma: f32 = rzb.pixels().map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / 3.0).sum::<f32>() / (160.0 * 120.0);
        assert!(mean_luma > 15.0, "3D timeline tunnel + radial zoom blur must render non-black geometry: mean={mean_luma}");
    }

    #[test]
    fn v140_metal_frosted_glass_and_stacked_vfx_perf_gate() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let w = 960u32;
        let h = 540u32;
        let bg = RgbaImage::from_pixel(w, h, Rgba([40, 35, 30, 255]));
        let ui = RgbaImage::from_pixel(640, 360, Rgba([180, 220, 255, 160]));
        let mut mask = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 255]));
        for y in 120..420 {
            for x in 320..640 {
                mask.put_pixel(x, y, Rgba([255, 255, 255, 255]));
            }
        }
        let h_curr = lumencut_scene::compute_plane_inv_homography_3x3(0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.7, 0.6, 50.0, 16.0 / 9.0);
        // Warm up GPU pool
        let _ = gpu.apply_layer_3d(&bg, &ui, h_curr, h_curr, 1.0, true, [0.8, 0.9, 1.0, 0.2], 0.05, 1.5, 0.5, lumencut_scene::BlendMode::Normal).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            let _ = gpu.apply_layer_3d(&bg, &ui, h_curr, h_curr, 1.0, true, [0.8, 0.9, 1.0, 0.2], 0.05, 1.5, 0.5, lumencut_scene::BlendMode::Normal).unwrap();
        }
        let frosted_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let t1 = std::time::Instant::now();
        let s1 = gpu.apply_saber_outline(&bg, &mask, 0.5, 3.0, 28.0, 1.8, 0.85, [0.08, 0.78, 1.0]).unwrap();
        let s2 = gpu.apply_fractal_lightning(&s1, [0.5, 0.5], &[[0.5, 0.15], [0.5, 0.85]], 0.5, 1.6, None, 0.8, 0.25, [0.22, 0.74, 1.0]).unwrap();
        let _s3 = gpu.apply_emissive_bloom_and_pupils(&s2, 0.85, 1.1, None, 0.0, [1.0, 1.0, 1.0]).unwrap();
        let stacked_ms = t1.elapsed().as_secs_f64() * 1000.0;

        eprintln!("V140_METAL_PERF_960x540: frosted_3d_hud_ms={frosted_ms:.2} stacked_saber_lightning_bloom_ms={stacked_ms:.2}");
        assert!(frosted_ms < 60.0 && stacked_ms < 120.0, "Unexpected Metal stall: frosted={frosted_ms:.2}ms stacked={stacked_ms:.2}ms");
    }

    #[test]
    fn v140_metal_planar_warp_accepts_animated_sequence_frames() {
        let gpu = GpuRenderer::new_headless().expect("Metal GPU adapter required");
        let base = RgbaImage::from_pixel(128, 128, Rgba([20, 22, 26, 255]));
        let f0 = RgbaImage::from_pixel(64, 64, Rgba([240, 40, 40, 255]));
        let f1 = RgbaImage::from_pixel(64, 64, Rgba([40, 240, 90, 255]));
        let inv_h = [2.0, 0.0, -0.5, 0.0, 2.0, -0.5, 0.0, 0.0, 1.0];
        let o0 = gpu.apply_planar_warp(&base, &f0, inv_h, 1.0, 0.01).unwrap();
        let o1 = gpu.apply_planar_warp(&base, &f1, inv_h, 1.0, 0.01).unwrap();
        assert!(o0.get_pixel(64, 64)[0] > 200 && o1.get_pixel(64, 64)[1] > 200);
    }
}
