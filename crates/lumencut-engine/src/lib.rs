pub mod color;
pub mod gpu;
pub mod graphics;
pub mod media;
pub mod qc;

pub use color::{build_ffmpeg_grade_vf, kelvin_to_rgb, OcioManager, RenderViewMode};
pub use gpu::{validate_all_wgsl_shaders, FrameRenderOutput, GpuRenderer, ScopesTelemetry};
pub use graphics::composite_graphic_layers;
pub use media::{
    export_10bit_master_from_source, extract_audio_wav, extract_frame_rgba, generate_scrub_proxy,
    probe_media,
};
pub use qc::{run_qc_gate, QcCheck, QcReport, QcSeverity};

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
}
