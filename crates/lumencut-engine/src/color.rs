use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use lumencut_scene::{ColorDag, ColorNode, ShaderEffect, ShaderEffectKind, VirtualLight, VirtualLightKind};
use std::path::Path;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GradeUniforms {
    pub lift_exposure: [f32; 4],
    pub gamma_contrast: [f32; 4],
    pub gain_pivot: [f32; 4],
    pub offset_sat: [f32; 4],
    pub wb_rolloff: [f32; 4],
    pub cdl_slope: [f32; 4],
    pub cdl_offset: [f32; 4],
    pub cdl_power: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LightDataUniform {
    pub pos_kind: [f32; 4],
    pub dir_radius: [f32; 4],
    pub color_intensity: [f32; 4],
    pub falloff_amb_mask: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RelightUniforms {
    pub light_count: [f32; 4],
    pub lights: [LightDataUniform; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VfxUniforms {
    pub halation_grain_glow_ca: [f32; 4],
    pub vignette_halftone_seed_en: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderViewMode {
    Graded,
    FalseColor,
    Raw,
    Normals,
    Mask,
}

/// Convert color temperature in Kelvin (2000K..12000K) to normalized linear RGB tint.
pub fn kelvin_to_rgb(kelvin: f32) -> [f32; 3] {
    let temp = (kelvin.clamp(1500.0, 15000.0)) / 100.0;
    let r = if temp <= 66.0 {
        255.0
    } else {
        (329.69873 * (temp - 60.0).powf(-0.13320476)).clamp(0.0, 255.0)
    };
    let g = if temp <= 66.0 {
        (99.4708 * temp.ln() - 161.11957).clamp(0.0, 255.0)
    } else {
        (288.12216 * (temp - 60.0).powf(-0.07551485)).clamp(0.0, 255.0)
    };
    let b = if temp >= 66.0 {
        255.0
    } else if temp <= 19.0 {
        0.0
    } else {
        (138.51773 * (temp - 10.0).ln() - 305.0448).clamp(0.0, 255.0)
    };
    [r / 255.0, g / 255.0, b / 255.0]
}

/// Pack active ColorDag primary/CDL nodes into a GPU GradeUniforms buffer.
pub fn pack_grade_uniforms(dag: &ColorDag, view_mode: RenderViewMode) -> GradeUniforms {
    let mut lift = [0.0_f32; 3];
    let mut gamma = [0.0_f32; 3];
    let mut gain = [1.0_f32; 3];
    let mut offset = [0.0_f32; 3];
    let mut exposure = 0.0_f32;
    let mut contrast = 1.0_f32;
    let mut pivot = 0.435_f32;
    let mut saturation = 1.0_f32;
    let mut temp_k_accum = 0.0_f32;
    let mut tint = 0.0_f32;
    let mut rolloff = 0.0_f32;
    let mut cdl_slope = [1.0_f32; 3];
    let mut cdl_offset = [0.0_f32; 3];
    let mut cdl_power = [1.0_f32; 3];
    let mut any_enabled = false;

    for node in &dag.nodes {
        if !node.enabled {
            continue;
        }
        any_enabled = true;
        for c in 0..3 {
            lift[c] += node.lift[c];
            gamma[c] += node.gamma[c];
            gain[c] *= node.gain[c];
            offset[c] += node.offset[c];
            cdl_slope[c] *= node.cdl_slope[c];
            cdl_offset[c] += node.cdl_offset[c];
            cdl_power[c] *= node.cdl_power[c];
        }
        exposure += node.exposure_stops;
        contrast *= node.contrast;
        pivot = node.pivot;
        saturation *= node.saturation;
        // Relative to 6500K neutral: warmer > 0, cooler < 0
        temp_k_accum += (6500.0 - node.temperature_k) / 2500.0;
        tint += node.tint;
        rolloff = rolloff.max(node.highlight_rolloff);
    }

    let vm = match view_mode {
        RenderViewMode::Graded => 0.0,
        RenderViewMode::FalseColor => 1.0,
        RenderViewMode::Raw | RenderViewMode::Normals | RenderViewMode::Mask => 2.0,
    };

    GradeUniforms {
        lift_exposure: [lift[0], lift[1], lift[2], exposure],
        gamma_contrast: [gamma[0], gamma[1], gamma[2], contrast],
        gain_pivot: [gain[0], gain[1], gain[2], pivot],
        offset_sat: [offset[0], offset[1], offset[2], saturation],
        wb_rolloff: [temp_k_accum.clamp(-1.5, 1.5), tint.clamp(-1.0, 1.0), rolloff, vm],
        cdl_slope: [cdl_slope[0], cdl_slope[1], cdl_slope[2], if any_enabled { 1.0 } else { 0.0 }],
        cdl_offset: [cdl_offset[0], cdl_offset[1], cdl_offset[2], 0.0],
        cdl_power: [cdl_power[0], cdl_power[1], cdl_power[2], 0.0],
    }
}

pub fn pack_relight_uniforms(lights: &[VirtualLight], debug_normals: bool) -> RelightUniforms {
    let zero_light = LightDataUniform {
        pos_kind: [0.0; 4],
        dir_radius: [0.0, 0.0, -1.0, 0.5],
        color_intensity: [1.0, 1.0, 1.0, 0.0],
        falloff_amb_mask: [1.5, 0.0, 0.0, 0.0],
    };
    let mut packed = [zero_light; 4];
    let count = lights.len().min(4);
    for (i, l) in lights.iter().take(4).enumerate() {
        let kind_f = match l.kind {
            VirtualLightKind::Directional => 0.0,
            VirtualLightKind::Point => 1.0,
            VirtualLightKind::Spot => 2.0,
            VirtualLightKind::Rim => 3.0,
        };
        let k_rgb = kelvin_to_rgb(l.color_kelvin);
        let col = [
            l.color_rgb[0] * k_rgb[0],
            l.color_rgb[1] * k_rgb[1],
            l.color_rgb[2] * k_rgb[2],
        ];
        packed[i] = LightDataUniform {
            pos_kind: [l.position[0], l.position[1], l.position[2], kind_f],
            dir_radius: [l.direction[0], l.direction[1], l.direction[2], l.radius],
            color_intensity: [col[0], col[1], col[2], l.intensity],
            falloff_amb_mask: [
                l.falloff,
                l.ambient_fill,
                if l.mask_id.is_some() { 1.0 } else { 0.0 },
                if l.enabled { 1.0 } else { 0.0 },
            ],
        };
    }
    RelightUniforms {
        light_count: [count as f32, if debug_normals { 1.0 } else { 0.0 }, 0.0, 0.0],
        lights: packed,
    }
}

pub fn pack_vfx_uniforms(effects: &[ShaderEffect], frame_seed: f32) -> VfxUniforms {
    let mut halation = 0.0_f32;
    let mut grain = 0.0_f32;
    let mut glow = 0.0_f32;
    let mut ca = 0.0_f32;
    let mut vignette = 0.0_f32;
    let mut halftone = 0.0_f32;
    let mut enabled = false;

    for fx in effects {
        if !fx.enabled || fx.intensity <= 0.0 {
            continue;
        }
        enabled = true;
        match fx.kind {
            ShaderEffectKind::Halation => halation += fx.intensity,
            ShaderEffectKind::FilmGrain => grain += fx.intensity,
            ShaderEffectKind::Glow => glow += fx.intensity,
            ShaderEffectKind::ChromaticAberration => ca += fx.intensity,
            ShaderEffectKind::Vignette => vignette += fx.intensity,
            ShaderEffectKind::Halftone => halftone += fx.intensity,
            ShaderEffectKind::PaperTear => grain += fx.intensity * 0.25,
        }
    }

    VfxUniforms {
        halation_grain_glow_ca: [halation, grain, glow, ca],
        vignette_halftone_seed_en: [vignette, halftone, frame_seed, if enabled { 1.0 } else { 0.0 }],
    }
}

/// Pure-Rust OpenColorIO (ocio-rs 2.5.2) ACES 2.0 transform helper & `.cube` 3D LUT applier.
pub struct OcioManager {
    config: ocio::Config,
}

impl OcioManager {
    pub fn aces_2_0() -> Result<Self> {
        let config = ocio::Config::create_from_builtin_config("cg-config-v4.0.0_aces-v2.0_ocio-v2.5")
            .or_else(|_| ocio::Config::create_from_builtin_config("studio-config-v4.0.0_aces-v2.0_ocio-v2.5"))
            .map_err(|e| anyhow!("Failed to load built-in OCIO ACES 2.0 config: {e}"))?;
        Ok(Self { config })
    }

    pub fn ocio_version(&self) -> &'static str {
        ocio::OCIO_VERSION
    }

    /// Transform a single RGB triplet via OCIO CPU processor (useful for exact ACES 2.0 calibration checks).
    pub fn transform_rgb(&self, src_space: &str, dst_space: &str, mut rgb: [f32; 3]) -> Result<[f32; 3]> {
        let proc = self
            .config
            .get_processor(src_space, dst_space)
            .map_err(|e| anyhow!("OCIO processor {src_space} -> {dst_space} failed: {e}"))?;
        let cpu = proc.default_cpu_processor();
        cpu.apply_rgb(&mut rgb);
        Ok(rgb)
    }

    /// Apply a `.cube` 3D LUT file via OCIO FileTransform with `intensity` blend onto an RGBA8 image.
    pub fn apply_cube_lut_rgba(&self, lut_path: &Path, intensity: f32, img: &mut image::RgbaImage) -> Result<()> {
        if !lut_path.exists() {
            return Err(anyhow!("LUT file not found: {}", lut_path.display()));
        }
        let ft = ocio::FileTransform::new(lut_path.to_string_lossy().as_ref());
        let proc = self
            .config
            .get_processor_for_transform(&ft.into(), ocio::TransformDirection::Forward)
            .map_err(|e| anyhow!("OCIO FileTransform failed for {}: {e}", lut_path.display()))?;
        let cpu = proc.default_cpu_processor();
        let alpha = intensity.clamp(0.0, 1.0);
        for px in img.pixels_mut() {
            let orig = [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0];
            let mut mapped = orig;
            cpu.apply_rgb(&mut mapped);
            for c in 0..3 {
                let v = orig[c] * (1.0 - alpha) + mapped[c] * alpha;
                px[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Ok(())
    }
}

/// Build an FFmpeg video filter chain approximating ColorNode settings for fast full-timeline exports
/// when rendering directly via FFmpeg.
pub fn build_ffmpeg_grade_vf(node: &ColorNode) -> String {
    let brightness = (node.exposure_stops * 0.12 + node.offset[0]).clamp(-0.6, 0.6);
    let contrast = node.contrast.clamp(0.4, 2.2);
    let sat = node.saturation.clamp(0.0, 2.5);
    let gamma = (1.0 + node.gamma[1]).clamp(0.3, 3.0);
    let temp_shift = ((6500.0 - node.temperature_k) / 4000.0).clamp(-0.4, 0.4);
    let mut filters = vec![
        format!("eq=brightness={brightness:.3}:contrast={contrast:.3}:saturation={sat:.3}:gamma={gamma:.3}"),
        format!("colorbalance=rm={temp_shift:.3}:bm={:.3}", -temp_shift),
    ];
    if let Some(lut) = &node.lut_path {
        if Path::new(lut).exists() {
            filters.push(format!("lut3d='{}'", lut.replace('\'', "\\'")));
        }
    }
    filters.join(",")
}
