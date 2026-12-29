use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RationalTime {
    pub value: f64,
    pub rate: f64,
}

impl RationalTime {
    pub fn new(value: f64, rate: f64) -> Self {
        Self { value, rate }
    }

    pub fn from_seconds(seconds: f64, rate: f64) -> Self {
        Self {
            value: (seconds * rate).round(),
            rate,
        }
    }

    pub fn to_seconds(self) -> f64 {
        if self.rate <= 0.0 {
            0.0
        } else {
            self.value / self.rate
        }
    }

    pub fn to_frames(self) -> i64 {
        self.value.round() as i64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TimeRange {
    pub start_time: RationalTime,
    pub duration: RationalTime,
}

impl TimeRange {
    pub fn from_seconds(start_s: f64, duration_s: f64, rate: f64) -> Self {
        Self {
            start_time: RationalTime::from_seconds(start_s, rate),
            duration: RationalTime::from_seconds(duration_s, rate),
        }
    }

    pub fn end_seconds(self) -> f64 {
        self.start_time.to_seconds() + self.duration.to_seconds()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    AcesCct,
    AcesCg,
    DaVinciIntermediate,
    Rec709,
    Rec2100Pq,
    Hlg,
    DisplayP3,
    Srgb,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaAsset {
    pub id: String,
    pub name: String,
    pub source_path: String,
    pub proxy_path: Option<String>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
    pub bit_depth: u8,
    pub codec: String,
    pub color_primaries: String,
    pub has_audio: bool,
    pub is_reference: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackKind {
    Video,
    Graphics,
    Captions,
    Audio,
    MusicStem,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transform2D {
    pub x: f32,
    pub y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rotation_deg: f32,
    pub opacity: f32,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            rotation_deg: 0.0,
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeedPoint {
    pub time_s: f64,
    pub speed: f32,
    pub ease: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorNodeKind {
    PrimaryWheels,
    Cdl,
    SplineCurves,
    ColorSlice,
    HslQualifier,
    PowerWindow,
    Lut3D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskRouting {
    #[default]
    FullFrame,
    SubjectOnly,
    BackgroundOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PowerWindowShape {
    #[default]
    Ellipse,
    LinearGradient,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PowerWindow {
    pub enabled: bool,
    #[serde(default)]
    pub shape: PowerWindowShape,
    pub center_x: f32,
    pub center_y: f32,
    pub radius_x: f32,
    pub radius_y: f32,
    #[serde(default)]
    pub rotation_deg: f32,
    pub feather: f32,
    #[serde(default)]
    pub invert: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HslQualifier {
    pub enabled: bool,
    /// Center hue in degrees [0..360)
    pub hue_center_deg: f32,
    /// Half-width of accepted hue band in degrees (e.g. 25.0)
    pub hue_width_deg: f32,
    pub sat_min: f32,
    pub sat_max: f32,
    pub luma_min: f32,
    pub luma_max: f32,
    pub softness: f32,
    #[serde(default)]
    pub invert: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorNode {
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub kind: ColorNodeKind,
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    pub offset: [f32; 3],
    pub exposure_stops: f32,
    pub contrast: f32,
    pub pivot: f32,
    pub temperature_k: f32,
    pub tint: f32,
    pub saturation: f32,
    pub highlight_rolloff: f32,
    pub cdl_slope: [f32; 3],
    pub cdl_offset: [f32; 3],
    pub cdl_power: [f32; 3],
    pub lut_path: Option<String>,
    pub lut_intensity: f32,
    pub mask_id: Option<String>,
    #[serde(default)]
    pub mask_routing: MaskRouting,
    #[serde(default)]
    pub power_window: Option<PowerWindow>,
    #[serde(default)]
    pub hsl_qualifier: Option<HslQualifier>,
    #[serde(default)]
    pub hue_shift_deg: f32,
    #[serde(default)]
    pub midtone_detail: f32,
    #[serde(default)]
    pub cas_sharpen: f32,
}

impl ColorNode {
    pub fn primary_default(label: impl Into<String>) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            label: label.into(),
            enabled: true,
            kind: ColorNodeKind::PrimaryWheels,
            lift: [0.0, 0.0, 0.0],
            gamma: [0.0, 0.0, 0.0],
            gain: [1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0],
            exposure_stops: 0.0,
            contrast: 1.0,
            pivot: 0.435,
            temperature_k: 6500.0,
            tint: 0.0,
            saturation: 1.0,
            highlight_rolloff: 0.15,
            cdl_slope: [1.0, 1.0, 1.0],
            cdl_offset: [0.0, 0.0, 0.0],
            cdl_power: [1.0, 1.0, 1.0],
            lut_path: None,
            lut_intensity: 1.0,
            mask_id: None,
            mask_routing: MaskRouting::FullFrame,
            power_window: None,
            hsl_qualifier: None,
            hue_shift_deg: 0.0,
            midtone_detail: 0.0,
            cas_sharpen: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorDag {
    pub ocio_idt: String,
    pub working_space: ColorSpace,
    pub nodes: Vec<ColorNode>,
    pub ocio_odt: String,
}

impl Default for ColorDag {
    fn default() -> Self {
        Self {
            ocio_idt: "Rec.709".to_string(),
            working_space: ColorSpace::AcesCct,
            nodes: vec![ColorNode::primary_default("Primary Balance")],
            ocio_odt: "Rec.709".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VirtualLightKind {
    Directional,
    Point,
    Spot,
    Rim,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualLight {
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub kind: VirtualLightKind,
    /// Normalized screen-space + depth coordinates: x,y in [0..1], z in [0.1..2.0]
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color_kelvin: f32,
    pub color_rgb: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub falloff: f32,
    pub ambient_fill: f32,
    pub mask_id: Option<String>,
}

impl VirtualLight {
    pub fn key_light_default() -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            label: "Warm Key Light".to_string(),
            enabled: true,
            kind: VirtualLightKind::Point,
            position: [0.28, 0.25, 0.65],
            direction: [0.4, 0.3, -0.86],
            color_kelvin: 4200.0,
            color_rgb: [1.0, 0.84, 0.66],
            intensity: 0.75,
            radius: 0.55,
            falloff: 1.4,
            ambient_fill: 0.08,
            mask_id: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShaderEffectKind {
    Halation,
    FilmGrain,
    Glow,
    PaperTear,
    Halftone,
    ChromaticAberration,
    Vignette,
    Sharpen,
    Clarity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderEffect {
    pub id: String,
    pub enabled: bool,
    pub kind: ShaderEffectKind,
    pub intensity: f32,
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphicLayerKind {
    KineticCaption,
    SvgVector,
    CutoutSticker,
    MotionTemplate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafeZonePreset {
    None,
    TikTok9x16,
    Reels9x16,
    YouTube16x9,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphicLayer {
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub kind: GraphicLayerKind,
    pub start_s: f64,
    pub duration_s: f64,
    pub z_index: i32,
    pub behind_subject: bool,
    pub x_norm: f32,
    pub y_norm: f32,
    pub scale: f32,
    pub rotation_deg: f32,
    pub opacity: f32,
    pub text: Option<String>,
    pub font_family: Option<String>,
    pub font_size_px: f32,
    pub color_hex: String,
    pub accent_hex: String,
    pub asset_path: Option<String>,
    pub animation_preset: String,
    pub safe_zone: SafeZonePreset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxEmitterKind {
    BlueTurboFlame,
    AmberFire,
    PlasmaJet,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FxNozzle {
    pub start_xy: [f32; 2],
    pub end_xy: [f32; 2],
    /// Normalized jet direction in screen UV space (e.g. [0.0, 1.0] downward/outward)
    pub dir_xy: [f32; 2],
    pub start_scale: f32,
    pub end_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FxBurst {
    /// Clip-local burst start time in seconds
    pub start_s: f64,
    /// Burst duration in seconds
    pub duration_s: f64,
    /// Peak flame intensity (typically 0.8..1.6)
    pub intensity: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FxEmitterEffect {
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub kind: FxEmitterKind,
    pub nozzles: Vec<FxNozzle>,
    pub bursts: Vec<FxBurst>,
    pub bounce_intensity: f32,
    pub suppress_warm_sparks: bool,
    pub suppress_y_min: f32,
    pub clip_duration_s: f64,
    /// Optional cached `.track.json` path binding nozzle positions per frame (zero manual keyframes)
    #[serde(default)]
    pub track_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanarOverlay {
    pub id: String,
    pub enabled: bool,
    pub track_path: String,
    /// Accepts a single static PNG/JPG, a frame-numbered sequence directory (`frame_%04d.png`), or a video clip.
    pub replacement_media_path: String,
    pub feather: f32,
    pub opacity: f32,
    #[serde(default)]
    pub sequence_fps: Option<f64>,
}

/// GPU multi-track compositing blend modes (`composite_layer.wgsl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Normal,
    Screen,
    Add,
    Multiply,
    Overlay,
}

impl BlendMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Normal => 0,
            Self::Screen => 1,
            Self::Add => 2,
            Self::Multiply => 3,
            Self::Overlay => 4,
        }
    }
}

/// Single keyframe for a 2.5D/3D AR or UI layer (`layer_3d.wgsl`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Transform3DKeyframe {
    pub time_s: f64,
    /// Horizontal offset in NDC `[-1..1]` (`0` = center)
    pub x: f32,
    /// Vertical offset in NDC `[-1..1]` (`0` = center)
    pub y: f32,
    /// Camera-space depth offset (`0` = focal plane, `> 0` farther away, `< 0` closer)
    pub z: f32,
    pub rx_deg: f32,
    pub ry_deg: f32,
    pub rz_deg: f32,
    pub sx: f32,
    pub sy: f32,
    pub opacity: f32,
}

impl Default for Transform3DKeyframe {
    fn default() -> Self {
        Self {
            time_s: 0.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            rx_deg: 0.0,
            ry_deg: 0.0,
            rz_deg: 0.0,
            sx: 0.55,
            sy: 0.55,
            opacity: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layer3DTransform {
    pub enabled: bool,
    pub fov_deg: f32,
    pub frosted_glass: bool,
    /// RGBA glass tint (e.g. `[0.78, 0.88, 1.0, 0.18]` for Apple visionOS glass)
    pub glass_tint: [f32; 4],
    pub glass_radius_px: f32,
    pub refraction_px: f32,
    pub motion_blur_shutter: f32,
    pub keyframes: Vec<Transform3DKeyframe>,
}

impl Default for Layer3DTransform {
    fn default() -> Self {
        Self {
            enabled: true,
            fov_deg: 50.0,
            frosted_glass: false,
            glass_tint: [0.82, 0.90, 1.0, 0.18],
            glass_radius_px: 28.0,
            refraction_px: 1.5,
            motion_blur_shutter: 0.5,
            keyframes: vec![Transform3DKeyframe::default()],
        }
    }
}

impl Layer3DTransform {
    pub fn sample(&self, local_t_s: f64) -> Transform3DKeyframe {
        if self.keyframes.is_empty() {
            return Transform3DKeyframe::default();
        }
        if self.keyframes.len() == 1 || local_t_s <= self.keyframes[0].time_s {
            return self.keyframes[0];
        }
        let last = *self.keyframes.last().unwrap();
        if local_t_s >= last.time_s {
            return last;
        }
        for w in self.keyframes.windows(2) {
            let a = w[0];
            let b = w[1];
            if local_t_s >= a.time_s && local_t_s <= b.time_s {
                let u = ((local_t_s - a.time_s) / (b.time_s - a.time_s).max(1e-6)).clamp(0.0, 1.0) as f32;
                let s = u * u * (3.0 - 2.0 * u);
                let lerp = |p: f32, q: f32| p + (q - p) * s;
                return Transform3DKeyframe {
                    time_s: local_t_s,
                    x: lerp(a.x, b.x),
                    y: lerp(a.y, b.y),
                    z: lerp(a.z, b.z),
                    rx_deg: lerp(a.rx_deg, b.rx_deg),
                    ry_deg: lerp(a.ry_deg, b.ry_deg),
                    rz_deg: lerp(a.rz_deg, b.rz_deg),
                    sx: lerp(a.sx, b.sx),
                    sy: lerp(a.sy, b.sy),
                    opacity: lerp(a.opacity, b.opacity),
                };
            }
        }
        last
    }
}

/// Ordered multi-track compositing layer (`V1..Vn`, 3D frosted HUD sequences, foreground hand occluders, double-exposure B-roll).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoLayerSpec {
    pub id: String,
    pub track_index: i32,
    pub z_index: i32,
    /// Path to video file, static PNG/JPG, or directory containing `frame_%04d.png`.
    pub media_path: String,
    pub in_s: f64,
    pub out_s: f64,
    #[serde(default)]
    pub blend_mode: BlendMode,
    pub opacity: f32,
    #[serde(default)]
    pub matte_path: Option<String>,
    #[serde(default)]
    pub invert_matte: bool,
    /// 4–8 px edge light-wrap bleeding background onto foreground matte edge (0.0..1.0).
    #[serde(default)]
    pub light_wrap_strength: f32,
    #[serde(default)]
    pub transform_3d: Option<Layer3DTransform>,
}

/// Pro VFX & AR GPU shader effects (`v1.4.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArShaderFxKind {
    SaberOutline,
    FractalLightning,
    RadialZoomBlur,
    EmissiveBloom,
    PupilGlow,
    TimelineTunnel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArShaderFxSpec {
    pub id: String,
    pub enabled: bool,
    pub target_id: String,
    pub kind: ArShaderFxKind,
    pub in_s: f64,
    pub out_s: f64,
    #[serde(default)]
    pub params: serde_json::Value,
    #[serde(default)]
    pub bindings: serde_json::Value,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimeRemapPoint {
    /// Clip-local output time in seconds
    pub time_s: f64,
    /// Playback speed multiplier (0.15x .. 8.0x)
    pub speed: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeRemapTrack {
    pub enabled: bool,
    pub optical_flow: bool,
    pub motion_blur_strength: f32,
    pub preset: String,
    pub points: Vec<TimeRemapPoint>,
}

impl TimeRemapTrack {
    pub fn from_preset(preset: &str, duration_s: f64, optical_flow: bool) -> Self {
        let d = duration_s.max(0.5);
        let points = match preset {
            "hero_bullet_time" => vec![
                TimeRemapPoint { time_s: 0.0, speed: 2.2 },
                TimeRemapPoint { time_s: d * 0.22, speed: 0.30 },
                TimeRemapPoint { time_s: d * 0.72, speed: 0.30 },
                TimeRemapPoint { time_s: d, speed: 2.0 },
            ],
            "flash_in_out" => vec![
                TimeRemapPoint { time_s: 0.0, speed: 3.5 },
                TimeRemapPoint { time_s: d * 0.18, speed: 1.0 },
                TimeRemapPoint { time_s: d * 0.82, speed: 1.0 },
                TimeRemapPoint { time_s: d, speed: 3.5 },
            ],
            "smooth_whip_accel" => vec![
                TimeRemapPoint { time_s: 0.0, speed: 0.85 },
                TimeRemapPoint { time_s: d * 0.65, speed: 1.10 },
                TimeRemapPoint { time_s: d, speed: 3.80 },
            ],
            _ => vec![
                // montage_drop_dip: fast entry -> dramatic slow-mo dip on drop -> snappy exit
                TimeRemapPoint { time_s: 0.0, speed: 2.6 },
                TimeRemapPoint { time_s: d * 0.28, speed: 0.45 },
                TimeRemapPoint { time_s: d * 0.68, speed: 0.65 },
                TimeRemapPoint { time_s: d, speed: 2.2 },
            ],
        };
        Self {
            enabled: true,
            optical_flow,
            motion_blur_strength: 0.65,
            preset: preset.to_string(),
            points,
        }
    }

    pub fn velocity_at(&self, t_s: f64) -> f32 {
        if !self.enabled || self.points.is_empty() {
            return 1.0;
        }
        if self.points.len() == 1 || t_s <= self.points[0].time_s {
            return self.points[0].speed.clamp(0.15, 8.0);
        }
        let last = self.points.last().unwrap();
        if t_s >= last.time_s {
            return last.speed.clamp(0.15, 8.0);
        }
        for w in self.points.windows(2) {
            let a = w[0];
            let b = w[1];
            if t_s >= a.time_s && t_s <= b.time_s {
                let u = ((t_s - a.time_s) / (b.time_s - a.time_s).max(1e-6)).clamp(0.0, 1.0) as f32;
                // Smoothstep cubic Bezier ease between velocity knots
                let s = u * u * (3.0 - 2.0 * u);
                return (a.speed + (b.speed - a.speed) * s).clamp(0.15, 8.0);
            }
        }
        1.0
    }

    /// Integrate velocity curve to map output time `out_t_s` -> source clip time `src_t_s`.
    pub fn source_time_at(&self, out_t_s: f64) -> f64 {
        if !self.enabled || self.points.is_empty() || out_t_s <= 0.0 {
            return out_t_s.max(0.0);
        }
        let steps = ((out_t_s * 60.0).ceil() as usize).clamp(4, 1200);
        let dt = out_t_s / steps as f64;
        let mut acc = 0.0_f64;
        for i in 0..steps {
            let mid_t = (i as f64 + 0.5) * dt;
            acc += self.velocity_at(mid_t) as f64 * dt;
        }
        acc
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensBokehZone {
    pub cx: f32,
    pub cy: f32,
    pub rx: f32,
    pub ry: f32,
    pub feather: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensBokehEffect {
    pub enabled: bool,
    pub radius_px: f32,
    pub bokeh_gain: f32,
    pub use_subject_mask: bool,
    pub keep_sharp_zones: Vec<LensBokehZone>,
    /// Optional vertical lower-body protection (pixels below this y with smooth fade stay sharp; set >= 1.1 to disable)
    pub min_sharp_y: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpatialVfxDag {
    pub depth_normal_cache_id: Option<String>,
    pub subject_mask_id: Option<String>,
    pub relight_lights: Vec<VirtualLight>,
    pub shader_fx: Vec<ShaderEffect>,
    pub graphic_layers: Vec<GraphicLayer>,
    #[serde(default)]
    pub fx_emitters: Vec<FxEmitterEffect>,
    #[serde(default)]
    pub lens_bokeh: Option<LensBokehEffect>,
    #[serde(default)]
    pub planar_overlays: Vec<PlanarOverlay>,
    #[serde(default)]
    pub temporal_denoise_strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    pub name: String,
    pub media_asset_id: String,
    pub source_range: TimeRange,
    pub timeline_start: RationalTime,
    pub enabled: bool,
    pub transform: Transform2D,
    #[serde(default)]
    pub animated_transform: crate::animation::AnimatedTransform,
    #[serde(default)]
    pub transition_in: Option<crate::animation::ClipTransition>,
    #[serde(default)]
    pub time_remap: Option<TimeRemapTrack>,
    pub speed_ramp: Vec<SpeedPoint>,
    pub color_dag: ColorDag,
    pub vfx_dag: SpatialVfxDag,
    pub audio_gain_db: f32,
    pub muted: bool,
    pub bus_id: String,
}

impl Clip {
    pub fn new(
        name: impl Into<String>,
        media_asset_id: impl Into<String>,
        source_range: TimeRange,
        timeline_start: RationalTime,
        bus_id: impl Into<String>,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            name: name.into(),
            media_asset_id: media_asset_id.into(),
            source_range,
            timeline_start,
            enabled: true,
            transform: Transform2D::default(),
            animated_transform: crate::animation::AnimatedTransform::default(),
            transition_in: None,
            time_remap: None,
            speed_ramp: Vec::new(),
            color_dag: ColorDag::default(),
            vfx_dag: SpatialVfxDag::default(),
            audio_gain_db: 0.0,
            muted: false,
            bus_id: bus_id.into(),
        }
    }

    pub fn timeline_end_s(&self) -> f64 {
        self.timeline_start.to_seconds() + self.source_range.duration.to_seconds()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gap {
    pub id: String,
    pub duration: RationalTime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transition {
    pub id: String,
    pub kind: String,
    pub in_offset: RationalTime,
    pub out_offset: RationalTime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "item_type", rename_all = "snake_case")]
pub enum TimelineItem {
    Clip(Clip),
    Gap(Gap),
    Transition(Transition),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track {
    pub id: String,
    pub name: String,
    pub kind: TrackKind,
    pub muted: bool,
    pub locked: bool,
    pub items: Vec<TimelineItem>,
}

impl Track {
    pub fn new(name: impl Into<String>, kind: TrackKind) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            name: name.into(),
            kind,
            muted: false,
            locked: false,
            items: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timeline {
    pub name: String,
    pub tracks: Vec<Track>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioBus {
    pub id: String,
    pub name: String,
    pub gain_db: f32,
    pub muted: bool,
    pub eq_highpass_hz: f32,
    pub eq_presence_db: f32,
    pub comp_threshold_db: f32,
    pub comp_ratio: f32,
    pub spectral_duck_key_bus: Option<String>,
    pub spectral_duck_depth_db: f32,
    pub spectral_duck_band_hz: [f32; 2],
    pub spatial_pan: f32,
    #[serde(default)]
    pub voice_iso_enabled: bool,
    #[serde(default = "default_voice_iso_att")]
    pub voice_iso_attenuation_db: f32,
    #[serde(default = "default_voice_iso_gate")]
    pub voice_iso_pause_gate_db: f32,
    #[serde(default = "default_voice_iso_mix")]
    pub voice_iso_dry_wet: f32,
    #[serde(default)]
    pub dialogue_match_ref_clip_id: Option<String>,
    #[serde(default = "default_dialogue_match_str")]
    pub dialogue_match_strength: f32,
    #[serde(default)]
    pub dialogue_match_room_tone: bool,
}

fn default_voice_iso_att() -> f32 { 25.0 }
fn default_voice_iso_gate() -> f32 { 20.0 }
fn default_voice_iso_mix() -> f32 { 0.92 }
fn default_dialogue_match_str() -> f32 { 0.75 }

impl AudioBus {
    pub fn dialogue_default() -> Self {
        Self {
            id: "bus_dialogue".to_string(),
            name: "Dialogue".to_string(),
            gain_db: 0.0,
            muted: false,
            eq_highpass_hz: 80.0,
            eq_presence_db: 1.5,
            comp_threshold_db: -18.0,
            comp_ratio: 3.0,
            spectral_duck_key_bus: None,
            spectral_duck_depth_db: 0.0,
            spectral_duck_band_hz: [1000.0, 4000.0],
            spatial_pan: 0.0,
            voice_iso_enabled: false,
            voice_iso_attenuation_db: 25.0,
            voice_iso_pause_gate_db: 20.0,
            voice_iso_dry_wet: 0.92,
            dialogue_match_ref_clip_id: None,
            dialogue_match_strength: 0.75,
            dialogue_match_room_tone: false,
        }
    }

    pub fn music_default() -> Self {
        Self {
            id: "bus_music".to_string(),
            name: "Music".to_string(),
            gain_db: -10.0,
            muted: false,
            eq_highpass_hz: 30.0,
            eq_presence_db: 0.0,
            comp_threshold_db: -12.0,
            comp_ratio: 2.0,
            spectral_duck_key_bus: Some("bus_dialogue".to_string()),
            spectral_duck_depth_db: -6.0,
            spectral_duck_band_hz: [1000.0, 4000.0],
            spatial_pan: 0.0,
            voice_iso_enabled: false,
            voice_iso_attenuation_db: 25.0,
            voice_iso_pause_gate_db: 20.0,
            voice_iso_dry_wet: 0.92,
            dialogue_match_ref_clip_id: None,
            dialogue_match_strength: 0.75,
            dialogue_match_room_tone: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignedWord {
    pub word: String,
    pub start_s: f64,
    pub end_s: f64,
    pub confidence: f32,
    pub speaker: Option<String>,
    pub is_filler: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeatGrid {
    pub bpm: f64,
    pub beats_s: Vec<f64>,
    pub downbeats_s: Vec<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SemanticIndex {
    pub transcripts: HashMap<String, Vec<AlignedWord>>,
    pub beat_grids: HashMap<String, BeatGrid>,
    pub shot_cuts: HashMap<String, Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub created_at: DateTime<Utc>,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub working_color_space: ColorSpace,
    pub delivery_color_space: ColorSpace,
    pub target_lufs: f32,
    pub safe_zone: SafeZonePreset,
    pub playhead_s: f64,
    pub selected_clip_id: Option<String>,
    pub media_assets: HashMap<String, MediaAsset>,
    pub timeline: Timeline,
    pub audio_buses: HashMap<String, AudioBus>,
    pub semantic_index: SemanticIndex,
    pub style_blueprints: HashMap<String, crate::style_blueprint::StyleBlueprint>,
    #[serde(default)]
    pub video_layers: Vec<VideoLayerSpec>,
    #[serde(default)]
    pub ar_shader_fx: Vec<ArShaderFxSpec>,
}

impl Project {
    pub fn new(name: impl Into<String>, width: u32, height: u32, fps: f64) -> Self {
        let mut audio_buses = HashMap::new();
        let dialogue = AudioBus::dialogue_default();
        let music = AudioBus::music_default();
        audio_buses.insert(dialogue.id.clone(), dialogue);
        audio_buses.insert(music.id.clone(), music);

        let safe_zone = if height > width {
            SafeZonePreset::TikTok9x16
        } else {
            SafeZonePreset::YouTube16x9
        };

        Self {
            id: Uuid::new_v4().to_string(),
            name: name.into(),
            created_at: Utc::now(),
            fps,
            width,
            height,
            working_color_space: ColorSpace::AcesCct,
            delivery_color_space: ColorSpace::Rec709,
            target_lufs: -14.0,
            safe_zone,
            playhead_s: 0.0,
            selected_clip_id: None,
            media_assets: HashMap::new(),
            timeline: Timeline {
                name: "Main Sequence".to_string(),
                tracks: vec![
                    Track::new("V1 Primary", TrackKind::Video),
                    Track::new("G1 Graphics & Collages", TrackKind::Graphics),
                    Track::new("C1 Kinetic Captions", TrackKind::Captions),
                    Track::new("A1 Dialogue", TrackKind::Audio),
                    Track::new("A2 Music Stems", TrackKind::MusicStem),
                ],
            },
            audio_buses,
            semantic_index: SemanticIndex::default(),
            style_blueprints: HashMap::new(),
            video_layers: Vec::new(),
            ar_shader_fx: Vec::new(),
        }
    }

    pub fn find_clip(&self, clip_id: &str) -> Option<&Clip> {
        for track in &self.timeline.tracks {
            for item in &track.items {
                if let TimelineItem::Clip(clip) = item {
                    if clip.id == clip_id {
                        return Some(clip);
                    }
                }
            }
        }
        None
    }

    pub fn find_clip_mut(&mut self, clip_id: &str) -> Option<&mut Clip> {
        for track in &mut self.timeline.tracks {
            for item in &mut track.items {
                if let TimelineItem::Clip(clip) = item {
                    if clip.id == clip_id {
                        return Some(clip);
                    }
                }
            }
        }
        None
    }

    pub fn total_duration_s(&self) -> f64 {
        let mut max_end = 0.0_f64;
        for track in &self.timeline.tracks {
            for item in &track.items {
                if let TimelineItem::Clip(clip) = item {
                    max_end = max_end.max(clip.timeline_end_s());
                }
            }
        }
        max_end
    }
}
