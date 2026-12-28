use crate::color::{
    pack_cas_uniforms, pack_grade_uniforms, pack_relight_uniforms, pack_single_node_uniforms,
    pack_vfx_uniforms, RenderViewMode,
};
use anyhow::{anyhow, Result};
use image::{Rgba, RgbaImage};
use lumencut_scene::{
    ColorDag, ColorNode, FxEmitterEffect, GpuTransitionKind, LensBokehEffect, ShaderEffect,
    VirtualLight,
};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

pub const PRIMARY_GRADE_WGSL: &str = include_str!("shaders/primary_grade.wgsl");
pub const RELIGHT_TIER1_WGSL: &str = include_str!("shaders/relight_tier1.wgsl");
pub const CAS_SHARPEN_WGSL: &str = include_str!("shaders/cas_sharpen.wgsl");
pub const VFX_PACK_WGSL: &str = include_str!("shaders/vfx_pack.wgsl");
pub const SCOPES_COMPUTE_WGSL: &str = include_str!("shaders/scopes_compute.wgsl");
pub const TRANSITIONS_WGSL: &str = include_str!("shaders/transitions.wgsl");
pub const FX_EMITTER_WGSL: &str = include_str!("shaders/fx_emitter.wgsl");
pub const LENS_BOKEH_WGSL: &str = include_str!("shaders/lens_bokeh.wgsl");
pub const MOTION_BLUR_WGSL: &str = include_str!("shaders/motion_blur.wgsl");
pub const PLANAR_WARP_WGSL: &str = include_str!("shaders/planar_warp.wgsl");
pub const TEMPORAL_DENOISE_WGSL: &str = include_str!("shaders/temporal_denoise.wgsl");
pub const HDR_TO_RGBA8_WGSL: &str = include_str!("shaders/hdr_to_rgba8.wgsl");

pub const NEURAL_LUT_DIM: u32 = 33;
pub const BILATERAL_GRID_VEC4_LEN: usize = 16 * 16 * 8 * 3; // 6,144 vec4<f32> = 12 affine channels
pub const BILATERAL_BUF_VEC4_LEN: usize = BILATERAL_GRID_VEC4_LEN + 22; // +16 (w1,b1) +4 (w2) +2 (cfg: [enable, b2, 0, 0])

/// Optional learned 2-layer 1x1 Conv guide_net (`3->16->1` SiLU+Sigmoid) from Model 1 Run 3.
#[derive(Debug, Clone)]
pub struct GuideNetWeights {
    pub w1_b1: [[f32; 4]; 16], // [w1_r, w1_g, w1_b, b1] for each of 16 hidden units
    pub w2: [f32; 16],
    pub b2: f32,
}

/// Payload produced by LumenCut Neural Foundry Model 1 (`LumenCutKeyframeNet` CoreML FP16 on M1 ANE):
/// - `lut_3d_rgb`: fused `33x33x33` RGB 3D LUT in `[b][g][r]` (`z=b, y=g, x=r`, len = `35,937`).
/// - `bilateral_grid`: `16x16x8` 3D bilateral grid (`6,144` `vec4<f32>` = 3 affine rows per voxel).
#[derive(Debug, Clone)]
pub struct NeuralLookPayload {
    pub lut_3d_rgb: Option<Vec<[f32; 3]>>,
    pub lut_strength: f32,
    pub bilateral_grid: Option<Vec<[f32; 4]>>,
    pub bilateral_strength: f32,
    pub guide_net: Option<GuideNetWeights>,
}

impl NeuralLookPayload {
    pub fn identity() -> Self {
        Self {
            lut_3d_rgb: None,
            lut_strength: 0.0,
            bilateral_grid: None,
            bilateral_strength: 0.0,
            guide_net: None,
        }
    }

    /// Fuse K=12 basis 3D LUTs (`identity_lut[3,33,33,33]` + `basis_delta[K,3,33,33,33]` in PyTorch `(C,R,G,B)` layout)
    /// using CoreML ANE weights `lut_w[K]`, transposed into WebGPU `texture_3d<f32>` `(B,G,R)` order!
    pub fn fuse_basis_luts_from_pytorch_layout(
        identity_crgb: &[f32],
        basis_delta_kcrgb: &[f32],
        lut_w: &[f32],
    ) -> Result<Vec<[f32; 3]>> {
        let d = NEURAL_LUT_DIM as usize;
        let stride_c = d * d * d;
        let stride_k = 3 * stride_c;
        if identity_crgb.len() != stride_k {
            return Err(anyhow!("identity_lut len {} != {}", identity_crgb.len(), stride_k));
        }
        if basis_delta_kcrgb.len() != lut_w.len() * stride_k {
            return Err(anyhow!("basis_delta len mismatch for K={}", lut_w.len()));
        }
        let mut out = vec![[0.0f32; 3]; stride_c];
        for b in 0..d {
            for g in 0..d {
                for r in 0..d {
                    let pt_rgb_idx = (r * d + g) * d + b;
                    let mut rgb = [0.0f32; 3];
                    for c in 0..3 {
                        let base = identity_crgb[c * stride_c + pt_rgb_idx];
                        let mut delta = 0.0f32;
                        for (k, &w) in lut_w.iter().enumerate() {
                            delta += w * basis_delta_kcrgb[k * stride_k + c * stride_c + pt_rgb_idx];
                        }
                        rgb[c] = (base + delta).clamp(0.0, 1.25);
                    }
                    out[(b * d + g) * d + r] = rgb;
                }
            }
        }
        Ok(out)
    }

    /// Repack PyTorch/CoreML `grid_3d` `[12, 8, 16, 16]` (`C, D, H, W`) into WGSL `bilateral_grid[6144]` (`((z*16+y)*16+x)*3 + row`).
    pub fn pack_bilateral_grid_from_cdhw(grid_cdhw: &[f32]) -> Result<Vec<[f32; 4]>> {
        let expected = 12 * 8 * 16 * 16;
        if grid_cdhw.len() != expected {
            return Err(anyhow!("grid_3d len {} != {}", grid_cdhw.len(), expected));
        }
        let mut out = vec![[0.0f32; 4]; BILATERAL_GRID_VEC4_LEN];
        let c_stride = 8 * 16 * 16;
        let z_stride = 16 * 16;
        for z in 0..8 {
            for y in 0..16 {
                for x in 0..16 {
                    let p = z * z_stride + y * 16 + x;
                    let dst = ((z * 16 + y) * 16 + x) * 3;
                    out[dst] = [
                        grid_cdhw[0 * c_stride + p],
                        grid_cdhw[1 * c_stride + p],
                        grid_cdhw[2 * c_stride + p],
                        grid_cdhw[9 * c_stride + p],
                    ];
                    out[dst + 1] = [
                        grid_cdhw[3 * c_stride + p],
                        grid_cdhw[4 * c_stride + p],
                        grid_cdhw[5 * c_stride + p],
                        grid_cdhw[10 * c_stride + p],
                    ];
                    out[dst + 2] = [
                        grid_cdhw[6 * c_stride + p],
                        grid_cdhw[7 * c_stride + p],
                        grid_cdhw[8 * c_stride + p],
                        grid_cdhw[11 * c_stride + p],
                    ];
                }
            }
        }
        Ok(out)
    }

    /// Build a `33x33x33` identity RGB LUT (`z=b, y=g, x=r`).
    pub fn identity_lut_33() -> Vec<[f32; 3]> {
        let d = NEURAL_LUT_DIM as usize;
        let mut out = Vec::with_capacity(d * d * d);
        let denom = (d - 1) as f32;
        for b in 0..d {
            for g in 0..d {
                for r in 0..d {
                    out.push([r as f32 / denom, g as f32 / denom, b as f32 / denom]);
                }
            }
        }
        out
    }
}

/// All parameters for a single-encoder chained timeline frame GPU render (1 upload, 0 intermediate readbacks, 1 RGBA8 readback).
pub struct TimelineGpuFrameParams<'a> {
    pub src_rgba: &'a RgbaImage,
    pub prev_raw_rgba: Option<&'a RgbaImage>,
    pub temporal_denoise_strength: f32,
    pub normal_depth_rgba: Option<&'a RgbaImage>,
    pub mask_rgba: Option<&'a RgbaImage>,
    pub color_dag: &'a ColorDag,
    pub neural_look: Option<&'a NeuralLookPayload>,
    pub lights: &'a [VirtualLight],
    pub vfx: &'a [ShaderEffect],
    pub bokeh: Option<&'a LensBokehEffect>,
    pub fx_emitters: &'a [FxEmitterEffect],
    pub local_t: f64,
    pub motion_blur: Option<(f32, [f32; 2], f32)>,
    pub transition: Option<(&'a RgbaImage, GpuTransitionKind, f32, f32)>,
    pub frame_seed: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MotionBlurUniforms {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PlanarWarpUniforms {
    h_row0: [f32; 4],
    h_row1: [f32; 4],
    h_row2: [f32; 4],
    cfg: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalDenoiseUniforms {
    cfg: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TransitionUniforms {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FxEmitterUniforms {
    ctrl: [f32; 4],
    meta: [f32; 4],
    nozzle_pos: [[f32; 4]; 4],
    nozzle_dir: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LensBokehUniforms {
    params: [f32; 4],
    meta: [f32; 4],
    zones: [[f32; 4]; 4],
    feathers: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopesTelemetry {
    pub width: u32,
    pub height: u32,
    pub rgb_p10: [f32; 3],
    pub rgb_p50: [f32; 3],
    pub rgb_p90: [f32; 3],
    pub luma_p10: f32,
    pub luma_p50: f32,
    pub luma_p90: f32,
    pub contrast_ratio: f32,
    pub avg_saturation: f32,
    pub shadow_clip_pct: f32,
    pub highlight_clip_pct: f32,
    pub skin_pixel_pct: f32,
    pub skin_luma_ire: Option<f32>,
    pub skin_hue_delta_deg: Option<f32>,
    pub hist_r_64: Vec<u32>,
    pub hist_g_64: Vec<u32>,
    pub hist_b_64: Vec<u32>,
    pub hist_luma_64: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct FrameRenderOutput {
    pub image: RgbaImage,
    pub scopes: ScopesTelemetry,
}

/// Validate all 12 embedded WGSL shaders through `naga` (used by tests & startup sanity checks).
pub fn validate_all_wgsl_shaders() -> Result<()> {
    let shaders = [
        ("primary_grade.wgsl", PRIMARY_GRADE_WGSL),
        ("relight_tier1.wgsl", RELIGHT_TIER1_WGSL),
        ("cas_sharpen.wgsl", CAS_SHARPEN_WGSL),
        ("vfx_pack.wgsl", VFX_PACK_WGSL),
        ("scopes_compute.wgsl", SCOPES_COMPUTE_WGSL),
        ("transitions.wgsl", TRANSITIONS_WGSL),
        ("fx_emitter.wgsl", FX_EMITTER_WGSL),
        ("lens_bokeh.wgsl", LENS_BOKEH_WGSL),
        ("motion_blur.wgsl", MOTION_BLUR_WGSL),
        ("planar_warp.wgsl", PLANAR_WARP_WGSL),
        ("temporal_denoise.wgsl", TEMPORAL_DENOISE_WGSL),
        ("hdr_to_rgba8.wgsl", HDR_TO_RGBA8_WGSL),
    ];
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    for (name, src) in shaders {
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| anyhow!("WGSL parse error in {name}: {}", e.emit_to_string(src)))?;
        validator
            .validate(&module)
            .map_err(|e| anyhow!("WGSL validation error in {name}: {e:?}"))?;
    }
    Ok(())
}

/// Reusable per-resolution VRAM texture & staging buffer pool (eliminates per-frame alloc/sync thrashing).
struct GpuFramePool {
    width: u32,
    height: u32,
    src_tex: wgpu::Texture,
    src_view: wgpu::TextureView,
    prev_tex: wgpu::Texture,
    prev_view: wgpu::TextureView,
    mask_tex: wgpu::Texture,
    mask_view: wgpu::TextureView,
    normals_tex: wgpu::Texture,
    normals_view: wgpu::TextureView,
    default_normals_tex: wgpu::Texture,
    default_normals_view: wgpu::TextureView,
    default_white_mask_tex: wgpu::Texture,
    default_white_mask_view: wgpu::TextureView,
    default_black_mask_tex: wgpu::Texture,
    default_black_mask_view: wgpu::TextureView,
    tex_ping: wgpu::Texture,
    ping_view: wgpu::TextureView,
    tex_pong: wgpu::Texture,
    pong_view: wgpu::TextureView,
    tex_out_u8: wgpu::Texture,
    out_u8_view: wgpu::TextureView,
    padded_bpr_u8: u32,
    readback_u8: wgpu::Buffer,
    scopes_gpu_buf: wgpu::Buffer,
    scopes_readback: wgpu::Buffer,
    scopes_byte_size: u64,
}

/// Real native GPU execution engine using `wgpu 31` (Metal on Apple Silicon, Vulkan/DX12 elsewhere).
/// Executes pooled 16-bit float HDR grading (+ Neural Foundry `33^3` 3D LUT & `16x16x8` 3D Bilateral Grid)
/// -> Tier-1 Relighting -> CAS -> VFX -> Bokeh -> FX Emitters -> Motion Blur -> Transitions -> RGBA8 pack
/// in a single Metal command encoder per frame.
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    grade_pipeline: wgpu::ComputePipeline,
    relight_pipeline: wgpu::ComputePipeline,
    cas_pipeline: wgpu::ComputePipeline,
    vfx_pipeline: wgpu::ComputePipeline,
    scopes_pipeline: wgpu::ComputePipeline,
    transition_pipeline: wgpu::ComputePipeline,
    fx_emitter_pipeline: wgpu::ComputePipeline,
    lens_bokeh_pipeline: wgpu::ComputePipeline,
    motion_blur_pipeline: wgpu::ComputePipeline,
    planar_warp_pipeline: wgpu::ComputePipeline,
    temporal_denoise_pipeline: wgpu::ComputePipeline,
    hdr_to_rgba8_pipeline: wgpu::ComputePipeline,
    neural_lut_tex: wgpu::Texture,
    neural_lut_view: wgpu::TextureView,
    neural_sampler: wgpu::Sampler,
    bilateral_grid_buf: wgpu::Buffer,
    frame_pool: Mutex<Option<GpuFramePool>>,
}

impl GpuRenderer {
    pub fn new_headless() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| anyhow!("No compatible GPU adapter found: {e:?}"))?;

        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("LumenCut GPU Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| anyhow!("wgpu request_device failed: {e:?}"))?;

        let mk_pipe = |label: &str, src: &str| {
            let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &sm,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let grade_pipeline = mk_pipe("primary_grade", PRIMARY_GRADE_WGSL);
        let relight_pipeline = mk_pipe("relight_tier1", RELIGHT_TIER1_WGSL);
        let cas_pipeline = mk_pipe("cas_sharpen", CAS_SHARPEN_WGSL);
        let vfx_pipeline = mk_pipe("vfx_pack", VFX_PACK_WGSL);
        let scopes_pipeline = mk_pipe("scopes_compute", SCOPES_COMPUTE_WGSL);
        let transition_pipeline = mk_pipe("transitions", TRANSITIONS_WGSL);
        let fx_emitter_pipeline = mk_pipe("fx_emitter", FX_EMITTER_WGSL);
        let lens_bokeh_pipeline = mk_pipe("lens_bokeh", LENS_BOKEH_WGSL);
        let motion_blur_pipeline = mk_pipe("motion_blur", MOTION_BLUR_WGSL);
        let planar_warp_pipeline = mk_pipe("planar_warp", PLANAR_WARP_WGSL);
        let temporal_denoise_pipeline = mk_pipe("temporal_denoise", TEMPORAL_DENOISE_WGSL);
        let hdr_to_rgba8_pipeline = mk_pipe("hdr_to_rgba8", HDR_TO_RGBA8_WGSL);

        // Allocate persistent 33x33x33 Rgba16Float 3D LUT texture initialized to identity
        let neural_lut_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("neural_lut_3d"),
            size: wgpu::Extent3d {
                width: NEURAL_LUT_DIM,
                height: NEURAL_LUT_DIM,
                depth_or_array_layers: NEURAL_LUT_DIM,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let id_lut = pack_lut_rgb_to_rgba16f(&NeuralLookPayload::identity_lut_33());
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &neural_lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &id_lut,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(NEURAL_LUT_DIM * 8),
                rows_per_image: Some(NEURAL_LUT_DIM),
            },
            wgpu::Extent3d {
                width: NEURAL_LUT_DIM,
                height: NEURAL_LUT_DIM,
                depth_or_array_layers: NEURAL_LUT_DIM,
            },
        );
        let neural_lut_view = neural_lut_tex.create_view(&Default::default());
        let neural_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("neural_lut_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // Persistent 16x16x8 3D Bilateral Grid + 22-vec4 guide_net tail initialized to exact identity (all zeros)
        let zero_grid = vec![[0.0f32; 4]; BILATERAL_BUF_VEC4_LEN];
        let bilateral_grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bilateral_grid_buf"),
            contents: bytemuck::cast_slice(&zero_grid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Ok(Self {
            device,
            queue,
            adapter_name,
            grade_pipeline,
            relight_pipeline,
            cas_pipeline,
            vfx_pipeline,
            scopes_pipeline,
            transition_pipeline,
            fx_emitter_pipeline,
            lens_bokeh_pipeline,
            motion_blur_pipeline,
            planar_warp_pipeline,
            temporal_denoise_pipeline,
            hdr_to_rgba8_pipeline,
            neural_lut_tex,
            neural_lut_view,
            neural_sampler,
            bilateral_grid_buf,
            frame_pool: Mutex::new(None),
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Upload a Neural Foundry Model 1 fused `33^3` 3D LUT and/or `16x16x8` 3D Bilateral Grid to VRAM.
    pub fn upload_neural_look(&self, payload: &NeuralLookPayload) -> Result<()> {
        if let Some(lut) = &payload.lut_3d_rgb {
            let expected = (NEURAL_LUT_DIM * NEURAL_LUT_DIM * NEURAL_LUT_DIM) as usize;
            if lut.len() != expected {
                return Err(anyhow!(
                    "Expected {} RGB entries for 33^3 3D LUT, got {}",
                    expected,
                    lut.len()
                ));
            }
            let packed = pack_lut_rgb_to_rgba16f(lut);
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.neural_lut_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &packed,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(NEURAL_LUT_DIM * 8),
                    rows_per_image: Some(NEURAL_LUT_DIM),
                },
                wgpu::Extent3d {
                    width: NEURAL_LUT_DIM,
                    height: NEURAL_LUT_DIM,
                    depth_or_array_layers: NEURAL_LUT_DIM,
                },
            );
        }
        if let Some(grid) = &payload.bilateral_grid {
            if grid.len() != BILATERAL_GRID_VEC4_LEN {
                return Err(anyhow!(
                    "Expected {} vec4 entries for 16x16x8 bilateral grid, got {}",
                    BILATERAL_GRID_VEC4_LEN,
                    grid.len()
                ));
            }
            let mut full_buf = vec![[0.0f32; 4]; BILATERAL_BUF_VEC4_LEN];
            full_buf[..BILATERAL_GRID_VEC4_LEN].copy_from_slice(grid);
            if let Some(gn) = &payload.guide_net {
                for i in 0..16 {
                    full_buf[6144 + i] = gn.w1_b1[i];
                }
                for g in 0..4 {
                    full_buf[6160 + g] = [
                        gn.w2[g * 4],
                        gn.w2[g * 4 + 1],
                        gn.w2[g * 4 + 2],
                        gn.w2[g * 4 + 3],
                    ];
                }
                full_buf[6165] = [1.0, gn.b2, 0.0, 0.0];
            }
            self.queue
                .write_buffer(&self.bilateral_grid_buf, 0, bytemuck::cast_slice(&full_buf));
        }
        Ok(())
    }

    fn ensure_pool<'a>(
        &self,
        slot: &'a mut Option<GpuFramePool>,
        width: u32,
        height: u32,
    ) -> &'a mut GpuFramePool {
        let rebuild = match slot {
            Some(p) => p.width != width || p.height != height,
            None => true,
        };
        if rebuild {
            let mk_u8 = |label: &str| {
                let t = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let v = t.create_view(&Default::default());
                (t, v)
            };
            let (src_tex, src_view) = mk_u8("pool_src");
            let (prev_tex, prev_view) = mk_u8("pool_prev");
            let (mask_tex, mask_view) = mk_u8("pool_mask");
            let (normals_tex, normals_view) = mk_u8("pool_normals");
            let (default_normals_tex, default_normals_view) = mk_u8("pool_default_normals");
            let (default_white_mask_tex, default_white_mask_view) = mk_u8("pool_default_white_mask");
            let (default_black_mask_tex, default_black_mask_view) = mk_u8("pool_default_black_mask");

            // Populate cached default textures ONCE per resolution!
            let def_n = synthesize_neutral_normal_depth(width, height);
            self.write_rgba8_into(&default_normals_tex, &def_n);
            let white_m = RgbaImage::from_pixel(width, height, Rgba([255, 255, 255, 255]));
            self.write_rgba8_into(&default_white_mask_tex, &white_m);
            let black_m = RgbaImage::from_pixel(width, height, Rgba([0, 0, 0, 255]));
            self.write_rgba8_into(&default_black_mask_tex, &black_m);

            let tex_ping = self.create_hdr_storage_tex("pool_ping", width, height);
            let ping_view = tex_ping.create_view(&Default::default());
            let tex_pong = self.create_hdr_storage_tex("pool_pong", width, height);
            let pong_view = tex_pong.create_view(&Default::default());

            let tex_out_u8 = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pool_out_u8"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let out_u8_view = tex_out_u8.create_view(&Default::default());

            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr_u8 = ((width * 4 + align - 1) / align) * align;
            let readback_u8 = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_readback_u8"),
                size: (padded_bpr_u8 * height) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let scopes_byte_size = ((256 * 4 + 16) * 4) as u64;
            let scopes_gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_scopes_gpu"),
                size: scopes_byte_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let scopes_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pool_scopes_readback"),
                size: scopes_byte_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            *slot = Some(GpuFramePool {
                width,
                height,
                src_tex,
                src_view,
                prev_tex,
                prev_view,
                mask_tex,
                mask_view,
                normals_tex,
                normals_view,
                default_normals_tex,
                default_normals_view,
                default_white_mask_tex,
                default_white_mask_view,
                default_black_mask_tex,
                default_black_mask_view,
                tex_ping,
                ping_view,
                tex_pong,
                pong_view,
                tex_out_u8,
                out_u8_view,
                padded_bpr_u8,
                readback_u8,
                scopes_gpu_buf,
                scopes_readback,
                scopes_byte_size,
            });
        }
        slot.as_mut().unwrap()
    }

    fn write_rgba8_into(&self, tex: &wgpu::Texture, img: &RgbaImage) {
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            img.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * img.width()),
                rows_per_image: Some(img.height()),
            },
            wgpu::Extent3d {
                width: img.width(),
                height: img.height(),
                depth_or_array_layers: 1,
            },
        );
    }

    fn make_grade_bg(
        &self,
        in_view: &wgpu::TextureView,
        mask_view: &wgpu::TextureView,
        out_view: &wgpu::TextureView,
        u_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_grade"),
            layout: &self.grade_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(mask_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out_view) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.neural_lut_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.neural_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: self.bilateral_grid_buf.as_entire_binding() },
            ],
        })
    }

    /// Execute the full pooled GPU pipeline on an input frame (Grade -> Tier-1 Relight -> CAS -> VFX -> Scopes).
    pub fn process_frame(
        &self,
        src_rgba: &RgbaImage,
        normal_depth_rgba: Option<&RgbaImage>,
        mask_rgba: Option<&RgbaImage>,
        color_dag: &ColorDag,
        lights: &[VirtualLight],
        vfx: &[ShaderEffect],
        view_mode: RenderViewMode,
        frame_seed: f32,
    ) -> Result<FrameRenderOutput> {
        self.process_frame_with_neural_look(
            src_rgba,
            normal_depth_rgba,
            mask_rgba,
            color_dag,
            None,
            lights,
            vfx,
            view_mode,
            frame_seed,
        )
    }

    /// Execute the pooled GPU pipeline including optional Neural Foundry Model 1 (`33^3` 3D LUT + `16x16x8` 3D Bilateral Grid) + GPU Scopes.
    pub fn process_frame_with_neural_look(
        &self,
        src_rgba: &RgbaImage,
        normal_depth_rgba: Option<&RgbaImage>,
        mask_rgba: Option<&RgbaImage>,
        color_dag: &ColorDag,
        neural_look: Option<&NeuralLookPayload>,
        lights: &[VirtualLight],
        vfx: &[ShaderEffect],
        view_mode: RenderViewMode,
        frame_seed: f32,
    ) -> Result<FrameRenderOutput> {
        let width = src_rgba.width();
        let height = src_rgba.height();
        if width == 0 || height == 0 {
            return Err(anyhow!("Empty input image"));
        }

        if let Some(nl) = neural_look {
            self.upload_neural_look(nl)?;
        }

        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);

        self.write_rgba8_into(&pool.src_tex, src_rgba);
        let normals_view = if let Some(n) = normal_depth_rgba {
            self.write_rgba8_into(&pool.normals_tex, n);
            &pool.normals_view
        } else {
            &pool.default_normals_view
        };
        let mask_view = if let Some(m) = mask_rgba {
            self.write_rgba8_into(&pool.mask_tex, m);
            &pool.mask_view
        } else {
            &pool.default_white_mask_view
        };

        let nl_lut_s = neural_look.map(|n| n.lut_strength).unwrap_or(0.0);
        let nl_bg_s = neural_look.map(|n| n.bilateral_strength).unwrap_or(0.0);
        let has_neural = nl_lut_s > 0.001 || nl_bg_s > 0.001;

        let enabled_nodes: Vec<&ColorNode> = if view_mode == RenderViewMode::Raw || view_mode == RenderViewMode::Normals {
            Vec::new()
        } else {
            color_dag.nodes.iter().filter(|n| n.enabled).collect()
        };

        // Ping-pong state: false => current result in ping, true => current result in pong
        let mut cur_in_pong = false;
        let mut cur_is_src = true;

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lumencut_process_frame_pooled"),
        });
        let wg_x = (width + 15) / 16;
        let wg_y = (height + 15) / 16;

        // Zero scopes buffer
        let zeros = vec![0u8; pool.scopes_byte_size as usize];
        self.queue.write_buffer(&pool.scopes_gpu_buf, 0, &zeros);

        // Keep uniform buffers + bind groups alive for encoder lifetime
        let mut grade_bgs: Vec<wgpu::BindGroup> = Vec::new();
        if enabled_nodes.is_empty() && !has_neural {
            let bypass_u = pack_grade_uniforms(color_dag, RenderViewMode::Raw);
            let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grade_bypass_u"),
                contents: bytemuck::bytes_of(&bypass_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            grade_bgs.push(self.make_grade_bg(&pool.src_view, mask_view, &pool.ping_view, &buf));
            cur_is_src = false;
            cur_in_pong = false;
        } else if enabled_nodes.is_empty() && has_neural {
            let mut u = pack_single_node_uniforms(&ColorNode::primary_default("Neural Look"), RenderViewMode::Graded);
            u.hsl_opts = [0.0, nl_lut_s, nl_bg_s, NEURAL_LUT_DIM as f32];
            let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grade_neural_u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            grade_bgs.push(self.make_grade_bg(&pool.src_view, mask_view, &pool.ping_view, &buf));
            cur_is_src = false;
            cur_in_pong = false;
        } else {
            let last_idx = enabled_nodes.len() - 1;
            for (idx, node) in enabled_nodes.iter().enumerate() {
                let mut u_data = pack_single_node_uniforms(node, RenderViewMode::Graded);
                if idx == last_idx && has_neural {
                    u_data.hsl_opts[1] = nl_lut_s;
                    u_data.hsl_opts[2] = nl_bg_s;
                    u_data.hsl_opts[3] = NEURAL_LUT_DIM as f32;
                }
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grade_node_u"),
                    contents: bytemuck::bytes_of(&u_data),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let in_v = if cur_is_src {
                    &pool.src_view
                } else if cur_in_pong {
                    &pool.pong_view
                } else {
                    &pool.ping_view
                };
                let (out_v, next_pong) = if cur_is_src || cur_in_pong {
                    (&pool.ping_view, false)
                } else {
                    (&pool.pong_view, true)
                };
                grade_bgs.push(self.make_grade_bg(in_v, mask_view, out_v, &buf));
                cur_is_src = false;
                cur_in_pong = next_pong;
            }
            if view_mode == RenderViewMode::FalseColor {
                let fc_u = pack_grade_uniforms(color_dag, RenderViewMode::FalseColor);
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grade_fc_u"),
                    contents: bytemuck::bytes_of(&fc_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let (in_v, out_v, next_pong) = if cur_in_pong {
                    (&pool.pong_view, &pool.ping_view, false)
                } else {
                    (&pool.ping_view, &pool.pong_view, true)
                };
                grade_bgs.push(self.make_grade_bg(in_v, mask_view, out_v, &buf));
                cur_in_pong = next_pong;
            }
        }

        // Optional Relight pass (skip if no lights and not Normals view!)
        let run_relight = (view_mode == RenderViewMode::Graded && !lights.is_empty())
            || view_mode == RenderViewMode::Normals;
        let bg_relight = if run_relight {
            let relight_u = pack_relight_uniforms(lights, view_mode == RenderViewMode::Normals);
            let relight_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relight_u"),
                contents: bytemuck::bytes_of(&relight_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (in_v, out_v, next_pong) = if cur_in_pong {
                (&pool.pong_view, &pool.ping_view, false)
            } else {
                (&pool.ping_view, &pool.pong_view, true)
            };
            cur_in_pong = next_pong;
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_relight"),
                layout: &self.relight_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(normals_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(mask_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 4, resource: relight_buf.as_entire_binding() },
                ],
            }))
        } else {
            None
        };

        // Optional CAS pass (skip if sharpen == 0 and midtone_detail == 0!)
        let cas_u = if view_mode == RenderViewMode::Graded {
            pack_cas_uniforms(color_dag, vfx)
        } else {
            crate::color::CasUniforms { params: [0.0; 4] }
        };
        let bg_cas = if cas_u.params[0].abs() > 0.005 || cas_u.params[1].abs() > 0.005 {
            let cas_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cas_u"),
                contents: bytemuck::bytes_of(&cas_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (in_v, out_v, next_pong) = if cur_in_pong {
                (&pool.pong_view, &pool.ping_view, false)
            } else {
                (&pool.ping_view, &pool.pong_view, true)
            };
            cur_in_pong = next_pong;
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_cas"),
                layout: &self.cas_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: cas_buf.as_entire_binding() },
                ],
            }))
        } else {
            None
        };

        // Optional VFX pack pass (skip if vfx empty!)
        let bg_vfx = if view_mode == RenderViewMode::Graded && !vfx.is_empty() {
            let vfx_u = pack_vfx_uniforms(vfx, frame_seed);
            let vfx_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vfx_u"),
                contents: bytemuck::bytes_of(&vfx_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (in_v, out_v, next_pong) = if cur_in_pong {
                (&pool.pong_view, &pool.ping_view, false)
            } else {
                (&pool.ping_view, &pool.pong_view, true)
            };
            cur_in_pong = next_pong;
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_vfx"),
                layout: &self.vfx_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: vfx_buf.as_entire_binding() },
                ],
            }))
        } else {
            None
        };

        let final_hdr_view = if cur_in_pong { &pool.pong_view } else { &pool.ping_view };

        let bg_scopes = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_scopes"),
            layout: &self.scopes_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(final_hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: pool.scopes_gpu_buf.as_entire_binding() },
            ],
        });

        let bg_pack = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_hdr_to_rgba8"),
            layout: &self.hdr_to_rgba8_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(final_hdr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.out_u8_view) },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.grade_pipeline);
            for bg in &grade_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            if let Some(bg) = &bg_relight {
                pass.set_pipeline(&self.relight_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            if let Some(bg) = &bg_cas {
                pass.set_pipeline(&self.cas_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            if let Some(bg) = &bg_vfx {
                pass.set_pipeline(&self.vfx_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            pass.set_pipeline(&self.scopes_pipeline);
            pass.set_bind_group(0, &bg_scopes, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.hdr_to_rgba8_pipeline);
            pass.set_bind_group(0, &bg_pack, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        encoder.copy_buffer_to_buffer(&pool.scopes_gpu_buf, 0, &pool.scopes_readback, 0, pool.scopes_byte_size);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &pool.tex_out_u8,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &pool.readback_u8,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pool.padded_bpr_u8),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );

        self.queue.submit(Some(encoder.finish()));

        let scopes_data = self.map_buffer_u32(&pool.scopes_readback)?;
        let out_img = self.readback_u8_to_image(&pool.readback_u8, width, height, pool.padded_bpr_u8)?;
        let scopes = decode_scopes_telemetry(width, height, &scopes_data);
        Ok(FrameRenderOutput { image: out_img, scopes })
    }

    /// Execute the ENTIRE timeline frame GPU stack in ONE pooled Metal command encoder (1 upload, 0 intermediate readbacks, 1 RGBA8 readback):
    /// Temporal Denoise -> Pre-FX Suppress -> Multi-Node Grade (+ Neural 33^3 3D LUT & 16x16x8 3D Bilateral Grid)
    /// -> Relight -> CAS -> VFX -> 48-Tap Lens Bokeh -> FX Emitters -> Motion Blur -> Transition -> RGBA8 Pack.
    pub fn render_timeline_frame_chained(&self, p: &TimelineGpuFrameParams<'_>) -> Result<RgbaImage> {
        let width = p.src_rgba.width();
        let height = p.src_rgba.height();
        if width == 0 || height == 0 {
            return Err(anyhow!("Empty input image"));
        }

        if let Some(nl) = p.neural_look {
            self.upload_neural_look(nl)?;
        }

        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);

        self.write_rgba8_into(&pool.src_tex, p.src_rgba);

        let mask_view = if let Some(m) = p.mask_rgba {
            self.write_rgba8_into(&pool.mask_tex, m);
            &pool.mask_view
        } else {
            &pool.default_white_mask_view
        };
        let bokeh_mask_view = if p.mask_rgba.is_some() {
            &pool.mask_view
        } else {
            &pool.default_black_mask_view
        };
        let normals_view = if !p.lights.is_empty() {
            if let Some(n) = p.normal_depth_rgba {
                self.write_rgba8_into(&pool.normals_tex, n);
                &pool.normals_view
            } else {
                &pool.default_normals_view
            }
        } else {
            &pool.default_normals_view
        };

        let mut cur_is_src = true;
        let mut cur_in_pong = false;
        let wg_x = (width + 15) / 16;
        let wg_y = (height + 15) / 16;

        // Track ordered compute dispatches so all bind groups stay alive until submit!
        enum DispatchStep<'a> {
            Run(&'a wgpu::ComputePipeline, wgpu::BindGroup),
        }
        let mut steps: Vec<DispatchStep<'_>> = Vec::with_capacity(10);

        macro_rules! cur_in_view {
            () => {
                if cur_is_src {
                    &pool.src_view
                } else if cur_in_pong {
                    &pool.pong_view
                } else {
                    &pool.ping_view
                }
            };
        }
        macro_rules! next_out_view {
            () => {{
                let (v, np) = if cur_is_src || cur_in_pong {
                    (&pool.ping_view, false)
                } else {
                    (&pool.pong_view, true)
                };
                cur_is_src = false;
                cur_in_pong = np;
                v
            }};
        }

        // 1. Optional Temporal Bilateral Denoise
        if p.temporal_denoise_strength > 0.01 {
            if let Some(prev) = p.prev_raw_rgba {
                if prev.width() == width && prev.height() == height {
                    self.write_rgba8_into(&pool.prev_tex, prev);
                    let u = TemporalDenoiseUniforms {
                        cfg: [p.temporal_denoise_strength.clamp(0.0, 1.0), 0.085, 0.35, 1.0],
                    };
                    let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("td_u"),
                        contents: bytemuck::bytes_of(&u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let in_v = cur_in_view!();
                    let out_v = next_out_view!();
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_td_chain"),
                        layout: &self.temporal_denoise_pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.prev_view) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out_v) },
                            wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                        ],
                    });
                    steps.push(DispatchStep::Run(&self.temporal_denoise_pipeline, bg));
                }
            }
        }

        // 2. Optional Pre-Grade FX Spark Suppression
        for em in p.fx_emitters {
            if em.enabled && em.suppress_warm_sparks {
                if let Some(u) = build_fx_emitter_uniforms(em, p.local_t, true, width, height) {
                    let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fx_sup_u"),
                        contents: bytemuck::bytes_of(&u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let in_v = cur_in_view!();
                    let out_v = next_out_view!();
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_fx_sup_chain"),
                        layout: &self.fx_emitter_pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                        ],
                    });
                    steps.push(DispatchStep::Run(&self.fx_emitter_pipeline, bg));
                }
            }
        }

        // 3. Multi-Node Primary Grade + Neural Foundry 33^3 3D LUT + 16x16x8 3D Bilateral Grid
        let nl_lut_s = p.neural_look.map(|n| n.lut_strength).unwrap_or(0.0);
        let nl_bg_s = p.neural_look.map(|n| n.bilateral_strength).unwrap_or(0.0);
        let has_neural = nl_lut_s > 0.001 || nl_bg_s > 0.001;
        let enabled_nodes: Vec<&ColorNode> = p.color_dag.nodes.iter().filter(|n| n.enabled).collect();

        if enabled_nodes.is_empty() && has_neural {
            let mut u = pack_single_node_uniforms(&ColorNode::primary_default("Neural Look"), RenderViewMode::Graded);
            u.hsl_opts = [0.0, nl_lut_s, nl_bg_s, NEURAL_LUT_DIM as f32];
            let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grade_nl_u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let in_v = cur_in_view!();
            let out_v = next_out_view!();
            steps.push(DispatchStep::Run(
                &self.grade_pipeline,
                self.make_grade_bg(in_v, mask_view, out_v, &buf),
            ));
        } else if !enabled_nodes.is_empty() {
            let last_idx = enabled_nodes.len() - 1;
            for (idx, node) in enabled_nodes.iter().enumerate() {
                let mut u_data = pack_single_node_uniforms(node, RenderViewMode::Graded);
                if idx == last_idx && has_neural {
                    u_data.hsl_opts[1] = nl_lut_s;
                    u_data.hsl_opts[2] = nl_bg_s;
                    u_data.hsl_opts[3] = NEURAL_LUT_DIM as f32;
                }
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grade_node_u"),
                    contents: bytemuck::bytes_of(&u_data),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let in_v = cur_in_view!();
                let out_v = next_out_view!();
                steps.push(DispatchStep::Run(
                    &self.grade_pipeline,
                    self.make_grade_bg(in_v, mask_view, out_v, &buf),
                ));
            }
        }

        // 4. Optional Tier-1 Relight (only when lights active!)
        if !p.lights.is_empty() {
            let relight_u = pack_relight_uniforms(p.lights, false);
            let relight_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relight_u"),
                contents: bytemuck::bytes_of(&relight_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let in_v = cur_in_view!();
            let out_v = next_out_view!();
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_relight_chain"),
                layout: &self.relight_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(normals_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(mask_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 4, resource: relight_buf.as_entire_binding() },
                ],
            });
            steps.push(DispatchStep::Run(&self.relight_pipeline, bg));
        }

        // 5. Optional CAS Sharpen
        let cas_u = pack_cas_uniforms(p.color_dag, p.vfx);
        if cas_u.params[0].abs() > 0.005 || cas_u.params[1].abs() > 0.005 {
            let cas_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cas_u"),
                contents: bytemuck::bytes_of(&cas_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let in_v = cur_in_view!();
            let out_v = next_out_view!();
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_cas_chain"),
                layout: &self.cas_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: cas_buf.as_entire_binding() },
                ],
            });
            steps.push(DispatchStep::Run(&self.cas_pipeline, bg));
        }

        // 6. Optional VFX Pack
        if !p.vfx.is_empty() {
            let vfx_u = pack_vfx_uniforms(p.vfx, p.frame_seed);
            let vfx_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vfx_u"),
                contents: bytemuck::bytes_of(&vfx_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let in_v = cur_in_view!();
            let out_v = next_out_view!();
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_vfx_chain"),
                layout: &self.vfx_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: vfx_buf.as_entire_binding() },
                ],
            });
            steps.push(DispatchStep::Run(&self.vfx_pipeline, bg));
        }

        // 7. Optional 48-Tap Occlusion-Aware Optical Lens Bokeh (chained directly on HDR VRAM!)
        if let Some(bokeh) = p.bokeh {
            if bokeh.enabled && bokeh.radius_px >= 0.5 {
                let u = build_bokeh_uniforms(bokeh, p.mask_rgba.is_some(), width);
                let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("bokeh_u_chain"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let in_v = cur_in_view!();
                let out_v = next_out_view!();
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_bokeh_chain"),
                    layout: &self.lens_bokeh_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(bokeh_mask_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out_v) },
                        wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                    ],
                });
                steps.push(DispatchStep::Run(&self.lens_bokeh_pipeline, bg));
            }
        }

        // 8. Optional Post-Grade Procedural FX Emitters
        for em in p.fx_emitters {
            if em.enabled {
                if let Some(u) = build_fx_emitter_uniforms(em, p.local_t, false, width, height) {
                    let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("fx_em_u_chain"),
                        contents: bytemuck::bytes_of(&u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                    let in_v = cur_in_view!();
                    let out_v = next_out_view!();
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_fx_em_chain"),
                        layout: &self.fx_emitter_pipeline.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                        ],
                    });
                    steps.push(DispatchStep::Run(&self.fx_emitter_pipeline, bg));
                }
            }
        }

        // 9. Optional Speed-Ramp Velocity Motion Blur
        if let Some((strength, dir_xy, radial_mix)) = p.motion_blur {
            if strength > 0.005 {
                let u = MotionBlurUniforms {
                    params: [strength.clamp(0.0, 1.0), dir_xy[0], dir_xy[1], radial_mix.clamp(0.0, 1.0)],
                };
                let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mb_u_chain"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let in_v = cur_in_view!();
                let out_v = next_out_view!();
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_mb_chain"),
                    layout: &self.motion_blur_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(out_v) },
                        wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                    ],
                });
                steps.push(DispatchStep::Run(&self.motion_blur_pipeline, bg));
            }
        }

        // 10. Optional GPU Transition Blend (prev_tail -> current HDR)
        if let Some((prev_tail, kind, progress, intensity)) = p.transition {
            let prev_resized = if prev_tail.width() != width || prev_tail.height() != height {
                Some(image::imageops::resize(prev_tail, width, height, image::imageops::FilterType::Triangle))
            } else {
                None
            };
            self.write_rgba8_into(&pool.prev_tex, prev_resized.as_ref().unwrap_or(prev_tail));
            let kind_f = match kind {
                GpuTransitionKind::CrossDissolve => 0.0,
                GpuTransitionKind::FilmBurn => 1.0,
                GpuTransitionKind::WhipPan => 2.0,
                GpuTransitionKind::ZoomPunch => 3.0,
                GpuTransitionKind::PaperRip => 4.0,
            };
            let u = TransitionUniforms {
                params: [progress.clamp(0.0, 1.0), kind_f, intensity, 1.0],
            };
            let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("tr_u_chain"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let in_b_v = cur_in_view!();
            let out_v = next_out_view!();
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_tr_chain"),
                layout: &self.transition_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.prev_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(in_b_v) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out_v) },
                    wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
                ],
            });
            steps.push(DispatchStep::Run(&self.transition_pipeline, bg));
        }

        // Fast bypass: if zero GPU stages were active, return input directly with ZERO GPU sync!
        if steps.is_empty() {
            return Ok(p.src_rgba.clone());
        }

        // 11. Final GPU HDR-to-RGBA8 pack -> 1 single readback
        let final_view = cur_in_view!();
        let bg_pack = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pack_chain"),
            layout: &self.hdr_to_rgba8_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(final_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.out_u8_view) },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lumencut_chained_frame_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in &steps {
                let DispatchStep::Run(pipe, bg) = step;
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            pass.set_pipeline(&self.hdr_to_rgba8_pipeline);
            pass.set_bind_group(0, &bg_pack, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &pool.tex_out_u8,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &pool.readback_u8,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pool.padded_bpr_u8),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );

        self.queue.submit(Some(encoder.finish()));
        self.readback_u8_to_image(&pool.readback_u8, width, height, pool.padded_bpr_u8)
    }

    /// Standalone GPU transition blend (uses pooled VRAM & RGBA8 pack).
    pub fn blend_transition(
        &self,
        frame_a: &RgbaImage,
        frame_b: &RgbaImage,
        kind: GpuTransitionKind,
        progress: f32,
        intensity: f32,
    ) -> Result<RgbaImage> {
        let width = frame_a.width();
        let height = frame_a.height();
        let fb_resized = if frame_b.width() != width || frame_b.height() != height {
            Some(image::imageops::resize(frame_b, width, height, image::imageops::FilterType::Triangle))
        } else {
            None
        };
        let fb = fb_resized.as_ref().unwrap_or(frame_b);
        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);
        self.write_rgba8_into(&pool.prev_tex, frame_a);
        self.write_rgba8_into(&pool.src_tex, fb);

        let kind_f = match kind {
            GpuTransitionKind::CrossDissolve => 0.0,
            GpuTransitionKind::FilmBurn => 1.0,
            GpuTransitionKind::WhipPan => 2.0,
            GpuTransitionKind::ZoomPunch => 3.0,
            GpuTransitionKind::PaperRip => 4.0,
        };
        let u = TransitionUniforms {
            params: [progress.clamp(0.0, 1.0), kind_f, intensity, 1.0],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tr_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_tr"),
            layout: &self.transition_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.prev_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.src_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_single_pooled(&self.transition_pipeline, &bg, pool)
    }

    pub fn apply_fx_emitter(
        &self,
        frame: &RgbaImage,
        emitter: &FxEmitterEffect,
        local_t: f64,
        suppress_stage: bool,
    ) -> Result<RgbaImage> {
        let width = frame.width();
        let height = frame.height();
        let Some(u) = build_fx_emitter_uniforms(emitter, local_t, suppress_stage, width, height) else {
            return Ok(frame.clone());
        };
        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);
        self.write_rgba8_into(&pool.src_tex, frame);
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fx_em_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_fx_em"),
            layout: &self.fx_emitter_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_single_pooled(&self.fx_emitter_pipeline, &bg, pool)
    }

    pub fn apply_lens_bokeh(
        &self,
        frame: &RgbaImage,
        mask_rgba: Option<&RgbaImage>,
        bokeh: &LensBokehEffect,
    ) -> Result<RgbaImage> {
        if !bokeh.enabled || bokeh.radius_px < 0.5 {
            return Ok(frame.clone());
        }
        let width = frame.width();
        let height = frame.height();
        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);
        self.write_rgba8_into(&pool.src_tex, frame);
        let m_view = if let Some(m) = mask_rgba {
            self.write_rgba8_into(&pool.mask_tex, m);
            &pool.mask_view
        } else {
            &pool.default_black_mask_view
        };
        let u = build_bokeh_uniforms(bokeh, mask_rgba.is_some(), width);
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bokeh_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_bokeh"),
            layout: &self.lens_bokeh_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(m_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_single_pooled(&self.lens_bokeh_pipeline, &bg, pool)
    }

    pub fn apply_motion_blur(
        &self,
        frame: &RgbaImage,
        strength: f32,
        dir_xy: [f32; 2],
        radial_mix: f32,
    ) -> Result<RgbaImage> {
        if strength <= 0.005 {
            return Ok(frame.clone());
        }
        let width = frame.width();
        let height = frame.height();
        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);
        self.write_rgba8_into(&pool.src_tex, frame);
        let u = MotionBlurUniforms {
            params: [strength.clamp(0.0, 1.0), dir_xy[0], dir_xy[1], radial_mix.clamp(0.0, 1.0)],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mb_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_mb"),
            layout: &self.motion_blur_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_single_pooled(&self.motion_blur_pipeline, &bg, pool)
    }

    pub fn apply_planar_warp(
        &self,
        base_frame: &RgbaImage,
        overlay_frame: &RgbaImage,
        inv_h_3x3: [f32; 9],
        opacity: f32,
        feather: f32,
    ) -> Result<RgbaImage> {
        let width = base_frame.width();
        let height = base_frame.height();
        let tex_ov = self.upload_rgba8_texture("pw_ov", overlay_frame);
        let vov = tex_ov.create_view(&Default::default());

        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);
        self.write_rgba8_into(&pool.src_tex, base_frame);

        let u = PlanarWarpUniforms {
            h_row0: [inv_h_3x3[0], inv_h_3x3[1], inv_h_3x3[2], 0.0],
            h_row1: [inv_h_3x3[3], inv_h_3x3[4], inv_h_3x3[5], 0.0],
            h_row2: [inv_h_3x3[6], inv_h_3x3[7], inv_h_3x3[8], 0.0],
            cfg: [opacity.clamp(0.0, 1.0), feather.clamp(0.004, 0.15), 1.0, 0.0],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pw_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pw"),
            layout: &self.planar_warp_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vov) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_single_pooled(&self.planar_warp_pipeline, &bg, pool)
    }

    pub fn apply_temporal_denoise(
        &self,
        curr_frame: &RgbaImage,
        prev_frame: &RgbaImage,
        strength: f32,
    ) -> Result<RgbaImage> {
        if strength <= 0.005 {
            return Ok(curr_frame.clone());
        }
        let width = curr_frame.width();
        let height = curr_frame.height();
        let prev_resized = if prev_frame.width() != width || prev_frame.height() != height {
            Some(image::imageops::resize(prev_frame, width, height, image::imageops::FilterType::Triangle))
        } else {
            None
        };
        let mut pool_guard = self.frame_pool.lock().map_err(|_| anyhow!("GPU pool poisoned"))?;
        let pool = self.ensure_pool(&mut pool_guard, width, height);
        self.write_rgba8_into(&pool.src_tex, curr_frame);
        self.write_rgba8_into(&pool.prev_tex, prev_resized.as_ref().unwrap_or(prev_frame));
        let u = TemporalDenoiseUniforms {
            cfg: [strength.clamp(0.0, 1.0), 0.085, 0.35, 1.0],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("td_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_td"),
            layout: &self.temporal_denoise_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.prev_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_single_pooled(&self.temporal_denoise_pipeline, &bg, pool)
    }

    fn dispatch_single_pooled(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        pool: &GpuFramePool,
    ) -> Result<RgbaImage> {
        let wg_x = (pool.width + 15) / 16;
        let wg_y = (pool.height + 15) / 16;
        let bg_pack = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pack_single"),
            layout: &self.hdr_to_rgba8_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&pool.ping_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&pool.out_u8_view) },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.hdr_to_rgba8_pipeline);
            pass.set_bind_group(0, &bg_pack, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &pool.tex_out_u8,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &pool.readback_u8,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pool.padded_bpr_u8),
                    rows_per_image: Some(pool.height),
                },
            },
            wgpu::Extent3d {
                width: pool.width,
                height: pool.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        self.readback_u8_to_image(&pool.readback_u8, pool.width, pool.height, pool.padded_bpr_u8)
    }

    fn readback_u8_to_image(
        &self,
        buf: &wgpu::Buffer,
        width: u32,
        height: u32,
        padded_bpr: u32,
    ) -> Result<RgbaImage> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|_| anyhow!("Buffer map channel closed"))?
            .map_err(|e| anyhow!("Buffer map failed: {e:?}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("Buffer mapped range error: {e:?}"))?;
        let row_bytes = (width * 4) as usize;
        let mut out_bytes = vec![0u8; row_bytes * height as usize];
        for y in 0..height as usize {
            let src_off = y * padded_bpr as usize;
            let dst_off = y * row_bytes;
            out_bytes[dst_off..dst_off + row_bytes]
                .copy_from_slice(&mapped[src_off..src_off + row_bytes]);
        }
        drop(mapped);
        buf.unmap();
        RgbaImage::from_raw(width, height, out_bytes)
            .ok_or_else(|| anyhow!("Failed building RgbaImage from readback"))
    }

    fn upload_rgba8_texture(&self, label: &str, img: &RgbaImage) -> wgpu::Texture {
        let size = wgpu::Extent3d {
            width: img.width(),
            height: img.height(),
            depth_or_array_layers: 1,
        };
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.write_rgba8_into(&tex, img);
        tex
    }

    fn create_hdr_storage_tex(&self, label: &str, width: u32, height: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn map_buffer_u32(&self, buf: &wgpu::Buffer) -> Result<Vec<u32>> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|_| anyhow!("Buffer map channel closed"))?
            .map_err(|e| anyhow!("Buffer map failed: {e:?}"))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("Buffer mapped range error: {e:?}"))?;
        let out = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        buf.unmap();
        Ok(out)
    }
}

fn build_fx_emitter_uniforms(
    emitter: &FxEmitterEffect,
    local_t: f64,
    suppress_stage: bool,
    width: u32,
    height: u32,
) -> Option<FxEmitterUniforms> {
    if !emitter.enabled {
        return None;
    }
    if suppress_stage && !emitter.suppress_warm_sparks {
        return None;
    }
    let mut env: f32 = 0.0;
    if !suppress_stage {
        for b in &emitter.bursts {
            if local_t >= b.start_s && local_t <= b.start_s + b.duration_s && b.duration_s > 0.005 {
                let p = ((local_t - b.start_s) / b.duration_s).clamp(0.0, 1.0) as f32;
                let shape = if p < 0.14 {
                    (p / 0.14).powf(0.55)
                } else if p < 0.45 {
                    1.0 - (p - 0.14) * 0.25
                } else {
                    0.9225 * (1.0 - (p - 0.45) / 0.55).max(0.0).powf(1.85)
                };
                env = env.max(shape * b.intensity);
            }
        }
        if env <= 0.002 || emitter.nozzles.is_empty() {
            return None;
        }
    }
    let aspect = (width as f32) / (height.max(1) as f32);
    let prog = if emitter.clip_duration_s > 0.01 {
        (local_t / emitter.clip_duration_s).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let kind_f = match emitter.kind {
        lumencut_scene::FxEmitterKind::BlueTurboFlame => 0.0,
        lumencut_scene::FxEmitterKind::AmberFire => 1.0,
        lumencut_scene::FxEmitterKind::PlasmaJet => 2.0,
    };
    let mut nozzle_pos = [[0.0f32; 4]; 4];
    let mut nozzle_dir = [[0.0f32; 4]; 4];
    let ncount = emitter.nozzles.len().min(4);
    for (i, n) in emitter.nozzles.iter().take(4).enumerate() {
        let nx = n.start_xy[0] + (n.end_xy[0] - n.start_xy[0]) * prog;
        let ny = n.start_xy[1] + (n.end_xy[1] - n.start_xy[1]) * prog;
        let sc = n.start_scale + (n.end_scale - n.start_scale) * prog;
        nozzle_pos[i] = [nx, ny, sc, (i as f32) * 1.73 + 0.5];
        nozzle_dir[i] = [n.dir_xy[0], n.dir_xy[1], 1.0, 1.0];
    }
    Some(FxEmitterUniforms {
        ctrl: [
            if suppress_stage { 1.0 } else { 0.0 },
            kind_f,
            local_t as f32,
            env,
        ],
        meta: [ncount as f32, emitter.bounce_intensity, emitter.suppress_y_min, aspect],
        nozzle_pos,
        nozzle_dir,
    })
}

fn build_bokeh_uniforms(bokeh: &LensBokehEffect, has_mask: bool, width: u32) -> LensBokehUniforms {
    let mut zones = [[0.0f32; 4]; 4];
    let mut feathers = [0.08f32; 4];
    let zcount = bokeh.keep_sharp_zones.len().min(4);
    for (i, z) in bokeh.keep_sharp_zones.iter().take(4).enumerate() {
        zones[i] = [z.cx, z.cy, z.rx, z.ry];
        feathers[i] = z.feather;
    }
    let scaled_radius = bokeh.radius_px * (width as f32 / 1080.0).max(0.5);
    LensBokehUniforms {
        params: [
            1.0,
            scaled_radius,
            bokeh.bokeh_gain,
            if bokeh.use_subject_mask && has_mask { 1.0 } else { 0.0 },
        ],
        meta: [zcount as f32, bokeh.min_sharp_y, 0.0, 0.0],
        zones,
        feathers,
    }
}

fn pack_lut_rgb_to_rgba16f(rgb: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() * 8);
    let one_f16 = f32_to_f16(1.0).to_le_bytes();
    for c in rgb {
        out.extend_from_slice(&f32_to_f16(c[0]).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(c[1]).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(c[2]).to_le_bytes());
        out.extend_from_slice(&one_f16);
    }
    out
}

/// IEEE 754 binary32 -> binary16 conversion (round-to-nearest-even for normal values).
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let frac = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (14 - exp);
        return sign | (m as u16);
    } else if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

fn synthesize_neutral_normal_depth(width: u32, height: u32) -> RgbaImage {
    let mut img = RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let nx = (x as f32 / width as f32 - 0.5) * 0.7;
            let ny = (y as f32 / height as f32 - 0.5) * 0.7;
            let nz = (1.0 - (nx * nx + ny * ny).min(0.95)).sqrt();
            let depth = (0.45 + 0.35 * nz).clamp(0.0, 1.0);
            img.put_pixel(
                x,
                y,
                Rgba([
                    ((nx * 0.5 + 0.5) * 255.0) as u8,
                    ((ny * 0.5 + 0.5) * 255.0) as u8,
                    ((nz * 0.5 + 0.5) * 255.0) as u8,
                    (depth * 255.0) as u8,
                ]),
            );
        }
    }
    img
}

fn decode_scopes_telemetry(width: u32, height: u32, data: &[u32]) -> ScopesTelemetry {
    let hr = &data[0..256];
    let hg = &data[256..512];
    let hb = &data[512..768];
    let hl = &data[768..1024];
    let stats = &data[1024..1040];

    let total = stats[0].max(1) as f32;
    let shadow_clip_pct = (stats[1] as f32 / total) * 100.0;
    let highlight_clip_pct = (stats[2] as f32 / total) * 100.0;
    let skin_px = stats[3];
    let skin_pixel_pct = (skin_px as f32 / total) * 100.0;
    let skin_luma_ire = if skin_px > 20 {
        Some((stats[4] as f32 / skin_px as f32) * 0.1)
    } else {
        None
    };
    let skin_hue_delta_deg = if skin_px > 20 {
        Some((stats[5] as f32 / skin_px as f32) * 0.01)
    } else {
        None
    };
    let avg_saturation = (stats[6] as f32 / total) / 1000.0;

    let rgb_p10 = [hist_quantile(hr, 0.10), hist_quantile(hg, 0.10), hist_quantile(hb, 0.10)];
    let rgb_p50 = [hist_quantile(hr, 0.50), hist_quantile(hg, 0.50), hist_quantile(hb, 0.50)];
    let rgb_p90 = [hist_quantile(hr, 0.90), hist_quantile(hg, 0.90), hist_quantile(hb, 0.90)];
    let luma_p10 = hist_quantile(hl, 0.10);
    let luma_p50 = hist_quantile(hl, 0.50);
    let luma_p90 = hist_quantile(hl, 0.90);
    let contrast_ratio = (luma_p90 + 0.05) / (luma_p10 + 0.05);

    ScopesTelemetry {
        width,
        height,
        rgb_p10,
        rgb_p50,
        rgb_p90,
        luma_p10,
        luma_p50,
        luma_p90,
        contrast_ratio,
        avg_saturation,
        shadow_clip_pct,
        highlight_clip_pct,
        skin_pixel_pct,
        skin_luma_ire,
        skin_hue_delta_deg,
        hist_r_64: downsample_hist_64(hr),
        hist_g_64: downsample_hist_64(hg),
        hist_b_64: downsample_hist_64(hb),
        hist_luma_64: downsample_hist_64(hl),
    }
}

fn hist_quantile(hist: &[u32], q: f32) -> f32 {
    let total: u64 = hist.iter().map(|&v| v as u64).sum();
    if total == 0 {
        return 0.0;
    }
    let target = (total as f64 * q as f64).round() as u64;
    let mut acc = 0u64;
    for (i, &cnt) in hist.iter().enumerate() {
        acc += cnt as u64;
        if acc >= target {
            return i as f32 / 255.0;
        }
    }
    1.0
}

fn downsample_hist_64(hist: &[u32]) -> Vec<u32> {
    (0..64)
        .map(|i| hist[i * 4..i * 4 + 4].iter().sum())
        .collect()
}
