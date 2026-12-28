use crate::color::{
    pack_cas_uniforms, pack_grade_uniforms, pack_relight_uniforms, pack_single_node_uniforms,
    pack_vfx_uniforms, RenderViewMode,
};
use anyhow::{anyhow, Result};
use image::{Rgba, RgbaImage};
use lumencut_scene::{ColorDag, ColorNode, ShaderEffect, VirtualLight};
use serde::{Deserialize, Serialize};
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
    /// Compact 64-bin parade & luma curves for live UI scopes & MCP Apps widgets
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

/// Validate all embedded WGSL shaders through `naga` (used by tests & startup sanity checks).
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

/// Real native GPU execution engine using `wgpu 31` (Metal on Apple Silicon, Vulkan/DX12 elsewhere).
/// Executes 16-bit float grading -> Tier-1 PBR Relighting -> VFX -> GPU Compute Scopes directly in VRAM.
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

        let grade_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("primary_grade"),
            source: wgpu::ShaderSource::Wgsl(PRIMARY_GRADE_WGSL.into()),
        });
        let relight_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("relight_tier1"),
            source: wgpu::ShaderSource::Wgsl(RELIGHT_TIER1_WGSL.into()),
        });
        let cas_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cas_sharpen"),
            source: wgpu::ShaderSource::Wgsl(CAS_SHARPEN_WGSL.into()),
        });
        let vfx_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vfx_pack"),
            source: wgpu::ShaderSource::Wgsl(VFX_PACK_WGSL.into()),
        });
        let scopes_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scopes_compute"),
            source: wgpu::ShaderSource::Wgsl(SCOPES_COMPUTE_WGSL.into()),
        });
        let transition_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("transitions"),
            source: wgpu::ShaderSource::Wgsl(TRANSITIONS_WGSL.into()),
        });
        let fx_emitter_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fx_emitter"),
            source: wgpu::ShaderSource::Wgsl(FX_EMITTER_WGSL.into()),
        });
        let lens_bokeh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lens_bokeh"),
            source: wgpu::ShaderSource::Wgsl(LENS_BOKEH_WGSL.into()),
        });
        let motion_blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("motion_blur"),
            source: wgpu::ShaderSource::Wgsl(MOTION_BLUR_WGSL.into()),
        });
        let planar_warp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("planar_warp"),
            source: wgpu::ShaderSource::Wgsl(PLANAR_WARP_WGSL.into()),
        });
        let temporal_denoise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("temporal_denoise"),
            source: wgpu::ShaderSource::Wgsl(TEMPORAL_DENOISE_WGSL.into()),
        });

        let grade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grade_pipeline"),
            layout: None,
            module: &grade_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let relight_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("relight_pipeline"),
            layout: None,
            module: &relight_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cas_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cas_pipeline"),
            layout: None,
            module: &cas_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let vfx_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vfx_pipeline"),
            layout: None,
            module: &vfx_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let scopes_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scopes_pipeline"),
            layout: None,
            module: &scopes_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let transition_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("transition_pipeline"),
            layout: None,
            module: &transition_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let fx_emitter_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fx_emitter_pipeline"),
            layout: None,
            module: &fx_emitter_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let lens_bokeh_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lens_bokeh_pipeline"),
            layout: None,
            module: &lens_bokeh_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let motion_blur_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("motion_blur_pipeline"),
            layout: None,
            module: &motion_blur_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let planar_warp_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("planar_warp_pipeline"),
            layout: None,
            module: &planar_warp_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let temporal_denoise_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("temporal_denoise_pipeline"),
            layout: None,
            module: &temporal_denoise_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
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
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Execute the full 4-pass GPU pipeline on an input frame (Grade -> Tier-1 Relight -> VFX -> Scopes).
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
        let width = src_rgba.width();
        let height = src_rgba.height();
        if width == 0 || height == 0 {
            return Err(anyhow!("Empty input image"));
        }

        // Upload source RGBA8 texture
        let src_tex = self.upload_rgba8_texture("src_tex", src_rgba);
        let default_normals = if normal_depth_rgba.is_none() {
            Some(synthesize_neutral_normal_depth(width, height))
        } else {
            None
        };
        let normals_img = normal_depth_rgba.unwrap_or_else(|| default_normals.as_ref().unwrap());
        let normals_tex = self.upload_rgba8_texture("normals_tex", normals_img);

        let default_mask = if mask_rgba.is_none() {
            Some(RgbaImage::from_pixel(width, height, Rgba([255, 255, 255, 255])))
        } else {
            None
        };
        let mask_img = mask_rgba.unwrap_or_else(|| default_mask.as_ref().unwrap());
        let mask_tex = self.upload_rgba8_texture("mask_tex", mask_img);

        // Allocate 16-bit float HDR ping-pong VRAM textures for multi-node serial micro-grading
        let tex_ping = self.create_hdr_storage_tex("tex_ping", width, height);
        let tex_pong = self.create_hdr_storage_tex("tex_pong", width, height);
        let tex_relit = self.create_hdr_storage_tex("tex_relit", width, height);
        let tex_cas = self.create_hdr_storage_tex("tex_cas", width, height);
        let tex_final = self.create_hdr_storage_tex("tex_final", width, height);

        let src_view = src_tex.create_view(&Default::default());
        let normals_view = normals_tex.create_view(&Default::default());
        let mask_view = mask_tex.create_view(&Default::default());
        let ping_view = tex_ping.create_view(&Default::default());
        let pong_view = tex_pong.create_view(&Default::default());
        let relit_view = tex_relit.create_view(&Default::default());
        let cas_view = tex_cas.create_view(&Default::default());
        let final_view = tex_final.create_view(&Default::default());

        // Build per-node uniforms & bind groups for sequential multi-node Micro-Grading
        let enabled_nodes: Vec<&ColorNode> = if view_mode == RenderViewMode::Raw || view_mode == RenderViewMode::Normals {
            Vec::new()
        } else {
            color_dag.nodes.iter().filter(|n| n.enabled).collect()
        };

        let mut node_grade_bgs: Vec<wgpu::BindGroup> = Vec::new();
        let mut last_grade_in_pong = false;

        if enabled_nodes.is_empty() {
            let bypass_u = pack_grade_uniforms(color_dag, RenderViewMode::Raw);
            let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("grade_bypass_u"),
                contents: bytemuck::bytes_of(&bypass_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            node_grade_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_grade_bypass"),
                layout: &self.grade_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&ping_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: buf.as_entire_binding() },
                ],
            }));
        } else {
            for (idx, node) in enabled_nodes.iter().enumerate() {
                let u_data = pack_single_node_uniforms(node, RenderViewMode::Graded);
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grade_node_u"),
                    contents: bytemuck::bytes_of(&u_data),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let in_view = if idx == 0 {
                    &src_view
                } else if idx % 2 == 1 {
                    &ping_view
                } else {
                    &pong_view
                };
                let out_view = if idx % 2 == 0 {
                    last_grade_in_pong = false;
                    &ping_view
                } else {
                    last_grade_in_pong = true;
                    &pong_view
                };
                node_grade_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_grade_node"),
                    layout: &self.grade_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: buf.as_entire_binding() },
                    ],
                }));
            }
            // Optional False Color inspection pass after all color nodes
            if view_mode == RenderViewMode::FalseColor {
                let fc_u = pack_grade_uniforms(color_dag, RenderViewMode::FalseColor);
                let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grade_fc_u"),
                    contents: bytemuck::bytes_of(&fc_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let (in_v, out_v) = if last_grade_in_pong {
                    last_grade_in_pong = false;
                    (&pong_view, &ping_view)
                } else {
                    last_grade_in_pong = true;
                    (&ping_view, &pong_view)
                };
                node_grade_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_grade_fc"),
                    layout: &self.grade_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(in_v) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mask_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(out_v) },
                        wgpu::BindGroupEntry { binding: 3, resource: buf.as_entire_binding() },
                    ],
                }));
            }
        }

        let graded_view = if last_grade_in_pong { &pong_view } else { &ping_view };

        let relight_u = pack_relight_uniforms(
            if view_mode == RenderViewMode::Graded || view_mode == RenderViewMode::Normals { lights } else { &[] },
            view_mode == RenderViewMode::Normals,
        );
        let relight_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("relight_uniforms"),
                contents: bytemuck::bytes_of(&relight_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let cas_u = if view_mode == RenderViewMode::Graded {
            pack_cas_uniforms(color_dag, vfx)
        } else {
            crate::color::CasUniforms { params: [0.0; 4] }
        };
        let cas_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cas_uniforms"),
                contents: bytemuck::bytes_of(&cas_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let vfx_u = pack_vfx_uniforms(
            if view_mode == RenderViewMode::Graded { vfx } else { &[] },
            frame_seed,
        );
        let vfx_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vfx_uniforms"),
                contents: bytemuck::bytes_of(&vfx_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let scopes_u32_count = 256 * 4 + 16;
        let scopes_byte_size = (scopes_u32_count * 4) as u64;
        let scopes_gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scopes_gpu_buf"),
            size: scopes_byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zeros = vec![0u8; scopes_byte_size as usize];
        self.queue.write_buffer(&scopes_gpu_buf, 0, &zeros);

        let scopes_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scopes_readback"),
            size: scopes_byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg_relight = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_relight"),
            layout: &self.relight_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(graded_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&normals_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&mask_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&relit_view) },
                wgpu::BindGroupEntry { binding: 4, resource: relight_buf.as_entire_binding() },
            ],
        });

        let bg_cas = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_cas"),
            layout: &self.cas_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&relit_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&cas_view) },
                wgpu::BindGroupEntry { binding: 2, resource: cas_buf.as_entire_binding() },
            ],
        });

        let bg_vfx = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_vfx"),
            layout: &self.vfx_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&cas_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&final_view) },
                wgpu::BindGroupEntry { binding: 2, resource: vfx_buf.as_entire_binding() },
            ],
        });

        let bg_scopes = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_scopes"),
            layout: &self.scopes_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&final_view) },
                wgpu::BindGroupEntry { binding: 1, resource: scopes_gpu_buf.as_entire_binding() },
            ],
        });

        let bytes_per_pixel = 8u32;
        let unpadded_bpr = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;
        let img_readback_size = (padded_bpr * height) as u64;
        let img_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("img_readback"),
            size: img_readback_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let wg_x = (width + 15) / 16;
        let wg_y = (height + 15) / 16;

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lumencut_frame_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.grade_pipeline);
            for bg in &node_grade_bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            pass.set_pipeline(&self.relight_pipeline);
            pass.set_bind_group(0, &bg_relight, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.cas_pipeline);
            pass.set_bind_group(0, &bg_cas, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.vfx_pipeline);
            pass.set_bind_group(0, &bg_vfx, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.scopes_pipeline);
            pass.set_bind_group(0, &bg_scopes, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        encoder.copy_buffer_to_buffer(&scopes_gpu_buf, 0, &scopes_readback, 0, scopes_byte_size);
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex_final,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &img_readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        // Map both readback buffers
        let scopes_data = self.map_buffer_u32(&scopes_readback)?;
        let raw_f16_bytes = self.map_buffer_bytes(&img_readback)?;

        let mut out_img = RgbaImage::new(width, height);
        for y in 0..height {
            let row_start = (y * padded_bpr) as usize;
            for x in 0..width {
                let px_off = row_start + (x * bytes_per_pixel) as usize;
                let r = f16_to_f32(u16::from_le_bytes([raw_f16_bytes[px_off], raw_f16_bytes[px_off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([raw_f16_bytes[px_off + 2], raw_f16_bytes[px_off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([raw_f16_bytes[px_off + 4], raw_f16_bytes[px_off + 5]]));
                let a = f16_to_f32(u16::from_le_bytes([raw_f16_bytes[px_off + 6], raw_f16_bytes[px_off + 7]]));
                out_img.put_pixel(
                    x,
                    y,
                    Rgba([
                        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (a.clamp(0.0, 1.0) * 255.0).round() as u8,
                    ]),
                );
            }
        }

        let scopes = decode_scopes_telemetry(width, height, &scopes_data);
        Ok(FrameRenderOutput {
            image: out_img,
            scopes,
        })
    }

    /// Blend two same-size frames using native Metal/wgpu GPU Transition shaders
    /// (`cross_dissolve`, `film_burn`, `whip_pan`, `zoom_punch`, `paper_rip`).
    pub fn blend_transition(
        &self,
        frame_a: &RgbaImage,
        frame_b: &RgbaImage,
        kind: lumencut_scene::GpuTransitionKind,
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

        let tex_a = self.upload_rgba8_texture("tr_a", frame_a);
        let tex_b = self.upload_rgba8_texture("tr_b", fb);
        let tex_out = self.create_hdr_storage_tex("tr_out", width, height);

        let kind_f = match kind {
            lumencut_scene::GpuTransitionKind::CrossDissolve => 0.0,
            lumencut_scene::GpuTransitionKind::FilmBurn => 1.0,
            lumencut_scene::GpuTransitionKind::WhipPan => 2.0,
            lumencut_scene::GpuTransitionKind::ZoomPunch => 3.0,
            lumencut_scene::GpuTransitionKind::PaperRip => 4.0,
        };
        let u = TransitionUniforms {
            params: [progress.clamp(0.0, 1.0), kind_f, intensity, 1.0],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tr_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let va = tex_a.create_view(&Default::default());
        let vb = tex_b.create_view(&Default::default());
        let vo = tex_out.create_view(&Default::default());

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_tr"),
            layout: &self.transition_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&va) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vb) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vo) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });

        let bytes_per_pixel = 8u32;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((width * bytes_per_pixel + align - 1) / align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tr_readback"),
            size: (padded_bpr * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.transition_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((width + 15) / 16, (height + 15) / 16, 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex_out,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(encoder.finish()));

        let raw = self.map_buffer_bytes(&readback)?;
        let mut out = RgbaImage::new(width, height);
        for y in 0..height {
            let row_start = (y * padded_bpr) as usize;
            for x in 0..width {
                let off = row_start + (x * bytes_per_pixel) as usize;
                let r = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                out.put_pixel(
                    x,
                    y,
                    Rgba([
                        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                        255,
                    ]),
                );
            }
        }
        Ok(out)
    }

    /// Execute native Metal/wgpu Procedural FX Emitter pass:
    /// - `suppress_stage = true`: Pre-grade surgical warm-spark cleanup below `suppress_y_min`.
    /// - `suppress_stage = false`: Post-grade HDR simultaneous multi-nozzle flames + physical bounce light.
    pub fn apply_fx_emitter(
        &self,
        frame: &RgbaImage,
        emitter: &lumencut_scene::FxEmitterEffect,
        local_t: f64,
        suppress_stage: bool,
    ) -> Result<RgbaImage> {
        if !emitter.enabled {
            return Ok(frame.clone());
        }
        if suppress_stage && !emitter.suppress_warm_sparks {
            return Ok(frame.clone());
        }

        // Compute burst envelope at local_t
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
                return Ok(frame.clone());
            }
        }

        let width = frame.width();
        let height = frame.height();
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

        let u = FxEmitterUniforms {
            ctrl: [
                if suppress_stage { 1.0 } else { 0.0 },
                kind_f,
                local_t as f32,
                env,
            ],
            meta: [ncount as f32, emitter.bounce_intensity, emitter.suppress_y_min, aspect],
            nozzle_pos,
            nozzle_dir,
        };

        let tex_src = self.upload_rgba8_texture("fx_em_src", frame);
        let tex_out = self.create_hdr_storage_tex("fx_em_out", width, height);
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fx_em_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vs = tex_src.create_view(&Default::default());
        let vo = tex_out.create_view(&Default::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_fx_em"),
            layout: &self.fx_emitter_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vs) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vo) },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
            ],
        });

        self.dispatch_and_readback_hdr(&self.fx_emitter_pipeline, &bg, &tex_out, width, height)
    }

    /// Execute native Metal/wgpu 48-tap Occlusion-Aware Optical Shallow-DOF Lens Bokeh pass.
    pub fn apply_lens_bokeh(
        &self,
        frame: &RgbaImage,
        mask_rgba: Option<&RgbaImage>,
        bokeh: &lumencut_scene::LensBokehEffect,
    ) -> Result<RgbaImage> {
        if !bokeh.enabled || bokeh.radius_px < 0.5 {
            return Ok(frame.clone());
        }
        let width = frame.width();
        let height = frame.height();
        let tex_src = self.upload_rgba8_texture("bokeh_src", frame);
        let default_mask = if mask_rgba.is_none() {
            Some(RgbaImage::from_pixel(width, height, Rgba([0, 0, 0, 255])))
        } else {
            None
        };
        let mask_img = mask_rgba.unwrap_or_else(|| default_mask.as_ref().unwrap());
        let tex_mask = self.upload_rgba8_texture("bokeh_mask", mask_img);
        let tex_out = self.create_hdr_storage_tex("bokeh_out", width, height);

        let mut zones = [[0.0f32; 4]; 4];
        let mut feathers = [0.08f32; 4];
        let zcount = bokeh.keep_sharp_zones.len().min(4);
        for (i, z) in bokeh.keep_sharp_zones.iter().take(4).enumerate() {
            zones[i] = [z.cx, z.cy, z.rx, z.ry];
            feathers[i] = z.feather;
        }

        // Scale radius relative to 1080p reference width so preview & master match optically
        let scaled_radius = bokeh.radius_px * (width as f32 / 1080.0).max(0.5);
        let u = LensBokehUniforms {
            params: [
                1.0,
                scaled_radius,
                bokeh.bokeh_gain,
                if bokeh.use_subject_mask && mask_rgba.is_some() { 1.0 } else { 0.0 },
            ],
            meta: [zcount as f32, bokeh.min_sharp_y, 0.0, 0.0],
            zones,
            feathers,
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bokeh_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vs = tex_src.create_view(&Default::default());
        let vm = tex_mask.create_view(&Default::default());
        let vo = tex_out.create_view(&Default::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_bokeh"),
            layout: &self.lens_bokeh_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vs) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vm) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vo) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });

        self.dispatch_and_readback_hdr(&self.lens_bokeh_pipeline, &bg, &tex_out, width, height)
    }

    /// Execute native Metal/wgpu Speed-Ramp Velocity Motion Blur pass (`motion_blur.wgsl`).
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
        let tex_src = self.upload_rgba8_texture("mb_src", frame);
        let tex_out = self.create_hdr_storage_tex("mb_out", width, height);
        let u = MotionBlurUniforms {
            params: [strength.clamp(0.0, 1.0), dir_xy[0], dir_xy[1], radial_mix.clamp(0.0, 1.0)],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mb_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vs = tex_src.create_view(&Default::default());
        let vo = tex_out.create_view(&Default::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_mb"),
            layout: &self.motion_blur_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vs) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vo) },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_readback_hdr(&self.motion_blur_pipeline, &bg, &tex_out, width, height)
    }

    /// Execute native Metal/wgpu 3x3 Homography Planar Surface Replacement pass (`planar_warp.wgsl`).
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
        let tex_base = self.upload_rgba8_texture("pw_base", base_frame);
        let tex_ov = self.upload_rgba8_texture("pw_ov", overlay_frame);
        let tex_out = self.create_hdr_storage_tex("pw_out", width, height);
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
        let vb = tex_base.create_view(&Default::default());
        let vov = tex_ov.create_view(&Default::default());
        let vo = tex_out.create_view(&Default::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pw"),
            layout: &self.planar_warp_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vb) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vov) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vo) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_readback_hdr(&self.planar_warp_pipeline, &bg, &tex_out, width, height)
    }

    /// Execute native Metal/wgpu Pre-ACES Temporal Bilateral Denoise pass (`temporal_denoise.wgsl`).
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
        let pf = prev_resized.as_ref().unwrap_or(prev_frame);
        let tex_curr = self.upload_rgba8_texture("td_curr", curr_frame);
        let tex_prev = self.upload_rgba8_texture("td_prev", pf);
        let tex_out = self.create_hdr_storage_tex("td_out", width, height);
        let u = TemporalDenoiseUniforms {
            cfg: [strength.clamp(0.0, 1.0), 0.085, 0.35, 1.0],
        };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("td_u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let vc = tex_curr.create_view(&Default::default());
        let vp = tex_prev.create_view(&Default::default());
        let vo = tex_out.create_view(&Default::default());
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_td"),
            layout: &self.temporal_denoise_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vc) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vp) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vo) },
                wgpu::BindGroupEntry { binding: 3, resource: u_buf.as_entire_binding() },
            ],
        });
        self.dispatch_and_readback_hdr(&self.temporal_denoise_pipeline, &bg, &tex_out, width, height)
    }

    fn dispatch_and_readback_hdr(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        tex_out: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<RgbaImage> {
        let bytes_per_pixel = 8u32;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((width * bytes_per_pixel + align - 1) / align) * align;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hdr_readback"),
            size: (padded_bpr * height) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups((width + 15) / 16, (height + 15) / 16, 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex_out,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(encoder.finish()));

        let raw = self.map_buffer_bytes(&readback)?;
        let mut out = RgbaImage::new(width, height);
        for y in 0..height {
            let row_start = (y * padded_bpr) as usize;
            for x in 0..width {
                let off = row_start + (x * bytes_per_pixel) as usize;
                let r = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                let g = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                let b = f16_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                out.put_pixel(
                    x,
                    y,
                    Rgba([
                        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                        255,
                    ]),
                );
            }
        }
        Ok(out)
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
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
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
            size,
        );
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

    fn map_buffer_bytes(&self, buf: &wgpu::Buffer) -> Result<Vec<u8>> {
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
            .map_err(|e| anyhow!("Buffer mapped range error: {e:?}"))?
            .to_vec();
        buf.unmap();
        Ok(data)
    }

    fn map_buffer_u32(&self, buf: &wgpu::Buffer) -> Result<Vec<u32>> {
        let bytes = self.map_buffer_bytes(buf)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}

/// Synthesize a gentle convex studio-portrait normal/depth fallback when no neural depth map has been cached yet.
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
        Some((stats[4] as f32 / skin_px as f32) * 0.1) // scaled *1000 -> IRE 0..100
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

/// IEEE 754 binary16 -> binary32 conversion.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        // Subnormal
        let val = (frac as f32) * 2.0_f32.powi(-24);
        return if sign == 1 { -val } else { val };
    } else if exp == 31 {
        return f32::from_bits((sign << 31) | 0x7F80_0000 | (frac << 13));
    }
    let f32_exp = exp + 127 - 15;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (frac << 13))
}
