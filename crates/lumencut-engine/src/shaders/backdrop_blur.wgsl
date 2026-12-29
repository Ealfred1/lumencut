// LumenCut Native Metal/wgpu Shared 4-Level Dual-Kawase Backdrop Blur Shader (#14)
// Run ONCE per frame when any active 3D layer has frosted_glass=true (1/2 -> 1/4 -> 1/8 -> 1/16, ~0.8 ms on M1).
// mode=0: 5-tap Dual-Kawase downsample; mode=1: 8-tap Dual-Kawase tent upsample.

struct KawaseUniforms {
    // x = mode (0=down, 1=up), y = offset_px (1.0..2.5), z = 0, w = 0
    cfg: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: KawaseUniforms;

fn sample_bilinear(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let dims = textureDimensions(tex);
    let fx = clamp(uv.x, 0.0, 1.0) * f32(dims.x - 1u);
    let fy = clamp(uv.y, 0.0, 1.0) * f32(dims.y - 1u);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, i32(dims.x) - 1);
    let y1 = min(y0 + 1, i32(dims.y) - 1);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let c00 = textureLoad(tex, vec2<i32>(x0, y0), 0);
    let c10 = textureLoad(tex, vec2<i32>(x1, y0), 0);
    let c01 = textureLoad(tex, vec2<i32>(x0, y1), 0);
    let c11 = textureLoad(tex, vec2<i32>(x1, y1), 0);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = textureDimensions(out_tex);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }
    let src_dims = textureDimensions(src_tex);
    let hp = vec2<f32>(0.5 / f32(src_dims.x), 0.5 / f32(src_dims.y)) * max(u.cfg.y, 0.5);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(out_dims.x), f32(out_dims.y));

    var acc = vec4<f32>(0.0);
    if (u.cfg.x < 0.5) {
        // 5-tap Dual-Kawase Downsample
        acc = sample_bilinear(src_tex, uv) * 4.0;
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(-hp.x, -hp.y));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>( hp.x, -hp.y));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(-hp.x,  hp.y));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>( hp.x,  hp.y));
        acc = acc / 8.0;
    } else {
        // 8-tap Dual-Kawase Upsample
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(-hp.x * 2.0, 0.0));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>( hp.x * 2.0, 0.0));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(0.0, -hp.y * 2.0));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(0.0,  hp.y * 2.0));
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(-hp.x, -hp.y)) * 2.0;
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>( hp.x, -hp.y)) * 2.0;
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>(-hp.x,  hp.y)) * 2.0;
        acc = acc + sample_bilinear(src_tex, uv + vec2<f32>( hp.x,  hp.y)) * 2.0;
        acc = acc / 12.0;
    }
    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), acc);
}
