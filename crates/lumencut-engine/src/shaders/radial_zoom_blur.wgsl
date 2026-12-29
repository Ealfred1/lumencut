// LumenCut Native Metal/wgpu Radial Hyper-Zoom Blur & Per-Channel RGB Chromatic Aberration Shader (#19)
// 20-tap radial gather centered on (cx, cy) with (1+ca, 1.0, 1-ca) RGB radial split for hyper-tunnel & macro whip-zooms.

struct RadialZoomUniforms {
    // x = center_x (0.5), y = center_y (0.5), z = blur_strength (0..0.35), w = chromatic_aberration (0..0.06)
    cfg: vec4<f32>,
    // x = inner_clear_radius (0..0.35), y = enabled (0/1), z = 0, w = 0
    extra: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: RadialZoomUniforms;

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
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = textureLoad(src_tex, coord, 0);
    if (u.extra.y < 0.5 || (u.cfg.z <= 0.0005 && u.cfg.w <= 0.0005)) {
        textureStore(out_tex, coord, base);
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let center = u.cfg.xy;
    let delta = uv - center;
    let r = length(delta);
    let falloff = smoothstep(u.extra.x, u.extra.x + 0.45, r);
    let strength = u.cfg.z * falloff;
    let ca = u.cfg.w * falloff;

    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    let taps = 20;
    for (var i: i32 = 0; i < taps; i = i + 1) {
        let f = f32(i) / f32(taps - 1); // 0..1 inward toward center
        let w = 1.0 - f * 0.55;
        let scale_g = 1.0 - strength * f;
        let scale_r = scale_g * (1.0 + ca);
        let scale_b = scale_g * (1.0 - ca);

        let r_ch = sample_bilinear(src_tex, clamp(center + delta * scale_r, vec2<f32>(0.0), vec2<f32>(1.0))).r;
        let g_ch = sample_bilinear(src_tex, clamp(center + delta * scale_g, vec2<f32>(0.0), vec2<f32>(1.0))).g;
        let b_ch = sample_bilinear(src_tex, clamp(center + delta * scale_b, vec2<f32>(0.0), vec2<f32>(1.0))).b;
        acc = acc + vec3<f32>(r_ch, g_ch, b_ch) * w;
        wsum = wsum + w;
    }

    textureStore(out_tex, coord, vec4<f32>(acc / max(wsum, 1e-4), base.a));
}
