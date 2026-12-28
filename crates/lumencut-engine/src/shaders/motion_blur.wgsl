// LumenCut Native Metal/wgpu Speed-Ramp Velocity Motion Blur Shader (#9)
// Synthesizes directional + radial zoom shutter-angle motion blur whenever speed_ramp velocity > 1.5x.

struct MotionBlurUniforms {
    // x = strength (0..1), y = dir_x, z = dir_y, w = radial_mix (0..1)
    params: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: MotionBlurUniforms;

fn load_clamped(dims: vec2<u32>, c: vec2<i32>) -> vec4<f32> {
    let cl = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    return textureLoad(src_tex, cl, 0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = load_clamped(dims, coord);
    let strength = clamp(u.params.x, 0.0, 1.0);
    if (strength <= 0.005) {
        textureStore(out_tex, coord, base);
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let radial_vec = (uv - vec2<f32>(0.5)) * 2.0;
    let linear_vec = vec2<f32>(u.params.y, u.params.z);
    let flow_vec = mix(linear_vec, radial_vec, clamp(u.params.w, 0.0, 1.0));
    let max_px = strength * (f32(dims.x) * 0.032);

    var acc = vec3<f32>(0.0);
    var w_sum = 0.0;
    let taps: i32 = 13;
    for (var i: i32 = -6; i <= 6; i = i + 1) {
        let frac = f32(i) / 6.0;
        let off = flow_vec * frac * max_px;
        let sc = coord + vec2<i32>(i32(round(off.x)), i32(round(off.y)));
        let w = 1.0 - abs(frac) * 0.45;
        acc = acc + load_clamped(dims, sc).rgb * w;
        w_sum = w_sum + w;
    }
    let out_rgb = clamp(acc / max(w_sum, 0.0001), vec3<f32>(0.0), vec3<f32>(1.0));
    textureStore(out_tex, coord, vec4<f32>(out_rgb, base.a));
}
