// Native Metal/Vulkan AMD FidelityFX Contrast-Adaptive Sharpening (CAS) + Midtone Clarity
struct CasUniforms {
    params: vec4<f32>, // x = cas_strength (0..1), y = midtone_detail/clarity (-1..1), z = enabled, w = 0
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: CasUniforms;

fn load_px(dims: vec2<u32>, c: vec2<i32>) -> vec3<f32> {
    let cl = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    return textureLoad(src_tex, cl, 0).rgb;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let center_rgba = textureLoad(src_tex, coord, 0);
    if (u.params.z < 0.5 || (u.params.x <= 0.001 && abs(u.params.y) <= 0.001)) {
        textureStore(out_tex, coord, center_rgba);
        return;
    }

    let e = center_rgba.rgb;
    let b = load_px(dims, coord + vec2<i32>(0, -1));
    let d = load_px(dims, coord + vec2<i32>(-1, 0));
    let f = load_px(dims, coord + vec2<i32>(1, 0));
    let h = load_px(dims, coord + vec2<i32>(0, 1));

    var out_col = e;

    // 1. Contrast-Adaptive Sharpening (prevents ringing/halos on sharp high-contrast edges)
    let strength = clamp(u.params.x, 0.0, 1.0);
    if (strength > 0.001) {
        let min_rgb = min(min(min(d, e), min(f, b)), h);
        let max_rgb = max(max(max(d, e), max(f, b)), h);
        let amp = clamp(min(min_rgb, vec3<f32>(1.0) - max_rgb) / max(max_rgb, vec3<f32>(0.001)), vec3<f32>(0.0), vec3<f32>(1.0));
        let sqrt_amp = sqrt(amp);
        let peak = -1.0 / mix(8.0, 5.0, strength);
        let w = sqrt_amp * peak;
        let rcp_w = vec3<f32>(1.0) / (vec3<f32>(1.0) + 4.0 * w);
        out_col = clamp(((b + d + f + h) * w + e) * rcp_w, vec3<f32>(0.0), vec3<f32>(1.5));
    }

    // 2. Local Midtone Detail / Clarity (wide 5x5 sparse neighborhood local contrast)
    let clarity = clamp(u.params.y, -1.0, 1.0);
    if (abs(clarity) > 0.001) {
        let blur = (
            load_px(dims, coord + vec2<i32>(-3, -3)) +
            load_px(dims, coord + vec2<i32>(3, -3)) +
            load_px(dims, coord + vec2<i32>(-3, 3)) +
            load_px(dims, coord + vec2<i32>(3, 3)) +
            load_px(dims, coord + vec2<i32>(0, -4)) +
            load_px(dims, coord + vec2<i32>(0, 4)) +
            load_px(dims, coord + vec2<i32>(-4, 0)) +
            load_px(dims, coord + vec2<i32>(4, 0))
        ) * 0.125;
        let luma = dot(out_col, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Bell curve peaking in midtones (protects blacks & bright highlights from harshness)
        let mid_weight = 1.0 - pow(clamp(luma * 2.0 - 1.0, -1.0, 1.0), 2.0);
        out_col = clamp(out_col + (out_col - blur) * clarity * 0.65 * mid_weight, vec3<f32>(0.0), vec3<f32>(1.5));
    }

    textureStore(out_tex, coord, vec4<f32>(out_col, center_rgba.a));
}
