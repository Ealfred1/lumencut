// LumenCut Native Metal/wgpu Pre-ACES Temporal Bilateral Denoise Shader (#11)
// Edge-preserving temporal-spatial bilateral filter that eliminates low-light & AI high-frequency shimmer
// without ghosting moving edges.

struct TemporalDenoiseUniforms {
    // x = strength (0..1), y = motion_sigma (0.04..0.18), z = spatial_mix (0..0.5), w = enabled
    cfg: vec4<f32>,
};

@group(0) @binding(0) var curr_tex: texture_2d<f32>;
@group(0) @binding(1) var prev_tex: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: TemporalDenoiseUniforms;

fn load_clamped(tex: texture_2d<f32>, dims: vec2<u32>, c: vec2<i32>) -> vec4<f32> {
    let cl = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    return textureLoad(tex, cl, 0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(curr_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let curr = load_clamped(curr_tex, dims, coord);
    if (u.cfg.w < 0.5 || u.cfg.x <= 0.005) {
        textureStore(out_tex, coord, curr);
        return;
    }

    let prev = load_clamped(prev_tex, dims, coord);
    let strength = clamp(u.cfg.x, 0.0, 1.0);
    let sigma = max(u.cfg.y, 0.03);

    // 1. Spatial 3x3 bilateral denoised estimate on current frame
    var sp_acc = curr.rgb;
    var sp_w = 1.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let nb = load_clamped(curr_tex, dims, coord + vec2<i32>(dx, dy)).rgb;
            let diff = length(nb - curr.rgb);
            let w = exp(-(diff * diff) / (2.0 * sigma * sigma)) * 0.65;
            sp_acc = sp_acc + nb * w;
            sp_w = sp_w + w;
        }
    }
    let spatial = sp_acc / max(sp_w, 0.001);

    // 2. Motion-rejected temporal blend with previous frame
    let t_diff = length(curr.rgb - prev.rgb);
    let t_weight = exp(-(t_diff * t_diff) / (2.0 * sigma * sigma)) * (strength * 0.55);
    let blended = mix(mix(curr.rgb, spatial, clamp(u.cfg.z * strength, 0.0, 0.65)), prev.rgb, t_weight);

    textureStore(out_tex, coord, vec4<f32>(clamp(blended, vec3<f32>(0.0), vec3<f32>(1.0)), curr.a));
}
