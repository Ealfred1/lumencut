struct ScopesBuffer {
    hist_r: array<atomic<u32>, 256>,
    hist_g: array<atomic<u32>, 256>,
    hist_b: array<atomic<u32>, 256>,
    hist_luma: array<atomic<u32>, 256>,
    // stats[0]=total_px, [1]=shadow_clip, [2]=highlight_clip, [3]=skin_px,
    // [4]=skin_luma_sum_1000, [5]=skin_i_delta_sum_1000, [6]=sat_sum_1000
    stats: array<atomic<u32>, 16>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> scopes: ScopesBuffer;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let c = clamp(textureLoad(src_tex, coord, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    let rb = u32(clamp(c.r * 255.0, 0.0, 255.0));
    let gb = u32(clamp(c.g * 255.0, 0.0, 255.0));
    let bb = u32(clamp(c.b * 255.0, 0.0, 255.0));
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let lb = u32(clamp(luma * 255.0, 0.0, 255.0));

    atomicAdd(&scopes.hist_r[rb], 1u);
    atomicAdd(&scopes.hist_g[gb], 1u);
    atomicAdd(&scopes.hist_b[bb], 1u);
    atomicAdd(&scopes.hist_luma[lb], 1u);
    atomicAdd(&scopes.stats[0], 1u);

    if (luma <= 0.015) {
        atomicAdd(&scopes.stats[1], 1u);
    }
    if (luma >= 0.985 || c.r >= 0.99 || c.g >= 0.99 || c.b >= 0.99) {
        atomicAdd(&scopes.stats[2], 1u);
    }

    let cmax = max(c.r, max(c.g, c.b));
    let cmin = min(c.r, min(c.g, c.b));
    let sat = select((cmax - cmin) / cmax, 0.0, cmax < 0.0001);
    atomicAdd(&scopes.stats[6], u32(sat * 1000.0));

    // Skin-tone heuristic in YIQ / vectorscope space (I-line alignment check)
    let yiq_i = 0.596 * c.r - 0.275 * c.g - 0.321 * c.b;
    let yiq_q = 0.212 * c.r - 0.523 * c.g + 0.311 * c.b;
    if (c.r > c.g && c.g > c.b && luma > 0.22 && luma < 0.85 && yiq_i > 0.04 && abs(yiq_q) < 0.14) {
        atomicAdd(&scopes.stats[3], 1u);
        atomicAdd(&scopes.stats[4], u32(luma * 1000.0));
        let angle_deg = abs(atan2(yiq_q, max(yiq_i, 0.001)) * 57.29578);
        atomicAdd(&scopes.stats[5], u32(min(angle_deg, 90.0) * 100.0));
    }
}
