// LumenCut Native Metal/wgpu Planar Surface Replacement Shader (#10)
// Maps a replacement image/video frame into a tracked screen/billboard quad via 3x3 inverse homography
// with bilinear filtering and feathered edge anti-aliasing.

struct PlanarWarpUniforms {
    // Inverse homography H^-1 (screen UV -> source overlay UV [0..1]^2)
    h_row0: vec4<f32>,
    h_row1: vec4<f32>,
    h_row2: vec4<f32>,
    // x = opacity (0..1), y = edge_feather (0.005..0.15), z = enabled, w = 0
    cfg: vec4<f32>,
};

@group(0) @binding(0) var base_tex: texture_2d<f32>;
@group(0) @binding(1) var overlay_tex: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: PlanarWarpUniforms;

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
    let dims = textureDimensions(base_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = textureLoad(base_tex, coord, 0);

    if (u.cfg.z < 0.5 || u.cfg.x <= 0.001) {
        textureStore(out_tex, coord, base);
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let p = vec3<f32>(uv.x, uv.y, 1.0);
    let wx = dot(u.h_row0.xyz, p);
    let wy = dot(u.h_row1.xyz, p);
    let ww = dot(u.h_row2.xyz, p);

    if (abs(ww) < 1e-5) {
        textureStore(out_tex, coord, base);
        return;
    }
    let suv = vec2<f32>(wx / ww, wy / ww);
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        textureStore(out_tex, coord, base);
        return;
    }

    let f = max(u.cfg.y, 0.004);
    let edge_x = smoothstep(0.0, f, suv.x) * (1.0 - smoothstep(1.0 - f, 1.0, suv.x));
    let edge_y = smoothstep(0.0, f, suv.y) * (1.0 - smoothstep(1.0 - f, 1.0, suv.y));
    let ov = sample_bilinear(overlay_tex, suv);
    let alpha = clamp(edge_x * edge_y * ov.a * u.cfg.x, 0.0, 1.0);
    let out_rgb = mix(base.rgb, ov.rgb, alpha);
    textureStore(out_tex, coord, vec4<f32>(out_rgb, base.a));
}
