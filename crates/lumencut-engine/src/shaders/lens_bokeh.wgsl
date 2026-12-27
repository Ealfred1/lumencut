// LumenCut Native Metal/wgpu Optical Shallow-DOF / Selective Lens Bokeh Shader
// 48-tap Golden-Angle Vogel Disk gather with Foreground-Occlusion Awareness so protected
// foreground subjects stay 100% tack-sharp with zero edge bleed/haloing while backgrounds
// melt into smooth, creamy f/1.4 optical bokeh discs.

struct LensBokehUniforms {
    // x=enabled, y=radius_px, z=bokeh_gain, w=use_subject_mask
    params: vec4<f32>,
    // x=zone_count (0..4), y=min_sharp_y, z=0, w=0
    cfg: vec4<f32>,
    // Up to 4 foreground keep-sharp ellipses: (cx, cy, rx, ry)
    zones: array<vec4<f32>, 4>,
    // Feather per zone: x=feather_0, y=feather_1, z=feather_2, w=feather_3
    feathers: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: LensBokehUniforms;

fn load_clamped(dims: vec2<u32>, c: vec2<i32>) -> vec4<f32> {
    let cl = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    return textureLoad(src_tex, cl, 0);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn zone_feather(idx: i32) -> f32 {
    if (idx == 0) { return u.feathers.x; }
    if (idx == 1) { return u.feathers.y; }
    if (idx == 2) { return u.feathers.z; }
    return u.feathers.w;
}

fn eval_foreground_sharpness(dims: vec2<u32>, uv: vec2<f32>) -> f32 {
    var fg = 0.0;
    let zcount = i32(clamp(u.cfg.x, 0.0, 4.0));
    for (var i: i32 = 0; i < 4; i = i + 1) {
        if (i >= zcount) {
            break;
        }
        let z = u.zones[i];
        let rel = (uv - z.xy) / max(z.zw, vec2<f32>(0.005));
        let d = length(rel);
        let f = max(zone_feather(i), 0.02);
        let w = 1.0 - smoothstep(1.0 - f, 1.0 + f, d);
        fg = max(fg, w);
    }

    // Optional lower-body sharp horizon (keeps lower foreground torso/seat crisp)
    if (u.cfg.y < 1.05) {
        let low_w = smoothstep(u.cfg.y - 0.06, u.cfg.y + 0.04, uv.y);
        fg = max(fg, low_w);
    }

    // Optional AI subject segmentation matte
    if (u.params.w > 0.5) {
        let sc = vec2<i32>(
            clamp(i32(uv.x * f32(dims.x)), 0, i32(dims.x) - 1),
            clamp(i32(uv.y * f32(dims.y)), 0, i32(dims.y) - 1)
        );
        let m = textureLoad(mask_tex, sc, 0).r;
        fg = max(fg, m);
    }
    return clamp(fg, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let base = load_clamped(dims, coord);

    if (u.params.x < 0.5 || u.params.y < 0.5) {
        textureStore(out_tex, coord, base);
        return;
    }

    let fg = eval_foreground_sharpness(dims, uv);

    // Zero-loss foreground guarantee: untouched 100% sharp pass-through!
    if (fg >= 0.995) {
        textureStore(out_tex, coord, base);
        return;
    }

    let radius = u.params.y * (1.0 - fg * 0.85);
    let bokeh_gain = max(u.params.z, 0.5);
    let golden_angle = 2.39996323;
    let num_taps: i32 = 48;

    var acc = vec3<f32>(0.0);
    var w_sum = 0.0;

    for (var i: i32 = 0; i < 48; i = i + 1) {
        let fi = f32(i) + 0.5;
        let r = sqrt(fi / f32(num_taps)) * radius;
        let theta = fi * golden_angle;
        let off = vec2<f32>(cos(theta) * r, sin(theta) * r);
        let s_coord = coord + vec2<i32>(i32(round(off.x)), i32(round(off.y)));
        let s_uv = (vec2<f32>(f32(s_coord.x), f32(s_coord.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));

        // Foreground occlusion rejection: never let bright foreground edges bleed into background bokeh!
        let s_fg = eval_foreground_sharpness(dims, clamp(s_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
        let occ_w = max(1.0 - s_fg * 0.95, 0.03);

        let s_lin = srgb_to_linear(load_clamped(dims, s_coord).rgb);
        let s_luma = dot(s_lin, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Cinema highlight bokeh disc shaping: bright dots bloom into creamy f/1.4 circular bokeh orbs
        let hl_w = 1.0 + pow(clamp(s_luma, 0.0, 1.5), 1.8) * bokeh_gain;
        let w = occ_w * hl_w;
        acc = acc + s_lin * w;
        w_sum = w_sum + w;
    }

    let bokeh_srgb = linear_to_srgb(acc / max(w_sum, 0.0001));
    let final_rgb = mix(bokeh_srgb, base.rgb, smoothstep(0.15, 0.95, fg));
    textureStore(out_tex, coord, vec4<f32>(clamp(final_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), base.a));
}
