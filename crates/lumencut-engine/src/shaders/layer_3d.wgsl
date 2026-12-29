// LumenCut Native Metal/wgpu 2.5D/3D AR Perspective Frosted-Glass & Velocity Motion-Blur Shader (#15)
// - Exact CPU-inverted 3x3 plane-to-screen homography (inv_h_curr + inv_h_prev)
// - 4x rotated-grid supersampling so tilted 3D UI text stays razor-sharp
// - Analytical rounded-rect SDF (sdRoundedBox) + live Dual-Kawase backdrop blur + chromatic refraction + 1.5px Fresnel rim
// - 7-tap centered per-pixel velocity motion blur whenever screen displacement > 1.5 px

struct Layer3DUniforms {
    // Current frame inverse homography (screen UV -> card UV [0..1]^2)
    h_curr_0: vec4<f32>,
    h_curr_1: vec4<f32>,
    h_curr_2: vec4<f32>,
    // Previous frame inverse homography (for exact per-pixel motion blur)
    h_prev_0: vec4<f32>,
    h_prev_1: vec4<f32>,
    h_prev_2: vec4<f32>,
    // x = opacity (0..1), y = frosted_glass (0/1), z = glass_radius_uv (0..0.25), w = refraction_px (0..4)
    cfg: vec4<f32>,
    // Glass RGBA tint (e.g. [0.82, 0.90, 1.0, 0.18])
    glass_tint: vec4<f32>,
    // x = motion_blur_shutter (0..1), y = blend_mode (0=Normal, 1=Screen, 2=Add), z = card_aspect (w/h), w = rim_strength
    fx: vec4<f32>,
};

@group(0) @binding(0) var base_tex: texture_2d<f32>;
@group(0) @binding(1) var blur_tex: texture_2d<f32>;
@group(0) @binding(2) var ui_tex: texture_2d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> u: Layer3DUniforms;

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

fn project_uv(h0: vec4<f32>, h1: vec4<f32>, h2: vec4<f32>, uv: vec2<f32>) -> vec3<f32> {
    let p = vec3<f32>(uv.x, uv.y, 1.0);
    let w = dot(h2.xyz, p);
    if (abs(w) < 1e-5) {
        return vec3<f32>(-10.0, -10.0, 0.0);
    }
    return vec3<f32>(dot(h0.xyz, p) / w, dot(h1.xyz, p) / w, 1.0);
}

fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn eval_card_at(screen_uv: vec2<f32>, inv_dims: vec2<f32>) -> vec4<f32> {
    // 4x rotated-grid supersampling in screen space projected into card UV for crisp tilted UI text
    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(-0.375, -0.125),
        vec2<f32>( 0.125, -0.375),
        vec2<f32>( 0.375,  0.125),
        vec2<f32>(-0.125,  0.375),
    );
    var acc_rgb = vec3<f32>(0.0);
    var acc_a = 0.0;
    var inside_hits = 0.0;
    var sd_sum = 0.0;
    let aspect = max(u.fx.z, 0.25);
    let half_b = vec2<f32>(0.5 * aspect, 0.5);
    let r = clamp(u.cfg.z, 0.0, 0.45 * min(half_b.x, half_b.y));

    for (var k: i32 = 0; k < 4; k = k + 1) {
        let suv = screen_uv + offsets[k] * inv_dims;
        let q = project_uv(u.h_curr_0, u.h_curr_1, u.h_curr_2, suv);
        if (q.z > 0.5 && q.x >= 0.0 && q.x <= 1.0 && q.y >= 0.0 && q.y <= 1.0) {
            let p_box = vec2<f32>((q.x - 0.5) * aspect, q.y - 0.5);
            let sd = sd_rounded_box(p_box, half_b, r);
            let edge_aa = 1.0 - smoothstep(-0.004, 0.004, sd);
            if (edge_aa > 0.001) {
                let texel = sample_bilinear(ui_tex, q.xy);
                acc_rgb = acc_rgb + texel.rgb * texel.a * edge_aa;
                acc_a = acc_a + texel.a * edge_aa;
                inside_hits = inside_hits + edge_aa;
                sd_sum = sd_sum + sd;
            }
        }
    }

    if (inside_hits <= 0.001) {
        return vec4<f32>(0.0);
    }

    let card_mask = inside_hits * 0.25;
    let ui_a = clamp(acc_a * 0.25, 0.0, 1.0);
    let ui_rgb = select(vec3<f32>(0.0), (acc_rgb * 0.25) / max(ui_a, 1e-4), ui_a > 1e-4);

    if (u.cfg.y > 0.5) {
        // Live visionOS Frosted Glass: sample shared Dual-Kawase backdrop blur + subtle chromatic refraction + Fresnel rim
        let refr = u.cfg.w * inv_dims;
        let bg_r = sample_bilinear(blur_tex, screen_uv + vec2<f32>(refr.x, 0.0)).r;
        let bg_g = sample_bilinear(blur_tex, screen_uv).g;
        let bg_b = sample_bilinear(blur_tex, screen_uv - vec2<f32>(refr.x, 0.0)).b;
        let frosted_bg = vec3<f32>(bg_r, bg_g, bg_b);
        let glass_base = mix(frosted_bg, u.glass_tint.rgb, clamp(u.glass_tint.a, 0.0, 0.85));

        // 1.5px Fresnel specular inner-rim highlight along rounded rect border
        let avg_sd = sd_sum / max(inside_hits, 1.0);
        let rim = smoothstep(-0.022, -0.002, avg_sd) * (1.0 - smoothstep(-0.002, 0.004, avg_sd));
        let rim_strength = max(u.fx.w, 0.35);
        let glass_rgb = glass_base + vec3<f32>(0.88, 0.94, 1.0) * rim * rim_strength;

        // Crisp alpha-over UI foreground onto frosted glass slab
        let final_rgb = mix(glass_rgb, ui_rgb, ui_a);
        return vec4<f32>(final_rgb, card_mask);
    }

    return vec4<f32>(ui_rgb, ui_a * card_mask);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(base_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = textureLoad(base_tex, coord, 0);
    if (u.cfg.x <= 0.001) {
        textureStore(out_tex, coord, base);
        return;
    }

    let fdims = vec2<f32>(f32(dims.x), f32(dims.y));
    let inv_dims = vec2<f32>(1.0) / fdims;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) * inv_dims;

    // Estimate per-pixel screen velocity using curr vs prev inverse homography
    let q_curr = project_uv(u.h_curr_0, u.h_curr_1, u.h_curr_2, uv);
    let q_prev = project_uv(u.h_prev_0, u.h_prev_1, u.h_prev_2, uv);
    var card_rgba = vec4<f32>(0.0);

    let shutter = clamp(u.fx.x, 0.0, 1.0);
    let duv = (q_curr.xy - q_prev.xy);
    let approx_px = length(duv * fdims) * shutter;

    if (shutter > 0.05 && q_curr.z > 0.5 && q_prev.z > 0.5 && approx_px > 1.5) {
        // 7-tap centered velocity motion blur along screen motion direction
        let vel_uv = clamp(duv * shutter, vec2<f32>(-0.08), vec2<f32>(0.08));
        var sum_rgb = vec3<f32>(0.0);
        var sum_a = 0.0;
        for (var i: i32 = -3; i <= 3; i = i + 1) {
            let t = f32(i) / 3.0;
            let sample_uv = clamp(uv - vel_uv * t * 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
            let c = eval_card_at(sample_uv, inv_dims);
            sum_rgb = sum_rgb + c.rgb * c.a;
            sum_a = sum_a + c.a;
        }
        let avg_a = sum_a / 7.0;
        let avg_rgb = select(vec3<f32>(0.0), (sum_rgb / 7.0) / max(avg_a, 1e-4), avg_a > 1e-4);
        card_rgba = vec4<f32>(avg_rgb, avg_a);
    } else {
        card_rgba = eval_card_at(uv, inv_dims);
    }

    let alpha = clamp(card_rgba.a * u.cfg.x, 0.0, 1.0);
    if (alpha <= 0.0005) {
        textureStore(out_tex, coord, base);
        return;
    }

    let mode = i32(round(u.fx.y));
    var out_rgb = base.rgb;
    if (mode == 1) {
        let b = clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        let f = clamp(card_rgba.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        out_rgb = mix(base.rgb, vec3<f32>(1.0) - (vec3<f32>(1.0) - b) * (vec3<f32>(1.0) - f), alpha);
    } else if (mode == 2) {
        out_rgb = base.rgb + max(card_rgba.rgb, vec3<f32>(0.0)) * alpha;
    } else {
        out_rgb = mix(base.rgb, card_rgba.rgb, alpha);
    }
    textureStore(out_tex, coord, vec4<f32>(out_rgb, base.a));
}
