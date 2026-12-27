// Native Metal/Vulkan GPU Transition Shader
// kind: 0 = cross_dissolve, 1 = film_burn, 2 = whip_pan, 3 = zoom_punch, 4 = paper_rip
struct TransitionUniforms {
    params: vec4<f32>, // x = progress [0..1], y = kind, z = intensity, w = seed
};

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: TransitionUniforms;

fn sample_clamped(tex: texture_2d<f32>, dims: vec2<u32>, uv: vec2<f32>) -> vec4<f32> {
    let px = vec2<i32>(
        clamp(i32(uv.x * f32(dims.x)), 0, i32(dims.x) - 1),
        clamp(i32(uv.y * f32(dims.y)), 0, i32(dims.y) - 1)
    );
    return textureLoad(tex, px, 0);
}

fn hash11(p: f32) -> f32 {
    return fract(sin(p * 127.1) * 43758.5453);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(tex_a);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let p = clamp(u.params.x, 0.0, 1.0);
    let kind = u.params.y;
    let intensity = max(u.params.z, 0.5);

    var out_c = vec4<f32>(0.0, 0.0, 0.0, 1.0);

    if (kind < 0.5) {
        // 0: Cross Dissolve
        let ca = sample_clamped(tex_a, dims, uv);
        let cb = sample_clamped(tex_b, dims, uv);
        let s = p * p * (3.0 - 2.0 * p);
        out_c = mix(ca, cb, s);
    } else if (kind < 1.5) {
        // 1: Organic Amber Film-Burn Light Leak
        let ca = sample_clamped(tex_a, dims, uv);
        let cb = sample_clamped(tex_b, dims, uv);
        let wave = sin(uv.x * 5.0 + p * 6.28) * 0.12 + cos(uv.y * 4.0 - p * 3.14) * 0.12;
        let bell = sin(p * 3.14159265);
        let leak = clamp((bell * 1.25 + wave * bell) * intensity, 0.0, 1.4);
        let base_mix = mix(ca.rgb, cb.rgb, smoothstep(0.32, 0.68, p));
        let burn_col = mix(vec3<f32>(1.0, 0.42, 0.06), vec3<f32>(1.0, 0.92, 0.52), clamp(uv.y + bell * 0.4, 0.0, 1.0));
        let burned = base_mix + burn_col * leak * 0.92;
        out_c = vec4<f32>(clamp(burned, vec3<f32>(0.0), vec3<f32>(1.4)), 1.0);
    } else if (kind < 2.5) {
        // 2: Directional Whip-Pan Motion Blur
        let bell = sin(p * 3.14159265);
        let blur_span = bell * 0.075 * intensity;
        var acc = vec3<f32>(0.0);
        for (var k: i32 = -3; k <= 3; k = k + 1) {
            let offset = f32(k) * blur_span / 3.0;
            let shift_x = uv.x + p + offset;
            if (shift_x < 1.0) {
                acc = acc + sample_clamped(tex_a, dims, vec2<f32>(shift_x, uv.y)).rgb;
            } else {
                acc = acc + sample_clamped(tex_b, dims, vec2<f32>(shift_x - 1.0, uv.y)).rgb;
            }
        }
        out_c = vec4<f32>(acc / 7.0, 1.0);
    } else if (kind < 3.5) {
        // 3: Radial Zoom Punch Blur
        let bell = sin(p * 3.14159265);
        let zoom_a = 1.0 + p * 0.35 * intensity;
        let zoom_b = 1.0 + (1.0 - p) * 0.35 * intensity;
        var acc = vec3<f32>(0.0);
        for (var k: i32 = 0; k < 5; k = k + 1) {
            let f = 1.0 + f32(k) * bell * 0.03 * intensity;
            let uva = (uv - vec2<f32>(0.5)) / (zoom_a * f) + vec2<f32>(0.5);
            let uvb = (uv - vec2<f32>(0.5)) / (zoom_b * f) + vec2<f32>(0.5);
            let ca = sample_clamped(tex_a, dims, uva).rgb;
            let cb = sample_clamped(tex_b, dims, uvb).rgb;
            acc = acc + mix(ca, cb, smoothstep(0.35, 0.65, p));
        }
        out_c = vec4<f32>(acc / 5.0, 1.0);
    } else {
        // 4: Torn Paper Collage Rip Wipe
        let jagged = (hash11(floor(uv.y * 42.0)) - 0.5) * 0.06 + sin(uv.y * 19.0) * 0.025;
        let edge = p * 1.16 - 0.08 + jagged;
        let ca = sample_clamped(tex_a, dims, uv).rgb;
        let cb = sample_clamped(tex_b, dims, uv).rgb;
        let dist = uv.x - edge;
        if (dist < 0.0) {
            out_c = vec4<f32>(cb, 1.0);
        } else if (dist < 0.022) {
            // Torn white paper fiber rim
            out_c = vec4<f32>(vec3<f32>(0.95, 0.93, 0.89), 1.0);
        } else {
            out_c = vec4<f32>(ca, 1.0);
        }
    }

    textureStore(out_tex, coord, out_c);
}
