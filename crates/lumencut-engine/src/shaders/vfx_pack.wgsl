struct VfxUniforms {
    halation_grain_glow_ca: vec4<f32>,  // x=halation, y=film_grain, z=glow, w=chromatic_aberration
    vignette_halftone_seed_en: vec4<f32>, // x=vignette, y=halftone, z=frame_seed, w=enabled
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: VfxUniforms;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q = q + vec2<f32>(dot(q, q + vec2<f32>(45.32)));
    return fract(q.x * q.y);
}

fn load_clamped(dims: vec2<u32>, c: vec2<i32>) -> vec4<f32> {
    let clamped = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    return textureLoad(src_tex, clamped, 0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let base = load_clamped(dims, coord);

    if (u.vignette_halftone_seed_en.w < 0.5) {
        textureStore(out_tex, coord, base);
        return;
    }

    var col = base.rgb;

    // 1. Chromatic aberration toward edges
    let ca = u.halation_grain_glow_ca.w;
    if (ca > 0.001) {
        let from_center = uv - vec2<f32>(0.5);
        let shift = vec2<i32>(i32(from_center.x * ca * 14.0), i32(from_center.y * ca * 14.0));
        col.r = load_clamped(dims, coord + shift).r;
        col.b = load_clamped(dims, coord - shift).b;
    }

    // 2. Film Halation (red-orange highlight scatter) & Optical Glow
    let halation = u.halation_grain_glow_ca.x;
    let glow = u.halation_grain_glow_ca.z;
    if (halation > 0.001 || glow > 0.001) {
        var blur_bright = vec3<f32>(0.0);
        let rad = 3;
        var taps = 0.0;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let s = load_clamped(dims, coord + vec2<i32>(dx * rad, dy * rad)).rgb;
                let excess = max(s - vec3<f32>(0.78), vec3<f32>(0.0));
                blur_bright = blur_bright + excess;
                taps = taps + 1.0;
            }
        }
        blur_bright = blur_bright / taps;
        col = col + blur_bright * vec3<f32>(1.0, 0.28, 0.08) * halation * 1.6;
        col = col + blur_bright * glow * 1.1;
    }

    // 3. Organic Film Grain
    let grain = u.halation_grain_glow_ca.y;
    if (grain > 0.001) {
        let n = hash21(vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(u.vignette_halftone_seed_en.z * 17.13, u.vignette_halftone_seed_en.z * 9.71)) - 0.5;
        let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
        // More visible in midtones, gentle in pure shadows/highlights
        let mask = 1.0 - abs(luma * 2.0 - 1.0) * 0.55;
        col = col + vec3<f32>(n * grain * 0.22 * mask);
    }

    // 4. Print Halftone stylization (for magazine/collage edits)
    let halftone = u.vignette_halftone_seed_en.y;
    if (halftone > 0.001) {
        let cell = fract(vec2<f32>(f32(gid.x), f32(gid.y)) / 5.0) - vec2<f32>(0.5);
        let dot_d = length(cell);
        let luma = clamp(dot(col, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
        let pat = select(0.72, 1.08, dot_d < luma * 0.52);
        col = mix(col, col * pat, halftone);
    }

    // 5. Optical Vignette
    let vig = u.vignette_halftone_seed_en.x;
    if (vig > 0.001) {
        let d = length(uv - vec2<f32>(0.5)) * 1.414;
        let factor = 1.0 - smoothstep(0.45, 1.05, d) * vig * 0.65;
        col = col * factor;
    }

    textureStore(out_tex, coord, vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.5)), base.a));
}
