// LumenCut Native Metal/wgpu Selective HDR Emissive Bloom + Optional Pupil Glow Shader (#18)
// Mode 0: Threshold extract (luma > threshold) + optional HDR white pupil glow injection (leftPupil/rightPupil)
// Mode 1: Dual-Kawase downsample (5-tap)
// Mode 2: Dual-Kawase upsample (8-tap tent)
// Mode 3: Final additive bloom composite onto HDR framebuffer

struct BloomUniforms {
    // x = mode (0=extract, 1=down, 2=up, 3=composite), y = threshold (0.75..1.5), z = intensity (0.2..2.5), w = kawase_offset (1.0..2.0)
    ctrl: vec4<f32>,
    // Optional HDR pupil glow: xy = leftPupil UV, zw = rightPupil UV (set x < 0 to disable)
    pupils: vec4<f32>,
    // x = pupil_radius_uv (0.008..0.035), y = pupil_hdr_boost (2.5..5.0), z = bw_face_flash (0..1), w = knee (0.25)
    pupil_cfg: vec4<f32>,
    // rgb = bloom/pupil tint (default [1.0, 1.0, 1.0]), a = 1.0
    tint: vec4<f32>,
};

@group(0) @binding(0) var src_a: texture_2d<f32>;
@group(0) @binding(1) var src_b: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: BloomUniforms;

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

fn eval_pupil_hdr(uv: vec2<f32>, aspect: f32) -> f32 {
    if (u.pupils.x < 0.0 || u.pupil_cfg.x <= 0.0005) {
        return 0.0;
    }
    let p = vec2<f32>(uv.x * aspect, uv.y);
    let lp = vec2<f32>(u.pupils.x * aspect, u.pupils.y);
    let rp = vec2<f32>(u.pupils.z * aspect, u.pupils.w);
    let r = u.pupil_cfg.x;
    let gl = exp(-pow(length(p - lp) / r, 2.2));
    var gr = 0.0;
    if (u.pupils.z >= 0.0) {
        gr = exp(-pow(length(p - rp) / r, 2.2));
    }
    return clamp(gl + gr, 0.0, 1.0) * u.pupil_cfg.y;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = textureDimensions(out_tex);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(out_dims.x), f32(out_dims.y));
    let mode = i32(round(u.ctrl.x));

    if (mode == 0) {
        // Selective HDR bright-pass extract + optional pupil glow emissive source
        let c = sample_bilinear(src_a, uv).rgb;
        let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
        let thresh = max(u.ctrl.y, 0.05);
        let knee = max(u.pupil_cfg.w, 0.15);
        let soft = clamp((luma - thresh + knee) / (2.0 * knee), 0.0, 1.0);
        let contrib = max(luma - thresh, 0.0) + soft * soft * knee;
        let scale = contrib / max(luma, 1e-4);
        var bright = c * scale;

        let aspect = f32(out_dims.x) / max(f32(out_dims.y), 1.0);
        let pupil_e = eval_pupil_hdr(uv, aspect);
        bright = bright + u.tint.rgb * pupil_e;
        textureStore(out_tex, coord, vec4<f32>(bright, 1.0));
        return;
    }

    if (mode == 1) {
        let src_dims = textureDimensions(src_a);
        let hp = vec2<f32>(0.5 / f32(src_dims.x), 0.5 / f32(src_dims.y)) * max(u.ctrl.w, 1.0);
        var acc = sample_bilinear(src_a, uv) * 4.0;
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(-hp.x, -hp.y));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>( hp.x, -hp.y));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(-hp.x,  hp.y));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>( hp.x,  hp.y));
        textureStore(out_tex, coord, acc / 8.0);
        return;
    }

    if (mode == 2) {
        let src_dims = textureDimensions(src_a);
        let hp = vec2<f32>(0.5 / f32(src_dims.x), 0.5 / f32(src_dims.y)) * max(u.ctrl.w, 1.0);
        var acc = vec4<f32>(0.0);
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(-hp.x * 2.0, 0.0));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>( hp.x * 2.0, 0.0));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(0.0, -hp.y * 2.0));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(0.0,  hp.y * 2.0));
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(-hp.x, -hp.y)) * 2.0;
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>( hp.x, -hp.y)) * 2.0;
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>(-hp.x,  hp.y)) * 2.0;
        acc = acc + sample_bilinear(src_a, uv + vec2<f32>( hp.x,  hp.y)) * 2.0;
        // Blend with higher mip (src_b) for silky multi-scale halo falloff
        let prev_mip = sample_bilinear(src_b, uv);
        textureStore(out_tex, coord, acc / 12.0 + prev_mip * 0.65);
        return;
    }

    // Mode 3: Final additive composite onto base HDR framebuffer (src_a = base, src_b = bloom pyramid)
    let base = textureLoad(src_a, coord, 0);
    let bloom = sample_bilinear(src_b, uv).rgb;
    var base_rgb = base.rgb;
    if (u.pupil_cfg.z > 0.001) {
        // Optional B&W high-contrast face flash (Shot 4)
        let luma = dot(base_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let bw = vec3<f32>(clamp((luma - 0.45) * 1.35 + 0.45, 0.0, 1.0));
        base_rgb = mix(base_rgb, bw, clamp(u.pupil_cfg.z, 0.0, 1.0));
    }
    let aspect = f32(out_dims.x) / max(f32(out_dims.y), 1.0);
    let pupil_direct = u.tint.rgb * eval_pupil_hdr(uv, aspect);
    let out_rgb = base_rgb + bloom * u.ctrl.z * u.tint.rgb + pupil_direct;
    textureStore(out_tex, coord, vec4<f32>(out_rgb, base.a));
}
