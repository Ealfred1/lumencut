// LumenCut Native Metal/wgpu Multi-Track Video Compositor & Edge Light-Wrap Shader (#13)
// Composites an ordered foreground video/sequence layer onto the 16-bit HDR ping-pong framebuffer
// supporting Normal (premultiplied/straight alpha), Screen, Add (unclamped HDR for bloom),
// Multiply, Overlay, optional foreground matte (with inversion), and 4-8 px background edge light-wrap.

struct CompositeUniforms {
    // x = blend_mode (0=Normal, 1=Screen, 2=Add, 3=Multiply, 4=Overlay)
    // y = opacity (0..1)
    // z = use_matte (0.0 or 1.0)
    // w = invert_matte (0.0 or 1.0)
    cfg: vec4<f32>,
    // x = light_wrap_strength (0..1), y = light_wrap_radius_px (4..8), z = premultiplied_fg (0/1), w = 0
    wrap: vec4<f32>,
};

@group(0) @binding(0) var base_tex: texture_2d<f32>;
@group(0) @binding(1) var fg_tex: texture_2d<f32>;
@group(0) @binding(2) var matte_tex: texture_2d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> u: CompositeUniforms;

fn load_clamped(tex: texture_2d<f32>, p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    let q = clamp(p, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(tex, q, 0);
}

fn blend_overlay_ch(b: f32, f: f32) -> f32 {
    if (b < 0.5) {
        return 2.0 * b * f;
    }
    return 1.0 - 2.0 * (1.0 - b) * (1.0 - f);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims_u = textureDimensions(base_tex);
    if (gid.x >= dims_u.x || gid.y >= dims_u.y) {
        return;
    }
    let dims = vec2<i32>(i32(dims_u.x), i32(dims_u.y));
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = textureLoad(base_tex, coord, 0);

    // Sample fg & matte at matching normalized coords if dimensions differ
    let fg_dims_u = textureDimensions(fg_tex);
    let fg_coord = vec2<i32>(
        clamp(i32((f32(gid.x) + 0.5) * f32(fg_dims_u.x) / f32(dims_u.x)), 0, i32(fg_dims_u.x) - 1),
        clamp(i32((f32(gid.y) + 0.5) * f32(fg_dims_u.y) / f32(dims_u.y)), 0, i32(fg_dims_u.y) - 1),
    );
    let fg_raw = textureLoad(fg_tex, fg_coord, 0);

    var matte = 1.0;
    if (u.cfg.z > 0.5) {
        let m_dims_u = textureDimensions(matte_tex);
        let m_coord = vec2<i32>(
            clamp(i32((f32(gid.x) + 0.5) * f32(m_dims_u.x) / f32(dims_u.x)), 0, i32(m_dims_u.x) - 1),
            clamp(i32((f32(gid.y) + 0.5) * f32(m_dims_u.y) / f32(dims_u.y)), 0, i32(m_dims_u.y) - 1),
        );
        let m_sample = textureLoad(matte_tex, m_coord, 0);
        matte = dot(m_sample.rgb, vec3<f32>(0.299, 0.587, 0.114));
        if (u.cfg.w > 0.5) {
            matte = 1.0 - matte;
        }
    }

    let alpha = clamp(fg_raw.a * matte * u.cfg.y, 0.0, 1.0);
    if (alpha <= 0.0005) {
        textureStore(out_tex, coord, base);
        return;
    }

    // Unpremultiply if fg was premultiplied for non-Normal blend math
    var fg_rgb = fg_raw.rgb;
    if (u.wrap.z > 0.5 && fg_raw.a > 0.001) {
        fg_rgb = fg_raw.rgb / fg_raw.a;
    }

    // Optional 4-8 px edge light-wrap: bleed blurred background light onto foreground matte boundary
    if (u.wrap.x > 0.001 && u.cfg.z > 0.5) {
        let r = i32(clamp(round(u.wrap.y), 2.0, 10.0));
        let m_dims_u = textureDimensions(matte_tex);
        let m_dims = vec2<i32>(i32(m_dims_u.x), i32(m_dims_u.y));
        let m_base = vec2<i32>(
            clamp(i32((f32(gid.x) + 0.5) * f32(m_dims_u.x) / f32(dims_u.x)), 0, m_dims.x - 1),
            clamp(i32((f32(gid.y) + 0.5) * f32(m_dims_u.y) / f32(dims_u.y)), 0, m_dims.y - 1),
        );
        // 8-tap ring measuring matte erosion (edge band) + background radiance
        var m_ring = 0.0;
        var bg_blur = vec3<f32>(0.0);
        let offsets = array<vec2<i32>, 8>(
            vec2<i32>(r, 0), vec2<i32>(-r, 0), vec2<i32>(0, r), vec2<i32>(0, -r),
            vec2<i32>(r, r), vec2<i32>(-r, r), vec2<i32>(r, -r), vec2<i32>(-r, -r)
        );
        for (var k: i32 = 0; k < 8; k = k + 1) {
            let ms = load_clamped(matte_tex, m_base + offsets[k], m_dims);
            var mv = dot(ms.rgb, vec3<f32>(0.299, 0.587, 0.114));
            if (u.cfg.w > 0.5) { mv = 1.0 - mv; }
            m_ring = m_ring + mv;
            bg_blur = bg_blur + load_clamped(base_tex, coord + offsets[k], dims).rgb;
        }
        m_ring = m_ring * 0.125;
        bg_blur = bg_blur * 0.125;
        // Edge weight peaks strictly inside foreground near outside background boundary
        let edge_w = clamp(matte * (1.0 - m_ring) * 1.8, 0.0, 1.0) * u.wrap.x;
        // Screen-like subtle colored light wrap
        fg_rgb = fg_rgb + bg_blur * edge_w * (vec3<f32>(1.0) - clamp(fg_rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 0.6);
    }

    let mode = i32(round(u.cfg.x));
    let b_clamp = clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let f_clamp = clamp(fg_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    var out_rgb = base.rgb;

    if (mode == 0) {
        // Normal (alpha over)
        out_rgb = mix(base.rgb, fg_rgb, alpha);
    } else if (mode == 1) {
        // Screen (safe [0,1])
        let blended = vec3<f32>(1.0) - (vec3<f32>(1.0) - b_clamp) * (vec3<f32>(1.0) - f_clamp);
        out_rgb = mix(base.rgb, blended, alpha);
    } else if (mode == 2) {
        // Add (UNCLAMPED 16-bit HDR so emissive lightning/Saber/pupils feed bloom.wgsl!)
        out_rgb = base.rgb + max(fg_rgb, vec3<f32>(0.0)) * alpha;
    } else if (mode == 3) {
        // Multiply
        let blended = b_clamp * f_clamp;
        out_rgb = mix(base.rgb, blended, alpha);
    } else {
        // Overlay
        let blended = vec3<f32>(
            blend_overlay_ch(b_clamp.r, f_clamp.r),
            blend_overlay_ch(b_clamp.g, f_clamp.g),
            blend_overlay_ch(b_clamp.b, f_clamp.b),
        );
        out_rgb = mix(base.rgb, blended, alpha);
    }

    textureStore(out_tex, coord, vec4<f32>(out_rgb, max(base.a, alpha)));
}
