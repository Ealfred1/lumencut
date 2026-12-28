struct GradeUniforms {
    lift_exposure: vec4<f32>,   // xyz = lift, w = exposure_stops
    gamma_contrast: vec4<f32>,  // xyz = gamma, w = contrast
    gain_pivot: vec4<f32>,      // xyz = gain, w = pivot
    offset_sat: vec4<f32>,      // xyz = offset, w = saturation
    wb_rolloff: vec4<f32>,      // x = temp_shift, y = tint, z = highlight_rolloff, w = view_mode (0=graded,1=false_color,2=raw)
    cdl_slope: vec4<f32>,       // xyz = slope, w = enabled
    cdl_offset: vec4<f32>,      // xyz = offset, w = hue_shift_deg
    cdl_power: vec4<f32>,       // xyz = power, w = mask_routing (0=full, 1=subject_only, 2=background_only)
    // Micro-grading Power Window
    pw_geom: vec4<f32>,         // x=cx, y=cy, z=rx, w=ry
    pw_opts: vec4<f32>,         // x=enabled, y=shape (0=ellipse,1=linear), z=feather, w=invert (and rot packed via sin/cos below)
    pw_rot: vec4<f32>,          // x=cos(rot), y=sin(rot), z=0, w=0
    // Micro-grading HSL Qualifier + Neural Foundry Model 1 Controls
    hsl_hue: vec4<f32>,         // x=enabled, y=hue_center_deg, z=hue_width_deg, w=softness
    hsl_sat_luma: vec4<f32>,    // x=sat_min, y=sat_max, z=luma_min, w=luma_max
    hsl_opts: vec4<f32>,        // x=invert, y=neural_lut_strength, z=bilateral_strength, w=lut_dim_f32 (33.0)
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u: GradeUniforms;
@group(0) @binding(4) var neural_lut_3d: texture_3d<f32>;
@group(0) @binding(5) var neural_sampler: sampler;
@group(0) @binding(6) var<storage, read> bilateral_grid: array<vec4<f32>>;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn luma_709(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let k = vec4<f32>(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    let p = mix(vec4<f32>(c.bg, k.wz), vec4<f32>(c.gb, k.xy), step(c.b, c.g));
    let q = mix(vec4<f32>(p.xyw, c.r), vec4<f32>(c.r, p.yzx), step(p.x, c.r));
    let d = q.x - min(q.w, q.y);
    let e = 1.0e-6;
    return vec3<f32>(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
    return c.z * mix(k.xxx, clamp(p - k.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
}

fn false_color_map(ire: f32) -> vec3<f32> {
    if (ire < 0.03) {
        return vec3<f32>(0.36, 0.08, 0.62);
    } else if (ire < 0.12) {
        return vec3<f32>(0.08, 0.28, 0.82);
    } else if (ire < 0.26) {
        return vec3<f32>(0.10, 0.62, 0.78);
    } else if (ire < 0.48) {
        return vec3<f32>(0.22, 0.72, 0.30);
    } else if (ire < 0.70) {
        return vec3<f32>(0.88, 0.56, 0.68);
    } else if (ire < 0.92) {
        return vec3<f32>(0.94, 0.84, 0.18);
    } else {
        return vec3<f32>(0.92, 0.12, 0.12);
    }
}

fn soft_highlight_rolloff(c: vec3<f32>, knee: f32) -> vec3<f32> {
    if (knee <= 0.001) {
        return c;
    }
    let threshold = clamp(1.0 - knee, 0.55, 0.98);
    let over = max(c - vec3<f32>(threshold), vec3<f32>(0.0));
    let compressed = vec3<f32>(threshold) + (vec3<f32>(1.0 - threshold) * (over / (over + vec3<f32>(1.0 - threshold))));
    return select(c, compressed, c > vec3<f32>(threshold));
}

fn eval_power_window(uv: vec2<f32>) -> f32 {
    if (u.pw_opts.x < 0.5) {
        return 1.0;
    }
    let rel = uv - u.pw_geom.xy;
    let rot = vec2<f32>(
        rel.x * u.pw_rot.x - rel.y * u.pw_rot.y,
        rel.x * u.pw_rot.y + rel.y * u.pw_rot.x
    );
    let feather = max(u.pw_opts.z, 0.01);
    var m = 1.0;
    if (u.pw_opts.y < 0.5) {
        // Feathered ellipse
        let d = length(vec2<f32>(rot.x / max(u.pw_geom.z, 0.01), rot.y / max(u.pw_geom.w, 0.01)));
        m = 1.0 - smoothstep(1.0 - feather, 1.0 + feather, d);
    } else {
        // Linear gradient ramp along rotated Y
        m = smoothstep(-feather, feather, rot.y);
    }
    return select(m, 1.0 - m, u.pw_opts.w > 0.5);
}

fn eval_hsl_qualifier(rgb: vec3<f32>) -> f32 {
    if (u.hsl_hue.x < 0.5) {
        return 1.0;
    }
    let hsv = rgb_to_hsv(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    let hue_deg = hsv.x * 360.0;
    let diff = abs(hue_deg - u.hsl_hue.y);
    let ang_dist = min(diff, 360.0 - diff);
    let soft = max(u.hsl_hue.w, 0.01);

    let w_hue = 1.0 - smoothstep(u.hsl_hue.z, u.hsl_hue.z + soft * 60.0, ang_dist);
    let w_sat = smoothstep(u.hsl_sat_luma.x - soft, u.hsl_sat_luma.x + soft, hsv.y)
        * (1.0 - smoothstep(u.hsl_sat_luma.y - soft, u.hsl_sat_luma.y + soft, hsv.y));
    let luma = luma_709(rgb);
    let w_lum = smoothstep(u.hsl_sat_luma.z - soft, u.hsl_sat_luma.z + soft, luma)
        * (1.0 - smoothstep(u.hsl_sat_luma.w - soft, u.hsl_sat_luma.w + soft, luma));

    let m = clamp(w_hue * w_sat * w_lum, 0.0, 1.0);
    return select(m, 1.0 - m, u.hsl_opts.x > 0.5);
}

fn eval_neural_3d_lut(c: vec3<f32>) -> vec3<f32> {
    let dim = max(u.hsl_opts.w, 2.0);
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    // Half-texel aligned coordinates match PyTorch F.grid_sample(align_corners=True)
    let lut_uvw = (clamped * (dim - 1.0) + vec3<f32>(0.5)) / dim;
    return textureSampleLevel(neural_lut_3d, neural_sampler, lut_uvw, 0.0).rgb;
}

fn load_bg_row(x: u32, y: u32, z: u32, row: u32) -> vec4<f32> {
    let idx = ((z * 16u + y) * 16u + x) * 3u + row;
    return bilateral_grid[idx];
}

fn eval_guide_z(c: vec3<f32>) -> f32 {
    // Optional 2-layer learned 1x1 Conv guide_net packed at bilateral_grid[6144..6165] (flag at [6165].x > 0.5)
    let cfg = bilateral_grid[6165u];
    if (cfg.x < 0.5) {
        return clamp(luma_709(c), 0.0, 1.0);
    }
    var acc = cfg.y; // b2 scalar
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let w1b1 = bilateral_grid[6144u + i];
        let h = dot(w1b1.xyz, c) + w1b1.w;
        let silu_h = h / (1.0 + exp(-h));
        let w2_pack = bilateral_grid[6160u + (i / 4u)];
        let w2_val = w2_pack[i % 4u];
        acc = acc + silu_h * w2_val;
    }
    return clamp(1.0 / (1.0 + exp(-acc)), 0.0, 1.0);
}

fn eval_bilateral_grid_3d(uv_corner: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let gx = clamp(uv_corner.x, 0.0, 1.0) * 15.0;
    let gy = clamp(uv_corner.y, 0.0, 1.0) * 15.0;
    let gz = eval_guide_z(c) * 7.0;

    let x0 = u32(floor(gx));
    let y0 = u32(floor(gy));
    let z0 = u32(floor(gz));
    let x1 = min(x0 + 1u, 15u);
    let y1 = min(y0 + 1u, 15u);
    let z1 = min(z0 + 1u, 7u);

    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let fz = gz - f32(z0);

    var r0 = vec4<f32>(0.0);
    var r1 = vec4<f32>(0.0);
    var r2 = vec4<f32>(0.0);

    for (var dz: u32 = 0u; dz < 2u; dz = dz + 1u) {
        let wz = select(1.0 - fz, fz, dz == 1u);
        let zz = select(z0, z1, dz == 1u);
        for (var dy: u32 = 0u; dy < 2u; dy = dy + 1u) {
            let wy = select(1.0 - fy, fy, dy == 1u);
            let yy = select(y0, y1, dy == 1u);
            for (var dx: u32 = 0u; dx < 2u; dx = dx + 1u) {
                let wx = select(1.0 - fx, fx, dx == 1u);
                let xx = select(x0, x1, dx == 1u);
                let w = wx * wy * wz;
                r0 = r0 + w * load_bg_row(xx, yy, zz, 0u);
                r1 = r1 + w * load_bg_row(xx, yy, zz, 1u);
                r2 = r2 + w * load_bg_row(xx, yy, zz, 2u);
            }
        }
    }

    let ar = 0.75 * tanh(r0.xyz);
    let ag = 0.75 * tanh(r1.xyz);
    let ab = 0.75 * tanh(r2.xyz);
    let bias = 0.35 * tanh(vec3<f32>(r0.w, r1.w, r2.w));
    let res = vec3<f32>(dot(ar, c), dot(ag, c), dot(ab, c)) + bias;
    return clamp(c + res, vec3<f32>(0.0), vec3<f32>(1.5));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let raw_px = textureLoad(src_tex, coord, 0);

    // Raw bypass mode
    if (u.wb_rolloff.w > 1.5 || u.cdl_slope.w < 0.5) {
        textureStore(out_tex, coord, raw_px);
        return;
    }

    // False color inspection pass (evaluated on final signal)
    if (u.wb_rolloff.w > 0.5 && u.wb_rolloff.w < 1.5) {
        let fc = false_color_map(luma_709(clamp(raw_px.rgb, vec3<f32>(0.0), vec3<f32>(1.0))));
        textureStore(out_tex, coord, vec4<f32>(fc, raw_px.a));
        return;
    }

    // Compute combined selective micro-grading matte: MaskRouting * PowerWindow * HSL Qualifier
    let subj_mask = textureLoad(mask_tex, coord, 0).r;
    var sel = 1.0;
    let routing = u.cdl_power.w;
    if (routing > 0.5 && routing < 1.5) {
        sel = subj_mask; // SubjectOnly
    } else if (routing >= 1.5) {
        sel = 1.0 - subj_mask; // BackgroundOnly
    }
    sel = sel * eval_power_window(uv) * eval_hsl_qualifier(raw_px.rgb);

    if (sel <= 0.001) {
        textureStore(out_tex, coord, raw_px);
        return;
    }

    var col = srgb_to_linear(raw_px.rgb);

    // 1. Exposure in photographic stops
    col = col * exp2(u.lift_exposure.w);

    // 2. White Balance (Kelvin warm/cool shift + Green/Magenta tint)
    let temp = u.wb_rolloff.x;
    let tint = u.wb_rolloff.y;
    let wb = vec3<f32>(1.0 + temp * 0.25 + tint * 0.08, 1.0 - tint * 0.16, 1.0 - temp * 0.25 + tint * 0.08);
    col = max(col * wb, vec3<f32>(0.0));

    // 3. ASC CDL (Slope -> Offset -> Power)
    col = max(col * u.cdl_slope.xyz + u.cdl_offset.xyz, vec3<f32>(0.0));
    col = pow(col, max(u.cdl_power.xyz, vec3<f32>(0.1)));

    // 4. Primary Wheels (Lift / Gamma / Gain / Offset) in perceptual domain
    var log_c = linear_to_srgb(col);
    log_c = log_c * u.gain_pivot.xyz + u.lift_exposure.xyz * (vec3<f32>(1.0) - log_c) + u.offset_sat.xyz;
    let gamma_pow = max(vec3<f32>(1.0) / max(vec3<f32>(1.0) + u.gamma_contrast.xyz, vec3<f32>(0.2)), vec3<f32>(0.2));
    log_c = pow(max(log_c, vec3<f32>(0.0)), gamma_pow);

    // 5. Contrast around pivot
    let pivot = u.gain_pivot.w;
    log_c = (log_c - vec3<f32>(pivot)) * u.gamma_contrast.w + vec3<f32>(pivot);

    // 6. Optional surgical Hue-vs-Hue secondary shift
    if (abs(u.cdl_offset.w) > 0.05) {
        var hsv = rgb_to_hsv(clamp(log_c, vec3<f32>(0.0), vec3<f32>(1.0)));
        hsv.x = fract(hsv.x + u.cdl_offset.w / 360.0);
        log_c = hsv_to_rgb(hsv);
    }

    // 7. Saturation
    let y = luma_709(log_c);
    log_c = mix(vec3<f32>(y), log_c, u.offset_sat.w);

    // 8. Cinema highlight roll-off shoulder
    log_c = soft_highlight_rolloff(max(log_c, vec3<f32>(0.0)), u.wb_rolloff.z);

    // 9. Optional Neural Foundry Model 1 Fused 33^3 3D LUT + 16x16x8 3D Bilateral Grid
    if (u.hsl_opts.y > 0.001) {
        let lut_rgb = eval_neural_3d_lut(log_c);
        log_c = mix(log_c, lut_rgb, clamp(u.hsl_opts.y, 0.0, 1.0));
    }
    if (u.hsl_opts.z > 0.001) {
        let uv_corner = vec2<f32>(
            f32(gid.x) / max(f32(dims.x - 1u), 1.0),
            f32(gid.y) / max(f32(dims.y - 1u), 1.0)
        );
        let bg_rgb = eval_bilateral_grid_3d(uv_corner, log_c);
        log_c = mix(log_c, bg_rgb, clamp(u.hsl_opts.z, 0.0, 1.0));
    }

    let final_rgb = mix(raw_px.rgb, clamp(log_c, vec3<f32>(0.0), vec3<f32>(1.5)), sel);
    textureStore(out_tex, coord, vec4<f32>(final_rgb, raw_px.a));
}
