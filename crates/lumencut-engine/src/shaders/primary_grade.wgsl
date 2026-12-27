struct GradeUniforms {
    lift_exposure: vec4<f32>,   // xyz = lift, w = exposure_stops
    gamma_contrast: vec4<f32>,  // xyz = gamma, w = contrast
    gain_pivot: vec4<f32>,      // xyz = gain, w = pivot
    offset_sat: vec4<f32>,      // xyz = offset, w = saturation
    wb_rolloff: vec4<f32>,      // x = temp_shift, y = tint, z = highlight_rolloff, w = view_mode (0=graded,1=false_color,2=raw)
    cdl_slope: vec4<f32>,       // xyz = slope, w = enabled
    cdl_offset: vec4<f32>,      // xyz = offset, w = lut_intensity
    cdl_power: vec4<f32>,       // xyz = power, w = working_space (0=ACEScct, 1=Rec709)
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: GradeUniforms;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn luma_709(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn false_color_map(ire: f32) -> vec3<f32> {
    if (ire < 0.03) {
        return vec3<f32>(0.36, 0.08, 0.62); // crushed black (purple)
    } else if (ire < 0.12) {
        return vec3<f32>(0.08, 0.28, 0.82); // deep shadow (blue)
    } else if (ire < 0.26) {
        return vec3<f32>(0.10, 0.62, 0.78); // low mid (cyan)
    } else if (ire < 0.48) {
        return vec3<f32>(0.22, 0.72, 0.30); // middle grey (green)
    } else if (ire < 0.70) {
        return vec3<f32>(0.88, 0.56, 0.68); // skin tone zone 50-70 IRE (pink)
    } else if (ire < 0.92) {
        return vec3<f32>(0.94, 0.84, 0.18); // bright highlight (yellow)
    } else {
        return vec3<f32>(0.92, 0.12, 0.12); // clipping >92 IRE (red)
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

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_px = textureLoad(src_tex, coord, 0);

    // Raw bypass mode
    if (u.wb_rolloff.w > 1.5 || u.cdl_slope.w < 0.5) {
        textureStore(out_tex, coord, raw_px);
        return;
    }

    // Move into scene-linear float working domain
    var col = srgb_to_linear(raw_px.rgb);

    // 1. Exposure in photographic stops
    let exp_mult = exp2(u.lift_exposure.w);
    col = col * exp_mult;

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

    // 6. Saturation
    let y = luma_709(log_c);
    log_c = mix(vec3<f32>(y), log_c, u.offset_sat.w);

    // 7. Smooth highlight roll-off (cinema shoulder)
    log_c = soft_highlight_rolloff(max(log_c, vec3<f32>(0.0)), u.wb_rolloff.z);

    // False color inspection mode
    if (u.wb_rolloff.w > 0.5 && u.wb_rolloff.w < 1.5) {
        let fc = false_color_map(luma_709(log_c));
        textureStore(out_tex, coord, vec4<f32>(fc, raw_px.a));
        return;
    }

    textureStore(out_tex, coord, vec4<f32>(clamp(log_c, vec3<f32>(0.0), vec3<f32>(1.5)), raw_px.a));
}
