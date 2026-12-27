// LumenCut Native Metal/wgpu Procedural GPU FX Emitter & Spark-Suppression Shader
// Supports two composable stages:
//   stage = 1.0 (Pre-Grade Cleanup): Surgical warm-spark streak & one-sided spill suppression below suppress_y_min
//   stage = 0.0 (Post-Grade HDR FX): Simultaneous multi-nozzle (up to 4) volumetric turbulent flames
//               (BlueTurboFlame / AmberFire / PlasmaJet) with Mach-diamond shock cores & physical bounce light.

struct FxEmitterUniforms {
    // x=stage (0=emit, 1=suppress_sparks), y=kind (0=blue_turbo, 1=amber_fire, 2=plasma),
    // z=time_s (for turbulent animation), w=burst_envelope (0..1.6)
    ctrl: vec4<f32>,
    // x=nozzle_count (1..4), y=bounce_intensity, z=suppress_y_min, w=aspect (width/height)
    cfg: vec4<f32>,
    // Up to 4 simultaneous nozzles:
    // nozzle_pos[i] = (x, y, scale, seed_offset)
    nozzle_pos: array<vec4<f32>, 4>,
    // nozzle_dir[i] = (dir_x, dir_y, length_mul, width_mul)
    nozzle_dir: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: FxEmitterUniforms;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn load_clamped(dims: vec2<u32>, c: vec2<i32>) -> vec4<f32> {
    let cl = clamp(c, vec2<i32>(0, 0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    return textureLoad(src_tex, cl, 0);
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(127.1, 311.7));
    q = q + vec2<f32>(dot(q, q + vec2<f32>(34.53)));
    return fract(q.x * q.y);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u2 = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i + vec2<f32>(0.0, 0.0));
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u2.x), mix(c, d, u2.x), u2.y);
}

fn fbm4(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.52;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        val = val + amp * noise2(p);
        p = p * 2.07 + vec2<f32>(13.7, 7.3);
        amp = amp * 0.5;
    }
    return val;
}

fn is_warm_spark_score(rgb: vec3<f32>) -> f32 {
    let maxc = max(rgb.r, max(rgb.g, rgb.b));
    let minc = min(rgb.r, min(rgb.g, rgb.b));
    let sat = (maxc - minc) / max(maxc, 0.001);
    let warm_rg = max(rgb.r - rgb.b, 0.0);
    let yellow_bal = smoothstep(0.06, 0.24, warm_rg) * smoothstep(0.14, 0.34, sat);
    // Bright white-yellow spark core (very high R & G with lower B)
    let core_spike = smoothstep(0.62, 0.88, rgb.r) * smoothstep(0.50, 0.80, rgb.g) * smoothstep(0.05, 0.22, rgb.r - rgb.b);
    return clamp(max(yellow_bal, core_spike), 0.0, 1.0);
}

fn suppress_sparks_pass(dims: vec2<u32>, coord: vec2<i32>, uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    let y_min = u.cfg.z;
    if (uv.y < y_min - 0.03) {
        return base;
    }
    let roi = smoothstep(y_min - 0.03, y_min + 0.02, uv.y);
    let col = base.rgb;
    let spark_w = is_warm_spark_score(col);

    // Sample clean surrounding neighbors (wide enough to jump cleanly across thin spark streaks)
    var best_col = col;
    var best_score = 10.0;
    let rad1: i32 = max(i32(f32(dims.x) * 0.018), 10);
    let rad2: i32 = max(i32(f32(dims.x) * 0.036), 22);

    var clean_sum = vec3<f32>(0.0);
    var clean_w = 0.0;

    // 8-direction two-ring clean neighbor probe
    let dirs = array<vec2<i32>, 8>(
        vec2<i32>(1, 0), vec2<i32>(-1, 0),
        vec2<i32>(0, 1), vec2<i32>(0, -1),
        vec2<i32>(1, 1), vec2<i32>(-1, 1),
        vec2<i32>(1, -1), vec2<i32>(-1, -1)
    );

    for (var i: i32 = 0; i < 8; i = i + 1) {
        let s1 = load_clamped(dims, coord + dirs[i] * rad1).rgb;
        let sc1 = is_warm_spark_score(s1);
        let l1 = dot(s1, vec3<f32>(0.299, 0.587, 0.114));
        let w1 = (1.0 - sc1) * (1.0 - smoothstep(0.75, 0.98, l1));
        clean_sum = clean_sum + s1 * w1;
        clean_w = clean_w + w1;
        if (sc1 + l1 * 0.35 < best_score) {
            best_score = sc1 + l1 * 0.35;
            best_col = s1;
        }

        let s2 = load_clamped(dims, coord + dirs[i] * rad2).rgb;
        let sc2 = is_warm_spark_score(s2);
        let l2 = dot(s2, vec3<f32>(0.299, 0.587, 0.114));
        let w2 = (1.0 - sc2) * (1.0 - smoothstep(0.75, 0.98, l2)) * 0.8;
        clean_sum = clean_sum + s2 * w2;
        clean_w = clean_w + w2;
        if (sc2 + l2 * 0.35 < best_score) {
            best_score = sc2 + l2 * 0.35;
            best_col = s2;
        }
    }

    let neighbor_clean = select(best_col, clean_sum / max(clean_w, 0.001), clean_w > 0.25);

    // Also catch pure white-hot spark cores on cobblestone/tire edge (much brighter than neighbor_clean)
    let cur_luma = dot(col, vec3<f32>(0.299, 0.587, 0.114));
    let nb_luma = dot(neighbor_clean, vec3<f32>(0.299, 0.587, 0.114));
    let bright_spike = smoothstep(0.06, 0.17, cur_luma - nb_luma) * smoothstep(0.42, 0.72, cur_luma);

    // On diffuser band (y_min..y_min+0.15), neutralize warm yellow diffuser glow to balanced grey-silver
    let diffuser_band = smoothstep(y_min - 0.02, y_min + 0.03, uv.y) * (1.0 - smoothstep(y_min + 0.12, y_min + 0.20, uv.y));
    let neutral_grey = vec3<f32>(dot(col, vec3<f32>(0.25, 0.45, 0.30)));
    // Softly cool/tame the bright yellow flash inside the exhaust/diffuser band
    let spill_w = smoothstep(0.05, 0.22, col.r - col.b) * diffuser_band;
    var out_rgb = mix(col, neutral_grey * 0.72, spill_w * 0.88);

    // Replace narrow spark streaks with clean cobblestone/diffuser neighbor
    let replace_w = clamp(max(spark_w, bright_spike) * roi, 0.0, 1.0);
    // Keep neutral color on replaced pixels too
    let clean_luma = dot(neighbor_clean, vec3<f32>(0.299, 0.587, 0.114));
    let clean_desat = mix(neighbor_clean, vec3<f32>(clean_luma), smoothstep(0.04, 0.15, neighbor_clean.r - neighbor_clean.b) * 0.85);
    out_rgb = mix(out_rgb, clean_desat, replace_w);

    return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), base.a);
}

fn flame_palette(density: f32, core: f32, kind: f32) -> vec3<f32> {
    if (kind < 0.5) {
        // BlueTurboFlame: Deep saturated BMW M4 S58 cobalt-blue/violet outer plasma + electric cyan inner + tight white-blue Mach core
        let violet_edge = vec3<f32>(0.20, 0.03, 0.92);
        let cobalt_mid  = vec3<f32>(0.01, 0.18, 1.00);
        let electric_cy = vec3<f32>(0.04, 0.62, 1.00);
        let white_core  = vec3<f32>(0.78, 0.94, 1.00);
        var c = mix(violet_edge, cobalt_mid, smoothstep(0.05, 0.42, density));
        c = mix(c, electric_cy, smoothstep(0.38, 0.82, density));
        c = mix(c, white_core, smoothstep(0.58, 0.98, core));
        return c;
    } else if (kind < 1.5) {
        // AmberFire: Classic cinema orange/gold/white fire
        let deep_red   = vec3<f32>(0.85, 0.12, 0.02);
        let orange_mid = vec3<f32>(1.00, 0.45, 0.05);
        let gold_hot   = vec3<f32>(1.00, 0.85, 0.32);
        let white_core = vec3<f32>(1.00, 0.98, 0.90);
        var c = mix(deep_red, orange_mid, smoothstep(0.05, 0.40, density));
        c = mix(c, gold_hot, smoothstep(0.35, 0.75, density));
        c = mix(c, white_core, smoothstep(0.50, 0.95, core));
        return c;
    } else {
        // PlasmaJet: Electric magenta-cyan sci-fi thruster
        let magenta = vec3<f32>(0.85, 0.10, 0.95);
        let cyan    = vec3<f32>(0.10, 0.85, 1.00);
        let white   = vec3<f32>(0.95, 0.98, 1.00);
        var c = mix(magenta, cyan, smoothstep(0.15, 0.70, density));
        c = mix(c, white, smoothstep(0.55, 0.95, core));
        return c;
    }
}

fn bounce_color(kind: f32) -> vec3<f32> {
    if (kind < 0.5) {
        return vec3<f32>(0.02, 0.32, 1.00); // Deep royal cobalt-cyan bounce (never washes white)
    } else if (kind < 1.5) {
        return vec3<f32>(1.00, 0.42, 0.06); // Warm fire orange bounce
    }
    return vec3<f32>(0.42, 0.25, 1.00);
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

    // Stage 1: Pre-grade surgical warm-spark cleanup
    if (u.ctrl.x > 0.5) {
        let cleaned = suppress_sparks_pass(dims, coord, uv, base);
        textureStore(out_tex, coord, cleaned);
        return;
    }

    // Stage 0: Volumetric HDR Flame & Physical Bounce Emission
    let env = u.ctrl.w;
    let count = i32(clamp(u.cfg.x, 0.0, 4.0));
    if (env <= 0.002 || count <= 0) {
        textureStore(out_tex, coord, base);
        return;
    }

    let kind = u.ctrl.y;
    let t = u.ctrl.z;
    let aspect = u.cfg.w;
    let bounce_gain = u.cfg.y;

    var lin = srgb_to_linear(base.rgb);
    let base_luma = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
    var total_flame = vec3<f32>(0.0);
    var total_bounce = 0.0;

    for (var i: i32 = 0; i < 4; i = i + 1) {
        if (i >= count) {
            break;
        }
        let npos = u.nozzle_pos[i]; // x, y, scale, seed_offset
        let ndir = u.nozzle_dir[i]; // dir_x, dir_y, length_mul, width_mul

        let origin = npos.xy;
        let sc = max(npos.z, 0.1);
        let seed = npos.w;

        // Aspect-corrected vector from exhaust pipe mouth
        let rel = vec2<f32>((uv.x - origin.x) * aspect, uv.y - origin.y);
        let dir_raw = vec2<f32>(ndir.x * aspect, ndir.y);
        let dir_n = normalize(dir_raw + vec2<f32>(0.0, 0.0001));
        let perp_n = vec2<f32>(-dir_n.y, dir_n.x);

        let along = dot(rel, dir_n);
        let perp = dot(rel, perp_n);

        // Slight flickering variation per pipe so twin banks look organic while firing together
        let flicker = 0.88 + 0.24 * noise2(vec2<f32>(t * 42.0 + seed * 7.1, seed * 3.3));
        let flame_len = (0.135 * ndir.z) * sc * (0.42 + 0.58 * env) * flicker;
        let pipe_rad = (0.0185 * ndir.w) * sc;

        // 1. Tight inside-pipe incandescent ignition core (keeps all 4 metallic barrels distinct!)
        let mouth_d = length(rel);
        let mouth_glow = exp(-pow(mouth_d / (pipe_rad * 0.82), 2.0)) * env * 0.52;
        total_flame = total_flame + flame_palette(0.85, 0.92, kind) * mouth_glow;

        // 2. Supersonic turbulent plasma jet shooting out of pipe
        let along_s = along + pipe_rad * 0.25; // start just inside pipe mouth
        if (along_s > 0.0 && along_s < flame_len * 1.45) {
            let u_len = clamp(along_s / max(flame_len, 0.005), 0.0, 1.4);

            // Domain-warped FBM scrolling violently outward along the jet axis
            let flow_p = vec2<f32>(perp / max(pipe_rad, 0.005) * 1.55 + seed * 4.7, u_len * 3.8 - t * 28.0 + seed * 11.3);
            let warp = fbm4(flow_p * 1.45) - 0.5;
            let turb = fbm4(flow_p * 2.6 + vec2<f32>(warp * 2.2, -t * 16.0));

            // Real jet envelope: tight out of nozzle, tapers into razor-detailed turbulent plasma tongues
            let width_profile = pipe_rad * (0.98 + 0.22 * sin(min(u_len, 1.0) * 3.14159)) * pow(max(1.0 - u_len * 0.88, 0.06), 0.62);
            let warped_perp = abs(perp + warp * pipe_rad * (0.48 + u_len * 1.10));
            let radial_mask = 1.0 - smoothstep(width_profile * 0.14, width_profile * (1.15 + turb * 0.44), warped_perp);

            // Longitudinal turbulent tail dissipation
            let tail_mask = (1.0 - smoothstep(0.42, 1.02 + turb * 0.34, u_len)) * smoothstep(0.0, 0.06, u_len);

            // Mach-diamond supersonic shock cones pulsing tightly along the inner center axis!
            let mach_wave = 0.5 + 0.5 * cos(u_len * 26.0 - t * 40.0 + seed);
            let mach_core = (1.0 - smoothstep(0.0, width_profile * 0.36, abs(perp + warp * pipe_rad * 0.18)))
                * (1.0 - smoothstep(0.0, 0.62, u_len))
                * (0.55 + 0.45 * mach_wave);

            let density = clamp(radial_mask * tail_mask * (0.52 + 0.72 * turb) * env, 0.0, 1.2);
            let core_val = clamp(mach_core * env * 0.92, 0.0, 1.1);

            // Subtle amber-orange unburnt-fuel tip flickers only at extreme jagged tip
            let tip_wisp = smoothstep(0.62, 0.96, u_len) * smoothstep(0.64, 0.86, turb) * radial_mask * env * 0.26;
            let f_col = flame_palette(density, core_val, kind);
            let flame_hdr = f_col * (density * 0.92 + core_val * 0.58) + vec3<f32>(1.0, 0.38, 0.05) * tip_wisp * select(0.0, 1.0, kind < 0.5);
            total_flame = total_flame + flame_hdr;
        }

        // 3. Subtle physical environmental bounce light on carbon diffuser & cobblestone ground
        let diff_d = length(vec2<f32>(rel.x * 0.85, (rel.y + 0.010 * sc) * 1.35));
        let diff_glow = exp(-pow(diff_d / (0.085 * sc), 2.0)) * 0.20;

        let gnd_rel = vec2<f32>(rel.x * 0.65, (rel.y - 0.100 * sc) * 1.05);
        let gnd_mask = smoothstep(origin.y + 0.025, origin.y + 0.085, uv.y);
        let gnd_glow = exp(-pow(length(gnd_rel) / (0.115 * sc), 2.0)) * gnd_mask * 0.16;

        total_bounce = total_bounce + (diff_glow + gnd_glow) * env * flicker;
    }

    // Clamp summed bounce across 4 pipes so cobblestone stays crisp with realistic blue reflection (zero whiteout!)
    let b_col = bounce_color(kind);
    let bounce_add = b_col * min(total_bounce, 0.42) * bounce_gain * (0.12 + 0.55 * clamp(base_luma, 0.0, 0.9));

    // Blend blue flame cleanly in linear light: darken daylight background slightly behind dense blue flame
    // (optical transparency/contrast so vivid blue plasma reads clearly even in bright daylight!)
    let flame_luma = dot(total_flame, vec3<f32>(0.2126, 0.7152, 0.0722));
    let bg_atten = 1.0 - clamp(flame_luma * 0.52, 0.0, 0.58);
    let combined = lin * bg_atten + bounce_add + total_flame;

    // Chroma-preserving luminance Reinhard compression (keeps intense blue fire DEEP BLUE instead of desaturating white!)
    let c_luma = dot(combined, vec3<f32>(0.2126, 0.7152, 0.0722));
    var mapped = combined;
    if (c_luma > 0.85) {
        let new_luma = 0.85 + ((c_luma - 0.85) / (1.0 + (c_luma - 0.85) * 1.4)) * 0.22;
        mapped = combined * (new_luma / max(c_luma, 0.0001));
    }
    let out_srgb = clamp(linear_to_srgb(max(mapped, vec3<f32>(0.0))), vec3<f32>(0.0), vec3<f32>(1.0));

    textureStore(out_tex, coord, vec4<f32>(out_srgb, base.a));
}
