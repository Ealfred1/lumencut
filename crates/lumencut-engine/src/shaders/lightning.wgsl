// LumenCut Native Metal/wgpu Screen-Clipped Fractal Electric Lightning & Fingertip Light-Spill Shader (#17)
// - Anchors bolt origin P0 to smoothed fingertip UV and endpoints P1..P4 inside screen quad
// - Optional inverse screen homography strictly clips lightning bolts inside tracked MacBook screen bezel
// - 18 Hz strobing midpoint/FBM-warped polyline SDFs (main trunk + forked branches) + soft inverse-square blue bounce spill

struct LightningUniforms {
    // xy = origin P0 (fingertip UV), z = time_s, w = intensity (0.5..3.5)
    origin_ctrl: vec4<f32>,
    // 4 bolt endpoints in screen UV: xy = P1, zw = P2
    targets_01: vec4<f32>,
    // xy = P3, zw = P4
    targets_23: vec4<f32>,
    // x = clip_to_quad (0/1), y = spill_intensity (0..1.5), z = spill_radius_uv (0.15..0.40), w = num_bolts (1..4)
    cfg: vec4<f32>,
    // Optional inverse screen homography H^-1 (screen UV -> screen quad UV [0..1]^2)
    h_row0: vec4<f32>,
    h_row1: vec4<f32>,
    h_row2: vec4<f32>,
    // rgb = plasma bolt color (e.g. [0.22, 0.74, 1.0]), a = core_thickness_uv (0.002..0.008)
    color: vec4<f32>,
};

@group(0) @binding(0) var base_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: LightningUniforms;

fn hash11(p: f32) -> f32 {
    var x = fract(p * 0.1031);
    x = x * (x + 33.33);
    x = x * (x + x);
    return fract(x);
}

fn noise1d(x: f32) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let s = f * f * (3.0 - 2.0 * f);
    return mix(hash11(i), hash11(i + 1.0), s);
}

fn eval_bolt_energy(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, seed: f32, thickness: f32) -> vec2<f32> {
    let ab = b - a;
    let ab_len = max(length(ab), 1e-4);
    let dir = ab / ab_len;
    let perp = vec2<f32>(-dir.y, dir.x);
    let rel = p - a;
    let along = dot(rel, dir);
    let t = clamp(along / ab_len, 0.0, 1.0);
    let end_fade = sin(t * 3.14159265);
    // Multi-octave zigzag displacement along perpendicular axis
    let disp = ((noise1d(t * 11.0 + seed * 17.3) - 0.5) * 0.055
              + (noise1d(t * 27.0 + seed * 41.7) - 0.5) * 0.024
              + (noise1d(t * 63.0 + seed * 89.1) - 0.5) * 0.010) * end_fade;
    let nearest = a + dir * clamp(along, 0.0, ab_len) + perp * disp;
    let d = length(p - nearest);
    let core = exp(-pow(d / max(thickness, 0.0012), 2.0));
    let halo = 1.0 / (1.0 + pow(d / (thickness * 5.5), 1.6));
    return vec2<f32>(core, halo);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(base_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base = textureLoad(base_tex, coord, 0);
    let intensity = u.origin_ctrl.w;
    if (intensity <= 0.001) {
        textureStore(out_tex, coord, base);
        return;
    }

    let aspect = f32(dims.x) / max(f32(dims.y), 1.0);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let p_asp = vec2<f32>(uv.x * aspect, uv.y);
    let p0_uv = u.origin_ctrl.xy;
    let p0 = vec2<f32>(p0_uv.x * aspect, p0_uv.y);

    // Check optional screen-quad clip mask (soft 1% edge feather inside laptop display bezel)
    var quad_mask = 1.0;
    if (u.cfg.x > 0.5) {
        let hp = vec3<f32>(uv.x, uv.y, 1.0);
        let ww = dot(u.h_row2.xyz, hp);
        if (abs(ww) < 1e-5) {
            quad_mask = 0.0;
        } else {
            let quv = vec2<f32>(dot(u.h_row0.xyz, hp) / ww, dot(u.h_row1.xyz, hp) / ww);
            let ex = smoothstep(0.0, 0.015, quv.x) * (1.0 - smoothstep(0.985, 1.0, quv.x));
            let ey = smoothstep(0.0, 0.015, quv.y) * (1.0 - smoothstep(0.985, 1.0, quv.y));
            quad_mask = clamp(ex * ey, 0.0, 1.0);
        }
    }

    // 18 Hz electric strobe seed
    let t_step = floor(u.origin_ctrl.z * 18.0);
    let strobe = 0.78 + 0.22 * hash11(t_step * 7.13);
    let thick = max(u.color.a, 0.003);
    let targets = array<vec2<f32>, 4>(
        u.targets_01.xy,
        u.targets_01.zw,
        u.targets_23.xy,
        u.targets_23.zw,
    );
    let n_bolts = clamp(i32(round(u.cfg.w)), 1, 4);

    var total_core = 0.0;
    var total_halo = 0.0;
    if (quad_mask > 0.001) {
        for (var i: i32 = 0; i < 4; i = i + 1) {
            if (i >= n_bolts) { break; }
            let tgt = vec2<f32>(targets[i].x * aspect, targets[i].y);
            let e_main = eval_bolt_energy(p_asp, p0, tgt, t_step + f32(i) * 13.7, thick);
            total_core = max(total_core, e_main.x);
            total_halo = total_halo + e_main.y;

            // Forked branch splitting off at 45% along the main bolt
            let mid = mix(p0, tgt, 0.45);
            let fork_dir = vec2<f32>(
                (hash11(t_step * 3.1 + f32(i) * 19.0) - 0.5) * 0.22,
                (hash11(t_step * 5.7 + f32(i) * 23.0) - 0.5) * 0.22,
            );
            let fork_end = mix(mid, tgt, 0.65) + fork_dir;
            let e_fork = eval_bolt_energy(p_asp, mid, fork_end, t_step + 101.0 + f32(i) * 9.3, thick * 0.65);
            total_core = max(total_core, e_fork.x * 0.75);
            total_halo = total_halo + e_fork.y * 0.55;
        }
    }

    // Contact plasma orb around fingertip origin P0 (visible even outside screen quad!)
    let d_tip = length(p_asp - p0);
    let tip_core = exp(-pow(d_tip / (thick * 3.5), 2.0));
    let tip_halo = exp(-pow(d_tip / (thick * 14.0), 1.5));

    // Wide inverse-square blue bounce spill illuminating hand/fingers/face
    let spill_r = max(u.cfg.z, 0.08);
    let spill = (1.0 / (1.0 + pow(d_tip / spill_r, 2.0))) * max(u.cfg.y, 0.0);

    let bolt_rgb = (u.color.rgb * total_halo * 0.95 + vec3<f32>(0.92, 0.97, 1.0) * total_core * 2.8) * quad_mask;
    let tip_rgb = u.color.rgb * tip_halo * 1.15 + vec3<f32>(0.95, 0.99, 1.0) * tip_core * 2.4;
    let spill_rgb = u.color.rgb * spill * 0.55;

    let out_rgb = base.rgb + (bolt_rgb + tip_rgb + spill_rgb) * intensity * strobe;
    textureStore(out_tex, coord, vec4<f32>(out_rgb, base.a));
}
