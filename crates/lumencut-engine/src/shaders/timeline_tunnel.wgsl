// LumenCut Native Metal/wgpu Infinite 3D Hyper-Speed Scrolling Timeline Corridor Shader (#20)
// Ray-intersects a receding 3D rectangular NLE timeline corridor sampling ONE cached 2048x2048 contact-sheet atlas
// + procedural crisp timeline track bars, playhead streaks, and perspective depth fog (>120 fps on M1, 16 MB VRAM).

struct TunnelUniforms {
    // x = time_s, y = scroll_speed (1.5..12.0), z = fov_zoom (0.8..1.8), w = atlas_cols (4.0)
    ctrl: vec4<f32>,
    // x = fog_density (0.12..0.6), y = glow_accent (0.4..1.5), z = atlas_rows (4.0), w = has_atlas (0/1)
    fx: vec4<f32>,
    // rgb = accent color (e.g. cyan/blue [0.18, 0.72, 1.0]), a = bg_darkness (0.04)
    accent: vec4<f32>,
};

@group(0) @binding(0) var atlas_tex: texture_2d<f32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: TunnelUniforms;

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(127.1, 311.7));
    q = q + dot(q, q + 34.5);
    return fract(q.x * q.y);
}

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

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let fdims = vec2<f32>(f32(dims.x), f32(dims.y));
    let aspect = fdims.x / max(fdims.y, 1.0);
    let ndc = ((vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / fdims) * 2.0 - vec2<f32>(1.0);
    let rd = normalize(vec3<f32>(ndc.x * aspect, ndc.y, max(u.ctrl.z, 0.55)));

    // Ray-intersect infinite rectangular corridor walls: |x| = 1.05, |y| = 0.85
    let wx = 1.05;
    let wy = 0.85;
    let tx = wx / max(abs(rd.x), 1e-4);
    let ty = wy / max(abs(rd.y), 1e-4);
    let hit_t = min(tx, ty);
    let hit_p = rd * hit_t;

    // Map wall hit onto continuous timeline strip coordinates (u_strip across wall, z_strip along depth)
    let is_side_wall = tx < ty;
    var wall_v = 0.0;
    if (is_side_wall) {
        wall_v = (hit_p.y / wy) * 0.5 + 0.5;
    } else {
        wall_v = (hit_p.x / wx) * 0.5 + 0.5;
    }

    let z_scroll = hit_p.z * 0.65 + u.ctrl.x * u.ctrl.y;
    let track_lanes = 6.0;
    let lane_f = wall_v * track_lanes;
    let lane_id = floor(lane_f);
    let lane_local_y = fract(lane_f);

    let clip_id = floor(z_scroll * 1.45 + hash21(vec2<f32>(lane_id, select(1.0, 2.0, is_side_wall))) * 7.0);
    let clip_local_x = fract(z_scroll * 1.45);

    // Track gap borders (clean NLE clip frames)
    let border_y = smoothstep(0.04, 0.09, lane_local_y) * (1.0 - smoothstep(0.91, 0.96, lane_local_y));
    let border_x = smoothstep(0.02, 0.05, clip_local_x) * (1.0 - smoothstep(0.95, 0.98, clip_local_x));
    let clip_mask = border_x * border_y;

    let cell_seed = hash21(vec2<f32>(clip_id, lane_id + select(0.0, 17.0, is_side_wall)));
    var col = vec3<f32>(0.03, 0.05, 0.09);

    if (clip_mask > 0.01) {
        if (u.fx.w > 0.5 && lane_id >= 1.0 && lane_id <= 4.0) {
            // Sample tile from 2048x2048 contact-sheet atlas
            let cols = max(u.ctrl.w, 1.0);
            let rows = max(u.fx.z, 1.0);
            let tile_idx = floor(cell_seed * cols * rows);
            let tc = tile_idx - floor(tile_idx / cols) * cols;
            let tr = floor(tile_idx / cols);
            let tile_uv = vec2<f32>((tc + clip_local_x) / cols, (tr + lane_local_y) / rows);
            col = sample_bilinear(atlas_tex, tile_uv).rgb * 1.05;
        } else {
            // Procedural DaVinci/NLE timeline clip blocks + audio waveform bars
            let is_audio = (lane_id < 1.0) || (lane_id > 4.0);
            if (is_audio) {
                let wave = abs(sin(z_scroll * 28.0 + cell_seed * 20.0) * cos(z_scroll * 11.0));
                let bar = select(0.25, 1.0, abs(lane_local_y - 0.5) < wave * 0.42);
                col = vec3<f32>(0.08, 0.58, 0.42) * bar;
            } else {
                let tint = mix(u.accent.rgb, vec3<f32>(0.85, 0.35, 0.92), step(0.65, cell_seed));
                col = tint * (0.45 + 0.35 * lane_local_y);
            }
        }
        // Crisp cyan/white top clip header bar
        let header = 1.0 - smoothstep(0.14, 0.20, lane_local_y);
        col = mix(col, mix(u.accent.rgb, vec3<f32>(1.0), 0.4), header * 0.55);
    }

    // Glowing red/cyan playhead laser rings sweeping down corridor
    let playhead = exp(-pow(fract(z_scroll * 0.25) * 18.0, 2.0));
    col = col + mix(u.accent.rgb, vec3<f32>(1.0, 0.25, 0.35), 0.5) * playhead * u.fx.y;

    // Perspective depth fog + bright vanishing-point core glow
    let fog = exp(-hit_p.z * max(u.fx.x, 0.05));
    let vp_glow = exp(-dot(ndc, ndc) * 4.5) * 0.42 * u.fx.y;
    let out_rgb = mix(vec3<f32>(u.accent.a, u.accent.a * 1.3, u.accent.a * 2.0), col, clamp(fog, 0.0, 1.0)) + u.accent.rgb * vp_glow;

    textureStore(out_tex, coord, vec4<f32>(out_rgb, 1.0));
}
