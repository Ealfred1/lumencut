struct LightData {
    pos_kind: vec4<f32>,         // xyz = screen-depth pos, w = kind (0=dir, 1=point, 2=spot, 3=rim)
    dir_radius: vec4<f32>,       // xyz = direction, w = radius
    color_intensity: vec4<f32>,  // rgb = linear color, w = intensity
    falloff_amb_mask: vec4<f32>, // x = falloff, y = ambient_fill, z = use_mask (0 or 1), w = enabled
};

struct RelightUniforms {
    light_count: vec4<f32>, // x = count (0..4), y = debug_normals (0 or 1)
    lights: array<LightData, 4>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var normal_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> u: RelightUniforms;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(src_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));

    let src = textureLoad(src_tex, coord, 0);
    let nd = textureLoad(normal_depth_tex, coord, 0);
    let mask_val = textureLoad(mask_tex, coord, 0).r;

    if (u.light_count.y > 0.5) {
        // Normals debug inspection view
        textureStore(out_tex, coord, vec4<f32>(nd.rgb, 1.0));
        return;
    }

    let count = u32(clamp(u.light_count.x, 0.0, 4.0));
    if (count == 0u) {
        textureStore(out_tex, coord, src);
        return;
    }

    let normal = normalize(nd.rgb * 2.0 - vec3<f32>(1.0));
    let depth = nd.a;
    let frag_pos = vec3<f32>(uv.x, uv.y, depth);
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);

    var accum_light = vec3<f32>(0.0);
    var ambient_add = 0.0;

    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let l = u.lights[i];
        if (l.falloff_amb_mask.w < 0.5) {
            continue;
        }
        let kind = l.pos_kind.w;
        let l_color = l.color_intensity.rgb;
        let intensity = l.color_intensity.w;
        let radius = max(l.dir_radius.w, 0.05);
        let falloff = max(l.falloff_amb_mask.x, 0.25);
        let mask_factor = select(1.0, mask_val, l.falloff_amb_mask.z > 0.5);

        var contrib = 0.0;
        if (kind < 0.5) {
            // Directional light
            let l_dir = normalize(-l.dir_radius.xyz);
            let ndotl = clamp((dot(normal, l_dir) + 0.25) / 1.25, 0.0, 1.0);
            let half_vec = normalize(l_dir + view_dir);
            let spec = pow(max(dot(normal, half_vec), 0.0), 24.0) * 0.22;
            contrib = (ndotl + spec) * intensity;
        } else if (kind < 2.5) {
            // Point or Spot light
            let to_light = l.pos_kind.xyz - frag_pos;
            let dist = length(to_light);
            let l_dir = to_light / max(dist, 0.0001);
            let atten = 1.0 / (1.0 + pow(dist / radius, falloff));
            let ndotl = clamp((dot(normal, l_dir) + 0.22) / 1.22, 0.0, 1.0);
            let half_vec = normalize(l_dir + view_dir);
            let spec = pow(max(dot(normal, half_vec), 0.0), 20.0) * 0.18;
            var spot_cone = 1.0;
            if (kind > 1.5) {
                let spot_dir = normalize(l.dir_radius.xyz);
                let align = dot(-l_dir, spot_dir);
                spot_cone = smoothstep(0.45, 0.85, align);
            }
            contrib = (ndotl + spec) * atten * spot_cone * intensity;
        } else {
            // Fresnel Rim Light for background separation
            let fresnel = pow(1.0 - max(dot(normal, view_dir), 0.0), 2.4);
            let l_dir = normalize(-l.dir_radius.xyz);
            let side = clamp(dot(normal, l_dir) * 0.5 + 0.5, 0.0, 1.0);
            contrib = fresnel * side * intensity * 1.4;
        }

        accum_light = accum_light + l_color * contrib * mask_factor;
        ambient_add = ambient_add + l.falloff_amb_mask.y * mask_factor;
    }

    // Scene-linear multiplicative + subtle additive wrap so lit shadows retain texture
    let relit = src.rgb * (vec3<f32>(1.0 + ambient_add) + accum_light * 0.85) + accum_light * 0.06;
    textureStore(out_tex, coord, vec4<f32>(clamp(relit, vec3<f32>(0.0), vec3<f32>(1.5)), src.a));
}
