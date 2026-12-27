---
name: motivated-relighting
description: Cinematographer-grade 3D virtual lighting and relighting rules—motivated key/fill/rim ratios, Kelvin color matching, and mask-constrained facial shaping.
---

# Motivated Relighting Craft Skill

Use LumenCut's Two-Tier Relighting system like a Director of Photography, not a neon filter:

1. **Read the Room First (`inspect.grab_frame(view="normals")` + `inspect.grab_frame(view="graded")`):**
   - Identify existing practical light sources (windows, lamps, sky direction) in the background so your added virtual lights feel **physically motivated**.
2. **Classic Sculpting Ratios (`color_light.relight_tier1_shader`):**
   - **Key Light (Rembrandt / 45° off-axis):** Place at `x: 0.22–0.32` (or `0.68–0.78`), `y: 0.18–0.30`, `z: 0.55–0.80`, warm tungsten (`3800–4800K`) or daylight (`5600K`), `intensity: 0.45–0.85`, soft `falloff: 1.2–1.8`.
   - **Subject Separation Rim Light:** Run `vfx_audio.track_subject_mask` first, then add a subtle `rim` light (`intensity: 0.25–0.50`, complementary cool `6500–7500K` or warm gold `3400K`) on the opposite side of the key to peel the subject cleanly off a flat or dark background.
   - **Avoid Over-Lit Plasticity:** Keep `ambient_fill <= 0.12` so shadows retain dimensionality and facial contrast stays natural.
3. **Two-Tier Escalation:**
   - Always preview and get user sign-off on **Tier-1 60 fps WGSL relighting** first via an isolated CRDT branch (`agent/relight`).
   - Only trigger **Tier-2 neural harmonization** (`color_light.harmonize_tier2_neural`) if the user explicitly wants photorealistic cast shadows/reflections and has configured a BYOK cloud key.
