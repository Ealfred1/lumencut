---
name: cinematic-color-science
description: DaVinci Resolve-grade scopes-first ACES 2.0 / DWG color grading workflow, skin-tone vectorscope protection, contrast ratios, and halation/grain finishing.
---

# Cinematic Color Science Craft Skill

Never grade blindly from compressed screenshots. Always follow this scopes-first workflow:

1. **Measure Before Grading (`inspect.scopes_telemetry` + `inspect.grab_frame(view="false_color")`):**
   - Read exact `p10` (shadows), `p50` (midtones), `p90` (highlights), highlight/shadow clipping %, and skin-tone vectorscope delta first.
2. **Node Order of Operations (`color_light.upsert_grade_node`):**
   - **Node 1 — Technical Balance (Primary Wheels / Exposure):** Set working space (`ACEScct` or `DaVinciIntermediate`). Anchor shadow floor around `p10 ≈ 0.04–0.08` (never crush blacks to `0.00` unless stylistically requested), protect highlights with `highlight_rolloff >= 0.15` so `highlight_clip_pct < 0.5%`, and neutralize unwanted fluorescent green/magenta tint first.
   - **Node 2 — Skin-Tone Protection:** Keep human skin luminance between **55–70 IRE** (`0.55–0.70` luma) and verify skin vectorscope hue stays tightly aligned with the I-line (`skin_hue_delta_deg < 8°`).
   - **Node 3 — Creative Look / Color Separation:** Apply subtle complementary contrast (e.g., warm highlights `cdl_slope [1.05, 1.00, 0.94]` with cool shadows `lift [-0.015, 0.0, 0.02]`) or a `.cube` 3D LUT at `0.45–0.75` intensity (rarely `1.0` full-blast).
   - **Node 4 — Optical Texture (`color_light.add_vfx_shader`):** Add subtle `halation` (`0.12–0.25`) and organic `film_grain` (`0.08–0.18`) *after* grading so grain sits naturally over the final tone curve.
3. **Verify Quantitatively:**
   - Re-run `inspect.scopes_telemetry` after grading and compare `main` vs. your `agent/*` branch before inviting the user to scrub the A/B split-screen.
