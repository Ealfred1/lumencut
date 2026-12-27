---
name: reference-style-cloning
description: Step-by-step protocol for reverse-engineering a reference Instagram/TikTok/YouTube video into a Style Blueprint (.style.json) and faithfully adapting it to new footage.
---

# Reference Style Cloning Craft Skill

When a user provides a reference video and asks to replicate its look, pacing, or edit style on their own footage:

1. **Extract Hard Telemetry First (`inspect.analyze_reference_video`):**
   - Never guess pacing or color purely by eyeballing a couple of screenshots. Run `inspect.analyze_reference_video(path)` to extract the exact `.style.json` Blueprint:
     - Hook vs. body shot durations & cut timestamps
     - Music BPM & cut-to-beat offset
     - Shadow (`p10`), midtone (`p50`), and highlight (`p90`) RGB targets, contrast ratio, saturation, and starter CDL
     - Zoom punch / speed-ramp motion energy
     - Audio LUFS & SFX hit cadence
     - Compact hero keyframe contact sheet
2. **Fork an Isolated Proposal Branch (`workflow.fork_branch("agent/style-clone")`)** so the user's `main` timeline stays untouched.
3. **Adapt — Don't Blindly Stamp:**
   - **Pacing:** Apply the reference's hook cadence (`hook_avg_shot_s`) and cut-on-beat tightness to the user's transcript/clips (`edit.cut_by_transcript` + `edit.beat_sync_sequence`).
   - **Color Matching:** Inspect the user's *own* footage scopes first (`inspect.scopes_telemetry`), then compute the **delta** needed to match the reference's contrast ratio, shadow floor, color temperature, and saturation—while protecting human skin tones (`cinematic-color-science`).
   - **Lighting & Texture:** If the reference has dramatic side lighting or film halation, apply motivated Tier-1 relighting (`color_light.relight_tier1_shader`) + matching `halation`/`film_grain` FX.
   - **Captions & Motion:** Apply the reference's caption chunk size, vertical placement (clamped to safe zones), and zoom-punch cadence (`edit.apply_caption_template` + `edit.apply_style_blueprint`).
4. **QC & Present A/B Comparison:**
   - Run `workflow.run_qc_gate`, verify every metric passes, and invite the user to scrub the live 60 fps A/B split-screen between `main` and `agent/style-clone`.
