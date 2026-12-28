# LumenCut (`v1.2.0`) — Local-First, AI-Native Video Studio & MCP Engine

**Repository:** https://github.com/Ealfred1/lumencut  
**License:** MIT (Open Source)  
**Latest Release:** `v1.2.0` (`54bcbbe`)  
**Engine Stack:** Rust · `wgpu 31` (Apple Metal / Vulkan / DX12) · OpenColorIO `2.5.2` (ACES 2.0) · Loro CRDT · OpenTimelineIO (`.otio`) · Apple Neural Engine (`Vision.framework`) · Tauri v2 · Model Context Protocol (MCP)

---

## Executive Summary

**LumenCut** is an open-source, local-first, AI-native non-linear video editor (NLE), GPU color/VFX engine, and **Model Context Protocol (MCP)** server engineered to run smoothly on everyday **8 GB Apple Silicon laptops**.

Existing code-based video tools (Remotion, HyperFrames, Motion Canvas) excel at programmatic motion graphics but hit hard walls on real footage finishing: 8-bit browser rendering, no multi-node micro color grading, no live GPU scopes, no 3D relighting, no real GPU VFX/bokeh shaders, and no moving subject segmentation. Commercial NLEs (DaVinci Resolve, Premiere/After Effects, CapCut) remain closed, asymmetric, or lack agent-callable finishing APIs.

**LumenCut unifies both worlds in one native Rust + Metal GPU engine** — usable simultaneously through:
1. **Any MCP-compatible AI agent** (Antigravity, Claude Desktop, Cursor, Windsurf, etc.) via **26 structured MCP tools**, live `nle://` resources, 3 interactive MCP Apps UI widgets, and 6 bundled Pro Editor Craft Skill Packs.
2. **A native desktop Studio UI** (Tauri v2, zero-dependency frontend) sharing the exact same Loro CRDT timeline with connected AI agents for non-destructive branching, diffing, and merging.

---

## Architecture Overview

| Layer | Crate / Directory | Core Responsibilities |
| :--- | :--- | :--- |
| **Scene Graph & CRDT** | `crates/lumencut-scene` | OTIO-superset Scene IR (`ir.rs`), Loro CRDT v1.21.3 multi-branch editing/diff/merge (`crdt.rs`), OpenTimelineIO `.otio` export/import (`otio.rs`), `.style.json` Reference Style Blueprint schema (`style_blueprint.rs`), keyframe/spring/handheld animation evaluator (`animation.rs`), CapCut-style Motion Templates (`templates.rs`). |
| **GPU Color, VFX & Renderer** | `crates/lumencut-engine` | `wgpu 31` 16-bit float HDR Metal GPU pipeline (`gpu.rs`) with **8 `naga`-validated WGSL compute shaders**, `ocio-rs 2.5.2` ACES 2.0 + `.cube` 3D LUTs (`color.rs`), native Apple Neural Engine per-frame video person matting (`vision_matte.rs` + `vision_matte.swift`), `ab_glyph` + `tiny-skia` + `resvg` + `taffy` OpenType typography & iPhone-bezel UI card compositor (`graphics.rs`), fail-closed QC gate (`qc.rs`), and WYSIWYG frame-by-frame multi-track timeline renderer with Apple VideoToolbox hardware encode (`timeline_renderer.rs`). |
| **Broadcast Audio DSP** | `crates/lumencut-audio` | 32-bit float EBU R128 LUFS & True Peak metering (`ebur128`), silence detection, `rustfft` BPM/beat-grid detection (`metrics.rs`), 80 Hz HPF, STFT 1–4 kHz vocal-keyed spectral sidechain ducking, loudness normalization, and 25 ms de-click crossfades (`dsp.rs`). |
| **MCP Server & Skills** | `crates/lumencut-mcp` | Dual-transport MCP server (`stdio` + Streamable HTTP `127.0.0.1:47290/mcp`), **26 live tools**, live `nle://` state/OTIO/style/template resources, 3 `ui://` MCP Apps widgets (`widgets.rs`), 6 bundled Pro Editor Craft Skill Packs (`skills/*/SKILL.md`), and 1-click MCP client installer (`installer.rs`). |
| **CLI & Diagnostics** | `crates/lumencut-cli` | `lumencut doctor` hardware/shader/OCIO/skills health check and `lumencut install-mcp <client>` zero-friction setup. |
| **Desktop Studio App** | `apps/studio` | Native Tauri v2 desktop studio with native file dialogs, live A/B grade comparison wiper, draggable 3D relight gizmo, GPU RGB parade scopes, micro-grading/CAS/Power Window/HSL/template controls, reference reel analyzer, and 1-click MCP setup modal. |
| **Local Neural Sidecar** | `sidecar/neural` | `uv`-managed Python FastAPI worker with single-slot 8 GB-safe `MemoryGovernor` (`eviction.py`), Reference Video Style Blueprint Extractor (`tasks/style_blueprint.py`), depth/normal maps, transcription/VAD, and optional BYOK cloud burst. |

---

## Complete Feature Inventory (v0.1 → v1.2.0)

### 1. DaVinci Resolve-Class Color Pipeline & Micro-Grading (`v0.1` + `v1.0.0`)
- **16-bit Float HDR Ping-Pong GPU Graph (`primary_grade.wgsl`):** Unlimited serial color nodes per clip in VRAM.
- **OpenColorIO `2.5.2` ACES 2.0 + `.cube` 3D LUTs:** Real scene-referred color management alongside ASC CDL (Slope / Offset / Power), Primary Wheels (Lift / Gamma / Gain / Offset), photographic exposure stops, Kelvin white balance & green/magenta tint, contrast pivot, and soft highlight roll-off shoulder.
- **Surgical Micro-Grading Controls:**
  - **Subject-vs-Background Node Routing (`mask_routing`):** Route individual grade nodes strictly to `full_frame`, `subject_only`, or `background_only` — enabling true Hollywood color separation (e.g., cooling/neutralizing room walls while keeping natural melanin skin warmth strictly on the actor).
  - **Feathered Power Windows:** Elliptical and linear-gradient spatial masks with rotation, feathering, and inversion.
  - **HSL Qualifiers & Hue-vs-Hue Secondary Shifts:** Isolate exact color bands (e.g., red brake calipers/taillights or skin tones) with hue center, width, saturation/luminance ranges, and softness.
- **AMD FidelityFX CAS Sharpening & Midtone Clarity (`cas_sharpen.wgsl`):** Artifact-free local contrast adaptive sharpening and micro-detail enhancement directly on GPU.
- **Live GPU Compute Scopes Telemetry (`scopes_compute.wgsl`):** Real-time RGB Parade, Luma Waveform, contrast ratio, clipping percentages, and vectorscope skin-tone alignment returned as structured JSON so AI agents grade by objective measurements rather than guesswork.

### 2. Native Metal GPU VFX, Relighting & Shallow-DOF Bokeh (`v1.0.0` → `v1.2.0`)
- **8 `naga`-Validated WGSL Compute Shaders:**
  1. `primary_grade.wgsl` — Multi-node HDR grading, Power Windows, HSL Qualifier, Subject/BG routing, False Color view.
  2. `relight_tier1.wgsl` — Live 60 fps Tier-1 3D PBR virtual studio relighting (Point, Directional, Spot, and Rim lights with Kelvin color temperature, falloff, and normal/depth response).
  3. `cas_sharpen.wgsl` — AMD FidelityFX Contrast Adaptive Sharpening + Midtone Clarity.
  4. `vfx_pack.wgsl` — Film halation, optical glow, chromatic aberration, organic 35mm film grain, print halftone, and optical vignette.
  5. `scopes_compute.wgsl` — Hardware-accelerated GPU histogram/parade/skin-vectorscope telemetry.
  6. `transitions.wgsl` — 5 native GPU transition shaders (`cross_dissolve`, `film_burn`, `whip_pan`, `zoom_punch`, `paper_rip`).
  7. **`fx_emitter.wgsl` (`v1.1.0`)** — Procedural volumetric HDR particle & flame emitter supporting up to **4 synchronized tracked nozzles** (`blue_turbo_flame`, `amber_fire`, `plasma_jet`), domain-warped 4-octave FBM turbulence, incandescent Mach-diamond shock cores, chroma-preserving Reinhard tone-mapping, physical environmental bounce light on surfaces/ground, and optional pre-grade warm-spark cleanup.
  8. **`lens_bokeh.wgsl` (`v1.1.0`)** — **48-tap Golden-Angle Vogel Disk** optical shallow-DOF lens bokeh shader with **foreground-occlusion awareness** (foreground pixels stay 100% tack-sharp and never bleed into background bokeh), cinema highlight bokeh disc shaping (`bokeh_gain`), configurable foreground protection zones, focal-plane horizon (`min_sharp_y`), and full moving `subject_mask` support.

### 3. Native Apple Neural Engine Per-Frame Video Person Matting (`v1.2.0`)
- Built directly into `lumencut-engine` (`vision_matte.swift` + `vision_matte.rs`) using macOS's built-in `Vision.framework` (`VNGeneratePersonSegmentationRequest(.accurate)` + `AVAssetReader` / `AVAssetWriter`).
- **Zero model downloads, zero Python bloat, 8 GB RAM safe:** Compiles once on macOS to `~/.lumencut/bin/`, processes full clips on Apple Silicon ANE into compact content-hash-cached intra-only grayscale mask `.mp4` files.
- **Lockstep Moving Mask Streaming (`timeline_renderer.rs`):** Streams the exact moving person matte frame-by-frame alongside the source video decoder and applies the **identical 2D camera transform** (handheld drift / zoom punch-in) so hair, braids, hands, and shoulders stay pixel-locked across every moving frame for Subject/BG grading, f/1.4 optical bokeh, and behind-subject text sandwiching.

### 4. CapCut / After Effects Velocity, Motion Graphics & UI Compositing (`v1.0.0` → `v1.2.0`)
- **Keyframe, Spring & Handheld Camera Engine (`animation.rs`):** `Linear`, `EaseInOut`, `EaseOutCubic`, underdamped physics `Spring`, and `Hold` tracks with built-in presets: `spring_zoom_punch`, `slow_push_in`, `slide_in_left`, `gentle_tilt`, **`handheld_drift`** (organic cinema camera breathing that breaks locked AI tripod shots with safe overscan), and **`punch_in_hold`** (A/B camera cut punch-ins).
- **Native OpenType Kinetic Typography & Motion Templates (`graphics.rs` + `templates.rs`):** Crisp `ab_glyph` + `tiny-skia` + `taffy` + `resvg` compositor supporting word-by-word highlighted kinetic captions, tilted brand hook pills, SVG vectors, transparent PNG stickers, and **behind-subject depth sandwiching** (`behind_subject: true`).
- **Titanium iPhone-Bezel Spring UI Card Compositor (`v1.2.0`):** `CutoutSticker` layers with `animation_preset: "phone_card_spring"` automatically render real app screenshots inside a sleek matte-black/titanium iPhone frame with analytical anti-aliased rounded clipping, Dynamic Island pill, 3-layer 3D drop shadow, PNG caching, and smooth spring slide-in/out.
- **Smart Multi-Clip Assembly & Frame-Accurate Trimming:**
  - `media_import_clip` supports exact `in_s`, `duration_s`, and `timeline_start_s` trimming (preserving sub-second beat-sync cuts down to single-frame precision).
  - `edit_cut_by_transcript` (removes silences/fillers with configurable breath margins).
  - `edit_beat_sync_sequence` (auto-detects BPM & beat grid via `rustfft`, snaps multi-clip montages + GPU transitions + spring zooms to the beat).

### 5. Reference Video Reverse-Engineering ("Style Cloning")
- `inspect_analyze_reference_video` extracts a reusable `.style.json` **Style Blueprint** from any reference Instagram/TikTok/YouTube reel: exact cut pacing, shot contact sheet, BPM/beat alignment, contrast ratio, estimated Kelvin temperature, saturation, suggested ASC CDL values, and motion profile — ready to apply via `edit_apply_style_blueprint`.

### 6. Broadcast Audio Mastering & Fail-Closed Production QC
- **32-bit Float Audio Pipeline:** Per-clip 25 ms de-click micro-fades, 80 Hz dialogue high-pass filtering, **STFT 1–4 kHz vocal-keyed spectral sidechain auto-ducking** on `bus_music` keyed to `bus_dialogue`, and EBU R128 loudness normalization (`-14 LUFS` target).
- **Fail-Closed QC Gate (`workflow_run_qc_gate`):** Deterministic pre-export audit checking for silent damage, flash cuts, black gaps, audio true-peak clipping, safe-zone collisions (TikTok/Reels 9:16), and shadow/highlight clipping.
- **Non-Destructive Loro CRDT Branching + OpenTimelineIO Export:** AI agents work on isolated branches (`workflow_fork_branch` → `workflow_diff_branches` → `workflow_merge_branch`), and every master export writes both the hardware-accelerated H.264/10-bit HEVC `.mp4` and a portable `.otio` project bundle.

---

## Complete MCP Tool Surface (26 Live Tools)

- **Media & Inspection (5):** `media_import_clip`, `inspect_scopes_telemetry`, `inspect_audio_metrics`, `inspect_grab_frame`, `inspect_analyze_reference_video`
- **Color, Relighting & GPU VFX (6):** `color_light_get_node_graph`, `color_light_upsert_grade_node`, `color_light_relight_tier1_shader`, `color_light_add_vfx_shader`, `color_light_add_fx_emitter`, `color_light_add_lens_bokeh`
- **Editing, Motion & Templates (8):** `edit_apply_caption_template`, `edit_upsert_graphic_layer`, `edit_apply_style_blueprint`, `edit_cut_by_transcript`, `edit_beat_sync_sequence`, `edit_animate_clip`, `edit_set_transition`, `edit_apply_motion_template`
- **Matting & Broadcast Audio DSP (2):** `vfx_audio_track_subject_mask`, `vfx_audio_configure_bus_dsp`
- **CRDT Branching, QC & Export (5):** `workflow_fork_branch`, `workflow_diff_branches`, `workflow_merge_branch`, `workflow_run_qc_gate`, `workflow_export_master`

---

## Real-World Verified Productions Built With LumenCut

1. **BMW M4 G82 131 BPM Automotive Phonk Edit (`v1.0` & `v1.1`):**
   - Frame-exact 530-frame (`17.667s`) 10-segment 131 BPM beat-sync edit with 3-node micro-grading (HSL Motorsport Red caliper/taillight isolation, CAS sharpening, Power Window), GPU transitions (`zoom_punch`, `whip_pan`, `film_burn`, `paper_rip`), OpenType typography, **simultaneous 4-pipe tracked blue turbo exhaust backfire flames (`fx_emitter.wgsl`)**, **48-tap occlusion-aware f/1.4 seat background bokeh (`lens_bokeh.wgsl`)**, and clipping-free `-14.1 LUFS / -3.53 dBTP` audio mastering.
2. **SOAVerify 81-Second Moody Netflix Drama Commercial (`v1.2.0`):**
   - Full 4-act, 20-clip commercial assembled 100% natively through LumenCut `v1.2.0` on Apple M1: frame-tight speech trimming (eliminating 2–3s AI dead-air stares), native Apple Neural Engine per-frame video person matting across all 20 clips, 2-node Subject-vs-Background Moody Netflix color separation (neutralizing AI orange & fluorescent green room casts while keeping warm sculpted melanin skin), moving f/1.4 optical background bokeh with foreground table protection, organic `handheld_drift` + A/B camera punch-ins, sleek titanium iPhone-bezel spring UI overlays of real SOAVerify mobile screens, STFT vocal-ducked cinema underscore, and brand end card.

---

## Release History (`Ealfred1/lumencut`)

- **`v0.1` (`fcd1d8b`):** Initial Rust workspace (`lumencut-scene`, `lumencut-audio`, `lumencut-engine`, `lumencut-mcp`, `lumencut-cli`), Tauri v2 Studio app, Python neural sidecar, OCIO ACES 2.0, Loro CRDT, Tier-1 3D relighting, GPU scopes.
- **`v1.0.0` (`12aaa66`):** Multi-node micro color grading (HSL Qualifier, Power Windows, Subject/BG routing), GPU CAS sharpening, keyframe/spring animations, 5 GPU transitions, OpenType kinetic captions & templates, beat-sync & transcript cutters, full WYSIWYG Metal GPU timeline renderer, 24 MCP tools.
- **`v1.0.x` (`6ced073`):** Sub-second exact clip duration preservation for fast beat-sync edits.
- **`v1.1.0` (`c70f4c9`):** Native Metal GPU Procedural FX Emitters (`fx_emitter.wgsl` — multi-nozzle flames + bounce light) & 48-tap Occlusion-Aware Optical Lens Bokeh (`lens_bokeh.wgsl`), 26 MCP tools.
- **`v1.2.0` (`54bcbbe`):** Native Apple Neural Engine per-frame video person matting (`vision_matte.swift` / `vision_matte.rs`), lockstep moving mask video streaming with transform alignment, organic `handheld_drift` & `punch_in_hold` camera motion, titanium iPhone-bezel spring UI card compositor (`phone_card_spring`), native `in_s`/`duration_s` clip trimming, and 25 ms audio de-click crossfades.
