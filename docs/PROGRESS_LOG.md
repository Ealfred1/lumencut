# LumenCut Engineering Progress Log & Roadmap

**Repository:** `/Users/eric/lumencut` (`https://github.com/Ealfred1/lumencut`, MIT License)
**Target Hardware:** Local-first 8 GB Apple Silicon M1 (Metal GPU + Apple Neural Engine) + Optional Google Colab GPU Burst Workers
**Last Updated:** 2026-12-31 (`main` @ `2edb2b1` + auto-aspect fix pending commit)

---

## 1. Completed & Verified Milestones (`v0.1` → `v1.4.0`)

### A. `v0.1 – v1.2` Foundation (Native Rust + Metal + ACES 2.0 + MCP)
- **Scene Graph & Collaboration (`lumencut-scene`):** OpenTimelineIO (`.otio`) superset IR, Loro CRDT fork/mutate/diff/merge branches, spring & cubic Bézier keyframe tracks, `TimeRemapTrack` speed ramps, handheld camera drift, CapCut-style motion templates, and Reference Style Blueprints (`.style.json`).
- **Color & Finishing (`lumencut-engine`):** 16/32-bit float HDR Metal `wgpu` compute pipeline, OpenColorIO (`ocio-rs`) ACES 2.0, primary wheels/CDL, micro-grading (Subject/Background mask routing, Power Windows, HSL qualifiers, CAS sharpening), Tier-1 3D normal/depth PBR relighting, live GPU RGB Parade/Waveform/Vectorscope scopes, 48-tap optical lens bokeh, velocity motion blur, temporal bilateral denoise, and fail-closed QC gate (`workflow_run_qc_gate`).
- **Graphics & Audio (`lumencut-engine`, `lumencut-audio`):** `tiny-skia` + `ab_glyph` + `resvg` kinetic captions/stickers/SVG overlays, WhisperX/VAD transcript cutting, beat-sync cutting, spectral sidechain ducking, EBU R128 loudness & True Peak analysis, and `sfx.rs` SQLite SFX pack indexer + procedural DSP cues.

### B. `v1.3.0` — OFFICIALLY FROZEN (`4d791ca`, `86201b6`, `76cf7c0`, `53b4c22`, `33ca3a7`, `f583ac1`, `5bb7260`)
1. **Model 1 (`v1.3` Neural + Spatial 3D LUT on M1 CoreML ANE):**
   - Colab Tesla T4 Run 3 (`LumenCutKeyframeNet_v13_run3.mlpackage`, `6.42 MB`): Pure Unpaired 4-Frame Reel Cloning (`n=240` FairFace faces) **`PSNR = 30.35 dB`**, **`Gaussian SSIM = 0.9645`**, **`Skin ΔE*00 = 1.37`**; 3 unseen held-out cinema looks zero-shot `27.76 dB / 0.9486 SSIM`.
   - Real Apple M1 CoreML ANE latency: **`p50 = 0.81 ms`, `p95 = 0.92 ms`** (`5.1×–6.0×` faster than CPU, `40.0 MB` Peak RSS, `0` swaps).
   - End-to-end PyTorch → CoreML ANE → Rust 12-LUT Fusion → Metal `primary_grade.wgsl` (`guide_net` packed) parity: **`59.19 dB PSNR`** (`1.36 / 255` max pixel error).
   - 150-frame moving clip `ema15` temporal stability: `0.000358` mean LUT weight delta (zero flicker).
2. **Pooled Metal GPU Pipeline (`GpuFramePool`):**
   - Single-encoder chained execution (`1` upload, `0` intermediate readbacks, `1` RGBA8 readback) → **`13.66 ms/frame` (`73.2 fps`)** on `1080×1920` with Grade + Cross-Dissolve + OpenType Captions (`9.07×` speedup from `123.92 ms/frame`, `200.3 MB` peak footprint, `0` swaps).
3. **Real DeepFilterNet3 ONNX (`crates/lumencut-audio/src/voice_iso.rs`):**
   - Replaced STFT fallback with real `tract-onnx` DeepFilterNet3 (`~/.lumencut/models/deepfilternet3/`) + Lanczos-4 48 kHz resampler + exact `1440`-sample lookahead alignment.
   - Real noisy dialogue benchmark (`2.00 dB` input SNR): **`+9.07 dB SNR / +8.96 dB SI-SDR`** (`48 kHz` stereo, `RTF = 0.1101`, `66.2 MB` RSS) and **`+9.63 dB SNR / +9.62 dB SI-SDR`** (`44.1 kHz` mono, `RTF = 0.0747`, `59.6 MB` RSS).
4. **Live Colab L4 `Wan2.1-VACE-1.3B` Object Insertion + Seamless Background Fix:**
   - CoTracker3 per-frame tracked mask + reactive neutral-gray `(127,127,127)` fill + native 480p upload slice + background-only seam harmonization (`abs_luma_mean = 0.00081`, zero background darkening jump in `LumenCut_VACE_Seamless_Fixed.mp4`).
5. **Live Colab L4 `CoTracker3 Online` + `4×4` RANSAC Planar Tracking + 52-Reel Viral Edit Brain:**
   - CoTracker3 occlusion tracking (`0.404 px` jitter, `0.944` planar RANSAC inlier ratio) + 52 real audio-muxed Reels auto-purged to `0` raw files in `~/.lumencut/rag/blueprints.db` (384-dim `all-MiniLM-L6-v2` + real `librosa` BPMs + `pyscenedetect` cuts).
6. **Transparent Closure Disclosures (`docs/ROADMAP_DEBT.md`, `5bb7260`):**
   - Logged honest `v1.3.0` disclosures (`rag.rs` 64-dim fallback when local Python `sentence-transformers` absent; `ema15` pending live `timeline_renderer.rs` hookup) and all 6 carry-over debt items (`VGGSfM`, `RIFE`, One-Euro smoother, VACE TeaCache/Lightning, live `ema15`, local ONNX MiniLM).

### C. `v1.4.0` — AR/HUD 2.5D/3D Compositor & Pro VFX Engine (`2edb2b1`, 33/33 Tests PASS)
1. **Multi-Track Video Compositor & Edge Light-Wrap (`composite_layer.wgsl` #13 + `timeline_renderer.rs`):**
   - Ordered `V1..Vn` layer stack with `Normal`, `Screen`, `Add` (unclamped HDR), `Multiply`, `Overlay`, matte routing, 4–8 px background-to-foreground edge light-wrap, strict `<= 3` concurrent live video decoder cap on 8 GB M1, animated sequence `planar_warp.wgsl`, and One-Euro track smoother (`smoothing.rs`, closing `DEBT-03`).
2. **2.5D/3D Frosted-Glass AR Stack (`backdrop_blur.wgsl` #14 + `layer_3d.wgsl` #15 + `html_ui_renderer.py`):**
   - Shared 4-level Dual-Kawase backdrop blur + exact `4×4` MVP → `3×3` inverse homography + `4×` rotated-grid supersampling + analytical rounded-rect SDF + chromatic glass refraction + Fresnel specular rim + 7-tap per-pixel velocity motion blur.
   - Stdlib-only Chrome-CDP deterministic transparent HTML5/CSS3/SVG UI sequence renderer (`~/.lumencut/cache/html_ui/<sha256>/`) + 5 visionOS/NLE templates.
   - **Verified M1 Metal speed:** **`5.79 ms/frame` (`172.7 fps`)** on `960×540`!
3. **Native Apple Neural Engine Landmarks & Hand-Gated Occlusion (`vision_landmarks.swift`, `vision_matte.swift` v1.4.0):**
   - Single-pass `VNDetectHumanHandPoseRequest` (21 joints × 2 hands) + `VNDetectFaceLandmarksRequest` (pupils) + One-Euro smoothing + automatic tap/swipe gesture event detection (**`58.3 MB` Peak RSS**).
   - Dual-mode matte (`person_accurate`, `foreground_instance`, and `hand_gated` intersecting `person_accurate` with a soft dilated 21-joint hand+forearm hull — zero desk/shoe leak!).
4. **Pro VFX WGSL Shader Pack (`mask_outline_glow.wgsl` #16, `lightning.wgsl` #17, `bloom.wgsl` #18, `radial_zoom_blur.wgsl` #19, `timeline_tunnel.wgsl` #20):**
   - 6-pass half-res JFA SDF Saber neon outline + contour-drifting particles, screen-clipped fractal electric lightning + fingertip bounce spill, 5-level Dual-Kawase selective HDR bloom + pupil glow, 20-tap radial hyper-zoom blur + RGB chromatic split, and ray-intersected 3D scrolling timeline corridor (`16 MB` VRAM, `2048×2048` atlas).
   - **Verified M1 Metal speed:** **`18.16 ms/frame`** stacked Saber + Lightning + Bloom!
5. **Tactile Foley SFX & 45 Live MCP Tools (`38 → 45`):**
   - Added `ui_tap_glass`, `glass_whoosh`, `electric_zap`, `power_hum_bloom`, `whip_pan_whoosh` + `edit_trigger_sfx_from_events`.
   - **33/33 `--release` tests pass** (`0` failed, `0` ignored), **20/20 `naga`-validated WGSL shaders**.
6. **Clean Zero-Overlay Veo Raw Acting Plates & Showcase Render (In Final Export `task-1741`):**
   - Generated & passed fail-closed Pre-VFX QC on 4 clean `1280×720 @ 24 fps` raw Veo plates (`99.6%` / `99.5%` hand confidence `>= 0.70`, `164` pupil frames, `1.000` screen planar inlier, `0.985` lid homography, zero leaked AI UI).
   - Fixed landscape auto-aspect import bug in `media_import_clip`; exporting 26.6s `LumenCut_v140_AR_VFX_Showcase.mp4` (`task-1741`).

---

## 2. Where We Are Going Next (`v1.4.5` → `v1.5.0`)

1. **IMMEDIATE PRODUCTION TEST (Before 5:00 PM Today): UniStore 2026 Wrapped Launch Master**
   - Full visual/color/audio audit + studio-grade color grading, real downloaded pro SFX layering, sound engineering (EQ, compression, dynamic loudness automation), and launch-ready export of `UNISTORE_2026_Wrapped_FINAL_Light_SongA.mp4`.
2. **`v1.4.5` — Pro Sound Engineering & Real Downloadable SFX Engine (NEW PRIORITIZED PILLAR):**
   - **Audio Dissection & Stem Control:** Multi-stem neural separation (BS-RoFormer / HTDemucs / SAM-Audio + DeepFilterNet3) splitting any video into `Dialogue`, `Music`, `Room Ambience/Noise`, and `SFX/Foley` with per-stem dB automation & surgical filtering.
   - **Broadcast Voice Finishing Chain:** Parametric + dynamic EQ (rumble high-pass, mud notch, presence clarity, air shelf), optical/FET vocal compression, de-esser, noise-floor shaper, and time-varying music ducking curves tied to vocal energy & beat drops (making talking-head voices sound rich, warm, close-mic, and natural while controlling background levels cleanly).
   - **Real Pro SFX Harvester & Auto-Indexer (`~/.lumencut/sfx/index.sqlite`):** Automated legal download/ingestion of real viral Instagram/TikTok studio SFX libraries (Freesound API CC0/CC-BY, Pixabay/Mixkit/OpenGameArt/Sonniss GDC packs) with automatic transient peak detection (`peak_offset_s`), spectral tagging, semantic search, and frame-locked placement so LumenCut uses REAL crisp studio foley instead of only procedural sine sweeps.
3. **`v1.4.x` Carry-Over Debt Closure (`docs/ROADMAP_DEBT.md`):**
   - Real Colab VGGSfM/COLMAP 3D camera solve (`DEBT-01`), real RIFE neural slow-mo (`DEBT-02`), VACE TeaCache/Lightning `< 60s` (`DEBT-04`), live `ema15` CoreML wiring in `timeline_renderer.rs` (`DEBT-05`), native `tract-onnx` `all-MiniLM-L6-v2` 384-dim query encoder (`DEBT-06`).
4. **`v1.5.0` — Frontier Visuals:**
   - Section 17 Multi-Zone Surreal Cinema Light-Sculpting, Universal Object Matter, and Intrinsic Decomposer (albedo/shading/relighting).
