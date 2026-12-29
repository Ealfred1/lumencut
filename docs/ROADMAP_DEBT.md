# LumenCut Roadmap Debt & v1.3.0 Closure Disclosures

**Freeze Baseline:** `v1.3.0` (`main`, 20/20 `cargo test --all --release` passing, 38 live MCP tools, 12/12 `naga`-validated WGSL shaders)

## 1. Transparent `v1.3.0` Closure Disclosures

1. **`rag.rs` Query-Time Embedding & Field Provenance (`crates/lumencut-scene/src/rag.rs`):**
   - `blueprints.db` stores **52 real 384-dim `sentence-transformers/all-MiniLM-L6-v2`** vectors generated on Colab GPU (`colab_harvest_50.py`).
   - At query time on M1, `rag_search_edit_blueprints` attempts `try_local_minilm_embed(query)` via local Python `sentence-transformers`; when `sentence-transformers` is not installed locally on M1, it **explicitly avoids cross-dim comparison** and re-projects blueprint metadata into the deterministic 64-dim hybrid LSH space + token/BPM/clip-count bonuses.
   - **Carry-over fix (`v1.4.x`):** Ship quantized local ONNX (`all-MiniLM-L6-v2` via `tract-onnx` or CoreML) inside `lumencut-scene` so M1 queries score directly against the 384-dim vectors with zero Python dependency.
   - **Field provenance:** `bpm`, `drop_timestamps_s`, `pacing_timeline`, `energy_score`, and `color_dna` in `blueprints.db` come from real `librosa_beat_track`, `pyscenedetect_content`, `opencv_farneback_flow`, and frame luma/saturation telemetry. `niche_tags` come from the harvest query niche + extracted telemetry tags; `caption_grammar` is currently heuristic defaults (not yet OCR/ASR/VLM extracted).

2. **`timeline_renderer.rs` Live `ema15` Wiring & BMW M4 Occlusion Telemetry:**
   - `ema15` temporal stability (`0.000358` mean LUT weight delta across 150 continuous moving frames) was verified in the standalone M1 CoreML ANE benchmark; `timeline_renderer.rs` currently still passes `neural_look: None` until the CoreML `KeyFrameNet` session + running `ema15` state is wired into the export loop (scheduled in `v1.4.x`).
   - On the 180-frame high-motion `bmw_m4_g82_montagem_ryukai.MP4` CoTracker3 track (`bmw_cotracker3_180f.track.json`), `occlusion_drops = 4`, `occlusion_recoveries = 0` (the montage cuts away from the exhaust nozzle mid-clip), and raw `mean_jitter_px = 5.487 px`.

---

## 2. Explicit `v1.3` Carry-Over Engineering Debt (Never Dropped)

| ID | Module | Current State | Target Upgrade | Priority |
| :--- | :--- | :--- | :--- | :--- |
| `DEBT-01` | `sidecar/vfx/tracking.py` (`vfx_solve_3d_camera`) | `local_4pt_heuristic_fallback` | Real Colab GPU VGGSfM / COLMAP 3D camera solve + Blender `.py` export | High (`v1.4.x`) |
| `DEBT-02` | `sidecar/vfx/optical_flow.py` | `ffmpeg_mci_optical_flow` | Real RIFE v4.x neural frame interpolation for butter-smooth slow-mo ramps | High (`v1.4.x`) |
| `DEBT-03` | `crates/lumencut-scene` & `sidecar/vfx/tracking.py` | Raw CoTracker3 point coordinates (5.49 px jitter on fast motion) | **One-Euro filter** (`min_cutoff=1.0, beta=0.05`) applied to both CoTracker3 tracks & Vision hand/face landmarks | **Immediate (`v1.4.0` Block 1)** |
| `DEBT-04` | `sidecar/colab_workers/vace_worker.ipynb` | 266.38s / 45 frames on NVIDIA L4 (20 steps, compute-bound) | Evaluate TeaCache / Wan2.2 VACE Lightning (4–8 steps) to push under 60s | Medium (`v1.4.x`) |
| `DEBT-05` | `crates/lumencut-engine/src/timeline_renderer.rs` | `neural_look: None` in timeline loop | Wire CoreML ANE Model 1 + `ema15` state directly into `timeline_renderer.rs` | High (`v1.4.x`) |
| `DEBT-06` | `crates/lumencut-scene/src/rag.rs` | Local 64-dim LSH fallback when Python `sentence-transformers` absent | Native `tract-onnx` `all-MiniLM-L6-v2` 384-dim query encoder + VLM/ASR `caption_grammar` extraction | Medium (`v1.4.x`) |

---

## 3. Queued Multi-Phase Roadmap (In Exact Priority Order)

1. **`v1.4.0` (ACTIVE PRIORITIZED PHASE):** AR/HUD 2.5D/3D Compositor & Pro VFX Engine — End-to-End Replication of `@ITSBHAVYA2.0` (Multi-track blend modes + light-wrap, 4×4 MVP frosted-glass 3D layers + Chrome-CDP HTML/SVG UI sequences, Apple Neural Engine 21-point hand/face landmarks + `VNGenerateForegroundInstanceMaskRequest` hand-gated occlusion, JFA SDF Saber contour glow + particles, screen-clipped fractal lightning, 5-level Dual-Kawase bloom, radial zoom blur + chromatic split, 3D infinite timeline tunnel, animated `planar_warp`, and keyframe-triggered tactile foley SFX).
2. **`v1.4.x`:** Close `DEBT-01` (VGGSfM), `DEBT-02` (RIFE), `DEBT-04` (TeaCache/Lightning), `DEBT-05` (live `ema15` CoreML wiring), `DEBT-06` (native ONNX MiniLM query).
3. **`v1.5.0`:** Section 17 Multi-Zone Surreal Cinema Light-Sculpting, Universal Object Matter, and Intrinsic Decomposer (albedo/shading/relighting).
