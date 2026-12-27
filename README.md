# LumenCut v1.0

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)

**LumenCut** is an open-source, AI-native, local-first video editor and **Model Context Protocol (MCP)** engine combining DaVinci Resolve-grade 16/32-bit ACES 2.0 micro color grading, live GPU scopes telemetry, and 60 fps Tier-1 3D Relighting with CapCut/After Effects velocity—keyframes, springs, GPU transition shaders, crisp OpenType kinetic typography, beat-synced multi-clip montage cutting, and Reference Video Style Blueprint cloning.

Engineered in native **Rust + `wgpu` (Apple Metal / Vulkan / DX12)** to fly even on everyday **8 GB unified-memory laptops**.

---

## What Makes LumenCut Different

- **True Multi-Node Micro & Selective Color Grading (on GPU):** Stack ordered 16/32-bit `Rgba16Float` grading nodes with **Subject vs. Background Mask Routing**, **Feathered Power Windows** (elliptical & linear gradients), **Surgical HSL Qualifiers** (isolate a shirt, sky, or skin tone), **Hue-vs-Hue shifts**, **`ocio-rs` ACES 2.0 + `.cube` 3D LUTs**, and native **AMD FidelityFX Contrast-Adaptive Sharpening (CAS) + Midtone Clarity** (`cas_sharpen.wgsl`).
- **Two-Tier 3D Relighting:** Real-time 60 fps `relight_tier1.wgsl` physically based directional/point/spot/rim lights over cached surface normals & subject mattes, plus optional BYOK Tier-2 neural harmonization.
- **WYSIWYG Frame-Accurate Multi-Track GPU Timeline Renderer:** Pipes multi-clip cuts, spring zoom punches, micro-grading, relighting, GPU transitions (`film_burn`, `whip_pan`, `zoom_punch`, `cross_dissolve`, `paper_rip`), and crisp OpenType kinetic captions/tilted pills/SVGs (in front of OR sandwiched behind the masked speaker!) directly into **Apple VideoToolbox hardware encoding** (`h264_videotoolbox` / 10-bit `libx265`) alongside a **32-bit float STFT 1–4 kHz spectral-ducked `-14 LUFS`** audio mix.
- **Multi-Clip AI Editorial Automation (24 MCP Tools):**
  - `edit_cut_by_transcript` — slices silences & verbal fillers with 100 ms natural breath margins and auto-generates word-synced kinetic captions.
  - `edit_beat_sync_sequence` — detects BPM/beats via `rustfft`, cuts multiple clips onto exact beats, injects spring zoom punches & GPU transitions, and ducks music under speech.
  - `inspect_analyze_reference_video` + `edit_apply_style_blueprint` — reverse-engineers any Instagram/TikTok/YouTube reference video into a reusable `.style.json` recipe.
- **Dual-Control Safety + 6 Bundled Pro Editor Craft Skills:** AI works on isolated **Loro CRDT** branches (`agent/*`) with live split-screen A/B review, **fail-closed QC gates** (blocking silent damage, flash cuts, black gaps, clipping, and 9:16 safe-zone collisions), and 6 built-in Craft Skills (`viral-retention-pacing`, `cinematic-color-science`, `motivated-relighting`, `sound-design-jl-cuts`, `collage-kinetic-typography`, `reference-style-cloning`).

---

## Quick Start (Local Laptop)

### 1. Build & Verify Hardware, Metal GPU, OCIO ACES 2.0 & 6 Shaders
```bash
cargo build -p lumencut-studio -p lumencut-mcp -p lumencut-cli
cargo run -p lumencut-cli -- doctor
```

### 2. One-Click Connect to Your AI Client (MCP)
```bash
# Registers stdio MCP automatically in Antigravity, Claude Desktop, Claude Code, or Cursor:
cargo run -p lumencut-cli -- install-mcp antigravity
# or: claude-desktop | claude-code | cursor
```

### 3. Launch Desktop Studio + Local 8 GB-Safe Neural Sidecar
```bash
./scripts/start-studio.sh
```

---

## Architecture

| Crate / Package | Role |
| :--- | :--- |
| `crates/lumencut-scene` | OTIO-superset Scene IR, Loro CRDT branching/diff/merge, Keyframe/Spring evaluator, `.style.json` Blueprints, CapCut-style Motion Templates |
| `crates/lumencut-engine` | `wgpu 31` Metal/Vulkan 6-shader pipeline (`primary_grade`, `relight_tier1`, `cas_sharpen`, `vfx_pack`, `scopes_compute`, `transitions`), `ocio-rs 2.5.2`, `ab_glyph` + `tiny-skia` + `resvg` + `taffy` graphics, `timeline_renderer.rs` VideoToolbox export, fail-closed QC gate |
| `crates/lumencut-audio` | 32-bit float EBU R128 LUFS/True Peak (`ebur128`), `rustfft` BPM/beat detector, 80 Hz HPF, STFT 1–4 kHz spectral sidechain ducker |
| `crates/lumencut-mcp` | Dual-transport MCP server (`stdio` + Streamable HTTP `127.0.0.1:47290/mcp`), **24 tools**, `nle://` live resources, MCP Apps (`ui://`) inline widgets, 1-click installer |
| `sidecar/neural` | `uv`-managed Python worker (`127.0.0.1:47291`) with single-slot `MemoryGovernor` (<2.4 GB RAM budget): Reference Style Blueprint extractor, depth/normals, matting, Whisper/VAD, optional BYOK burst |
| `apps/studio` | Lightweight zero-build Tauri v2 desktop studio with live A/B split-screen wiper, draggable 3D relight gizmo, GPU RGB parade scopes, micro-grading & templates |
| `skills/` | 6 bundled Pro Editor Craft Skill Packs exposed as MCP Prompts & Resources |

## License

MIT License — see [LICENSE](LICENSE).
