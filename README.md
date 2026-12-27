# LumenCut

AI-native, local-first video studio and **Model Context Protocol (MCP 2026-07-28)** engine combining DaVinci Resolve-grade 16/32-bit ACES 2.0 color science, live GPU scopes telemetry, and 60 fps Tier-1 3D Relighting with CapCut/IG/TikTok velocity, Reference Video Style Blueprint cloning, and bundled Pro Editor Craft Skills.

Engineered to run smoothly on everyday **8 GB unified-memory laptops** (Apple Silicon Metal / Vulkan / DX12).

## Architecture

- **`crates/lumencut-scene`** — OpenTimelineIO-superset Scene IR + **Loro CRDT** conflict-free branching (`main` vs. isolated `agent/*` branches) + `.style.json` Reference Style Blueprint schema.
- **`crates/lumencut-engine`** — Native Rust **`wgpu` 31** Metal/Vulkan/DX12 GPU compositor (`Rgba16Float`), **`ocio-rs` (OCIO 2.5.2 / ACES 2.0)** + `.cube` 3D LUTs, 4 `naga`-validated WGSL compute shaders (`primary_grade`, `relight_tier1`, `vfx_pack`, `scopes_compute`), pure-Rust **`taffy` + `tiny-skia` + `resvg`** vector/caption/collage graphics compositor, FFmpeg 10-bit master export, and fail-closed **QC Gate**.
- **`crates/lumencut-audio`** — 32-bit float audio engine with EBU R128 LUFS/True Peak metering (`ebur128`), FFT beat/onset grid detector (`rustfft`), and STFT vocal-keyed spectral sidechain ducking (1–4 kHz).
- **`crates/lumencut-mcp`** — Dual-transport MCP 2026 server (`stdio` + Streamable HTTP on `127.0.0.1:47290/mcp`), 19 read/write editorial/color/relight/QC tools, `nle://` live resources, MCP Apps (`ui://`) inline review widgets, Craft Skill prompts, and a **1-click MCP installer** for Antigravity, Claude Desktop, Claude Code, and Cursor.
- **`sidecar/neural`** — `uv`-managed local Python worker (`127.0.0.1:47291`) with a strict single-slot **MemoryGovernor** (evicts every model immediately after use so peak RAM stays under 2.4 GB on 8 GB laptops): Reference Video Style Blueprint Extractor, Depth/Normal maps for Tier-1 Relighting, Subject Alpha Matting, WhisperX transcription, and optional BYOK cloud burst.
- **`apps/studio`** — Lightweight **Tauri v2 + SolidJS** optical dark-bench studio UI with live split-screen A/B branch wiper, draggable 3D Relight gizmo, live GPU RGB Parade scopes, magnetic timeline, and 1-click AI (MCP) setup.
- **`skills/`** — 6 bundled Pro Editor Craft Skill Packs exposed directly as MCP Prompts & Resources.

## Quick Start (Local Laptop)

### 1. Verify Hardware, Metal GPU, OCIO ACES 2.0 & Craft Skills
```bash
cargo run -p lumencut-cli -- doctor
```

### 2. One-Click Connect to Your AI Client (MCP)
```bash
# Build the standalone MCP server binary first
cargo build --release -p lumencut-mcp

# Register with Antigravity, Claude Desktop, Claude Code, or Cursor:
cargo run -p lumencut-cli -- install-mcp antigravity
# or: claude-desktop | claude-code | cursor
```

### 3. Run the Local Neural Sidecar (Optional — Auto-Fallback Built In)
```bash
cd sidecar/neural
uv sync
uv run uvicorn server:app --host 127.0.0.1 --port 47291
```

### 4. Launch LumenCut Desktop Studio
```bash
cd apps/studio && pnpm install && pnpm build
cd /Users/eric/lumencut && cargo run -p lumencut-studio
```

## Verification Suite
```bash
# Rust workspace unit + Metal GPU + OCIO + MCP end-to-end tests
cargo test -p lumencut-scene -p lumencut-audio -p lumencut-engine -p lumencut-mcp

# Local neural sidecar 8 GB RAM eviction & Reference Style Blueprint tests
cd sidecar/neural && uv run pytest -v
```
