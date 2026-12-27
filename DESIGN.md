# LumenCut Studio Design Contract

## Pass 1 — Architecture & Design Plan
- **Subject & narrative spine:** A dark optical color-grading and editorial bench modeled after anodized cinema hardware and calibrated reference monitors, where the user's video frame is the sole vivid element on screen.
- **Color contract (OKLCH, ~93/7 neutral-to-accent, justified dark for grading accuracy):**
  - `--bg-bench`: `oklch(14.5% 0.008 250)` — primary optical graphite surface (never `#000`)
  - `--bg-panel`: `oklch(17.5% 0.008 250)` — inspector, media bin, timeline lanes
  - `--bg-raise`: `oklch(21.5% 0.009 250)` — active strips, input tracks, hover surfaces
  - `--hairline`: `oklch(100% 0 0 / 0.08)` — 1px structural dividers only
  - `--ink`: `oklch(93.5% 0.004 250)` — primary labels & controls
  - `--ink-muted`: `oklch(65% 0.008 250)` — secondary metadata & numeric labels
  - `--accent`: `oklch(72% 0.16 55)` — calibrated tungsten amber (key-light / cinema tally)
  - Functional pass/warn/clip text only (never pill badges): `--ok: oklch(72% 0.14 148)`, `--clip: oklch(68% 0.19 25)`.
- **Typography contract:**
  - `IBM Plex Sans` (capped at weights `400` and `500`, sentence case, zero Title Case Everything).
  - `IBM Plex Mono` (`font-variant-numeric: tabular-nums`) strictly for timecodes, LUFS/dBTP, RGB scope telemetry, and CRDT handles.
- **Directed interactive moments:**
  1. Split-screen A/B wiper over the monitor canvas comparing `main` vs. any `agent/*` CRDT proposal branch.
  2. Direct-manipulation 3D Relight target gizmo overlaid on the monitor canvas.
  3. Live RGB Parade, Luma Waveform, and Vectorscope (with skin-tone I-line) synchronized to frame telemetry.

## Pass 2 — Anti-Slop Critique & Chanel Pass
- Zero indigo/purple/emerald clichés, zero shadows or glassmorphism, zero pill badges or sparkle glyphs, zero redundant stat grids.
- **Chanel removal:** Eliminated decorative icon rails and floating summary cards; telemetry sits directly inside the scopes drawer as a flat hairline-separated readout strip.
