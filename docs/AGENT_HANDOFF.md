# LumenCut: Agent Handoff (written 2026-12-31 ~18:00 local)

Read this first if you are another agent picking up this project.

## 1. What LumenCut is
Local-first, AI-native video editor and MCP engine for an 8 GB Apple Silicon M1 (Rust + wgpu/Metal + WGSL), with optional Google Colab GPU burst.
- Repo (local): `/Users/eric/lumencut`. Public MIT repo: https://github.com/Ealfred1/lumencut
- MCP binary: `/Users/eric/lumencut/target/release/lumencut-mcp`. It speaks JSON-RPC over stdio, 45 tools. Tool schemas live in `crates/lumencut-mcp/src/server.rs`.
- Crates: `lumencut-scene`, `lumencut-audio`, `lumencut-engine`, `lumencut-mcp`. Sidecars are in `sidecar/` (Swift Apple Neural Engine vision helpers, Python graphics and audio helpers).
- Tests: `cargo test --release` (33/33 passing at v1.4.0). Disk got tight once ("No space left on device"), so check `df -h /` before big builds.

## 2. Version status
| Version | State |
|---|---|
| v1.3.0 | Frozen by Gemini. Debts are in `docs/ROADMAP_DEBT.md`. |
| v1.4.0 | AR/HUD 2.5D/3D compositor, VFX engine, 20 WGSL shaders. Pushed as `2edb2b1`. |
| v1.4.5 | Pro Sound Engineering + real SFX engine. **Not built into the crates yet.** Only prototyped in Python scripts (see section 5). |

**Uncommitted in the repo:**
- `crates/lumencut-mcp/src/server.rs`: auto-aspect fix, so a landscape import adopts native width/height/fps.
- `docs/PROGRESS_LOG.md`
- `docs/SOUND_ENGINEERING_DEEP_RESEARCH.md`
- this file

**Known small bug:** the Shot 6 JFA saber halo shows a 64 px box step. Fix in `mask_outline_glow.wgsl` with `smoothstep(62.0, 38.0, dist_px)`.

## 3. How we talk to Gemini and Colab (the part to get right)
All of this goes through **browser subagents**, because there is no Gemini or Colab API access.
- Always call `invoke_subagent` with `TypeName: browser` and `Model: "flash"`. With `inherit` the subagent wrongly uses Chrome DevTools MCP instead of the built-in webview.
- A subagent can be reused with `send_message` using its conversationId. Do not kill idle ones.
- If a Gemini/Colab page needs login, the user does it in the browser pane.

**Conversation IDs**
- This main conversation: `b4c429ec-414d-4d52-80d9-03461587954e`. Artifacts and scratch are in `/Users/eric/.gemini/antigravity/brain/b4c429ec-414d-4d52-80d9-03461587954e/`.

**Gemini chats (web)**
| Chat | URL | Use |
|---|---|---|
| "GPU vs. MacBook" (Neon High) | https://gemini.google.com/app/2cb73fb5b84c02ba | The architecture and sign-off chat. Post every milestone and raw benchmark here. Gemini has given verdicts like "Conditional Freeze v1.3-rc1" and the v1.4 blueprint. |
| "Apple Silicon AI Audio Engine" (Deep Research) | https://gemini.google.com/app/1542d27ce7d623e0 | The finished sound-engineering Deep Research report (full text saved, see section 6). |
| Raw-plate video generation | https://gemini.google.com/app/c5ab0942b7c2e558 | Veo clean plates for the AR/VFX showcase. |
| First video-tools research | https://gemini.google.com/app/c0ccf76c8b14e1b4 | Deep Research on Remotion, Hyperframes, CapCut and Resolve. |

**Browser subagents**
| Role | conversationId | Purpose |
|---|---|---|
| Gemini Spec Reader | `3b9689c6-03ab-4d3a-8c77-2aa7c2ba22bf` | Posts to and reads the "GPU vs. MacBook" chat. **Cancelled by the user at 16:33Z**, idle until messaged. |
| Colab GPU Trainer | `aafbc94c-ae35-4376-95c0-b99cf59eb725` | Runs Colab notebooks (neural LUT training, VACE worker). |
| Gemini Raw Plate Downloader & Creator | `21f4afc6-956c-4701-b158-c03a833e2740` | Veo plates. Downloads must navigate each `<video>` src directly, because bulk download aborts on `contribution.usercontent.google.com`. |
| Gemini Raw Plate Creator | `5d9b5687-b20e-4e3d-9ec6-b76949784525` | Idle. |
| Gemini Raw Plate Creator (errored, HTTP 429) | `132899f1-f65d-47c2-afd7-6c78685cd9a3` | Dead. |
| Gemini Deep Research Operator | `cf7eb3a5-be5b-4a2e-94b1-2e67edc8cd1c` | First deep research. |
| Gemini Sound Engineering Deep Researcher | `5aa0369d-6684-497a-8c95-fd7a86b4596c` | Cancelled by the user. |
| Audio Deep Research Extractor | `5b9a2da7-7794-4bac-8401-df1f531fa836` | Extracted the 68k-char report. Raw slices are in `.../5b9a2da7-.../browser_sandbox/outputs/step_*.json`. |
| Hero Anchor Still Generator (image-generator) | `3a7f0230-b887-4887-8e92-63ab9ca18ccd` | Stills. |

**Colab**
- Notebooks used: `foundry_v13_neural_lut_trainer.ipynb` (Model 1 training on a T4) and `vace_worker.ipynb` (Wan2.1-VACE-1.3B, run on an L4, exposed through a Cloudflare quick tunnel).
- The tunnel URL changes every session. `vace_client.py` takes the URL from the worker output.
- Results reported to Gemini so far:
  - Model 1 Run 3: PSNR 30.34 dB, skin ΔE 1.37, CoreML ANE p50 0.81 ms.
  - End-to-end PyTorch to CoreML to Rust to Metal parity: 59.19 dB.
  - VACE seam harmonization: luma seam −90%.
- The **Colab-trained models still to be done or reported** are in `docs/ROADMAP_DEBT.md` (check the file; I did not re-verify it here).

**Rules the user set**
- Keep Gemini (Neon High) in sync after every milestone, on the same chat.
- Be honest and never exaggerate. If something does not work, say so and research a combination of open-source approaches.
- Do not overstate audio quality. A/B listen with `read_file` on audio before claiming improvement.

## 4. The UniStore launch video (the live deliverable)
- Source: `/Users/eric/Downloads/UNISTORE_2026_Wrapped_FINAL_Light_SongA.mp4` (96.7 s, 1080x1920, 30 fps).
- Segment map: `.../scratch/unistore_launch/segments.json` (11 talking-head and 11 graphic slides).
- Current output (V3): `/Users/eric/Downloads/UNISTORE_2026_Wrapped_LAUNCH_MASTER.mp4` (copy in `/Users/eric/lumencut/exports/..._V3.mp4`). The video track is the V2 hqdn3d-denoised encode, stream-copied.
- Pipeline scripts: `.../scratch/render_unistore_launch_v2.py` and `.../scratch/render_unistore_launch_v3.py`.

**V3 audio method**
1. HTDemucs v4 (`demucs` installed with pip `--no-deps` against the local torch). It runs on CPU with 6 threads, about 170 s. MPS stalled. Output: `vocals_htdemucs.wav` and `music_htdemucs.wav`.
2. Music is `orig - vocals`, computed in float32.
3. LumenCut MCP calls: `media_import_clip` (arg `path`), `vfx_audio_isolate_voice`, `workflow_export_master`. DeepFilterNet3 ONNX is run on the isolated voice through a tiny carrier .mov. Note that `media_import_clip` returns plain text containing `clip_id=...`, not JSON.
4. Voice chain: HPF, notches, LR4 de-esser, FET then optical compression, EQ, expander.
5. Music bus: 32-band Mid/Side ducker plus broadband ducking, then loudnorm to -14 LUFS.

**User feedback on V3: what to do next (V4)**
- Voice is much better. Keep it.
- Music is now almost inaudible. Raise it, and let it swell back up when she is not speaking, ducking again when she starts. V3 ducks -11.5 dB while speaking and -3.5 dB otherwise, with a 0.45 s hold. Retune this, for example about -6 to -7 dB under speech and about 0 dB in the gaps, and verify by listening.
- Counter sounds are poor. The synthetic "digital ticks" sound like bops. The user also said **not every counter needs a sound**, so use fewer. Use a real recording instead: hand tally clicker (first choice), split-flap, or film-advance wheel. Click only on visible number changes, at most about 15 per second. Vary volume and pitch slightly, slow down near the target, and end on a heavier click. Keep it under the music. Sources must be commercially safe: CC0 from freesound.org (needs the user's OK or key), or the user's own recordings.
- Keyboard: **use the user's real recordings from Flowvent** (found on disk):
  `/Users/eric/Downloads/Flowvent redesign video/Keyboard sounds/` with `mechanical keyboard typing.wav` (about 20 s), `enter key press.wav`, `mouse click.wav`, and a reference `how it sounds in the video.mp4`. Cut single keystrokes from the typing wav and place them at the `0:46.15` "tote bag" search typing, ending with the Enter press.
- Mixkit pop/whoosh/sub-drop were accepted as they are, but the user noted the "pop" counters were bad.
- The user wants the video out as soon as possible. It was meant to post before 5 PM, and it is already past that.

## 5. Where the sound-engineering code lives
Prototypes only: the two Python scripts above. Production Rust that exists: `crates/lumencut-audio` (`voice_iso.rs` with DeepFilterNet3 via tract-onnx, `dsp.rs`, `sfx.rs`, `dialogue_match.rs`, `metrics.rs`). MCP audio tools: `vfx_audio_isolate_voice`, `vfx_audio_match_dialogue`, `vfx_audio_configure_bus_dsp`, `edit_insert_sfx_cue`, `edit_trigger_sfx_from_events`.
Real SFX: 18 Mixkit WAVs in `~/.lumencut/sfx/pro_pack/` with a `manifest.json`.

## 6. Research docs
- `docs/SOUND_ENGINEERING_DEEP_RESEARCH.md` (and a copy in the brain folder as `sound_engineering_deep_research.md`). The saved text is the report body without the final source list. It had 5 interactive previews that could not be read.
- Key points: HTDemucs, Bandit-v2 Speech ONNX and MossFormer2_SE_48K are the local separators. BS-RoFormer and SAM-Audio need Colab. Run a 7-block dialogue chain. Use a spectral Mid/Side ducker. Use commercially safe SFX sources only: Kenney CC0, filtered FSD50K, Sonniss GDC (user-downloaded), and Freesound only under proper terms. Do not scrape Mixkit and do not use BBC SFX commercially.

## 7. v1.4.5 TODO (in order)
1. Ship UniStore V4 audio (section 4).
2. Port the V3 prototypes into `lumencut-audio` and expose them as MCP tools: `audio_dissect_stems`, `audio_shape_stem_dsp`, `audio_automate_mix_envelope`, `sfx_harvest_real_pack`, `sfx_spot_timeline_cues`.
3. SFX catalogue: SQLite with license, creator and source URL, plus `onset_s` and `peak_offset_s` anchors and an auto ATTRIBUTION.txt.
4. Add the anti-clutter spotting rules (no whoosh on slow moves, protect silence before reveals).
5. Commit the uncommitted files. Fix the saber halo. Run `cargo test --release`. Post proof to the Gemini chat.

## 8. Gotchas
- Do not run `uvx --with torch ...`: it downloads about 120 MB of torch each time. Use the local pyenv Python (torch 2.10, onnxruntime 1.24).
- Always pass `Model: "flash"` to browser subagents.
- Escape or avoid reading huge outputs in chat. Save big text to files.
- The Gemini "Spec Reader" tab can fail with DNS errors (`oauth2.googleapis.com`). Retry the same subagent.
