---
name: sound-design-jl-cuts
description: Broadcast and creator audio engineering rules—dialogue clarity, spectral sidechain ducking, loudness standards, and transition SFX discipline.
---

# Sound Design & Mix Craft Skill

Audio quality accounts for half of perceived video quality. Never deliver an unchecked mix:

1. **Inspect Before Mixing (`inspect.audio_metrics`):**
   - Check integrated LUFS, True Peak (`dBTP`), RMS, and silence flags before touching gains.
2. **Dialogue Bus First (`vfx_audio.configure_bus_dsp`):**
   - Engage `80 Hz` high-pass filter to clear mic rumble/handling noise.
   - Add gentle vocal presence (`+1.5 dB` around 2–4 kHz) and smooth compression (`threshold: -18 dB`, `ratio: 3.0`).
3. **Surgical Spectral Ducking (Zero Pumping):**
   - Separate music stems (`vfx_audio.separate_stems`) when background music has competing vocals—mute or attenuate music vocals under speech!
   - Enable **spectral sidechain ducking** on `bus_music` keyed to `bus_dialogue`: carve `-5 to -8 dB` specifically in the **`1000–4000 Hz`** speech-intelligibility band while keeping the bass groove alive.
4. **Loudness Targets & Silent-Damage Prevention:**
   - Short-form (TikTok / Reels / Shorts): **`-14.0 LUFS`** integrated, **`-1.0 dBTP`** true peak ceiling.
   - YouTube / Long-form: **`-16.0 LUFS`** integrated, **`-1.0 dBTP`** true peak ceiling.
   - Always run `workflow.run_qc_gate` to verify zero accidentally muted tracks (`is_effectively_silent == false`) and zero clipping (`true_peak_dbtp <= -1.0`).
