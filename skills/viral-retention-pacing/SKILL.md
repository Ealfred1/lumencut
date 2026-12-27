---
name: viral-retention-pacing
description: High-retention short-form and YouTube editorial pacing rules from top creators—hooks, J/L cuts, natural breath margins, pattern interrupts, and punch-in framing.
---

# Viral Retention Pacing Craft Skill

Follow these exact editorial standards when cutting raw footage in LumenCut:

1. **First-3-Second Hook Law:**
   - Open directly on motion, visual contrast, or the strongest verbal thesis—never dead air, throat clearing, or slow fade-ins.
   - Hook shot lengths should average **1.0–1.8 seconds** before settling into **2.2–3.8 seconds** in the body.
2. **Breath-Aware Silence Removal (`edit.cut_by_transcript`):**
   - Trim dead pauses longer than `0.35s`, **but always preserve `80–120 ms` of natural breath room** around cuts so speech flows naturally instead of sounding robotically clipped.
   - Strip verbal fillers (`um`, `uh`, `like`, `you know`) only when removing them does not clip the adjacent consonant attack.
3. **J-Cuts & L-Cuts (Invisible Transitions):**
   - Let incoming B-roll audio or next-sentence voice lead the visual cut by **0.20–0.40s** (J-cut) so cuts feel narrative rather than mechanical.
4. **Pattern Interrupts & Punch-In Framing:**
   - On talking-head A-roll, apply subtle `1.08×`–`1.14×` scale punch-ins on punchlines or key claims (keep eye-line aligned near the upper third `y ≈ 0.33`).
   - Pair visual cuts with music downbeats (`inspect.beat_and_cut_grid` + `edit.beat_sync_sequence`), targeting cut-to-beat accuracy within `±40 ms`.
5. **QC Verification:**
   - Never leave accidental flash cuts (`< 3 frames` / `< 0.1s`) or unintended black-frame gaps. Always run `workflow.run_qc_gate` before proposing a merge.
