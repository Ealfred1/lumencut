---
name: collage-kinetic-typography
description: High-craft Instagram/TikTok motion design rules—subject-behind-text depth sandwiches, safe zones, readable kinetic typography, and tactile collage layering.
---

# Collage & Kinetic Typography Craft Skill

Create standout Photoshop/Illustrator/After-Effects-style Instagram & TikTok overlays without visual clutter:

1. **9:16 Platform Safe Zones (Mandatory):**
   - Keep all captions, callout cards, and critical stickers inside:
     - `x`: `0.08` to `0.84` (clear of right-side TikTok/Reels like/comment/share buttons!)
     - `y`: `0.15` to `0.76` (clear of top status bar and bottom caption/handle overlay!)
2. **Behind-Subject Depth Sandwiching:**
   - For high-impact titles or hero keywords, run `vfx_audio.track_subject_mask` and place large kinetic text or SVG cutouts with `behind_subject: true` so the speaker's head/shoulders cleanly overlap the typography.
3. **Kinetic Caption Discipline (`edit.apply_caption_template`):**
   - Chunk speech into **2–4 words per beat**—never wall-of-text subtitles.
   - Use **2 colors max**: crisp high-contrast ink (`#F5F4F0`) + one deliberate accent (`#F59E0B` amber or reference-matched accent) highlighting only the active spoken word.
4. **Collage & Vector Restraint (`edit.upsert_graphic_layer`):**
   - Combine at most 2–3 visual elements on screen at once (e.g., 1 masked subject + 1 paper-tear SVG callout + active caption).
   - Pair cutout/collage pops with subtle `paper_tear` or `film_grain` texture and a crisp transition hit (`-20 dB`) so graphics feel physically integrated into the shot.
