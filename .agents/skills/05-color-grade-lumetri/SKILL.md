---
name: color-grade-lumetri
description: Applies calibrated Two-Pass Lumetri Color grading and .cube LUT application on Premiere Pro Track V4 Adjustment Layers via apply_lumetri_grade.
---

# Programmatic Lumetri Color Grading Skill

## Goal
Deliver consistent, broadcast-safe aesthetic color grading matching the reference edit without manual wheel adjustments.

## Two-Pass / Three-Pass Grading Pipeline (Premiere 26.5.3 Safe)

### Pass 1 & 2: Hero-Grouped Exposure, HLG Recovery & Shot-Matching (`V1` / `V2`)
- Cluster clips into `<= 5` lighting groups via `plan_premiere_color_batches.py`.
- Batch-apply `Lumetri Color` to footage clips (`batch_apply_effect`), calibrate the 4–5 lighting hero clips (`Basic Correction`: blacks `>= 5.0 IRE`, highlights `<= 95.0 IRE`, Rec. 2100 HLG offset when `arib-std-b67`), and propagate to group members via `copy_effect_values`.

### Pass 3: Creative Look Profile
- When using a starter `.prproj` template with a pre-seeded Adjustment Layer on the top track, apply the Pass 3 creative look there (`style_dna.json` `lumetri_matrix` or `resources/aesthetic_looks.json`).
- Otherwise apply Pass 3 cleanly via the downstream `Creative` (`Faded Film`, `Sharpen`, `Vibrance`) and `Vignette` (`Amount`) tabs on footage clips (never titles/cutouts).

