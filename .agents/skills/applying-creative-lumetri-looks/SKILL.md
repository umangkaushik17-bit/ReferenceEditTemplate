---
name: applying-creative-lumetri-looks
description: Applies stylized aesthetic color grades, clones reference video color palettes from style_dna.json, configures Track V4 adjustment layers, and performs closed-loop visual QA in Premiere Pro MCP. Trigger this skill when grading for mood, cinematic looks, or matching a reference edit's color style.
---

# Creative Lumetri Looks & Closed-Loop Color QA Skill

## When to Use This Skill
- After primary camera normalization (`balancing-primary-color-and-skins`) is complete.
- When applying a stylized aesthetic (Teal & Orange, Moody Matte, High-Retention Viral Pop, Clean Studio, Cyberpunk, Warm Golden Hour).
- When transferring the extracted color DNA (`lumetri_matrix` in `02_analysis/style_dna.json`) from a reference edit onto the timeline.

## Step-by-Step Workflow

### Step 1: Select Creative Grade Source
1. **If cloning a Reference Video**: Read `lumetri_matrix` from `02_analysis/style_dna.json`.
2. **If prompted by Aesthetic Name**: Read `.agents/skills/applying-creative-lumetri-looks/references/lumetri-look-matrices.md` and select the matching profile.

### Step 2: Apply Pass 3 Creative Grade Without Destroying Pass 1
1. If starting from a `.prproj` template containing a reusable Adjustment Layer, place it across the top video track below titles/captions (`V4`/`V5`) so one grade unifies `V1`–`V2`.
2. Otherwise (since Premiere 26.5.3 CEP does not expose `newAdjustmentLayer` or `.cube` path setters via `apply_lut`), keep Pass 1/2 inside `Basic Correction` and apply Pass 3 cleanly inside the downstream `Creative` (`Faded Film`, `Sharpen`, `Vibrance`) and `Vignette` (`Amount`) sections on footage clips (propagated via `copy_effect_values` alongside Pass 1/2 or updated on hero + copied). Never apply creative grades to title/cutout overlay tracks.

### Step 3: Mandatory Closed-Loop Scope & Visual QA
1. Move the playhead across representative checkpoints (A-roll face close-up, HLG/outdoor/indoor transitions, and high-contrast highlights) and call `capture_frame` (never modal `export_frame` in Premiere 26.5.3). Save captured PNGs into `02_analysis/qa_frames/`.
2. Run `virtual_scopes.py --frames_dir 02_analysis/qa_frames --output 02_analysis/qa_scopes.json`.
3. Verify that:
   - `p99_white` is `<= 95.0 IRE` and `p01_black` is `>= 5.0 IRE`.
   - `skin_luma_ire` sits naturally balanced (`42.0–72.0 IRE` depending on complexion/lighting) without orange/magenta clipping.
4. Visually inspect the captured frames or proof grid using multimodal vision. If clipping or color banding appears, adjust `Highlights`/`Whites`/`Blacks`/`Saturation` and re-verify.

