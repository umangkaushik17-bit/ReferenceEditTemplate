---
name: balancing-primary-color-and-skins
description: Normalizes exposure, neutralizes white balance color casts, protects skin-tone IRE levels, and matches B-roll clips to A-roll hero shots using OpenCV virtual scopes and Premiere Pro Lumetri Basic Correction. Trigger this skill before applying any creative LUT or stylized grade.
---

# Primary Color Balancing & Shot-Matching Skill

## When to Use This Skill
- Before applying any creative look or aesthetic grade in Premiere Pro.
- When A-roll talking-head clips and B-roll cutaways have mismatched lighting, exposure, or color temperature.
- When raw footage looks washed out (Log/Flat), underexposed, or has an indoor tungsten/outdoor blue cast.

## Step 1: Run Virtual Scopes Telemetry (Active Picture Only)
1. Export representative frames from each timeline clip (or point directly to clip frame folders in `02_analysis/clip_frames/`) and run:
   ```powershell
   python .agents/skills/balancing-primary-color-and-skins/scripts/virtual_scopes.py --frames_dir 02_analysis/clip_frames --output 02_analysis/color_telemetry.json --match_to <hero_clip_stem>
   ```
2. By default (`auto_crop_active=True`), `extract_active_region` automatically strips static black letterbox/pillarbox/windowbox bars before calculating IRE percentiles so black bars never drag `p01_black` or `p50_mid` down to zero. Pass `--no_crop_active` only when inspecting explicit full-frame matting plates.
3. Read `02_analysis/color_telemetry.json`:
   - `active_region`: verified cropped bounding box `[x, y, w, h]` vs `full_size`.
   - `luma_ire`: `p01_black`, `p25_shadow`, `p50_mid`, `p75_high`, `p99_white`, `dynamic_range`.
   - `rgb_parade_cast`: `r_bias`, `g_bias`, `b_bias` in neutral midtones.
   - `skin_metrics`: `skin_detected`, `skin_luma_ire` (`55-70 IRE`), YCrCb shifts.
   - `environment_metrics`: `mean_saturation_pct`, `green_fraction`, `sky_blue_fraction`, `warm_fraction`.
   - `recommended_primary_lumetri`: mathematically derived Pass 1 values (enforces highlight safety `exposure <= 0` whenever `p99_white > 94.0`).

## Step 2: Build Hero-Grouped Color Execution Plan (Token-Efficient Flash Batching)
Run `plan_premiere_color_batches.py` to cluster clips into `<= 5` lighting groups (auto-detecting Rec. 2100 HLG `arib-std-b67` clips) and generate `02_analysis/premiere_color_execution_plan.json`:
```powershell
python .agents/skills/balancing-primary-color-and-skins/scripts/plan_premiere_color_batches.py
```

## Step 3: Apply Pass 1 & Pass 2 via `batch_apply_effect` + `copy_effect_values`
Delegate Premiere MCP execution to a `flash` subagent:
1. Select raw footage tracks (`V1` and any `V2` footage/photo foregrounds, never `V3` cutouts or `V4` titles) and run `batch_apply_effect(effect_name="Lumetri Color", target="selected")`.
2. Tune ONLY the `4–5` lighting-group hero clips (`hero_presets` in `premiere_color_execution_plan.json`) using `set_effect_property`.
3. Propagate each hero's calibrated Basic Correction (`Exposure`, `Contrast`, `Highlights`, `Shadows`, `Whites`, `Blacks`, `Temperature`, `Tint`, `Saturation`) across matching clips in 1 call each using `copy_effect_values`.
