"""Token-Efficient Premiere Pro Color Batch Planner (v4.0).

Reads `02_analysis/color_group_manifest.json`, `02_analysis/color_telemetry.json`, and
`02_analysis/style_dna.json` and produces `02_analysis/premiere_color_execution_plan.json`
designed for Flash subagent execution via Premiere Pro MCP:
  1. `batch_apply_targets`: Targets only raw V1/V2 footage clips (skips V3 cutouts & V4 titles).
  2. `hero_presets`: Computes calibrated Pass 1/2 Lumetri sliders for <= 5 lighting-group heroes,
     handling Rec. 2100 HLG (`arib-std-b67`) base exposure/highlight headroom automatically.
  3. `copy_pairs`: Maps each hero to all matching group clips for 1-call `copy_effect_values`.
  4. `pass3_creative`: Emits Creative (`Faded Film`, `Sharpen`, `Vibrance`) & Vignette (`Amount`)
     settings (or starter Adjustment Layer parameters) with skin-protection dampening.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _lookup_telemetry(clip_entry: dict[str, Any], telemetry: dict[str, Any]) -> dict[str, Any]:
    name = str(clip_entry.get("name", ""))
    stem = Path(name).stem
    for cand in (name, stem, f"slot_{int(clip_entry.get('slot_id', 0)):02d}", stem.lower()):
        if cand in telemetry:
            return telemetry[cand]
    for k, v in telemetry.items():
        if stem and (stem in k or k in stem):
            return v
    return {}


def _compute_hero_lumetri(hero_clip: dict[str, Any], tel: dict[str, Any], style_dna: dict[str, Any]) -> dict[str, Any]:
    lu = tel.get("luma_ire", {})
    cast = tel.get("rgb_parade_cast", {})
    sk = tel.get("skin_metrics", {})
    rec = tel.get("recommended_primary_lumetri", {})
    match = tel.get("match_delta_to_hero", {}).get("direct_lumetri_to_match_hero", {})

    ct = str(hero_clip.get("color_transfer", "bt709")).lower()
    p01 = float(lu.get("p01_black", 5.0))
    p50 = float(lu.get("p50_mid", 50.0))
    p99 = float(lu.get("p99_white", 85.0))
    skin_detected = bool(sk.get("skin_detected", False))

    if ct == "arib-std-b67":
        # Rec. 2100 HLG clips render ~2.5 EV bright on Rec. 709 Premiere sequences
        exposure = round(-2.60 + max(-0.35, min(0.35, (52.0 - p50) * 0.025)), 2)
        contrast = -42
        highlights = -55 if p99 > 90.0 else -38
        whites = -32 if p99 > 90.0 else -18
        shadows = 22 if p50 < 48.0 else 10
        blacks = -10 if p01 > 7.5 else -4
    else:
        exposure = float(match.get("exposure", rec.get("exposure", 0.0)))
        # Clamp exposure safely per color-grading-invariants.md
        if p99 > 94.0:
            exposure = min(0.0, exposure)
        else:
            exposure = max(-0.6, min(0.45, exposure))
        contrast = int(max(-15, min(15, match.get("contrast", rec.get("contrast", 0)))))
        highlights = int(max(-45, min(10, match.get("highlights", rec.get("highlights", 0)))))
        if p99 > 88.0:
            highlights = min(highlights, -12)
        whites = -10 if p99 > 90.0 else int(max(-20, min(10, rec.get("whites", 0))))
        shadows = int(max(-15, min(25, match.get("shadows", rec.get("shadows", 6 if p50 < 48.0 else 0)))))
        blacks = int(max(-8, min(10, rec.get("blacks", 6 if p01 < 4.5 else 0))))

    r_bias = float(cast.get("r_bias", 0.0))
    b_bias = float(cast.get("b_bias", 0.0))
    raw_temp = int(match.get("temperature", rec.get("temperature", 0)))
    if skin_detected and ct != "arib-std-b67":
        raw_temp = max(-8, min(8, raw_temp))
    elif ct == "arib-std-b67":
        raw_temp = max(-10, min(22, int(round((2.5 - (r_bias - b_bias) * 0.5) * 4.0))))

    raw_tint = int(max(-6, min(6, match.get("tint", rec.get("tint", 0)))))
    raw_sat = int(max(88, min(112 if skin_detected else 118, match.get("saturation", rec.get("saturation", 100)))))

    return {
        "Exposure": round(exposure, 2),
        "Contrast": contrast,
        "Highlights": highlights,
        "Shadows": shadows,
        "Whites": whites,
        "Blacks": blacks,
        "Temperature": raw_temp,
        "Tint": raw_tint,
        "Saturation": raw_sat,
    }


def build_premiere_color_execution_plan(
    manifest_path: str = "02_analysis/color_group_manifest.json",
    telemetry_path: str = "02_analysis/color_telemetry.json",
    style_dna_path: str = "02_analysis/style_dna.json",
    out_path: str = "02_analysis/premiere_color_execution_plan.json",
) -> dict[str, Any]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    telemetry = json.loads(Path(telemetry_path).read_text(encoding="utf-8")) if Path(telemetry_path).exists() else {}
    style_dna = json.loads(Path(style_dna_path).read_text(encoding="utf-8")) if Path(style_dna_path).exists() else {}

    clips = manifest.get("clips", [])
    by_group: dict[str, list[dict[str, Any]]] = {}
    for cl in clips:
        gid = str(cl.get("lighting_group_id", "default"))
        by_group.setdefault(gid, []).append(cl)

    hero_presets: list[dict[str, Any]] = []
    copy_pairs: list[dict[str, Any]] = []
    total_slider_calls = 0

    for gid, members in sorted(by_group.items()):
        hero = next((m for m in members if m.get("is_hero_color_anchor")), members[0])
        tel = _lookup_telemetry(hero, telemetry)
        sliders = _compute_hero_lumetri(hero, tel, style_dna)
        non_default_sliders = {
            k: v for k, v in sliders.items()
            if (abs(float(v) - 100.0) > 1e-4 if k == "Saturation" else abs(float(v)) > 1e-4)
        }
        total_slider_calls += len(non_default_sliders)
        followers = [m for m in members if m is not hero]
        hero_presets.append(
            {
                "lighting_group_id": gid,
                "hero_slot_id": hero["slot_id"],
                "hero_clip_name": hero["name"],
                "hero_track": hero.get("track", "V1"),
                "color_transfer": hero.get("color_transfer", "bt709"),
                "member_count": len(members),
                "lumetri_basic_correction": non_default_sliders,
            }
        )
        if followers:
            total_slider_calls += len(followers)  # 1 copy_effect_values call each
            copy_pairs.append(
                {
                    "lighting_group_id": gid,
                    "source_slot_id": hero["slot_id"],
                    "source_clip_name": hero["name"],
                    "target_slots": [
                        {
                            "slot_id": f["slot_id"],
                            "clip_name": f["name"],
                            "track": f.get("track", "V1"),
                        }
                        for f in followers
                    ],
                }
            )

    dna_matrix = style_dna.get("layer_3_aesthetic_typography_and_color", {}).get("lumetri_matrix", {})
    pass3_creative = {
        "Faded Film": int(max(0, min(8, dna_matrix.get("faded_film", 4)))),
        "Sharpen": int(max(0, min(20, dna_matrix.get("sharpen", 12)))),
        "Vibrance": int(max(-10, min(12, dna_matrix.get("vibrance", 5)))),
        "Amount": round(max(-0.85, min(0.0, float(dna_matrix.get("vignette_amount", -0.65)) * 0.65)), 2),
    }
    # Add Pass 3 hero settings + follower copy efficiency estimate
    total_slider_calls += len(hero_presets) * len(pass3_creative) + sum(len(cp["target_slots"]) for cp in copy_pairs)
    naive_calls = max(1, len(clips) * 13)

    plan_out = {
        "schema_version": "4.0",
        "batch_apply_targets": {
            "tool": "batch_apply_effect",
            "effect_name": "Lumetri Color",
            "target_tracks": ["V1", "V2_raw_footage_only"],
            "exclude_tracks": ["V3_cutouts", "V4_titles"],
        },
        "hero_presets": hero_presets,
        "copy_pairs": copy_pairs,
        "pass3_creative": {
            "preferred_mode": "starter_template_adjustment_layer_V4_if_present_else_hero_creative_vignette",
            "creative_and_vignette_sliders": pass3_creative,
        },
        "qa_gate": {
            "tool": "capture_frame",
            "command": "python .agents/skills/balancing-primary-color-and-skins/scripts/virtual_scopes.py --frames_dir 02_analysis/qa_frames --output 02_analysis/qa_scopes.json",
            "invariants": {"min_p01_ire": 5.0, "max_p99_ire": 95.0},
        },
        "efficiency_summary": {
            "total_clips": len(clips),
            "hero_groups": len(hero_presets),
            "estimated_mcp_calls_grouped": total_slider_calls,
            "estimated_mcp_calls_naive": naive_calls,
            "call_reduction_pct": round((1.0 - (total_slider_calls / naive_calls)) * 100.0, 1),
        },
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(plan_out, indent=2), encoding="utf-8")
    return plan_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hero-grouped Premiere Lumetri batch plan.")
    parser.add_argument("--manifest", default="02_analysis/color_group_manifest.json")
    parser.add_argument("--telemetry", default="02_analysis/color_telemetry.json")
    parser.add_argument("--style_dna", default="02_analysis/style_dna.json")
    parser.add_argument("--out", default="02_analysis/premiere_color_execution_plan.json")
    args = parser.parse_args()

    res = build_premiere_color_execution_plan(args.manifest, args.telemetry, args.style_dna, args.out)
    eff = res["efficiency_summary"]
    print(
        f"[OK] Planned {eff['hero_groups']} lighting heroes across {eff['total_clips']} clips "
        f"({eff['estimated_mcp_calls_grouped']} vs {eff['estimated_mcp_calls_naive']} naive calls, "
        f"-{eff['call_reduction_pct']}%) -> {args.out}"
    )


if __name__ == "__main__":
    main()
