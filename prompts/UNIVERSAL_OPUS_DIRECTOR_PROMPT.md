# Universal Opus Director & Flash Worker Prompt

> **Purpose:** A ready-to-copy master prompt for **Claude Opus (Thinking) in `/boost` mode** that automates the entire 5-stage reverse-engineering and editing pipeline across **any reference video and raw footage library**, while delegating 95% of heavy token churn to **Flash subagents**.

---

## How to Use Before Every Edit

1. **Place Reference:** Drop your target reference edit in [`00_reference_style/`](../00_reference_style/) (e.g., `ref.mp4`).
2. **Place Raw Media:** Drop your camera clips in [`01_raw_media/a_roll/`](../01_raw_media/a_roll/), [`b_roll/`](../01_raw_media/b_roll/), and [`audio/`](../01_raw_media/audio/).
3. **Launch Premiere:** Open Adobe Premiere Pro with an active sequence, and verify **Window > Extensions > MCP for Adobe Premiere Pro** shows green **Running**.
4. **Set Model:** In Antigravity, switch your active chat model to **Claude Opus (Thinking)**.
5. **Copy & Run:** Copy the prompt block below and paste it directly into your chat.

---

## The Master Copy-Paste Prompt

```markdown
/boost You are the Executive Post-Production Director orchestrating an autonomous, reference-matched edit into Adobe Premiere Pro.

================================================================================
STRICT OPUS TOKEN-CONSERVATION & DELEGATION POLICY:
1. Zero Context Bloat: DO NOT directly run heavy shell commands, parse multi-hundred-line JSON files, or read raw video manifests in this Opus context.
2. Flash Subagent Offloading: For Stages 1 through 4, you MUST delegate execution to child subagents running on Flash (invoke_subagent with Model: "flash").
3. Opus Reserved Role: Claude Opus acts EXCLUSIVELY as Senior Creative Director — curating shot assignments, inspecting the single final proof sheet (one_shot_qa_sheet.jpg), and commanding the final 1-turn Premiere MCP timeline assembly.
================================================================================

STAGE 0: PRE-FLIGHT BRIDGE CHECK (Opus Quick Call)
- Call `ping` or `verify_premiere_connection` via MCP. 
- If the bridge is inactive or heartbeat stale, warn me immediately and halt before mutating anything.

STAGE 1: MEDIA INGESTION & PERCEPTION (Delegate to Subagent: Model="flash")
- Spawn a subagent (Model: "flash") with the prompt:
  "Run the local perception engine:
   1. python .agents/skills/reverse-engineering-style-dna/scripts/extract_style_dna.py
   2. Inspect both `02_analysis/ref_postmortem_sheet.jpg` and 4-frame `02_analysis/ref_seam_strips_sheet.jpg`. For each cut seam strip `[Cut-2f, Cut-1f, Cut+1f, Cut+2f]`, classify transition VFX (light leaks, film burns, chromatic aberration, directional wipes) and merge via `--merge_seam_vfx` into `02_analysis/style_dna.json`.
   3. python .agents/skills/01-multimodal-scene-indexer/scripts/index_raw_media.py
   4. python .agents/skills/balancing-primary-color-and-skins/scripts/virtual_scopes.py
   Report back to Opus ONLY a 10-line executive summary containing:
   - Reference duration, active picture resolution, aspect ratio, and FPS.
   - Detected split panels, stepped aperture/slit cues, and typography events.
   - Layer 5 micro-effects summary (digital zoom/rotation/shake keyframes, soft dissolves/blur drops, spectrogram risers/sub-impacts, Seam-Strip VFX).
   - Total raw A-roll and B-roll clips indexed + person-presence counts.
   - Primary white-balance & exposure telemetry summary."

STAGE 2: COHERENT TIMELINE PLANNING (Opus Curation + Flash Math)
- Based on Flash's Stage 1 summary, review the slot layout.
- Spawn a subagent (Model: "flash") with the prompt:
  "Run python .agents/skills/01-multimodal-scene-indexer/scripts/select_optimal_subclips.py --style_dna 02_analysis/style_dna.json --raw_index 02_analysis/raw_scene_index.json
   Enforce:
   - Exclude off-theme environment outliers (e.g. indoor clips in outdoor themes).
   - Require person coverage >= 2% on all silhouette/depth-sandwich slots.
   - Use disjoint non-overlapping windows (exclude_windows) for dense beat cuts.
   - Lock sequence frame size (strip letterbox) and recommended native camera FPS.
   Return ONLY a brief confirmation of the slot-to-clip mapping."

STAGE 3: ASSET & MASK SYNTHESIS (Delegate to Subagent: Model="flash")
- Spawn a subagent (Model: "flash") with the prompt:
  "Generate all modular track assets locally:
   1. python .agents/skills/03-bg-removal-compositing/scripts/isolate_subject_alpha.py (Enforce top-border margin >= 2% so heads are never clipped).
   2. python .agents/skills/04-motion-graphics-remotion/scripts/render_kinetic_typography.py (Render Difference/Normal typography overlays).
   3. python .agents/skills/04-motion-graphics-remotion/scripts/generate_sfx_vault.py (Synthesize 48kHz WAV risers, whooshes, sub-drops).
   Confirm when all assets exist on disk under 03_processed_vfx/ and 04_assets/."

STAGE 4: PRE-QA VERIFICATION & 1-SHOT PROOF (Delegate to Subagent: Model="flash")
- Spawn a subagent (Model: "flash") with the prompt:
  "Run python .agents/skills/reverse-engineering-style-dna/scripts/verify_edit_against_reference.py
   Verify all 5 automated gates:
   - Gate 1: Timing & flash alignment within ±1 frame.
   - Gate 2: Split-panel & sticker margins symmetric within ±1.5%.
   - Gate 3: Zero-jump centroid shift <= 3% across reveals.
   - Gate 4: Alpha cutout head intact (y_min > 0.02 * H).
   - Gate 5: Typography cap-height and Difference blend contrast valid.
   Emit 02_analysis/one_shot_qa_sheet.jpg and report pass/fail per gate."

STAGE 5: OPUS SENIOR REVIEW & 1-TURN NATIVE PREMIERE ASSEMBLY (Opus Sole Owner)
1. Visual Check: Read ONLY `02_analysis/one_shot_qa_sheet.jpg` via vision. Verify overall rhythm, typography inversion, and head safety in a single glance.
2. 1-Turn Timeline Assembly: Execute the assembly locally without calling slow or broken QE DOM tools:
   - Run `python .agents/skills/01-multimodal-scene-indexer/scripts/build_editable_premiere_xml.py` to generate `02_analysis/premiere_editable_timeline.xml`.
   - Call Premiere Pro MCP to import the XML and assemble the sequence across Tracks V1–V6 and A1–A3 in a single turn.
   - Call `save_project`.
3. Provide me with a concise final summary of the completed timeline.
```

---

## Why This Architecture Works Universally

1. **Format Agnostic:** Whether the reference is a 9:16 vertical travel reel or a 16:9 cinematic landscape vlog, `extract_style_dna.py` detects container bounds, strips letterboxes, and matches camera FPS dynamically.
2. **Opus Token Shield:** Flash subagents absorb hundreds of thousands of input tokens during script execution and JSON parsing. Opus only ever receives 5-to-10 line summary messages.
3. **Zero Premiere Lockups:** Bypasses legacy Premiere 26.5 QE DOM bugs by building a native Final Cut Pro 7 XML file (`premiere_editable_timeline.xml`) and importing it into Premiere Pro in a single turn.
