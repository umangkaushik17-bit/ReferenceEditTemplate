---
name: multimodal-scene-indexer
description: Indexes raw media files in 01_raw_media/ into frame-accurate scene manifests, word-level speech transcripts with silence detection (>0.35s), and optimizes peak cinematic sub-clip moments via computer vision (camera stability, focus/sharpness, composition, exposure) before editing in Premiere Pro.
---

# Multimodal Scene Indexer & Subclip Planner (v2.0)

Generates verified perception manifests across **both** `01_raw_media/a_roll/` and `01_raw_media/b_roll/` before touching the Premiere Pro timeline.

## Step 1 — Index Raw Media (`index_raw_media.py` or `run_pipeline.py`)
```powershell
python .agents/skills/01-multimodal-scene-indexer/scripts/index_raw_media.py --raw_dir 01_raw_media --analysis_dir 02_analysis --style_dna 02_analysis/style_dna.json
# Or run unified hardware-routed / Cloud Proxy orchestrator:
python run_pipeline.py --mode auto --non_interactive
```
Outputs `02_analysis/raw_scene_index.json` and `02_analysis/raw_transcript_words.json`:
- Probes true camera resolution, `aspect_ratio`, `color_transfer`, and authoritative **`fps`** (`recommended_sequence_fps`, e.g., `60fps`) concurrently across `max(1, cpu_count - 2)` workers.
- Routes decode & PyTorch compute dynamically via [`hardware_config.py`](file:///c:/Users/shres/Desktop/New%20folder%20(4)/hardware_config.py) (`cuda` / `mps` / `dml` / `qsv` / `d3d11va` / CPU fallback).
- Computes active-picture virtual scopes (`virtual_scopes.analyze_video_file_scopes`) and `environment` tags (`outdoor_green_landscape`, `outdoor_scenic`, `indoor_or_enclosed`, `green_fraction`) to catch dark/interior visual mismatches.
- **Context-Aware Batched DeepLabV3:** Checks `style_dna.json` first and skips DeepLabV3 unless cutouts, `mask_transitions`, or `is_depth_sandwich` are required; when active, stacks sample frames (`[N, 3, H, W]`) into a single tensor batch per clip across both `a_roll` and `b_roll`.
- **Single-Pass VAD + Silence Gate:** Runs one FFmpeg `-vn` pass computing `silencedetect` (`> 0.35s`) plus `webrtcvad`/energy speech likelihood so music, wind noise, and silent clips bypass `faster-whisper` automatically (override with `--force_transcribe` or skip with `--no_transcribe`).

## Step 2 — Optimize Subclips & Synthesize Timeline Plan (`select_optimal_subclips.py`)
```powershell
python .agents/skills/01-multimodal-scene-indexer/scripts/select_optimal_subclips.py --style_dna 02_analysis/style_dna.json --raw_index 02_analysis/raw_scene_index.json --output 02_analysis/optimal_subclips.json --out_plan 02_analysis/timeline_plan.json
```
- **Visual Theme Filter:** Automatically excludes off-theme indoor/enclosed shots when `style_dna.json` specifies `outdoor_scene_consistency_required: true`.
- **Subject Verification Gate:** Slots tagged with `mask_transitions` (`require_person: true`) exclusively select windows verified by DeepLabV3 to contain `>= 2.0%` foreground human subject coverage (preventing empty-grass masks).
- **Adaptive Micro-Cut & Disjoint Reuse:** Scales optical-flow + Laplacian + composition + exposure sampling up to `>= 10 fps` for fast `< 0.6s` beat cuts and enforces non-overlapping `exclude_windows` whenever clips are reused across rapid beat montages.
- Emits both `02_analysis/optimal_subclips.json` and pre-flight `02_analysis/timeline_plan.json` (`4.0-hybrid-raw` with raw-linked handles, `lighting_group_id` clustering, `motion_plan`, and native `recommended_sequence_fps`).

## Step 3 — Build Native Hybrid Editable Premiere XML (`build_editable_premiere_xml.py`)
```powershell
python .agents/skills/01-multimodal-scene-indexer/scripts/build_editable_premiere_xml.py --plan 02_analysis/timeline_plan.json --style_dna 02_analysis/style_dna.json --raw_index 02_analysis/raw_scene_index.json --out 02_analysis/premiere_editable_timeline.xml
```
- Links `V1`/`V2` and `A1` directly to original `01_raw_media/` files (full source handles, `cover_no_stretch` scale, native `Basic Motion` photo zooms, `fit_blur_dual_layer` wide-photo blurred backgrounds, `Opacity` fades, muted-by-default `A1` camera audio, and uncut `A3` music with XML fade keyframes).
- Emits companion `02_analysis/color_group_manifest.json` (and `mogrt_placement_manifest.json` when `.mogrt` files exist).
