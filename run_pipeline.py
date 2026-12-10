"""Unified Hardware-Aware Video Editing Pipeline Orchestrator (Phase 4 CLI Entry Point).

1. Evaluates host hardware capabilities (RAM, CPU cores, CUDA/MPS/DML/QSV/D3D11VA) at startup.
2. When RAM < 16GB (or <= 4 cores) and no discrete CUDA/MPS GPU is available, prompts interactive
   users to enable Cloud Proxy Mode (transcoding 360p/16kHz proxies locally, running heavy Whisper +
   DeepLabV3 remotely, and rehydrating JSON manifests to local high-res 01_raw_media/ links).
3. Runs Style DNA extraction -> Raw Media Indexing (Local HW-accelerated OR Cloud Proxy) ->
   Coherent Subclip Planning -> Optional Raw-Linked FCP7 Premiere XML assembly.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

_ROOT_DIR = Path(__file__).resolve().parent
_INDEXER_DIR = _ROOT_DIR / ".agents" / "skills" / "01-multimodal-scene-indexer" / "scripts"
_STYLE_DIR = _ROOT_DIR / ".agents" / "skills" / "reverse-engineering-style-dna" / "scripts"
for _p in (str(_ROOT_DIR), str(_INDEXER_DIR), str(_STYLE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_proxy_orchestrator import run_cloud_proxy_analysis  # noqa: E402
from hardware_config import probe_system_profile, should_recommend_cloud_proxy  # noqa: E402


def select_execution_mode(
    requested_mode: str = "auto",
    profile: dict[str, Any] | None = None,
    endpoint_url: str | None = None,
    interactive: bool | None = None,
    input_fn: Callable[[str], str] = input,
) -> tuple[str, str]:
    """Choose 'local' or 'cloud' execution mode honoring resource profiling & prompt rules."""
    prof = profile or probe_system_profile()
    mode_norm = (requested_mode or "auto").strip().lower()
    if mode_norm == "cloud":
        return "cloud", "explicit_cloud_mode"
    if mode_norm == "local":
        return "local", "explicit_local_mode"

    recommend, reason = should_recommend_cloud_proxy(prof)
    if not recommend:
        return "local", f"capable_host ({reason})"

    is_tty = sys.stdin.isatty() if interactive is None else bool(interactive)
    if is_tty:
        try:
            ans = input_fn(
                f"[PROFILE] Low-resource hardware detected ({reason}).\n"
                "          Enable Cloud Proxy Mode (360p/16kHz upload -> local XML link)? [y/N]: "
            ).strip().lower()
        except EOFError:
            ans = "n"
        if ans in ("y", "yes"):
            if endpoint_url or os.environ.get("CLOUD_PROXY_ENDPOINT"):
                return "cloud", f"user_confirmed_cloud_proxy ({reason})"
            print("[WARN] No --endpoint / CLOUD_PROXY_ENDPOINT configured; falling back to local accelerated CPU/QSV mode.")
            return "local", "cloud_prompt_confirmed_but_missing_endpoint"
        return "local", "user_declined_cloud_proxy"

    return "local", f"non_interactive_auto_local ({reason})"


def _find_default_reference(ref_dir: str = "00_reference_style") -> str | None:
    p = Path(ref_dir)
    if not p.exists():
        return None
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
            return str(f)
    return None


def orchestrate_pipeline(
    raw_dir: str = "01_raw_media",
    analysis_dir: str = "02_analysis",
    ref_path: str | None = None,
    assets_dir: str = "04_assets",
    mode: str = "auto",
    endpoint_url: str | None = None,
    api_key: str | None = None,
    whisper_model: str = "base",
    scan_person: bool = True,
    force_person_scan: bool = False,
    transcribe_speech: bool = True,
    force_transcribe: bool = False,
    force_reindex: bool = False,
    build_xml: bool = True,
    non_interactive: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end hardware-routed perception, planning, and raw-linked XML generation."""
    t0 = time.perf_counter()
    prof = probe_system_profile()
    endpoint = endpoint_url or os.environ.get("CLOUD_PROXY_ENDPOINT")
    key = api_key or os.environ.get("CLOUD_PROXY_API_KEY")

    print(
        f"[HARDWARE] OS={prof['platform']} | CPU={prof['physical_cores']}c/{prof['cpu_count']}t "
        f"| RAM={prof['ram_total_gb']}GB | Torch={prof['torch_device']} | FFmpegHW={prof['ffmpeg_hwaccel']} "
        f"| Workers={prof['optimal_workers']} | Batch={prof['optimal_batch_size']}"
    )

    chosen_mode, mode_reason = select_execution_mode(
        requested_mode=mode,
        profile=prof,
        endpoint_url=endpoint,
        interactive=(not non_interactive) and sys.stdin.isatty(),
    )
    print(f"[MODE] Execution={chosen_mode} ({mode_reason})")

    if chosen_mode == "cloud" and not endpoint:
        raise SystemExit(
            "[ERROR] Cloud Proxy Mode requested without an endpoint. "
            "Pass --endpoint https://<your-runpod-or-modal-url>/analyze or set CLOUD_PROXY_ENDPOINT."
        )

    analysis_p = Path(analysis_dir)
    analysis_p.mkdir(parents=True, exist_ok=True)
    style_dna_out = analysis_p / "style_dna.json"

    ref_video = ref_path or _find_default_reference()
    if ref_video and Path(ref_video).exists():
        from extract_style_dna import extract_style_dna

        t_dna = time.perf_counter()
        extract_style_dna(ref_video, str(style_dna_out), assets_dir=assets_dir)
        print(f"[STAGE 1A] Style DNA extracted in {time.perf_counter() - t_dna:.2f}s -> {style_dna_out}")

    t_idx = time.perf_counter()
    dna_arg = str(style_dna_out) if style_dna_out.exists() else None
    if chosen_mode == "cloud":
        assert endpoint is not None
        manifest, transcripts = run_cloud_proxy_analysis(
            endpoint_url=endpoint,
            raw_dir=raw_dir,
            analysis_dir=analysis_dir,
            style_dna_path=dna_arg,
            whisper_model=whisper_model,
            scan_person=scan_person or force_person_scan,
            transcribe_speech=transcribe_speech,
            api_key=key,
        )
    else:
        from index_raw_media import index_raw_media

        manifest, transcripts = index_raw_media(
            raw_dir=raw_dir,
            analysis_dir=analysis_dir,
            scan_person=scan_person,
            transcribe_speech=transcribe_speech,
            whisper_model=whisper_model,
            force_reindex=force_reindex,
            style_dna_path=dna_arg,
            force_person_scan=force_person_scan,
            force_transcribe=force_transcribe,
        )
    print(f"[STAGE 1B] Indexed {manifest.get('total_clips', 0)} clips ({len(transcripts)} transcripts) in {time.perf_counter() - t_idx:.2f}s")

    plan_out_info: dict[str, Any] = {}
    if style_dna_out.exists() and (analysis_p / "raw_scene_index.json").exists():
        from select_optimal_subclips import build_optimal_timeline_plan

        opt, plan = build_optimal_timeline_plan(
            style_dna_path=str(style_dna_out),
            raw_index_path=str(analysis_p / "raw_scene_index.json"),
            output_subclips_path=str(analysis_p / "optimal_subclips.json"),
            output_plan_path=str(analysis_p / "timeline_plan.json"),
        )
        plan_out_info = {
            "segments": len(plan.get("timeline_segments", [])),
            "subclips": len(opt.get("optimized_subclips", [])),
        }
        print(f"[STAGE 2] Planned {plan_out_info['segments']} segments -> {analysis_p / 'timeline_plan.json'}")

        if build_xml:
            from build_editable_premiere_xml import build_editable_fcp7_xml

            xml_res = build_editable_fcp7_xml(
                plan_path=str(analysis_p / "timeline_plan.json"),
                style_dna_path=str(style_dna_out),
                raw_index_path=str(analysis_p / "raw_scene_index.json"),
                out_xml_path=str(analysis_p / "premiere_editable_timeline.xml"),
            )
            plan_out_info["xml"] = xml_res
            print(f"[STAGE 3] Built Raw-Linked Premiere XML -> {analysis_p / 'premiere_editable_timeline.xml'}")

    return {
        "hardware_profile": prof,
        "execution_mode": chosen_mode,
        "mode_reason": mode_reason,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "raw_scene_index": manifest,
        "plan_summary": plan_out_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hardware-Aware Video Analysis & Cloud Proxy Orchestrator.")
    parser.add_argument("--raw_dir", default="01_raw_media", help="Raw media root directory")
    parser.add_argument("--analysis_dir", default="02_analysis", help="Output analysis manifests directory")
    parser.add_argument("--ref", "--reference", dest="ref", default=None, help="Optional reference video path")
    parser.add_argument("--assets_dir", default="04_assets", help="Assets directory")
    parser.add_argument("--mode", choices=["auto", "local", "cloud"], default="auto", help="Execution mode (auto prompts if RAM < 16GB and no GPU)")
    parser.add_argument("--endpoint", default=None, help="Cloud Proxy GPU endpoint URL (or env CLOUD_PROXY_ENDPOINT)")
    parser.add_argument("--api_key", default=None, help="Optional Bearer token for cloud endpoint (or env CLOUD_PROXY_API_KEY)")
    parser.add_argument("--whisper_model", default="base", help="Whisper model size (tiny, base, small, large-v3)")
    parser.add_argument("--no_person_scan", action="store_true", help="Skip DeepLabV3 person scan")
    parser.add_argument("--force_person_scan", action="store_true", help="Force DeepLabV3 person scan regardless of style_dna")
    parser.add_argument("--no_transcribe", action="store_true", help="Skip Whisper ASR transcription")
    parser.add_argument("--force_transcribe", action="store_true", help="Bypass VAD energy gate and force Whisper transcription")
    parser.add_argument("--force_reindex", action="store_true", help="Ignore cached raw_scene_index entries")
    parser.add_argument("--no_xml", action="store_true", help="Skip Premiere XML generation")
    parser.add_argument("--non_interactive", action="store_true", help="Never wait on stdin prompts")
    args = parser.parse_args()

    res = orchestrate_pipeline(
        raw_dir=args.raw_dir,
        analysis_dir=args.analysis_dir,
        ref_path=args.ref,
        assets_dir=args.assets_dir,
        mode=args.mode,
        endpoint_url=args.endpoint,
        api_key=args.api_key,
        whisper_model=args.whisper_model,
        scan_person=not args.no_person_scan,
        force_person_scan=args.force_person_scan,
        transcribe_speech=not args.no_transcribe,
        force_transcribe=args.force_transcribe,
        force_reindex=args.force_reindex,
        build_xml=not args.no_xml,
        non_interactive=args.non_interactive,
    )
    print(f"[OK] Pipeline finished in {res['elapsed_sec']}s (mode={res['execution_mode']})")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
