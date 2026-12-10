"""Multimodal Raw Media, Word-Level ASR Transcript & Subject Indexer (v3.0).

Indexes a_roll, b_roll, and audio media into 02_analysis/raw_scene_index.json and
02_analysis/raw_transcript_words.json with:
- Device-agnostic hardware routing via `hardware_config.py` (CUDA / MPS / DirectML / QSV / D3D11VA / CPU)
- Concurrent clip worker pool (`ThreadPoolExecutor`, `max_workers = max(1, os.cpu_count() - 2)`)
- Single-pass FFmpeg silencedetect (>0.35s) + Audio Energy / `webrtcvad` speech-likelihood gating
  (skips `faster-whisper` automatically on music beds, wind noise, or ambient non-speech clips)
- Context-aware PyTorch DeepLabV3 triggering (reads `style_dna.json`; skips person segmentation
  unless template uses cutouts, `mask_transitions`, or `is_depth_sandwich`)
- Batched PyTorch `[N, 3, H, W]` `torch.stack` inference (zero single-frame `unsqueeze(0)` loops)
- Authoritative rational/VFR-aware stream FPS, resolution, and color_transfer probing
- Active-picture virtual scopes, environment tags, and 32-D semantic shot descriptors.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any

import cv2
import numpy as np

# Ensure workspace root and virtual_scopes helper directory are importable
_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[3]
_SCOPES_DIR = _SCRIPTS_DIR.parents[1] / "balancing-primary-color-and-skins" / "scripts"
for _p in (str(_REPO_ROOT), str(_SCOPES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hardware_config import (  # noqa: E402
    get_ffmpeg_hwaccel,
    get_optimal_batch_size,
    get_optimal_worker_count,
    resolve_torch_device,
)
from virtual_scopes import (  # noqa: E402
    analyze_frame_scopes,
    analyze_shot_semantics,
    analyze_video_file_scopes,
    fast_sample_keyframes,
    probe_video_stream_info,
)

try:
    import webrtcvad  # type: ignore
except ImportError:
    webrtcvad = None

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
MEDIA_EXTS = VIDEO_EXTS + IMAGE_EXTS
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".aac", ".flac")
FILLER_WORDS = {"um", "uh", "erm", "er", "ah", "hmm", "uhh", "umm"}

_MODEL_LOCK = threading.Lock()
_WHISPER_LOCK = threading.Lock()
_DEEPLAB_BUNDLE: tuple[Any, Any, str, Any] | None = None
_WHISPER_BUNDLE: tuple[Any, str] | None = None


def style_requires_person_segmentation(style_dna_path: str | Path | None = None) -> tuple[bool, str]:
    """Check `style_dna.json` to decide whether DeepLabV3 person segmentation is actually required."""
    if not style_dna_path:
        return True, "no_style_dna_path_default_scan"
    p = Path(style_dna_path)
    if not p.exists():
        return True, "style_dna_missing_default_scan"
    try:
        dna = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return True, f"style_dna_parse_error ({exc})"

    layer1 = dna.get("layer_1_temporal_grammar", {}) or {}
    layer3 = dna.get("layer_3_aesthetic_typography_and_color", {}) or {}
    typo = layer3.get("typography", {}) or {}
    slots = dna.get("layer_4_narrative_slots", []) or []

    if (
        dna.get("requires_subject_cutouts")
        or dna.get("is_depth_sandwich")
        or layer1.get("requires_subject_cutouts")
        or layer1.get("is_depth_sandwich")
        or layer1.get("depth_sandwich_events")
    ):
        return True, "style_dna_explicit_cutout_or_depth_sandwich"

    if layer1.get("mask_transitions"):
        return True, "mask_transitions_present"

    for st in layer1.get("strobe_and_blink_schedules", []) or []:
        st_type = str(st.get("type", "")).lower()
        st_reg = str(st.get("region", "")).lower()
        if "cutout" in st_type or "subject" in st_reg:
            return True, "cutout_strobe_present"

    for sl in slots:
        if (
            sl.get("mask_transitions")
            or sl.get("is_depth_sandwich")
            or sl.get("requires_cutout")
            or sl.get("require_person")
        ):
            return True, "slot_requires_person_or_mask"

    for ev in typo.get("events", []) or []:
        if ev.get("is_depth_sandwich") or ev.get("depth_sandwich") or ev.get("requires_cutout"):
            return True, "typography_depth_sandwich"

    return False, "style_dna_no_cutouts_masks_or_depth_sandwich"


def _get_deeplab_person_model() -> tuple[Any, Any, str, Any] | None:
    """Thread-safe lazy loader for torchvision DeepLabV3 MobileNetV3-Large on best hardware device."""
    global _DEEPLAB_BUNDLE
    if _DEEPLAB_BUNDLE is not None:
        return _DEEPLAB_BUNDLE
    with _MODEL_LOCK:
        if _DEEPLAB_BUNDLE is not None:
            return _DEEPLAB_BUNDLE
        try:
            from torchvision.models.segmentation import (
                DeepLabV3_MobileNet_V3_Large_Weights,
                deeplabv3_mobilenet_v3_large,
            )

            dev_name, device = resolve_torch_device()
            weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
            model = deeplabv3_mobilenet_v3_large(weights=weights)
            if device is not None:
                model = model.to(device)
            model.eval()
            _DEEPLAB_BUNDLE = (model, weights.transforms(), dev_name, device)
            return _DEEPLAB_BUNDLE
        except Exception as exc:
            print(f"[WARN] DeepLabV3 person detector unavailable ({exc}); skipping AI person detection.")
            return None


def _get_whisper_model(model_size: str = "base") -> tuple[Any, str] | None:
    """Thread-safe lazy loader for faster-whisper ASR model (float16 CUDA / int8 CPU)."""
    global _WHISPER_BUNDLE
    if _WHISPER_BUNDLE is not None:
        return _WHISPER_BUNDLE
    with _MODEL_LOCK:
        if _WHISPER_BUNDLE is not None:
            return _WHISPER_BUNDLE
        try:
            from faster_whisper import WhisperModel

            dev_name, _ = resolve_torch_device()
            whisper_dev = "cuda" if dev_name == "cuda" else "cpu"
            compute_type = "float16" if whisper_dev == "cuda" else "int8"
            cpu_threads = max(2, min(12, os.cpu_count() or 4))
            try:
                model = WhisperModel(
                    model_size,
                    device=whisper_dev,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                    local_files_only=True,
                )
            except Exception:
                model = WhisperModel(
                    model_size,
                    device=whisper_dev,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                )
            _WHISPER_BUNDLE = (model, f"{whisper_dev}:{compute_type}")
            return _WHISPER_BUNDLE
        except Exception as exc:
            print(f"[INFO] faster-whisper ASR not active ({exc}); using FFmpeg silence + acoustic VAD.")
            return None


def _probe_media_info(path: str) -> dict[str, Any]:
    """Probe resolution, authoritative frame rate, VFR status, color_transfer, audio presence, and duration."""
    info = probe_video_stream_info(path)
    width = info["width"]
    height = info["height"]
    return {
        "duration": info["duration"],
        "width": width,
        "height": height,
        "fps": info["fps"],
        "is_vfr": info["is_vfr"],
        "aspect_ratio": round(width / max(1, height), 3) if height else 0.0,
        "has_audio": info["has_audio"],
        "pix_fmt": info.get("pix_fmt", ""),
        "color_transfer": info.get("color_transfer", "bt709"),
        "_probe_meta": info,
    }


def _assess_speech_likelihood_from_chunks(
    total_frames: int,
    vad_speech_frames: int,
    sum_sq: float,
    total_samples: int,
    peak_abs: int,
    fft_voice_ratios: list[float],
    rms_blocks: list[float],
    active_speech_dur: float,
) -> dict[str, Any]:
    """Evaluate volume + webrtcvad + voice-band modulation to filter silence, wind, and pure music."""
    mean_rms = float(np.sqrt(sum_sq / max(1, total_samples)) / 32768.0)
    peak_norm = float(peak_abs / 32768.0)
    mean_dbfs = round(20.0 * float(np.log10(max(mean_rms, 1e-6))), 2)
    peak_dbfs = round(20.0 * float(np.log10(max(peak_norm, 1e-6))), 2)

    speech_ratio = float(vad_speech_frames / max(1, total_frames))
    speech_dur_est = round(vad_speech_frames * 0.03, 3)
    voice_band_ratio = round(float(np.mean(fft_voice_ratios)) if fft_voice_ratios else 0.0, 3)

    # Syllable modulation depth: continuous drone wind or wall-to-wall compressed music has flat RMS envelope
    rms_cv = 0.0
    if len(rms_blocks) >= 6:
        arr = np.array(rms_blocks, dtype=np.float32)
        rms_cv = round(float(np.std(arr) / max(1e-6, float(np.mean(arr)))), 3)

    vad_engine = "webrtcvad_aggr2" if webrtcvad is not None else "spectral_energy_vad"

    if total_samples == 0 or peak_dbfs < -38.0 or mean_dbfs < -52.0:
        return {
            "should_transcribe": False,
            "reason": "below_volume_threshold",
            "vad_engine": vad_engine,
            "speech_ratio": round(speech_ratio, 3),
            "speech_est_sec": speech_dur_est,
            "mean_dbfs": mean_dbfs,
            "peak_dbfs": peak_dbfs,
            "voice_band_ratio": voice_band_ratio,
            "rms_cv": rms_cv,
        }

    if active_speech_dur < 0.25 or speech_dur_est < 0.30 or speech_ratio < 0.11:
        return {
            "should_transcribe": False,
            "reason": "insufficient_vad_speech",
            "vad_engine": vad_engine,
            "speech_ratio": round(speech_ratio, 3),
            "speech_est_sec": speech_dur_est,
            "mean_dbfs": mean_dbfs,
            "peak_dbfs": peak_dbfs,
            "voice_band_ratio": voice_band_ratio,
            "rms_cv": rms_cv,
        }

    # Sub-bass wind rumble check (<280 Hz dominates spectrum)
    if voice_band_ratio < 0.20:
        return {
            "should_transcribe": False,
            "reason": "wind_or_low_freq_noise",
            "vad_engine": vad_engine,
            "speech_ratio": round(speech_ratio, 3),
            "speech_est_sec": speech_dur_est,
            "mean_dbfs": mean_dbfs,
            "peak_dbfs": peak_dbfs,
            "voice_band_ratio": voice_band_ratio,
            "rms_cv": rms_cv,
        }

    # Dense wall-to-wall pad/drone music check (no natural speech syllable amplitude modulation)
    if len(rms_blocks) >= 15 and rms_cv < 0.08:
        return {
            "should_transcribe": False,
            "reason": "steady_non_speech_audio",
            "vad_engine": vad_engine,
            "speech_ratio": round(speech_ratio, 3),
            "speech_est_sec": speech_dur_est,
            "mean_dbfs": mean_dbfs,
            "peak_dbfs": peak_dbfs,
            "voice_band_ratio": voice_band_ratio,
            "rms_cv": rms_cv,
        }

    return {
        "should_transcribe": True,
        "reason": "speech_likelihood_high",
        "vad_engine": vad_engine,
        "speech_ratio": round(speech_ratio, 3),
        "speech_est_sec": speech_dur_est,
        "mean_dbfs": mean_dbfs,
        "peak_dbfs": peak_dbfs,
        "voice_band_ratio": voice_band_ratio,
        "rms_cv": rms_cv,
    }


def _analyze_audio_vad_and_silences(path: str, total_dur: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ONE FFmpeg -vn pass performing silencedetect AND streaming 16kHz mono PCM for VAD energy gating."""
    chunk_samples = 480  # 30ms @ 16000Hz (exact webrtcvad frame size)
    chunk_bytes = chunk_samples * 2
    max_vad_chunks = 3000  # Inspect up to 90s of audio for VAD without buffering large files

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-vn",
        "-i",
        path,
        "-af",
        "silencedetect=noise=-35dB:d=0.35",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    vad = webrtcvad.Vad(2) if webrtcvad is not None else None
    total_frames = 0
    vad_speech_frames = 0
    sum_sq = 0.0
    total_samples = 0
    peak_abs = 0
    fft_voice_ratios: list[float] = []
    rms_blocks: list[float] = []
    block_accum: list[float] = []

    try:
        assert proc.stdout is not None
        leftover = b""
        while True:
            raw = proc.stdout.read(chunk_bytes * 8)
            if not raw:
                break
            data = leftover + raw
            n_full = len(data) // chunk_bytes
            leftover = data[n_full * chunk_bytes :]
            for i in range(n_full):
                if total_frames >= max_vad_chunks:
                    continue
                frame_b = data[i * chunk_bytes : (i + 1) * chunk_bytes]
                arr = np.frombuffer(frame_b, dtype=np.int16)
                arr_f = arr.astype(np.float32)
                frame_peak = int(np.max(np.abs(arr))) if arr.size else 0
                if frame_peak > peak_abs:
                    peak_abs = frame_peak
                sum_sq += float(np.sum(arr_f * arr_f))
                total_samples += arr.size
                total_frames += 1

                frame_rms = float(np.sqrt(np.mean(arr_f * arr_f)) / 32768.0) if arr.size else 0.0
                block_accum.append(frame_rms)
                if len(block_accum) >= 3:  # ~90ms syllable block
                    rms_blocks.append(float(np.mean(block_accum)))
                    block_accum.clear()

                is_active = False
                if vad is not None:
                    try:
                        is_active = bool(vad.is_speech(frame_b, 16000))
                    except Exception:
                        is_active = frame_rms >= 0.015
                else:
                    is_active = frame_rms >= 0.015

                # Spectral voice-band (300-3400Hz) check on every 10th active chunk
                if is_active:
                    vad_speech_frames += 1
                    if len(fft_voice_ratios) < 64 and (total_frames % 5 == 1):
                        win = arr_f * np.hanning(len(arr_f))
                        spec = np.abs(np.fft.rfft(win)) ** 2
                        freqs = np.fft.rfftfreq(len(win), d=1.0 / 16000.0)
                        tot_e = float(np.sum(spec)) + 1e-9
                        voice_e = float(np.sum(spec[(freqs >= 300.0) & (freqs <= 3400.0)]))
                        fft_voice_ratios.append(voice_e / tot_e)

        proc.stdout.close()
        stderr_txt = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    starts = [float(x) for x in re.findall(r"silence_start: ([0-9.]+)", stderr_txt)]
    ends = [float(x) for x in re.findall(r"silence_end: ([0-9.]+)", stderr_txt)]

    speech_segments: list[dict[str, Any]] = []
    cur_t = 0.0
    for i, s_t in enumerate(starts):
        if s_t > cur_t + 0.1:
            speech_segments.append({"start": round(cur_t, 3), "end": round(s_t, 3), "type": "speech"})
        e_t = ends[i] if i < len(ends) else total_dur
        if e_t > s_t:
            speech_segments.append(
                {
                    "start": round(s_t, 3),
                    "end": round(e_t, 3),
                    "type": "silence_cut_candidate",
                    "duration": round(e_t - s_t, 3),
                }
            )
        cur_t = e_t
    if total_dur > cur_t + 0.1:
        speech_segments.append({"start": round(cur_t, 3), "end": round(total_dur, 3), "type": "speech"})

    active_speech_dur = sum(
        float(s["end"]) - float(s["start"]) for s in speech_segments if s.get("type") == "speech"
    )
    vad_gate = _assess_speech_likelihood_from_chunks(
        total_frames=total_frames,
        vad_speech_frames=vad_speech_frames,
        sum_sq=sum_sq,
        total_samples=total_samples,
        peak_abs=peak_abs,
        fft_voice_ratios=fft_voice_ratios,
        rms_blocks=rms_blocks,
        active_speech_dur=active_speech_dur,
    )
    return speech_segments, vad_gate


def _detect_silences(path: str, total_dur: float) -> list[dict[str, Any]]:
    """Backwards-compatible helper returning FFmpeg silence/speech timeline."""
    segs, _ = _analyze_audio_vad_and_silences(path, total_dur)
    return segs


def _transcribe_words_and_takes(
    path: str,
    speech_segments: list[dict[str, Any]],
    enable_asr: bool = True,
    whisper_model_size: str = "base",
    vad_gate: dict[str, Any] | None = None,
    bypass_vad_gate: bool = False,
) -> dict[str, Any]:
    """Extract word-level timestamps, filler words, retake pruning flags, and emphasis words."""
    active_speech_dur = sum(
        float(s["end"]) - float(s["start"]) for s in speech_segments if s.get("type") == "speech"
    )
    if not enable_asr:
        return {
            "asr_engine": "disabled_no_transcribe",
            "language": None,
            "full_text": "",
            "word_count": 0,
            "words": [],
            "phrases": [],
            "emphasis_words": [],
            "retake_cuts": [],
            "vad_gate": vad_gate or {"should_transcribe": False, "reason": "cli_disabled"},
        }

    if not bypass_vad_gate:
        if vad_gate is not None and not vad_gate.get("should_transcribe", False):
            return {
                "asr_engine": f"skipped_vad_gate ({vad_gate.get('reason', 'non_speech')})",
                "language": None,
                "full_text": "",
                "word_count": 0,
                "words": [],
                "phrases": [],
                "emphasis_words": [],
                "retake_cuts": [],
                "vad_gate": vad_gate,
            }
        if active_speech_dur < 0.25:
            return {
                "asr_engine": "silence_vad_only",
                "language": None,
                "full_text": "",
                "word_count": 0,
                "words": [],
                "phrases": [],
                "emphasis_words": [],
                "retake_cuts": [],
                "vad_gate": vad_gate or {"should_transcribe": False, "reason": "active_speech_lt_0.25s"},
            }

    bundle = _get_whisper_model(model_size=whisper_model_size)
    if bundle is None:
        return {
            "asr_engine": "silence_vad_only",
            "language": None,
            "full_text": "",
            "word_count": 0,
            "words": [],
            "phrases": [],
            "emphasis_words": [],
            "retake_cuts": [],
            "vad_gate": vad_gate,
        }

    model, backend_tag = bundle
    try:
        with _WHISPER_LOCK:
            segments_gen, info = model.transcribe(
                path,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350},
            )
            seg_list = list(segments_gen)

        words_out: list[dict[str, Any]] = []
        phrases_out: list[dict[str, Any]] = []
        for seg in seg_list:
            seg_text = (seg.text or "").strip()
            if not seg_text:
                continue
            seg_words = []
            for w in seg.words or []:
                w_clean = w.word.strip()
                if not w_clean:
                    continue
                norm = re.sub(r"[^a-zA-Z0-9']+", "", w_clean).lower()
                is_filler = norm in FILLER_WORDS
                dur_w = max(0.04, float(w.end) - float(w.start))
                emphasis = round(
                    min(1.0, (0.55 * float(w.probability) + 0.45 * min(1.0, dur_w / 0.42)))
                    if (len(norm) >= 4 and not is_filler)
                    else 0.2,
                    3,
                )
                w_entry = {
                    "word": w_clean,
                    "normalized": norm,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "duration": round(dur_w, 3),
                    "probability": round(float(w.probability), 3),
                    "is_filler": is_filler,
                    "emphasis_score": emphasis,
                }
                words_out.append(w_entry)
                seg_words.append(w_entry)

            phrases_out.append(
                {
                    "phrase_id": len(phrases_out) + 1,
                    "text": seg_text,
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "avg_logprob": round(float(seg.avg_logprob), 3),
                    "no_speech_prob": round(float(seg.no_speech_prob), 3),
                    "is_retake_candidate": False,
                    "keep_take": True,
                    "j_cut_lead_frames": 5,
                    "l_cut_trail_frames": 5,
                    "words": seg_words,
                }
            )

        retake_cuts: list[dict[str, Any]] = []
        for i in range(len(phrases_out) - 1):
            t_cur = re.sub(r"[^a-z0-9 ]+", "", phrases_out[i]["text"].lower()).strip()
            t_nxt = re.sub(r"[^a-z0-9 ]+", "", phrases_out[i + 1]["text"].lower()).strip()
            if len(t_cur) >= 6 and len(t_nxt) >= 6:
                sim = SequenceMatcher(None, t_cur, t_nxt).ratio()
                prefix_match = t_nxt.startswith(t_cur[: min(12, len(t_cur))])
                if sim >= 0.68 or prefix_match:
                    phrases_out[i]["is_retake_candidate"] = True
                    phrases_out[i]["keep_take"] = False
                    retake_cuts.append(
                        {
                            "discard_phrase_id": phrases_out[i]["phrase_id"],
                            "discard_start": phrases_out[i]["start"],
                            "discard_end": phrases_out[i]["end"],
                            "kept_phrase_id": phrases_out[i + 1]["phrase_id"],
                            "similarity": round(sim, 3),
                        }
                    )

        emphasis_words = [
            w for w in words_out if w["emphasis_score"] >= 0.72 and not w["is_filler"]
        ]
        return {
            "asr_engine": f"faster_whisper_{whisper_model_size} ({backend_tag})",
            "language": getattr(info, "language", None),
            "language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
            "full_text": " ".join(p["text"] for p in phrases_out if p["keep_take"]),
            "word_count": len(words_out),
            "words": words_out,
            "phrases": phrases_out,
            "emphasis_words": emphasis_words[:50],
            "retake_cuts": retake_cuts,
            "vad_gate": vad_gate,
        }
    except Exception as exc:
        return {
            "asr_engine": f"fallback_silence_only ({exc})",
            "language": None,
            "full_text": "",
            "word_count": 0,
            "words": [],
            "phrases": [],
            "emphasis_words": [],
            "retake_cuts": [],
            "vad_gate": vad_gate,
        }


def _scan_person_presence(
    video_path: str,
    duration: float,
    sample_times: list[float] | None = None,
    sample_frames: list[np.ndarray] | None = None,
    n_samples: int = 8,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run batched DeepLabV3 COCO class-15 segmentation via torch.stack([N, 3, H, W]) once per clip."""
    bundle = _get_deeplab_person_model()
    if bundle is None:
        return {"has_person": False, "max_person_coverage_pct": 0.0, "person_samples": [], "detector": "unavailable"}

    import torch
    from PIL import Image

    model, preprocess, dev_name, device = bundle
    if sample_frames is None or sample_times is None:
        sample_times, sample_frames, _ = fast_sample_keyframes(
            video_path, target_width=480, max_frames=n_samples, meta=meta
        )

    valid_pairs = [(float(t), fr) for t, fr in zip(sample_times, sample_frames) if fr is not None]
    if not valid_pairs:
        return {"has_person": False, "max_person_coverage_pct": 0.0, "person_samples": [], "detector": "no_frames"}

    # Normalize all frames in batch to identical spatial dimensions so torchvision transforms stack cleanly
    ref_h, ref_w = valid_pairs[0][1].shape[:2]
    target_w = 384
    target_h = max(216, (int(round(target_w * ref_h / max(1, ref_w))) // 8) * 8)

    tensors = []
    valid_times: list[float] = []
    for t_sec, frame in valid_pairs:
        small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        tensors.append(preprocess(pil_img))
        valid_times.append(t_sec)

    batch_tensor = torch.stack(tensors, dim=0)
    batch_size = get_optimal_batch_size(dev_name)
    preds_batches: list[np.ndarray] = []

    with torch.no_grad():
        for start_i in range(0, len(valid_times), batch_size):
            chunk = batch_tensor[start_i : start_i + batch_size]
            if device is not None:
                chunk = chunk.to(device)
            out = model(chunk)["out"]
            preds_np = out.argmax(1).byte().cpu().numpy()
            preds_batches.append(preds_np)

    all_preds = np.concatenate(preds_batches, axis=0)

    person_samples: list[dict[str, Any]] = []
    for t_sec, preds in zip(valid_times, all_preds):
        person_mask = preds == 15
        cov_pct = float(np.mean(person_mask) * 100.0)
        if cov_pct >= 0.8:
            mh, mw = person_mask.shape[:2]
            ys, xs = np.where(person_mask)
            cx_pct = float(np.mean(xs) / max(1, mw) * 100.0)
            cy_pct = float(np.mean(ys) / max(1, mh) * 100.0)
            top_head_margin_pct = round(float(ys.min()) / max(1, mh) * 100.0, 2)
            head_safe = bool(top_head_margin_pct >= 2.0)
            center_dist = abs(cx_pct - 50.0) / 50.0
            centered_score = round(max(0.0, 1.0 - center_dist), 3)
            person_samples.append(
                {
                    "time_sec": round(t_sec, 3),
                    "coverage_pct": round(cov_pct, 2),
                    "center_x_pct": round(cx_pct, 1),
                    "center_y_pct": round(cy_pct, 1),
                    "top_head_margin_pct": top_head_margin_pct,
                    "head_safe": head_safe,
                    "centered_score": centered_score,
                }
            )

    max_cov = max((p["coverage_pct"] for p in person_samples), default=0.0)
    has_person = bool(max_cov >= 1.5 and person_samples)
    head_safe_samples = [p for p in person_samples if p.get("head_safe", True) and p["coverage_pct"] >= 1.5]
    cand_pool = head_safe_samples if head_safe_samples else person_samples
    best_sample = max(cand_pool, key=lambda p: p["coverage_pct"] * (0.6 + 0.4 * p["centered_score"])) if cand_pool else None
    valid_ts = [p["time_sec"] for p in cand_pool if p["coverage_pct"] >= 1.5]
    best_window = [round(min(valid_ts), 3), round(max(valid_ts), 3)] if valid_ts else None

    return {
        "has_person": has_person,
        "skipped": False,
        "max_person_coverage_pct": round(max_cov, 2),
        "best_timestamp_sec": best_sample["time_sec"] if best_sample else None,
        "best_person_window_sec": best_window,
        "person_samples": person_samples,
        "batched_frames": len(valid_times),
        "detector": f"deeplabv3_mobilenet_v3_large ({dev_name})",
    }


def _classify_environment(scopes: dict[str, Any]) -> dict[str, Any]:
    """Derive scene environment category & visual-coherence flags from active scopes."""
    env = scopes.get("environment_metrics", {})
    luma = scopes.get("luma_ire", {})
    green_f = float(env.get("green_fraction", 0.0))
    sky_f = float(env.get("sky_blue_fraction", 0.0))
    warm_f = float(env.get("warm_fraction", 0.0))
    mid_ire = float(luma.get("p50_mid", 50.0))

    if green_f >= 0.08:
        category = "outdoor_green_landscape"
    elif sky_f >= 0.06 or (green_f >= 0.05 and mid_ire >= 40.0):
        category = "outdoor_scenic"
    elif green_f < 0.05 and sky_f < 0.045:
        category = "indoor_or_enclosed"
    else:
        category = "neutral_mixed"

    return {
        "scene_category": category,
        "green_fraction": round(green_f, 4),
        "sky_blue_fraction": round(sky_f, 4),
        "warm_fraction": round(warm_f, 4),
        "mean_saturation_pct": env.get("mean_saturation_pct", 0.0),
        "is_outdoor_green": green_f >= 0.06,
        "likely_indoor": category == "indoor_or_enclosed",
    }


def _process_clip_io_stage(task: tuple[str, int, Path, bool]) -> dict[str, Any] | None:
    """Worker-pool stage: probe metadata, single-pass audio VAD/silences, HW frame decode & CV scopes."""
    role, order_idx, f_path, keep_frames = task
    file_stat = f_path.stat()
    is_image = f_path.suffix.lower() in IMAGE_EXTS

    if is_image:
        try:
            from PIL import Image, ImageOps

            with Image.open(f_path) as pim:
                pim = ImageOps.exif_transpose(pim).convert("RGB")
                img = cv2.cvtColor(np.array(pim), cv2.COLOR_RGB2BGR)
        except Exception:
            img = cv2.imread(str(f_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        # Downscale working buffer for high-MP photos (preserves native w/h metadata while cutting RAM/CPU 10-25x)
        short = min(w, h)
        if short > 720:
            scale = 720.0 / float(short)
            work_img = cv2.resize(
                img,
                (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work_img = img
        media_info = {
            "duration": 5.0,
            "width": w,
            "height": h,
            "fps": 30.0,
            "is_vfr": False,
            "aspect_ratio": round(w / max(1, h), 3) if h else 0.0,
            "has_audio": False,
            "is_image": True,
            "color_transfer": "srgb",
        }
        speech_segments: list[dict[str, Any]] = []
        vad_gate = {"should_transcribe": False, "reason": "image_asset"}
        sample_times = [0.0]
        sample_frames = [work_img]
        scopes = analyze_frame_scopes(work_img, auto_crop_active=True)
        env_tags = _classify_environment(scopes) if scopes else {}
        shot_semantics = analyze_shot_semantics(sample_frames, auto_crop_active=True)
        return {
            "kind": "media",
            "role": role,
            "order_idx": order_idx,
            "path": f_path,
            "file_size": file_stat.st_size,
            "media_info": media_info,
            "speech_segments": speech_segments,
            "vad_gate": vad_gate,
            "sample_times": sample_times,
            "sample_frames": sample_frames if keep_frames else [],
            "scopes": scopes,
            "env_tags": env_tags,
            "shot_semantics": shot_semantics,
        }

    media_info = _probe_media_info(str(f_path))
    media_info["is_image"] = False
    probe_meta = media_info.pop("_probe_meta", None)

    if media_info["has_audio"]:
        speech_segments, vad_gate = _analyze_audio_vad_and_silences(str(f_path), media_info["duration"])
    else:
        speech_segments = []
        vad_gate = {"should_transcribe": False, "reason": "no_audio_stream"}

    sample_times, sample_frames, _ = fast_sample_keyframes(
        str(f_path),
        target_width=480,
        max_frames=8,
        meta=probe_meta,
    )
    scopes = analyze_video_file_scopes(str(f_path), frames=sample_frames)
    env_tags = _classify_environment(scopes) if scopes else {}
    shot_semantics = analyze_shot_semantics(sample_frames, auto_crop_active=True)

    return {
        "kind": "media",
        "role": role,
        "order_idx": order_idx,
        "path": f_path,
        "file_size": file_stat.st_size,
        "media_info": media_info,
        "probe_meta": probe_meta,
        "speech_segments": speech_segments,
        "vad_gate": vad_gate,
        "sample_times": sample_times,
        "sample_frames": sample_frames if keep_frames else [],
        "scopes": scopes,
        "env_tags": env_tags,
        "shot_semantics": shot_semantics,
    }


def _process_audio_io_stage(af: Path, order_idx: int) -> dict[str, Any]:
    """Worker-pool stage for standalone audio/ files."""
    ai = _probe_media_info(str(af))
    sp_segs, vad_gate = _analyze_audio_vad_and_silences(str(af), ai["duration"])
    return {
        "kind": "audio",
        "order_idx": order_idx,
        "path": af,
        "file_size": af.stat().st_size,
        "media_info": ai,
        "speech_segments": sp_segs,
        "vad_gate": vad_gate,
    }


def index_raw_media(
    raw_dir: str = "01_raw_media",
    analysis_dir: str = "02_analysis",
    scan_person: bool = True,
    transcribe_speech: bool = True,
    whisper_model: str = "base",
    force_reindex: bool = False,
    style_dna_path: str | None = None,
    force_person_scan: bool = False,
    force_transcribe: bool = False,
    max_workers: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Index all a_roll, b_roll, and audio files concurrently with smart VAD & Style-DNA gating."""
    raw_p = Path(raw_dir)
    analysis_p = Path(analysis_dir)
    analysis_p.mkdir(parents=True, exist_ok=True)

    # Resolve active style_dna.json for Context-Aware DeepLabV3 gating (Phase 1.2)
    resolved_dna = style_dna_path
    if resolved_dna is None:
        default_dna = analysis_p / "style_dna.json"
        if default_dna.exists():
            resolved_dna = str(default_dna)

    if force_person_scan:
        effective_scan_person = True
        person_gate_reason = "forced_by_flag"
    elif not scan_person:
        effective_scan_person = False
        person_gate_reason = "disabled_by_flag"
    elif resolved_dna and Path(resolved_dna).exists():
        effective_scan_person, person_gate_reason = style_requires_person_segmentation(resolved_dna)
    else:
        effective_scan_person = True
        person_gate_reason = "no_style_dna_default_scan"

    cached_scenes: dict[str, dict[str, Any]] = {}
    cached_transcripts: dict[str, dict[str, Any]] = {}
    scene_index_file = analysis_p / "raw_scene_index.json"
    transcript_file = analysis_p / "raw_transcript_words.json"
    if not force_reindex and scene_index_file.exists():
        try:
            old_scene_data = json.loads(scene_index_file.read_text(encoding="utf-8"))
            for c in old_scene_data.get("clips", []):
                if c.get("file_name") and c.get("shot_semantics") and c.get("person_tracking"):
                    cached_scenes[f"{c.get('role')}/{c.get('file_name')}"] = c
        except Exception:
            pass
    if not force_reindex and transcript_file.exists():
        try:
            old_tr_data = json.loads(transcript_file.read_text(encoding="utf-8"))
            for t in old_tr_data:
                if t.get("file"):
                    cached_transcripts[f"{t.get('role')}/{t.get('file')}"] = t
        except Exception:
            pass

    dev_name, _ = resolve_torch_device()
    hwaccel_name = get_ffmpeg_hwaccel()
    workers = max(1, int(max_workers)) if max_workers else get_optimal_worker_count()

    # Enumerate media tasks deterministically
    media_tasks: list[tuple[str, int, Path, bool]] = []
    cached_media_results: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    clip_counter = 0

    for role in ("a_roll", "b_roll"):
        role_dir = raw_p / role
        if not role_dir.exists():
            continue
        files = sorted(f for f in role_dir.iterdir() if f.is_file() and f.suffix.lower() in MEDIA_EXTS)
        for f in files:
            clip_counter += 1
            cache_key = f"{role}/{f.name}"
            cached_clip = cached_scenes.get(cache_key)
            cached_tr = cached_transcripts.get(cache_key)

            cache_valid = False
            if cached_clip and cached_tr:
                size_ok = (cached_clip.get("file_size") is None) or (cached_clip.get("file_size") == f.stat().st_size)
                pt_skipped = bool(cached_clip.get("person_tracking", {}).get("skipped", False))
                person_ok = (not effective_scan_person) or (not pt_skipped)
                tr_engine = str(cached_tr.get("asr_engine") or "")
                asr_ok = (not transcribe_speech) or (tr_engine != "disabled_no_transcribe")
                cache_valid = bool(size_ok and person_ok and asr_ok)

            if cache_valid and cached_clip and cached_tr:
                c_copy = dict(cached_clip)
                c_copy["clip_id"] = f"{role}_{clip_counter:02d}"
                c_copy["path"] = f.as_posix()
                t_copy = dict(cached_tr)
                t_copy["path"] = f.as_posix()
                cached_media_results[clip_counter] = (c_copy, t_copy)
            else:
                media_tasks.append((role, clip_counter, f, effective_scan_person))

    audio_tasks: list[tuple[int, Path]] = []
    audio_dir = raw_p / "audio"
    if audio_dir.exists():
        for idx_a, af in enumerate(sorted(audio_dir.iterdir())):
            if af.is_file() and af.suffix.lower() in AUDIO_EXTS:
                audio_tasks.append((idx_a, af))

    # Stage A: Concurrent Worker Pool (`max_workers = max(1, os.cpu_count() - 2)`)
    pool_workers = min(workers, max(1, len(media_tasks) + len(audio_tasks)))
    prepared_media: list[dict[str, Any]] = []
    prepared_audio: list[dict[str, Any]] = []

    if media_tasks or audio_tasks:
        with ThreadPoolExecutor(max_workers=pool_workers) as executor:
            media_futures = [executor.submit(_process_clip_io_stage, t) for t in media_tasks]
            audio_futures = [executor.submit(_process_audio_io_stage, af, idx_a) for idx_a, af in audio_tasks]

            for fut in media_futures:
                res = fut.result()
                if res is not None:
                    prepared_media.append(res)
            for fut in audio_futures:
                prepared_audio.append(fut.result())

    # Stage B: Batched DeepLabV3 (only if context requires cutouts/masks) + VAD-Gated ASR
    media_entries_by_idx: dict[int, tuple[dict[str, Any], dict[str, Any]]] = dict(cached_media_results)

    for item in sorted(prepared_media, key=lambda x: x["order_idx"]):
        role = item["role"]
        o_idx = item["order_idx"]
        f_path = item["path"]
        media_info = item["media_info"]
        speech_segments = item["speech_segments"]
        silence_cuts = [s for s in speech_segments if s.get("type") == "silence_cut_candidate"]

        if effective_scan_person:
            person_info = _scan_person_presence(
                str(f_path),
                media_info["duration"],
                sample_times=item["sample_times"],
                sample_frames=item["sample_frames"],
                n_samples=1 if media_info.get("is_image") else 8,
                meta=item.get("probe_meta"),
            )
        else:
            person_info = {
                "has_person": False,
                "skipped": True,
                "reason": person_gate_reason,
                "max_person_coverage_pct": 0.0,
                "person_samples": [],
                "detector": "bypassed_by_style_dna",
            }

        # Free decoded frames immediately after DeepLabV3 / CV completion
        item["sample_frames"] = []

        if media_info.get("is_image"):
            asr_data = {
                "asr_engine": "none_image",
                "language": None,
                "full_text": "",
                "word_count": 0,
                "words": [],
                "phrases": [],
                "emphasis_words": [],
                "retake_cuts": [],
                "vad_gate": item["vad_gate"],
            }
        elif media_info.get("has_audio"):
            asr_data = _transcribe_words_and_takes(
                str(f_path),
                speech_segments,
                enable_asr=transcribe_speech,
                whisper_model_size=whisper_model,
                vad_gate=item["vad_gate"],
                bypass_vad_gate=force_transcribe,
            )
        else:
            asr_data = {
                "asr_engine": "no_audio_stream",
                "language": None,
                "full_text": "",
                "word_count": 0,
                "words": [],
                "phrases": [],
                "emphasis_words": [],
                "retake_cuts": [],
                "vad_gate": item["vad_gate"],
            }

        scene_entry = {
            "clip_id": f"{role}_{o_idx:02d}",
            "role": role,
            "file_name": f_path.name,
            "path": f_path.as_posix(),
            "file_size": item["file_size"],
            "is_image": media_info.get("is_image", False),
            "duration_sec": media_info["duration"],
            "resolution": f"{media_info['width']}x{media_info['height']}",
            "width": media_info["width"],
            "height": media_info["height"],
            "fps": media_info["fps"],
            "is_vfr": media_info["is_vfr"],
            "aspect_ratio": media_info["aspect_ratio"],
            "has_audio": media_info["has_audio"],
            "color_transfer": media_info.get("color_transfer", "bt709"),
            "silence_count": len(silence_cuts),
            "word_count": asr_data.get("word_count", 0),
            "vad_gate": asr_data.get("vad_gate", item["vad_gate"]),
            "environment": item["env_tags"],
            "shot_semantics": item["shot_semantics"],
            "person_tracking": person_info,
            "scopes_baseline": item["scopes"],
            "speech_timeline": speech_segments,
        }
        tr_entry = {
            "file": f_path.name,
            "role": role,
            "path": f_path.as_posix(),
            "asr_engine": asr_data.get("asr_engine"),
            "language": asr_data.get("language"),
            "vad_gate": asr_data.get("vad_gate", item["vad_gate"]),
            "full_text": asr_data.get("full_text", ""),
            "word_count": asr_data.get("word_count", 0),
            "words": asr_data.get("words", []),
            "phrases": asr_data.get("phrases", []),
            "emphasis_words": asr_data.get("emphasis_words", []),
            "retake_cuts": asr_data.get("retake_cuts", []),
            "segments": speech_segments,
        }
        media_entries_by_idx[o_idx] = (scene_entry, tr_entry)

    scene_manifest: list[dict[str, Any]] = []
    transcript_manifest: list[dict[str, Any]] = []
    for k in sorted(media_entries_by_idx.keys()):
        sc, tr = media_entries_by_idx[k]
        scene_manifest.append(sc)
        transcript_manifest.append(tr)

    audio_files: list[dict[str, Any]] = []
    for a_item in sorted(prepared_audio, key=lambda x: x["order_idx"]):
        af = a_item["path"]
        ai = a_item["media_info"]
        sp_segs = a_item["speech_segments"]
        asr_af = _transcribe_words_and_takes(
            str(af),
            sp_segs,
            enable_asr=transcribe_speech,
            whisper_model_size=whisper_model,
            vad_gate=a_item["vad_gate"],
            bypass_vad_gate=force_transcribe,
        )
        audio_files.append(
            {
                "file_name": af.name,
                "path": af.as_posix(),
                "duration_sec": ai["duration"],
                "word_count": asr_af.get("word_count", 0),
                "vad_gate": asr_af.get("vad_gate", a_item["vad_gate"]),
            }
        )
        transcript_manifest.append(
            {
                "file": af.name,
                "role": "audio",
                "path": af.as_posix(),
                "asr_engine": asr_af.get("asr_engine"),
                "language": asr_af.get("language"),
                "vad_gate": asr_af.get("vad_gate", a_item["vad_gate"]),
                "full_text": asr_af.get("full_text", ""),
                "word_count": asr_af.get("word_count", 0),
                "words": asr_af.get("words", []),
                "phrases": asr_af.get("phrases", []),
                "emphasis_words": asr_af.get("emphasis_words", []),
                "retake_cuts": asr_af.get("retake_cuts", []),
                "segments": sp_segs,
            }
        )

    video_fps_values = [c["fps"] for c in scene_manifest if c["fps"] > 0 and not c.get("is_image")]
    fps_values = video_fps_values if video_fps_values else [c["fps"] for c in scene_manifest if c["fps"] > 0]
    project_max_fps = max(fps_values) if fps_values else 30.0

    manifest_out = {
        "schema_version": "3.0",
        "compute_device": dev_name,
        "ffmpeg_hwaccel": hwaccel_name,
        "workers_used": workers,
        "person_scan_active": effective_scan_person,
        "person_scan_policy": person_gate_reason,
        "total_clips": len(scene_manifest),
        "a_roll_count": sum(1 for c in scene_manifest if c["role"] == "a_roll"),
        "b_roll_count": sum(1 for c in scene_manifest if c["role"] == "b_roll"),
        "video_count": sum(1 for c in scene_manifest if not c.get("is_image")),
        "image_count": sum(1 for c in scene_manifest if c.get("is_image")),
        "recommended_sequence_fps": project_max_fps,
        "clips": scene_manifest,
        "audio_files": audio_files,
    }

    (analysis_p / "raw_scene_index.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    (analysis_p / "raw_transcript_words.json").write_text(json.dumps(transcript_manifest, indent=2), encoding="utf-8")
    return manifest_out, transcript_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Index raw a_roll, b_roll, and audio media with HW acceleration, VAD gating & batched AI.")
    parser.add_argument("--raw_dir", default="01_raw_media", help="Raw media folder containing a_roll/b_roll/audio")
    parser.add_argument("--analysis_dir", default="02_analysis", help="Output analysis directory")
    parser.add_argument("--style_dna", default=None, help="Optional style_dna.json path for context-aware DeepLabV3 gating")
    parser.add_argument("--no_person_scan", action="store_true", help="Skip DeepLabV3 person scan")
    parser.add_argument("--force_person_scan", action="store_true", help="Force DeepLabV3 person scan even if style_dna has no masks/cutouts")
    parser.add_argument("--no_transcribe", action="store_true", help="Skip faster-whisper word-level ASR transcription")
    parser.add_argument("--force_transcribe", action="store_true", help="Bypass audio VAD/energy gate and force Whisper transcription")
    parser.add_argument("--force_reindex", action="store_true", help="Ignore existing cache and re-index all files")
    parser.add_argument("--whisper_model", default="base", help="faster-whisper model size (tiny, base, small, large-v3)")
    parser.add_argument("--workers", type=int, default=None, help="Override concurrent worker pool count")
    args = parser.parse_args()

    manifest, _ = index_raw_media(
        args.raw_dir,
        args.analysis_dir,
        scan_person=not args.no_person_scan,
        transcribe_speech=not args.no_transcribe,
        whisper_model=args.whisper_model,
        force_reindex=args.force_reindex,
        style_dna_path=args.style_dna,
        force_person_scan=args.force_person_scan,
        force_transcribe=args.force_transcribe,
        max_workers=args.workers,
    )
    print(
        f"[OK] Indexed {manifest['total_clips']} clips "
        f"(a_roll={manifest['a_roll_count']}, b_roll={manifest['b_roll_count']}), "
        f"seq_fps={manifest['recommended_sequence_fps']}, device={manifest['compute_device']}, "
        f"hwaccel={manifest['ffmpeg_hwaccel']}, workers={manifest['workers_used']}, "
        f"person_scan={manifest['person_scan_active']} ({manifest['person_scan_policy']})"
    )
    for c in manifest["clips"]:
        env = c.get("environment", {})
        pt = c.get("person_tracking", {})
        sem = c.get("shot_semantics", {})
        vad = c.get("vad_gate", {})
        print(
            f"  - [{c['role']}] {c['file_name']} ({c['duration_sec']}s @ {c['fps']}fps {c['resolution']}) "
            f"| env={env.get('scene_category')} (green={env.get('green_fraction')}) "
            f"| shot={sem.get('shot_scale')}/{sem.get('camera_motion')} "
            f"| person={pt.get('has_person')} ({pt.get('max_person_coverage_pct', 0)}%, skipped={pt.get('skipped', False)}) "
            f"| words={c.get('word_count', 0)} (vad={vad.get('reason', 'n/a')})"
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
