"""Cloud Proxy Fallback Engine (Phase 4): Local 360p/16kHz Transcode, Remote Dispatch & Manifest Rehydration.

Enables low-resource machines (<16GB RAM without CUDA/MPS GPU) to offload heavy Whisper ASR
and DeepLabV3 segmentation to an online GPU worker (e.g., RunPod, Modal, Colab, or Docker GPU),
while preserving 100% local high-res 01_raw_media/ links for Premiere Pro XML assembly.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import zipfile

_ROOT_DIR = Path(__file__).resolve().parent
_INDEXER_DIR = _ROOT_DIR / ".agents" / "skills" / "01-multimodal-scene-indexer" / "scripts"
_SCOPES_DIR = _ROOT_DIR / ".agents" / "skills" / "balancing-primary-color-and-skins" / "scripts"
for _p in (str(_ROOT_DIR), str(_INDEXER_DIR), str(_SCOPES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hardware_config import get_ffmpeg_decode_candidates, get_optimal_worker_count  # noqa: E402
from virtual_scopes import analyze_video_file_scopes, fast_sample_keyframes, probe_video_stream_info  # noqa: E402

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".aac", ".flac")


def _transcode_single_asset(task: tuple[str, Path, Path]) -> dict[str, Any]:
    """Transcode one raw media file into a lightweight 360p / 16kHz mono proxy preserving source metadata."""
    role, src_path, out_root = task
    role_out = out_root / role
    role_out.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix.lower()

    if role == "audio" or ext in AUDIO_EXTS:
        meta = probe_video_stream_info(str(src_path))
        dst = role_out / f"{src_path.stem}_proxy16k.wav"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
        return {
            "role": "audio",
            "file_name": src_path.name,
            "proxy_name": dst.name,
            "proxy_rel": f"audio/{dst.name}",
            "raw_path": src_path.as_posix(),
            "proxy_path": dst.as_posix(),
            "is_image": False,
            "is_audio_only": True,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "duration_sec": meta["duration"],
            "is_vfr": False,
            "has_audio": True,
            "color_transfer": "none",
            "raw_bytes": src_path.stat().st_size,
            "proxy_bytes": dst.stat().st_size,
        }

    if ext in IMAGE_EXTS:
        import cv2
        from PIL import Image, ImageOps

        dst = role_out / f"{src_path.stem}_proxy480.jpg"
        try:
            with Image.open(src_path) as pim:
                pim = ImageOps.exif_transpose(pim).convert("RGB")
                orig_w, orig_h = pim.size
                scale = min(1.0, 480.0 / max(1, min(orig_w, orig_h)))
                nw, nh = max(64, int(round(orig_w * scale))), max(64, int(round(orig_h * scale)))
                if (nw, nh) != (orig_w, orig_h):
                    pim = pim.resize((nw, nh), Image.Resampling.BILINEAR)
                pim.save(dst, format="JPEG", quality=85)
        except Exception:
            img = cv2.imread(str(src_path))
            if img is None:
                raise RuntimeError(f"Failed to read image {src_path}")
            orig_h, orig_w = img.shape[:2]
            scale = min(1.0, 480.0 / max(1, min(orig_w, orig_h)))
            nw, nh = max(64, int(round(orig_w * scale))), max(64, int(round(orig_h * scale)))
            small = cv2.resize(img, (nw, nh))
            cv2.imwrite(str(dst), small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        return {
            "role": role,
            "file_name": src_path.name,
            "proxy_name": dst.name,
            "proxy_rel": f"{role}/{dst.name}",
            "raw_path": src_path.as_posix(),
            "proxy_path": dst.as_posix(),
            "is_image": True,
            "is_audio_only": False,
            "width": orig_w,
            "height": orig_h,
            "fps": 30.0,
            "duration_sec": 5.0,
            "is_vfr": False,
            "has_audio": False,
            "color_transfer": "srgb",
            "raw_bytes": src_path.stat().st_size,
            "proxy_bytes": dst.stat().st_size,
        }

    # Video clip -> 360p H.264 MP4 + 16kHz mono AAC (trying HW decode first, CPU fallback)
    meta = probe_video_stream_info(str(src_path))
    dst = role_out / f"{src_path.stem}_proxy360.mp4"
    scale_expr = "scale='if(gte(iw,ih),-2,360)':'if(gte(iw,ih),360,-2)':flags=fast_bilinear"
    audio_args = (
        ["-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "64k"]
        if meta.get("has_audio")
        else ["-an"]
    )

    last_err = ""
    ok_done = False
    for hw_args in get_ffmpeg_decode_candidates(for_nokey=False, pix_fmt=meta.get("pix_fmt")):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            *hw_args,
            "-i",
            str(src_path),
            "-vf",
            scale_expr,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "28",
            "-pix_fmt",
            "yuv420p",
            *audio_args,
            "-movflags",
            "+faststart",
            str(dst),
        ]
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        if res.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            ok_done = True
            break
        last_err = (res.stderr or "").strip()

    if not ok_done:
        raise RuntimeError(f"360p/16kHz proxy transcode failed for {src_path}: {last_err}")

    return {
        "role": role,
        "file_name": src_path.name,
        "proxy_name": dst.name,
        "proxy_rel": f"{role}/{dst.name}",
        "raw_path": src_path.as_posix(),
        "proxy_path": dst.as_posix(),
        "is_image": False,
        "is_audio_only": False,
        "width": meta["width"],
        "height": meta["height"],
        "fps": meta["fps"],
        "duration_sec": meta["duration"],
        "is_vfr": meta["is_vfr"],
        "has_audio": meta["has_audio"],
        "color_transfer": meta.get("color_transfer", "bt709"),
        "raw_bytes": src_path.stat().st_size,
        "proxy_bytes": dst.stat().st_size,
    }


def transcode_cloud_proxies(
    raw_dir: str = "01_raw_media",
    proxy_dir: str = "02_analysis/cloud_proxies",
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Transcode 01_raw_media/ concurrently into compact 360p/16kHz proxies and record local source map."""
    raw_p = Path(raw_dir)
    proxy_p = Path(proxy_dir)
    if proxy_p.exists():
        shutil.rmtree(proxy_p, ignore_errors=True)
    proxy_p.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, Path, Path]] = []
    for role, valid_exts in (("a_roll", VIDEO_EXTS + IMAGE_EXTS), ("b_roll", VIDEO_EXTS + IMAGE_EXTS), ("audio", AUDIO_EXTS)):
        rdir = raw_p / role
        if not rdir.exists():
            continue
        for f in sorted(rdir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid_exts:
                tasks.append((role, f, proxy_p))

    workers = min(max_workers or get_optimal_worker_count(), max(1, len(tasks)))
    entries: list[dict[str, Any]] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for item in ex.map(_transcode_single_asset, tasks):
                entries.append(item)

    total_raw_mb = round(sum(e["raw_bytes"] for e in entries) / (1024 * 1024), 2)
    total_proxy_mb = round(sum(e["proxy_bytes"] for e in entries) / (1024 * 1024), 2)
    proxy_map = {
        "schema_version": "4.0-cloud-proxy",
        "raw_dir": raw_p.as_posix(),
        "proxy_dir": proxy_p.as_posix(),
        "asset_count": len(entries),
        "total_raw_mb": total_raw_mb,
        "total_proxy_mb": total_proxy_mb,
        "entries": entries,
    }
    (proxy_p / "proxy_map.json").write_text(json.dumps(proxy_map, indent=2), encoding="utf-8")
    return proxy_map


def package_proxy_bundle(
    proxy_map: dict[str, Any],
    style_dna_path: str | None = None,
    whisper_model: str = "base",
    scan_person: bool = True,
    transcribe_speech: bool = True,
) -> Path:
    """Create a zip archive containing 360p/16kHz proxies and analysis configuration JSON."""
    proxy_dir = Path(proxy_map["proxy_dir"])
    zip_path = proxy_dir / "cloud_payload.zip"

    style_dna_obj: dict[str, Any] | None = None
    if style_dna_path and Path(style_dna_path).exists():
        try:
            style_dna_obj = json.loads(Path(style_dna_path).read_text(encoding="utf-8"))
        except Exception:
            style_dna_obj = None

    req_cfg = {
        "whisper_model": whisper_model,
        "scan_person": scan_person,
        "transcribe_speech": transcribe_speech,
        "has_style_dna": style_dna_obj is not None,
    }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("proxy_request.json", json.dumps(req_cfg, indent=2))
        if style_dna_obj is not None:
            zf.writestr("style_dna.json", json.dumps(style_dna_obj))
        for ent in proxy_map.get("entries", []):
            p_file = Path(ent["proxy_path"])
            if p_file.exists():
                zf.write(p_file, arcname=f"raw/{ent['proxy_rel']}")

    return zip_path


def dispatch_cloud_proxy_job(
    endpoint_url: str,
    zip_path: Path,
    api_key: str | None = None,
    timeout_sec: int = 600,
    poll_interval_sec: float = 2.0,
) -> dict[str, Any]:
    """Upload proxy zip bundle to a RunPod / Modal / FastAPI HTTP endpoint and retrieve JSON results."""
    payload = zip_path.read_bytes()
    headers = {
        "Content-Type": "application/zip",
        "X-Filename": zip_path.name,
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(endpoint_url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            resp_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Cloud endpoint HTTP {exc.code} at {endpoint_url}: {body}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed calling cloud proxy endpoint {endpoint_url}: {exc}") from exc

    # Unwrap RunPod-style `{status, output}` envelope or poll async `/status/<id>`
    if isinstance(resp_data, dict) and "id" in resp_data and str(resp_data.get("status", "")).upper() in ("IN_QUEUE", "IN_PROGRESS"):
        job_id = str(resp_data["id"])
        base_url = endpoint_url.rsplit("/", 1)[0]
        status_url = resp_data.get("status_url") or f"{base_url}/status/{job_id}"
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            time.sleep(poll_interval_sec)
            s_headers = {"Accept": "application/json"}
            if api_key:
                s_headers["Authorization"] = f"Bearer {api_key}"
            s_req = urllib.request.Request(status_url, headers=s_headers, method="GET")
            with urllib.request.urlopen(s_req, timeout=60) as s_resp:
                resp_data = json.loads(s_resp.read().decode("utf-8"))
            st = str(resp_data.get("status", "")).upper()
            if st == "COMPLETED":
                break
            if st in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RuntimeError(f"Cloud job {job_id} ended with status {st}: {resp_data}")

    if isinstance(resp_data, dict) and "output" in resp_data and isinstance(resp_data["output"], dict):
        return resp_data["output"]
    return resp_data


def rehydrate_cloud_manifests(
    cloud_result: dict[str, Any],
    proxy_map: dict[str, Any],
    analysis_dir: str = "02_analysis",
    refresh_local_scopes: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Re-bind cloud-generated AI analysis manifests to exact local full-res 01_raw_media/ paths & metadata."""
    analysis_p = Path(analysis_dir)
    analysis_p.mkdir(parents=True, exist_ok=True)

    by_proxy_key: dict[str, dict[str, Any]] = {}
    for ent in proxy_map.get("entries", []):
        by_proxy_key[f"{ent['role']}/{ent['proxy_name']}"] = ent

    cloud_scene = cloud_result.get("raw_scene_index", {})
    cloud_transcripts = cloud_result.get("raw_transcript_words", [])

    rehydrated_clips: list[dict[str, Any]] = []
    for clip in cloud_scene.get("clips", []):
        key = f"{clip.get('role')}/{clip.get('file_name')}"
        orig = by_proxy_key.get(key)
        merged = dict(clip)
        if orig:
            raw_p = orig["raw_path"]
            w, h = int(orig["width"]), int(orig["height"])
            merged["file_name"] = orig["file_name"]
            merged["path"] = raw_p
            merged["width"] = w
            merged["height"] = h
            merged["resolution"] = f"{w}x{h}"
            merged["aspect_ratio"] = round(w / max(1, h), 3) if h else 0.0
            merged["fps"] = orig["fps"]
            merged["is_vfr"] = orig["is_vfr"]
            merged["duration_sec"] = orig["duration_sec"]
            merged["has_audio"] = orig["has_audio"]
            merged["color_transfer"] = orig["color_transfer"]
            merged["analyzed_via_cloud_proxy"] = orig["proxy_rel"]

            # Refresh color scopes & environment tags directly from original high-res asset if available locally
            if refresh_local_scopes and not orig.get("is_image") and Path(raw_p).exists():
                try:
                    from index_raw_media import _classify_environment

                    _, frames, _ = fast_sample_keyframes(raw_p, target_width=480, max_frames=6)
                    if frames:
                        sc = analyze_video_file_scopes(raw_p, frames=frames)
                        if sc:
                            merged["scopes_baseline"] = sc
                            merged["environment"] = _classify_environment(sc)
                except Exception:
                    pass
        rehydrated_clips.append(merged)

    rehydrated_audio_files: list[dict[str, Any]] = []
    for af in cloud_scene.get("audio_files", []):
        orig = by_proxy_key.get(f"audio/{af.get('file_name')}")
        merged_a = dict(af)
        if orig:
            merged_a["file_name"] = orig["file_name"]
            merged_a["path"] = orig["raw_path"]
            merged_a["duration_sec"] = orig["duration_sec"]
        rehydrated_audio_files.append(merged_a)

    rehydrated_transcripts: list[dict[str, Any]] = []
    for tr in cloud_transcripts:
        key = f"{tr.get('role')}/{tr.get('file')}"
        orig = by_proxy_key.get(key)
        merged_t = dict(tr)
        if orig:
            merged_t["file"] = orig["file_name"]
            merged_t["path"] = orig["raw_path"]
        rehydrated_transcripts.append(merged_t)

    video_fps_values = [c["fps"] for c in rehydrated_clips if c.get("fps", 0) > 0 and not c.get("is_image")]
    fps_values = video_fps_values if video_fps_values else [c["fps"] for c in rehydrated_clips if c.get("fps", 0) > 0]
    project_max_fps = max(fps_values) if fps_values else 30.0

    manifest_out = {
        **cloud_scene,
        "schema_version": "3.0-cloud-rehydrated",
        "execution_mode": "cloud_proxy_offload",
        "recommended_sequence_fps": project_max_fps,
        "clips": rehydrated_clips,
        "audio_files": rehydrated_audio_files,
    }

    (analysis_p / "raw_scene_index.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    (analysis_p / "raw_transcript_words.json").write_text(json.dumps(rehydrated_transcripts, indent=2), encoding="utf-8")
    return manifest_out, rehydrated_transcripts


def run_cloud_proxy_analysis(
    endpoint_url: str,
    raw_dir: str = "01_raw_media",
    analysis_dir: str = "02_analysis",
    proxy_dir: str = "02_analysis/cloud_proxies",
    style_dna_path: str | None = None,
    whisper_model: str = "base",
    scan_person: bool = True,
    transcribe_speech: bool = True,
    api_key: str | None = None,
    keep_proxies: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Full Phase 4 flow: transcode 360p/16kHz proxies -> ship to cloud -> download & rehydrate local links."""
    proxy_map = transcode_cloud_proxies(raw_dir=raw_dir, proxy_dir=proxy_dir)
    if proxy_map["asset_count"] == 0:
        raise RuntimeError(f"No raw media assets found under {raw_dir}/ (a_roll, b_roll, audio)")

    zip_path = package_proxy_bundle(
        proxy_map,
        style_dna_path=style_dna_path,
        whisper_model=whisper_model,
        scan_person=scan_person,
        transcribe_speech=transcribe_speech,
    )
    print(
        f"[CLOUD] Proxied {proxy_map['asset_count']} files "
        f"({proxy_map['total_raw_mb']} MB raw -> {proxy_map['total_proxy_mb']} MB 360p/16kHz, "
        f"zip={round(zip_path.stat().st_size / (1024 * 1024), 2)} MB). Uploading to {endpoint_url} ..."
    )
    cloud_result = dispatch_cloud_proxy_job(endpoint_url, zip_path, api_key=api_key)
    manifest_out, transcript_out = rehydrate_cloud_manifests(
        cloud_result, proxy_map, analysis_dir=analysis_dir
    )
    if not keep_proxies:
        shutil.rmtree(proxy_dir, ignore_errors=True)
    return manifest_out, transcript_out
