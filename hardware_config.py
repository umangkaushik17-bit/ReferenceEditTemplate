"""Dynamic Device-Agnostic Hardware Router & FFmpeg Acceleration Engine.

Provides unified runtime detection and hardware routing across any host machine
(Apple Silicon MPS/VideoToolbox, NVIDIA CUDA, Intel Quick Sync / DirectML, AMD D3D11VA/ROCm,
Linux VAAPI, or pure multi-core CPU):
  - `get_torch_device()`     : 'cuda' > 'mps' > 'dml' > 'cpu'
  - `resolve_torch_device()` : (device_name, device_obj) with thread pool tuning
  - `get_ffmpeg_hwaccel()`   : 'cuda' > 'videotoolbox' > 'qsv' > 'd3d11va' > 'vaapi' > None
  - `probe_system_profile()` : RAM GB, CPU logical/physical cores, worker count, GPU status
  - Hardware-accelerated FFmpeg frame iterators & stream decoders with automatic software fallback
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
from typing import Any, Iterator

import numpy as np

FFMPEG_HWACCEL_PRIORITY = ("cuda", "videotoolbox", "qsv", "d3d11va", "vaapi")

_LOCK = threading.Lock()
_CACHED_FFMPEG_ALL: list[str] | None = None
_CACHED_FFMPEG_HWACCEL: str | None = None
_HWACCEL_PROBED = False
_TORCH_THREADS_CONFIGURED = False


def get_optimal_worker_count(max_cap: int | None = None) -> int:
    """Return recommended concurrent clip worker count: max(1, os.cpu_count() - 2)."""
    workers = max(1, (os.cpu_count() or 2) - 2)
    if max_cap is not None and max_cap > 0:
        workers = min(workers, int(max_cap))
    return workers


def get_system_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) without hard dependency on psutil."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        gb = 1024.0**3
        return round(vm.total / gb, 2), round(vm.available / gb, 2)
    except Exception:
        pass

    if os.name == "nt":
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                gb = 1024.0**3
                return round(stat.ullTotalPhys / gb, 2), round(stat.ullAvailPhys / gb, 2)
        except Exception:
            pass
    elif hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            gb = 1024.0**3
            return round((page_size * total_pages) / gb, 2), round((page_size * avail_pages) / gb, 2)
        except Exception:
            pass

    return 8.0, 4.0


def resolve_torch_device() -> tuple[str, Any]:
    """Detect best PyTorch compute backend ('cuda' -> 'mps' -> 'dml' -> 'cpu') and return (name, device_obj)."""
    global _TORCH_THREADS_CONFIGURED
    forced = (os.environ.get("AE_TORCH_DEVICE") or os.environ.get("PREMIERE_TORCH_DEVICE") or "").strip().lower()

    try:
        import torch

        if forced == "cpu":
            dev_name, dev_obj = "cpu", torch.device("cpu")
        elif torch.cuda.is_available() and forced in ("", "cuda"):
            dev_name, dev_obj = "cuda", torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and forced in ("", "mps"):
            dev_name, dev_obj = "mps", torch.device("mps")
        else:
            dml_dev = None
            if forced in ("", "dml", "directml"):
                try:
                    import torch_directml  # type: ignore

                    if torch_directml.is_available():
                        dml_dev = torch_directml.device()
                except Exception:
                    dml_dev = None
            if dml_dev is not None:
                dev_name, dev_obj = "dml", dml_dev
            else:
                dev_name, dev_obj = "cpu", torch.device("cpu")

        if dev_name == "cpu" and not _TORCH_THREADS_CONFIGURED:
            with _LOCK:
                if not _TORCH_THREADS_CONFIGURED:
                    cpu_n = os.cpu_count() or 4
                    # Use up to 12 threads on multi-core hosts without starving OS / FFmpeg workers
                    torch.set_num_threads(max(2, min(12, cpu_n)))
                    _TORCH_THREADS_CONFIGURED = True
        return dev_name, dev_obj
    except Exception:
        return "cpu", None


def get_torch_device() -> str:
    """Return canonical PyTorch compute target string: 'cuda', 'mps', 'dml', or 'cpu'."""
    dev_name, _ = resolve_torch_device()
    return dev_name


def _probe_ffmpeg_hwaccel_list() -> list[str]:
    """Query compiled hardware acceleration names from `ffmpeg -hwaccels`."""
    global _CACHED_FFMPEG_ALL
    if _CACHED_FFMPEG_ALL is not None:
        return list(_CACHED_FFMPEG_ALL)
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        names: list[str] = []
        for raw_line in (res.stdout or "").splitlines():
            tok = raw_line.strip().lower()
            if tok and not tok.startswith("hardware acceleration") and " " not in tok:
                names.append(tok)
        with _LOCK:
            _CACHED_FFMPEG_ALL = names
        return list(names)
    except Exception:
        return []


def _test_hwaccel_runtime(backend: str) -> bool:
    """Verify the FFmpeg hwaccel driver initializes cleanly on this host hardware."""
    if backend == "videotoolbox" and sys.platform != "darwin":
        return False
    if backend == "vaapi" and os.name == "nt":
        return False
    if backend == "d3d11va" and os.name != "nt":
        return False

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-init_hw_device",
        f"{backend}=hw0",
        "-f",
        "lavfi",
        "-i",
        "nullsrc=s=64x64:d=0.04",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if res.returncode == 0:
            return True
        if backend == "videotoolbox" and sys.platform == "darwin":
            res2 = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-hwaccel",
                    "videotoolbox",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=0.04",
                    "-f",
                    "null",
                    "-",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
            )
            return res2.returncode == 0
        return False
    except Exception:
        return False


def get_ffmpeg_hwaccel(verify_runtime: bool = True) -> str | None:
    """Return highest-priority working FFmpeg hwaccel ('cuda' > 'videotoolbox' > 'qsv' > 'd3d11va' > 'vaapi') or None."""
    global _CACHED_FFMPEG_HWACCEL, _HWACCEL_PROBED
    forced = os.environ.get("AE_FFMPEG_HWACCEL")
    if forced is not None:
        val = forced.strip().lower()
        return None if val in ("", "none", "cpu", "off") else val

    if verify_runtime and _HWACCEL_PROBED:
        return _CACHED_FFMPEG_HWACCEL

    available = set(_probe_ffmpeg_hwaccel_list())
    chosen: str | None = None
    for cand in FFMPEG_HWACCEL_PRIORITY:
        if cand not in available:
            continue
        if not verify_runtime:
            if cand == "videotoolbox" and sys.platform != "darwin":
                continue
            chosen = cand
            break
        if _test_hwaccel_runtime(cand):
            chosen = cand
            break

    if verify_runtime:
        with _LOCK:
            _CACHED_FFMPEG_HWACCEL = chosen
            _HWACCEL_PROBED = True
    return chosen


def get_ffmpeg_decode_candidates(for_nokey: bool = False, pix_fmt: str | None = None) -> list[list[str]]:
    """Return ordered list of FFmpeg input hwaccel arg lists, ending with software CPU `[]`.

    Note: Intel QSV ignores `-skip_frame nokey` on H.264/HEVC streams and decodes every frame,
    so `for_nokey=True` prefers `d3d11va` / `cuda` / `videotoolbox` / `vaapi` before software CPU.
    """
    primary = get_ffmpeg_hwaccel()
    available = set(_probe_ffmpeg_hwaccel_list())
    candidates: list[list[str]] = []

    def _fmt_args(engine: str) -> list[str]:
        if engine == "qsv":
            fmt = "p010le" if (pix_fmt and "10" in pix_fmt.lower()) else "nv12"
            return ["-hwaccel", "qsv", "-hwaccel_output_format", fmt]
        return ["-hwaccel", engine]

    if primary:
        if for_nokey and primary == "qsv":
            if "d3d11va" in available and _test_hwaccel_runtime("d3d11va"):
                candidates.append(["-hwaccel", "d3d11va"])
        else:
            candidates.append(_fmt_args(primary))
            if primary == "qsv" and "d3d11va" in available and _test_hwaccel_runtime("d3d11va"):
                candidates.append(["-hwaccel", "d3d11va"])

    candidates.append([])
    return candidates


def get_optimal_batch_size(device_name: str | None = None, ram_total_gb: float | None = None, high_res_vfx: bool = False) -> int:
    """Select safe PyTorch inference batch size balancing throughput vs shared RAM constraints."""
    dev = device_name or get_torch_device()
    if ram_total_gb is None:
        ram_total_gb, _ = get_system_ram_gb()
    if dev in ("cuda", "mps"):
        return 8 if high_res_vfx else (16 if ram_total_gb >= 16.0 else 8)
    if dev == "dml":
        return 4 if high_res_vfx else 8
    return 4 if high_res_vfx else (8 if ram_total_gb >= 12.0 else 4)


def probe_system_profile() -> dict[str, Any]:
    """Collect host compute profile for dynamic hardware routing and Cloud Proxy recommendations."""
    ram_total_gb, ram_avail_gb = get_system_ram_gb()
    cpu_count = os.cpu_count() or 1
    phys_cores = cpu_count
    try:
        import psutil  # type: ignore

        phys_cores = psutil.cpu_count(logical=False) or cpu_count
    except Exception:
        pass

    torch_dev = get_torch_device()
    hwaccel = get_ffmpeg_hwaccel()
    has_gpu = torch_dev in ("cuda", "mps")
    is_low_res = bool((ram_total_gb < 16.0 or cpu_count <= 4) and not has_gpu)

    return {
        "platform": sys.platform,
        "cpu_count": cpu_count,
        "physical_cores": phys_cores,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "torch_device": torch_dev,
        "ffmpeg_hwaccel": hwaccel,
        "has_discrete_or_mps_gpu": has_gpu,
        "is_low_resource": is_low_res,
        "optimal_workers": get_optimal_worker_count(),
        "optimal_batch_size": get_optimal_batch_size(torch_dev, ram_total_gb),
    }


def should_recommend_cloud_proxy(profile: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Evaluate Phase 4 Cloud Proxy trigger: RAM < 16GB (or <= 4 cores) and no CUDA/MPS GPU."""
    prof = profile or probe_system_profile()
    ram_gb = float(prof.get("ram_total_gb", 8.0))
    cpu_n = int(prof.get("cpu_count", 1))
    dev = str(prof.get("torch_device", "cpu"))
    has_gpu = dev in ("cuda", "mps")
    if not has_gpu and (ram_gb < 16.0 or cpu_n <= 4):
        return (
            True,
            f"RAM={ram_gb:.2f}GB (< 16GB) / CPU threads={cpu_n}, compute={dev} (no CUDA/MPS GPU)",
        )
    return (
        False,
        f"RAM={ram_gb:.2f}GB, CPU threads={cpu_n}, compute={dev}, hwaccel={prof.get('ffmpeg_hwaccel')}",
    )


def _probe_basic_video(video_path: str) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    info = json.loads(res.stdout or "{}")
    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})

    def _rat(val: str | None) -> float:
        if not val or val == "0/0":
            return 0.0
        parts = str(val).split("/")
        if len(parts) == 2 and float(parts[1]) > 0:
            return float(parts[0]) / float(parts[1])
        try:
            return float(val)
        except ValueError:
            return 0.0

    r_fps = _rat(v_stream.get("r_frame_rate"))
    avg_fps = _rat(v_stream.get("avg_frame_rate"))
    fps = avg_fps if (avg_fps > 1.0 and (r_fps <= 0 or r_fps > 240.0 or abs(r_fps - avg_fps) > 1.5)) else (r_fps or avg_fps or 30.0)
    w = int(v_stream.get("width", 1920) or 1920)
    h = int(v_stream.get("height", 1080) or 1080)
    dur = float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    return {
        "width": w,
        "height": h,
        "fps": round(fps, 4),
        "duration": round(dur, 3),
        "pix_fmt": str(v_stream.get("pix_fmt") or ""),
    }


def _compute_scaled_dims(src_w: int, src_h: int, max_short_edge: int | None = None, target_width: int | None = None) -> tuple[int, int]:
    """Compute even-aligned output dimensions preserving aspect ratio without upscaling."""
    if target_width is not None and target_width > 0:
        out_w = max(64, int(target_width) // 2 * 2)
        out_h = max(64, int(round(src_h * out_w / max(1, src_w))) // 2 * 2)
        return out_w, out_h
    if max_short_edge is not None and max_short_edge > 0:
        short = min(src_w, src_h)
        if short > max_short_edge:
            scale = float(max_short_edge) / float(short)
            out_w = max(64, int(round(src_w * scale)) // 2 * 2)
            out_h = max(64, int(round(src_h * scale)) // 2 * 2)
            return out_w, out_h
    return max(2, src_w // 2 * 2), max(2, src_h // 2 * 2)


def iter_video_frames_ffmpeg(
    video_path: str,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    max_short_edge: int | None = None,
    target_width: int | None = None,
    frame_stride: int = 1,
    meta: dict[str, Any] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Stream BGR24 frames one at a time via hardware-accelerated FFmpeg pipe (with CPU fallback)."""
    vinfo = meta or _probe_basic_video(video_path)
    src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
    pix_fmt = str(vinfo.get("pix_fmt") or "")
    out_w, out_h = _compute_scaled_dims(src_w, src_h, max_short_edge=max_short_edge, target_width=target_width)
    frame_bytes = out_w * out_h * 3

    vf_parts: list[str] = []
    stride = max(1, int(frame_stride))
    if stride > 1:
        vf_parts.append(f"select='not(mod(n\\,{stride}))'")
    if (out_w, out_h) != (src_w, src_h):
        vf_parts.append(f"scale={out_w}:{out_h}:flags=fast_bilinear")
    vf_args = ["-vf", ",".join(vf_parts)] if vf_parts else []
    vsync_args = ["-vsync", "vfr"] if stride > 1 else []

    trim_in: list[str] = []
    if start_sec and start_sec > 0.0:
        trim_in += ["-ss", f"{float(start_sec):.4f}"]
    if duration_sec is not None and duration_sec > 0.0:
        trim_in += ["-t", f"{float(duration_sec):.4f}"]

    for hw_args in get_ffmpeg_decode_candidates(for_nokey=False, pix_fmt=pix_fmt):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            *hw_args,
            *trim_in,
            "-i",
            str(video_path),
            *vsync_args,
            *vf_args,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=max(1024 * 1024, frame_bytes * 4),
        )
        yielded = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = bytearray()
                while len(buf) < frame_bytes:
                    chunk = proc.stdout.read(frame_bytes - len(buf))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(bytes(buf), dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                yield yielded * stride, frame
                yielded += 1
            proc.stdout.close()
            if proc.stderr:
                _ = proc.stderr.read()
                proc.stderr.close()
            ret = proc.wait()
            if yielded > 0 or ret == 0:
                return
        finally:
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr and not proc.stderr.closed:
                proc.stderr.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def extract_frames_at_indices_ffmpeg(
    video_path: str,
    frame_indices: list[int],
    max_short_edge: int | None = None,
    target_width: int | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[int, np.ndarray]:
    """Decode only a sparse set of exact frame indices via FFmpeg select filter (zero slow OpenCV seeks)."""
    unique_idx = sorted({max(0, int(i)) for i in frame_indices})
    if not unique_idx:
        return {}

    vinfo = meta or _probe_basic_video(video_path)
    src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
    pix_fmt = str(vinfo.get("pix_fmt") or "")
    out_w, out_h = _compute_scaled_dims(src_w, src_h, max_short_edge=max_short_edge, target_width=target_width)
    frame_bytes = out_w * out_h * 3

    expr = "+".join(f"eq(n\\,{i})" for i in unique_idx)
    vf = f"select='{expr}'"
    if (out_w, out_h) != (src_w, src_h):
        vf += f",scale={out_w}:{out_h}:flags=fast_bilinear"

    for hw_args in get_ffmpeg_decode_candidates(for_nokey=False, pix_fmt=pix_fmt):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            *hw_args,
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-vsync",
            "0",
            "-frames:v",
            str(len(unique_idx)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False)
        n_dec = len(res.stdout) // frame_bytes if frame_bytes > 0 else 0
        if n_dec > 0:
            arr = np.frombuffer(res.stdout[: n_dec * frame_bytes], dtype=np.uint8).reshape((n_dec, out_h, out_w, 3))
            return {unique_idx[k]: arr[k].copy() for k in range(min(n_dec, len(unique_idx)))}
        if res.returncode == 0:
            return {}
    return {}
