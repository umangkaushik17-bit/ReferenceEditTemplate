"""Foreground Subject Isolation & Temporally-Smoothed Silhouette Compositing (v3.0).

Supports three compositing modes without any silent dummy fallback:
  - alpha_cutout     : ProRes 4444 (.mov, yuva444p10le) with edge-decontaminated straight alpha for V1/V2/V3 depth titles.
  - silhouette_black : Solid white (#FFFFFF) foreground subject over pure black (#000000) background.
  - silhouette_live  : Solid white (#FFFFFF) foreground subject composited over original live background.

Features:
  - Hardware-accelerated FFmpeg pipe decoding (`cuda` / `videotoolbox` / `qsv` / `d3d11va` / CPU fallback; zero slow OpenCV HEVC seeks)
  - Dynamic PyTorch compute routing (`cuda` / `mps` / `dml` / multi-core `cpu`) via `hardware_config.py`
  - Micro-batched `torch.stack([B, 3, H, W])` inference (reduces CPU/GPU dispatch overhead while keeping peak RAM streaming-low)
  - Motion-adaptive temporal alpha smoothing & foreground edge color decontamination
  - Direct FFmpeg rawvideo stdin pipe encoding + subject presence / head-safe verification gates.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[3]
_SCOPES_DIR = _SCRIPTS_DIR.parents[1] / "balancing-primary-color-and-skins" / "scripts"
for _p in (str(_REPO_ROOT), str(_SCOPES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hardware_config import (  # noqa: E402
    get_optimal_batch_size,
    iter_video_frames_ffmpeg,
    resolve_torch_device,
)
from virtual_scopes import probe_video_stream_info  # noqa: E402


def _load_segmentation_backend(backbone: str = "mobilenet") -> dict[str, Any]:
    """Load PyTorch DeepLabV3 (CUDA/MPS/DirectML/CPU) or MediaPipe Selfie Segmentation."""
    dev_name, device = resolve_torch_device()

    if backbone == "mediapipe":
        try:
            import mediapipe as mp

            mp_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
            return {"type": "mediapipe", "segmenter": mp_seg, "device_name": "cpu_mediapipe", "device": None}
        except Exception as exc:
            print(f"[WARN] MediaPipe unavailable ({exc}); falling back to DeepLabV3 mobilenet.")
            backbone = "mobilenet"

    import torch
    from torchvision.models.segmentation import (
        DeepLabV3_MobileNet_V3_Large_Weights,
        DeepLabV3_ResNet50_Weights,
        deeplabv3_mobilenet_v3_large,
        deeplabv3_resnet50,
    )

    if backbone == "resnet50":
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        model = deeplabv3_resnet50(weights=weights)
    else:
        weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        model = deeplabv3_mobilenet_v3_large(weights=weights)

    if device is not None:
        model = model.to(device)
    model.eval()
    return {
        "type": "deeplab",
        "model": model,
        "preprocess": weights.transforms(),
        "torch": torch,
        "device_name": dev_name,
        "device": device,
    }


def _decontaminate_foreground_edges(frame_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replace background color bleed in semi-transparent edge pixels (0.02 < alpha < 0.85) with interior foreground color."""
    core_mask = (alpha >= 0.82).astype(np.uint8)
    edge_mask = (alpha > 0.02) & (alpha < 0.82)
    if np.count_nonzero(core_mask) < 32 or not np.any(edge_mask):
        return frame_bgr

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated_fg = cv2.dilate(frame_bgr * core_mask[..., None], kernel, iterations=2)
    dilated_w = cv2.dilate(core_mask, kernel, iterations=2)
    valid_replace = edge_mask & (dilated_w > 0)

    out = frame_bgr.copy()
    blend_w = np.clip((0.82 - alpha) / 0.80, 0.0, 1.0)[..., None]
    out_f = out.astype(np.float32)
    rep_f = dilated_fg.astype(np.float32)
    out[valid_replace] = np.clip(
        (1.0 - blend_w[valid_replace]) * out_f[valid_replace] + blend_w[valid_replace] * rep_f[valid_replace],
        0,
        255,
    ).astype(np.uint8)
    return out


def _postprocess_alpha_mask(
    raw_mask: np.ndarray,
    orig_w: int,
    orig_h: int,
    feather_px: int,
    prev_alpha: np.ndarray | None,
    temporal_smooth: float,
) -> np.ndarray:
    """Resize predicted soft matte, apply motion-adaptive temporal EMA, morphology, and feathering."""
    alpha_full = (
        cv2.resize(raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        if raw_mask.shape[:2] != (orig_h, orig_w)
        else raw_mask
    )
    if prev_alpha is not None and prev_alpha.shape == alpha_full.shape and temporal_smooth > 0.0:
        diff = np.abs(alpha_full - prev_alpha)
        adaptive_w = np.where(diff < 0.32, temporal_smooth, temporal_smooth * 0.25).astype(np.float32)
        alpha_full = (1.0 - adaptive_w) * alpha_full + adaptive_w * prev_alpha

    binary = (alpha_full >= 0.42).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    k = max(1, feather_px * 2 + 1)
    soft = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (k, k), 0)
    return np.clip(soft, 0.0, 1.0)


def _predict_person_alpha_batch(
    frames_bgr: list[np.ndarray],
    backend: dict[str, Any],
    infer_width: int = 480,
    feather_px: int = 3,
    prev_alpha: np.ndarray | None = None,
    temporal_smooth: float = 0.28,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Run micro-batched torch.stack inference + sequential temporal stabilization over a chunk of frames."""
    if not frames_bgr:
        return [], prev_alpha

    orig_h, orig_w = frames_bgr[0].shape[:2]
    raw_masks: list[np.ndarray] = []

    if backend["type"] == "mediapipe":
        for frame_bgr in frames_bgr:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = backend["segmenter"].process(rgb)
            rm = (
                res.segmentation_mask.astype(np.float32)
                if res.segmentation_mask is not None
                else np.zeros((orig_h, orig_w), dtype=np.float32)
            )
            raw_masks.append(rm)
    else:
        from PIL import Image

        torch_mod = backend["torch"]
        model = backend["model"]
        preprocess = backend["preprocess"]
        device = backend["device"]

        scale_h = max(64, (int(round(orig_h * infer_width / max(1, orig_w))) // 8) * 8)
        tensors = []
        for frame_bgr in frames_bgr:
            small_rgb = cv2.cvtColor(
                cv2.resize(frame_bgr, (infer_width, scale_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            tensors.append(preprocess(Image.fromarray(small_rgb)))

        batch_tensor = torch_mod.stack(tensors, dim=0)
        if device is not None:
            batch_tensor = batch_tensor.to(device)

        with torch_mod.no_grad():
            logits = model(batch_tensor)["out"]  # (B, 21, Ht, Wt)
            probs = torch_mod.softmax(logits, dim=1)
            person_prob_batch = probs[:, 15].detach().cpu().numpy()
            cls_map_batch = logits.argmax(1).detach().cpu().numpy()

        for cls_map, p_prob in zip(cls_map_batch, person_prob_batch):
            raw_masks.append(np.where((cls_map == 15) | (p_prob >= 0.48), p_prob, 0.0).astype(np.float32))

    stabilized_alphas: list[np.ndarray] = []
    cur_prev = prev_alpha
    for rm in raw_masks:
        soft = _postprocess_alpha_mask(rm, orig_w, orig_h, feather_px, cur_prev, temporal_smooth)
        stabilized_alphas.append(soft)
        cur_prev = soft

    return stabilized_alphas, cur_prev


def _predict_person_alpha(
    frame_bgr: np.ndarray,
    backend: dict[str, Any],
    infer_width: int = 480,
    feather_px: int = 3,
    prev_alpha: np.ndarray | None = None,
    temporal_smooth: float = 0.28,
) -> np.ndarray:
    """Single-frame compatibility wrapper around micro-batched alpha prediction."""
    alphas, _ = _predict_person_alpha_batch(
        [frame_bgr],
        backend=backend,
        infer_width=infer_width,
        feather_px=feather_px,
        prev_alpha=prev_alpha,
        temporal_smooth=temporal_smooth,
    )
    return alphas[0]


def _complete_person_head_and_lcc(alpha: np.ndarray, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Keep only the largest connected person component and return (cleaned_alpha, top_head_margin_pct)."""
    h, _ = alpha.shape[:2]
    bw = (alpha >= 0.35).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_lbl <= 1:
        return alpha, 100.0

    best_i = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    clean_a = np.where(labels == best_i, alpha, 0.0).astype(np.float32)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_a = cv2.morphologyEx(clean_a, cv2.MORPH_CLOSE, kernel)

    ys = np.where(clean_a >= 0.40)[0]
    top_margin_pct = (float(ys.min()) / float(max(1, h))) * 100.0 if ys.size > 0 else 100.0
    return clean_a, round(top_margin_pct, 2)


def enforce_depth_sandwich_width_ratio(
    alpha: np.ndarray,
    text_width_pct: float = 25.0,
    max_occlusion_ratio: float = 0.52,
) -> np.ndarray:
    """Constrain depth-sandwich foreground alpha width so both outer letters stay readable."""
    _, w = alpha.shape[:2]
    max_subj_sigma = max(0.035, (text_width_pct / 100.0) * max_occlusion_ratio * 0.5)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    _, x_idx = np.where(alpha >= 0.35)
    cx_norm = float(np.mean(x_idx)) / float(max(1, w)) if x_idx.size > 0 else 0.50
    col_envelope = np.exp(-0.5 * ((xs - cx_norm) / max_subj_sigma) ** 2).astype(np.float32)
    return alpha * col_envelope


def render_clean_white_flash_cutout(
    frame_bgr: np.ndarray,
    alpha: np.ndarray,
    flash_target: str = "subject",
) -> np.ndarray:
    """Render solid warm-white (#FAFBF2) silhouette flash without raw negative inversion."""
    a2 = alpha[:, :, 0] if alpha.ndim == 3 else alpha
    core = (a2 >= 0.58).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, kernel)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, kernel)
    solid_a = (cv2.GaussianBlur(core, (3, 3), 0.8).astype(np.float32) / 255.0)[..., None]

    fr_f = frame_bgr.astype(np.float32)
    if flash_target == "background":
        white_bg = np.full_like(fr_f, (235.0, 247.0, 245.0))
        bright_subj = np.clip(fr_f * 1.04 + 4.0, 0.0, 255.0)
        return np.clip(white_bg * (1.0 - solid_a) + bright_subj * solid_a, 0, 255).astype(np.uint8)
    white_subj = np.full_like(fr_f, (242.0, 251.0, 250.0))
    return np.clip(fr_f * (1.0 - solid_a) + white_subj * solid_a, 0, 255).astype(np.uint8)


def _flush_compositing_batch(
    batch_frames: list[np.ndarray],
    backend: dict[str, Any],
    infer_width: int,
    prev_alpha: np.ndarray | None,
    temporal_smooth: float,
    mode: str,
    proc: subprocess.Popen[bytes],
    coverages: list[float],
    head_margins: list[float],
) -> tuple[np.ndarray | None, int]:
    """Run micro-batched inference, post-process masks, and stream encoded bytes directly to FFmpeg."""
    alphas, next_prev = _predict_person_alpha_batch(
        batch_frames,
        backend=backend,
        infer_width=infer_width,
        prev_alpha=prev_alpha,
        temporal_smooth=temporal_smooth,
    )
    assert proc.stdin is not None
    written_cnt = 0
    for frame, raw_alpha in zip(batch_frames, alphas):
        alpha, top_margin_pct = _complete_person_head_and_lcc(raw_alpha, frame)
        next_prev = alpha
        cov_pct = float(np.mean(alpha > 0.5) * 100.0)
        coverages.append(cov_pct)
        head_margins.append(top_margin_pct)

        if mode == "silhouette_black":
            white_fg = np.full_like(frame, 255, dtype=np.float32)
            out_bgr = (white_fg * alpha[..., None]).astype(np.uint8)
            proc.stdin.write(out_bgr.tobytes())
        elif mode == "silhouette_live":
            white_fg = np.full_like(frame, 255, dtype=np.float32)
            comp = white_fg * alpha[..., None] + frame.astype(np.float32) * (1.0 - alpha[..., None])
            out_bgr = np.clip(comp, 0, 255).astype(np.uint8)
            proc.stdin.write(out_bgr.tobytes())
        else:
            clean_bgr = _decontaminate_foreground_edges(frame, alpha)
            alpha_u8 = (alpha * 255.0).astype(np.uint8)
            bgra = cv2.merge([clean_bgr[:, :, 0], clean_bgr[:, :, 1], clean_bgr[:, :, 2], alpha_u8])
            proc.stdin.write(bgra.tobytes())
        written_cnt += 1
    return next_prev, written_cnt


def isolate_subject(
    input_video: str,
    output_mov: str,
    mode: str = "alpha_cutout",
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    backbone: str = "mobilenet",
    min_coverage_pct: float = 0.5,
    temporal_smooth: float = 0.28,
    verify_head_safe: bool = True,
    min_head_margin_pct: float = 1.2,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Segment foreground human subject using micro-batched GPU/CPU inference & HW FFmpeg pipes."""
    in_p = Path(input_video)
    if not in_p.exists():
        raise FileNotFoundError(f"Input video not found: {input_video}")

    out_p = Path(output_mov)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out_p = out_p.parent / f"._tmp_encode_{out_p.name}"

    vmeta = probe_video_stream_info(str(in_p))
    w = int(vmeta["width"])
    h = int(vmeta["height"])
    fps = float(vmeta["fps"] or 30.0)
    total_dur = float(vmeta["duration"] or 0.0)
    if total_dur > 0.0 and start_sec >= total_dur:
        raise ValueError(f"Start offset {start_sec}s exceeds source duration {total_dur}s for {input_video}")

    backend = _load_segmentation_backend(backbone=backbone)
    infer_w = 512 if backend["device_name"] in ("cuda", "mps", "dml", "directml") else 448
    eff_batch = max(1, int(batch_size)) if batch_size else get_optimal_batch_size(backend["device_name"], high_res_vfx=True)

    in_pix_fmt = "bgra" if mode == "alpha_cutout" else "bgr24"
    out_pix_fmt = "yuva444p10le" if mode == "alpha_cutout" else "yuv420p"
    codec = "prores_ks" if out_p.suffix.lower() == ".mov" else "libx264"

    ffmpeg_cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        in_pix_fmt,
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-c:v",
        codec,
    ]
    if codec == "prores_ks":
        ffmpeg_cmd += ["-profile:v", "4"]
    ffmpeg_cmd += ["-pix_fmt", out_pix_fmt, str(tmp_out_p)]

    coverages: list[float] = []
    head_margins: list[float] = []
    written = 0
    prev_alpha: np.ndarray | None = None
    proc: subprocess.Popen[bytes] | None = None

    try:
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None

        buf_frames: list[np.ndarray] = []
        for _, frame in iter_video_frames_ffmpeg(
            str(in_p),
            start_sec=start_sec,
            duration_sec=duration_sec,
            frame_stride=1,
            meta=vmeta,
        ):
            buf_frames.append(frame)
            if len(buf_frames) >= eff_batch:
                prev_alpha, w_cnt = _flush_compositing_batch(
                    buf_frames,
                    backend,
                    infer_w,
                    prev_alpha,
                    temporal_smooth,
                    mode,
                    proc,
                    coverages,
                    head_margins,
                )
                written += w_cnt
                buf_frames.clear()

        if buf_frames:
            prev_alpha, w_cnt = _flush_compositing_batch(
                buf_frames,
                backend,
                infer_w,
                prev_alpha,
                temporal_smooth,
                mode,
                proc,
                coverages,
                head_margins,
            )
            written += w_cnt
            buf_frames.clear()

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encode failed (exit {ret}): {stderr_bytes.decode('utf-8', errors='ignore')}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()

    mean_cov = float(np.mean(coverages)) if coverages else 0.0
    max_cov = float(np.max(coverages)) if coverages else 0.0
    med_head_margin = float(np.median(head_margins)) if head_margins else 100.0
    head_safe = bool(med_head_margin >= min_head_margin_pct)
    if written == 0 or max_cov < min_coverage_pct or (verify_head_safe and not head_safe):
        if tmp_out_p.exists():
            tmp_out_p.unlink()
        raise RuntimeError(
            f"[ERROR] Subject cutout failed quality gate in {input_video} [{start_sec:.2f}s..]: "
            f"max_cov={max_cov:.2f}% (min={min_coverage_pct:.2f}%), "
            f"median_top_head_margin={med_head_margin:.2f}% (min={min_head_margin_pct:.2f}%, head_safe={head_safe}). "
            f"Select a frame window where the subject's full head and torso are inside the frame."
        )

    shutil.move(str(tmp_out_p), str(out_p))
    return {
        "output": out_p.as_posix(),
        "mode": mode,
        "device": backend["device_name"],
        "batch_size": eff_batch,
        "frames": written,
        "fps": round(fps, 3),
        "mean_subject_coverage_pct": round(mean_cov, 2),
        "max_subject_coverage_pct": round(max_cov, 2),
        "median_top_head_margin_pct": round(med_head_margin, 2),
        "head_safe": head_safe,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolate foreground subject using batched GPU/CPU DeepLabV3 or MediaPipe + ProRes 4444 pipe.")
    parser.add_argument("--input", required=True, help="Source video path")
    parser.add_argument("--output", required=True, help="Output .mov (or .mp4 for opaque silhouette modes)")
    parser.add_argument(
        "--mode",
        choices=["alpha_cutout", "silhouette_black", "silhouette_live"],
        default="alpha_cutout",
        help="Compositing output mode",
    )
    parser.add_argument("--start_sec", type=float, default=0.0, help="Optional trim start in seconds")
    parser.add_argument("--duration_sec", type=float, default=None, help="Optional trim duration in seconds")
    parser.add_argument("--backbone", choices=["mobilenet", "resnet50", "mediapipe"], default="mobilenet")
    parser.add_argument("--min_coverage_pct", type=float, default=0.5, help="Fail loudly if subject coverage below threshold")
    parser.add_argument("--temporal_smooth", type=float, default=0.28, help="Temporal EMA smoothing weight [0..0.7]")
    parser.add_argument("--batch_size", type=int, default=None, help="Override inference micro-batch size")
    args = parser.parse_args()

    res = isolate_subject(
        args.input,
        args.output,
        mode=args.mode,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        backbone=args.backbone,
        min_coverage_pct=args.min_coverage_pct,
        temporal_smooth=args.temporal_smooth,
        batch_size=args.batch_size,
    )
    print(
        f"[OK] Exported {res['mode']} -> {res['output']} "
        f"({res['frames']}f @ {res['fps']}fps, device={res['device']}, batch={res['batch_size']}, cov={res['mean_subject_coverage_pct']}%)",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
