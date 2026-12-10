"""Peak Cinematic Subclip Optimizer & Style-to-Footage Slot Planner (v2.1).

Computes:
- 4D CV moment quality (optical-flow camera stability, Laplacian focus sharpness,
  rule-of-thirds visual energy, exposure safety) via true adaptive sub-second frame sampling
- Visual-environment coherence (green/outdoor consistency)
- Semantic slot matching (32-D visual fingerprint cosine similarity, shot scale, camera motion continuity)
- PyTorch DeepLabV3 person-subject presence verification (GPU/CPU auto-detected)
- Frame-snapped & beat-locked cut timing + Premiere Pro tick conversion (`254016000000` ticks/sec)
- Track A2 pre-cut SFX transient placement plan, Speed-Ramp curves, and Punch-In zoom keyframes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

import cv2
import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[3]
_SCOPES_DIR = _SCRIPTS_DIR.parents[1] / "balancing-primary-color-and-skins" / "scripts"
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR), str(_SCOPES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hardware_config import get_optimal_batch_size  # noqa: E402
from index_raw_media import _get_deeplab_person_model  # noqa: E402
from virtual_scopes import (  # noqa: E402
    adaptive_sample_frames,
    seconds_to_premiere_ticks,
    snap_time_to_frame,
)

_CLIP_ANALYSIS_CACHE: dict[str, dict[str, Any]] = {}
_COLOR_TRANSFER_CACHE: dict[str, str] = {}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _probe_color_transfer_fast(clip_obj: dict[str, Any]) -> str:
    """Detect Rec. 2100 HLG (arib-std-b67), Rec. 709, or sRGB for color-batch grouping."""
    cached_ct = clip_obj.get("color_transfer")
    if cached_ct:
        return str(cached_ct)
    p_str = str(clip_obj.get("path") or clip_obj.get("source_path") or "")
    if not p_str:
        return "bt709"
    if clip_obj.get("is_image") or Path(p_str).suffix.lower() in _IMAGE_EXTS:
        return "srgb"
    if p_str in _COLOR_TRANSFER_CACHE:
        return _COLOR_TRANSFER_CACHE[p_str]
    ct = "bt709"
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_transfer",
                "-of",
                "default=nw=1:nk=1",
                p_str,
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        val = (res.stdout or "").strip().lower()
        if val:
            ct = val
    except Exception:
        pass
    _COLOR_TRANSFER_CACHE[p_str] = ct
    return ct


def _assign_lighting_groups(
    slot_assignments: list[dict[str, Any]],
    clip_meta_by_name: dict[str, dict[str, Any]],
    max_groups: int = 5,
) -> dict[str, Any]:
    """Cluster planned clips into <= max_groups lighting buckets and elect 1 hero anchor per group."""
    raw_groups: dict[str, list[dict[str, Any]]] = {}
    for seg in slot_assignments:
        cmeta = clip_meta_by_name.get(seg.get("assigned_clip", ""), {})
        scopes = cmeta.get("scopes_baseline", {})
        lu = scopes.get("luma_ire", {})
        cast = scopes.get("rgb_parade_cast", {})
        env = cmeta.get("environment", {})
        ct = seg.get("color_transfer") or _probe_color_transfer_fast(cmeta or seg)
        seg["color_transfer"] = ct

        mid = float(lu.get("p50_mid", 50.0))
        warm_delta = float(cast.get("r_bias", 0.0)) - float(cast.get("b_bias", 0.0))
        scene = str(env.get("scene_category") or "")
        env_tag = "outdoor" if "outdoor" in scene else "indoor"

        if ct == "arib-std-b67":
            base_grp = f"hlg_{env_tag}_{'warm' if warm_delta >= 2.0 else 'neutral'}"
        else:
            luma_tag = "dark" if mid < 46.0 else ("bright" if mid > 57.0 else "balanced")
            tone_tag = "warm" if warm_delta >= 3.0 else ("cool" if warm_delta < 0.8 else "neutral")
            base_grp = f"{env_tag}_{luma_tag}_{tone_tag}"

        seg["_raw_lighting_group"] = base_grp
        seg["_mid_ire"] = mid
        raw_groups.setdefault(base_grp, []).append(seg)

    # Merge smallest non-HLG groups if total exceeds max_groups
    ordered_keys = sorted(raw_groups.keys(), key=lambda k: (0 if k.startswith("hlg_") else 1, -len(raw_groups[k])))
    kept_keys = ordered_keys[:max_groups]
    for extra_k in ordered_keys[max_groups:]:
        extra_segs = raw_groups.pop(extra_k)
        avg_mid = float(np.mean([s["_mid_ire"] for s in extra_segs]))
        best_target = min(
            kept_keys,
            key=lambda k: abs(float(np.mean([s["_mid_ire"] for s in raw_groups[k]])) - avg_mid)
            + (100.0 if k.startswith("hlg_") != extra_k.startswith("hlg_") else 0.0),
        )
        raw_groups[best_target].extend(extra_segs)

    group_summary: dict[str, Any] = {}
    for g_idx, g_name in enumerate(sorted(raw_groups.keys()), start=1):
        members = raw_groups[g_name]
        # Elect the member with highest quality_score & non-clipped midtones as hero
        hero_seg = max(
            members,
            key=lambda s: float(s.get("quality_score", 0.0)) - abs(float(s.get("_mid_ire", 50.0)) - 52.0) * 0.01,
        )
        hero_slot = int(hero_seg["slot_id"])
        for s in members:
            s["lighting_group_id"] = g_name
            s["is_hero_color_anchor"] = int(s["slot_id"]) == hero_slot
            s.pop("_raw_lighting_group", None)
            s.pop("_mid_ire", None)
        group_summary[g_name] = {
            "group_index": g_idx,
            "hero_slot_id": hero_slot,
            "hero_clip": hero_seg.get("assigned_clip"),
            "color_transfer": hero_seg.get("color_transfer"),
            "member_slots": [int(s["slot_id"]) for s in members],
            "clip_count": len(members),
        }
    return group_summary


def compute_focus_score(gray: np.ndarray) -> float:
    """Laplacian variance edge crispness mapped cleanly to [0, 1]."""
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(min(1.0, lap / 500.0))


def compute_composition_energy(gray: np.ndarray) -> float:
    """Rule-of-thirds / central subject Sobel edge balance mapped to [0, 1]."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    h, w = mag.shape
    roi = mag[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
    return float(min(1.0, (float(np.mean(roi)) / 45.0) if roi.size else 0.0))


def compute_exposure_score(gray: np.ndarray) -> float:
    """Reward balanced midtones (90-165), penalize severe underexposure or highlight blowout."""
    mean_v = float(np.mean(gray))
    clip_hi = float(np.mean(gray > 248))
    clip_lo = float(np.mean(gray < 10))
    mid_fit = max(0.0, 1.0 - abs(mean_v - 122.0) / 110.0)
    return float(max(0.0, mid_fit - 1.5 * clip_hi - 1.2 * clip_lo))


def _estimate_person_coverage_batch(frames_bgr: list[np.ndarray]) -> tuple[list[float], list[float], list[float]]:
    """Run batched DeepLabV3 inference via torch.stack([N, 3, H, W]) across candidate frames."""
    if not frames_bgr:
        return [], [], []
    bundle = _get_deeplab_person_model()
    if bundle is None:
        n = len(frames_bgr)
        return [0.0] * n, [0.0] * n, [100.0] * n

    import torch
    from PIL import Image

    model, preprocess, dev_name, device = bundle
    ref_h, ref_w = frames_bgr[0].shape[:2]
    target_w = 320
    target_h = max(180, (int(round(target_w * ref_h / max(1, ref_w))) // 8) * 8)

    tensors = []
    for fr in frames_bgr:
        small = cv2.resize(fr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        tensors.append(preprocess(pil_img))

    batch_tensor = torch.stack(tensors, dim=0)
    batch_size = get_optimal_batch_size(dev_name)
    preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tensors), batch_size):
            chunk = batch_tensor[i : i + batch_size]
            if device is not None:
                chunk = chunk.to(device)
            out = model(chunk)["out"]
            preds_list.append(out.argmax(1).byte().cpu().numpy())

    all_preds = np.concatenate(preds_list, axis=0)
    covs, aligns, head_margins = [], [], []
    for preds in all_preds:
        mask = preds == 15
        cov_pct = float(np.mean(mask) * 100.0)
        if cov_pct < 0.4:
            covs.append(round(cov_pct, 2))
            aligns.append(0.0)
            head_margins.append(100.0)
            continue
        mh, mw = mask.shape[:2]
        ys, xs = np.where(mask)
        top_margin_pct = round(float(ys.min()) / max(1, mh) * 100.0, 2)
        cx = float(np.mean(xs) / max(1, mw))
        cy = float(np.mean(ys) / max(1, mh))
        align = max(0.0, 1.0 - (abs(cx - 0.5) * 1.4 + abs(cy - 0.52) * 0.8))
        covs.append(round(cov_pct, 2))
        aligns.append(round(align, 3))
        head_margins.append(top_margin_pct)
    return covs, aligns, head_margins


def _estimate_person_coverage(frame_bgr: np.ndarray) -> tuple[float, float, float]:
    """Return (person_coverage_pct, center_alignment_0_to_1, top_head_margin_pct) for a single BGR frame."""
    covs, aligns, hms = _estimate_person_coverage_batch([frame_bgr])
    return covs[0], aligns[0], hms[0]


def _analyze_clip_cached(
    clip_path: str,
    require_person: bool = False,
    sample_fps: float = 5.0,
) -> dict[str, Any] | None:
    """Decode & cache container keyframes + 4D CV scores + optional batched DeepLabV3 person tracks once per clip."""
    key = str(Path(clip_path).resolve())
    cached = _CLIP_ANALYSIS_CACHE.get(key)
    if cached is not None:
        if require_person and not cached.get("person_computed"):
            frames_for_scan = cached.get("frames") or []
            if not frames_for_scan:
                times_f, frames_for_scan, _ = adaptive_sample_frames(
                    clip_path, target_width=480, sample_fps=sample_fps, max_frames=8
                )
                if frames_for_scan:
                    cached["times"] = times_f
            p_covs, p_aligns, p_head_margins = _estimate_person_coverage_batch(frames_for_scan)
            cached["person_covs"] = p_covs
            cached["person_aligns"] = p_aligns
            cached["person_head_margins"] = p_head_margins
            cached["person_computed"] = True
        return cached

    times, frames, meta = adaptive_sample_frames(
        clip_path,
        target_width=480,
        sample_fps=sample_fps,
        max_frames=16,
    )
    if len(times) < 2:
        return None

    focus_scores: list[float] = []
    comp_scores: list[float] = []
    exp_scores: list[float] = []
    stability_scores: list[float] = []
    motion_mags: list[float] = []

    prev_gray: np.ndarray | None = None
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        focus_scores.append(compute_focus_score(gray))
        comp_scores.append(compute_composition_energy(gray))
        exp_scores.append(compute_exposure_score(gray))
        stab = 0.85
        mag = 0.0
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, cast(Any, None), 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = float(np.median(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)))
            stab = float(max(0.0, 1.0 - (mag / 18.0)))
        stability_scores.append(stab)
        motion_mags.append(mag)
        prev_gray = gray

    if require_person:
        p_covs, p_aligns, p_head_margins = _estimate_person_coverage_batch(frames)
    else:
        p_covs, p_aligns, p_head_margins = [], [], []

    entry = {
        "times": times,
        "frames": frames,
        "dur": float(meta.get("duration") or times[-1]),
        "fps": float(meta.get("fps") or 30.0),
        "focus": focus_scores,
        "comp": comp_scores,
        "exp": exp_scores,
        "stab": stability_scores,
        "motion": motion_mags,
        "person_covs": p_covs,
        "person_aligns": p_aligns,
        "person_head_margins": p_head_margins,
        "person_computed": require_person,
    }
    _CLIP_ANALYSIS_CACHE[key] = entry
    return entry


def analyze_clip_moments(
    clip_path: str,
    target_duration: float,
    sample_fps: float = 5.0,
    min_in_sec: float = 0.0,
    max_out_sec: float | None = None,
    exclude_windows: list[tuple[float, float]] | None = None,
    require_person: bool = False,
    min_person_pct: float = 2.0,
) -> dict[str, Any] | None:
    """Search clip timeline for optimal non-overlapping [t_in, t_out] cinematic window."""
    eff_sample_fps = max(sample_fps, 8.0 if target_duration < 0.6 else 5.0)
    data = _analyze_clip_cached(clip_path, require_person=require_person, sample_fps=eff_sample_fps)
    if data is None:
        return None

    is_img = bool(data.get("is_image", False)) or Path(clip_path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    dur = data["dur"]
    fps = data["fps"]
    times = np.array(data["times"], dtype=np.float64)
    if dur <= 0.05 or times.size < 2:
        return None

    t_limit = min(dur, max_out_sec) if max_out_sec is not None else dur
    eff_target = min(max(0.08, float(target_duration)), max(0.08, t_limit - min_in_sec - 0.05))
    max_start = max(min_in_sec, t_limit - eff_target)

    if is_img:
        # Still frame image: fixed at t_in = 0.0 with target duration
        p_cov = round(float(data["person_covs"][0]), 2) if data.get("person_covs") else 0.0
        p_al = round(float(data["person_aligns"][0]), 3) if data.get("person_aligns") else 0.0
        p_hm = round(float(data["person_head_margins"][0]), 2) if data.get("person_head_margins") else 100.0
        img_score = 0.85
        if require_person:
            if p_cov < min_person_pct or p_hm < 2.0:
                img_score -= 2.5
            else:
                img_score += 0.45 * min(1.0, p_cov / 15.0) + 0.35 * p_al

        out_s = snap_time_to_frame(eff_target, fps)
        return {
            "file_path": Path(clip_path).as_posix(),
            "source_duration_sec": round(dur, 3),
            "source_fps": round(fps, 3),
            "recommended_in_sec": 0.0,
            "recommended_out_sec": round(out_s, 3),
            "recommended_in_ticks": 0,
            "recommended_out_ticks": seconds_to_premiere_ticks(out_s),
            "target_duration_sec": round(target_duration, 3),
            "quality_score": round(float(img_score), 3),
            "is_image": True,
            "metrics": {
                "stability": 1.0,
                "focus": round(float(data["focus"][0]), 3) if data.get("focus") else 0.85,
                "composition": round(float(data["comp"][0]), 3) if data.get("comp") else 0.80,
                "exposure": round(float(data["exp"][0]), 3) if data.get("exp") else 0.85,
                "peak_action_offset_sec": 0.0,
                "person_coverage_pct": p_cov,
                "person_alignment": p_al,
                "top_head_margin_pct": p_hm,
                "head_safe": bool(p_hm >= 2.0),
                "is_still_frame": True,
            },
        }

    grid_step = min(0.30, max(0.10, eff_target * 0.75))
    candidates = np.arange(min_in_sec, max_start + 1e-6, grid_step)
    if candidates.size == 0:
        candidates = np.array([min_in_sec])

    excl = exclude_windows or []
    best_score = -1e9
    best_in = float(candidates[0])
    best_metrics: dict[str, Any] = {}

    for t_s in candidates:
        t_s = float(t_s)
        t_e = min(t_limit, t_s + eff_target)
        if any(min(t_e, ex_e) - max(t_s, ex_s) > 0.06 for ex_s, ex_e in excl):
            continue

        t_mid = 0.5 * (t_s + t_e)
        probe_ts = np.array([t_s, t_mid, t_e], dtype=np.float64)
        avg_foc = float(np.asarray(np.interp(probe_ts, times, data["focus"]), dtype=np.float64).mean())
        avg_stab = float(np.asarray(np.interp(probe_ts, times, data["stab"]), dtype=np.float64).mean())
        avg_comp = float(np.asarray(np.interp(probe_ts, times, data["comp"]), dtype=np.float64).mean())
        avg_exp = float(np.asarray(np.interp(probe_ts, times, data["exp"]), dtype=np.float64).mean())
        raw_quality = 0.32 * avg_stab + 0.28 * avg_foc + 0.22 * avg_comp + 0.18 * avg_exp

        # Locate peak action/motion frame offset inside the window for beat-drop synchronization
        idx_s = int(np.argmin(np.abs(times - t_s)))
        idx_m = int(np.argmin(np.abs(times - t_mid)))
        idx_e = int(np.argmin(np.abs(times - t_e)))
        lo, hi = min(idx_s, idx_e), max(idx_s, idx_e) + 1
        win_motions = data["motion"][lo:hi]
        peak_rel_idx = int(np.argmax(win_motions)) if win_motions else 0
        peak_time = float(times[min(len(times) - 1, lo + peak_rel_idx)])
        peak_offset_sec = round(max(0.0, min(eff_target, peak_time - t_s)), 3)

        person_cov = 0.0
        person_align = 0.0
        head_margin_pct = 100.0
        if require_person and data.get("person_computed"):
            cov_s = data["person_covs"][idx_s]
            cov_m = data["person_covs"][idx_m]
            al_s = data["person_aligns"][idx_s]
            al_m = data["person_aligns"][idx_m]
            hm_s = data.get("person_head_margins", [100.0] * len(times))[idx_s]
            hm_m = data.get("person_head_margins", [100.0] * len(times))[idx_m]
            person_cov = min(cov_s, cov_m) if cov_s > 0 and cov_m > 0 else max(cov_s, cov_m) * 0.5
            person_align = (al_s + al_m) * 0.5
            head_margin_pct = min(hm_s, hm_m)
            # Reject / heavily penalize windows where person coverage is too low OR head is clipped at top border (<= 2.0% H)
            if person_cov < min_person_pct or head_margin_pct < 2.0:
                raw_quality -= 2.5
            else:
                raw_quality += 0.45 * min(1.0, person_cov / 15.0) + 0.35 * person_align

        if raw_quality > best_score:
            best_score = raw_quality
            best_in = t_s
            best_metrics = {
                "stability": round(avg_stab, 3),
                "focus": round(avg_foc, 3),
                "composition": round(avg_comp, 3),
                "exposure": round(avg_exp, 3),
                "peak_action_offset_sec": peak_offset_sec,
                "person_coverage_pct": round(person_cov, 2),
                "person_alignment": round(person_align, 3),
                "top_head_margin_pct": round(head_margin_pct, 2),
                "head_safe": bool(head_margin_pct >= 2.0),
            }

    if not best_metrics:
        best_in = float(min_in_sec)
        best_score = 0.5
        best_metrics = {
            "stability": round(float(np.mean(data["stab"])), 3),
            "focus": round(float(np.mean(data["focus"])), 3),
            "composition": round(float(np.mean(data["comp"])), 3),
            "exposure": round(float(np.mean(data["exp"])), 3),
            "peak_action_offset_sec": round(0.5 * target_duration, 3),
            "person_coverage_pct": 0.0,
            "person_alignment": 0.0,
            "overlap_relaxed": True,
        }

    in_sec = snap_time_to_frame(best_in, fps)
    out_sec = snap_time_to_frame(min(t_limit, in_sec + target_duration), fps)
    return {
        "file_path": Path(clip_path).as_posix(),
        "source_duration_sec": round(dur, 3),
        "source_fps": round(fps, 3),
        "recommended_in_sec": round(in_sec, 3),
        "recommended_out_sec": round(out_sec, 3),
        "recommended_in_ticks": seconds_to_premiere_ticks(in_sec),
        "recommended_out_ticks": seconds_to_premiere_ticks(out_sec),
        "target_duration_sec": round(target_duration, 3),
        "quality_score": round(float(best_score), 3),
        "metrics": best_metrics,
    }


def _resolve_clip_path(clip_name_or_path: str, raw_index: dict[str, Any] | None = None) -> str | None:
    """Resolve clip filename or path across raw_scene_index, a_roll/, and b_roll/."""
    cand = Path(clip_name_or_path)
    if cand.exists():
        return cand.as_posix()
    if raw_index:
        for c in raw_index.get("clips", []):
            if c.get("file_name") == cand.name or c.get("path") == clip_name_or_path:
                if Path(c["path"]).exists():
                    return c["path"]
    for sub in ("a_roll", "b_roll"):
        p = Path("01_raw_media") / sub / cand.name
        if p.exists():
            return p.as_posix()
    return None


def _score_clip_theme_fit(
    clip_entry: dict[str, Any],
    coherence_target: dict[str, Any],
    project_median_green: float = 0.0,
) -> tuple[bool, float]:
    """Return (is_eligible, coherence_score) so indoor/enclosed low-green outliers are excluded when alpine/outdoor consistency applies."""
    env = clip_entry.get("environment", {})
    green_f = float(env.get("green_fraction", 0.0))
    sky_f = float(env.get("sky_blue_fraction", 0.0))
    likely_indoor = bool(env.get("likely_indoor", False))

    need_outdoor = bool(coherence_target.get("outdoor_scene_consistency_required", False))
    tgt_green = float(coherence_target.get("mean_green_fraction", 0.0))

    if need_outdoor and (
        likely_indoor
        or (tgt_green >= 0.08 and green_f < 0.025 and sky_f < 0.025)
        or (project_median_green >= 0.15 and green_f < 0.05 and sky_f < 0.045)
    ):
        return False, -1.0

    if tgt_green > 0:
        fit = 1.0 - min(1.0, abs(green_f - tgt_green) / max(0.25, tgt_green))
    else:
        fit = 0.7
    return True, round(0.6 * fit + 0.4 * min(1.0, green_f * 2.5 + sky_f * 1.5), 3)


def _compute_semantic_slot_affinity(
    clip_entry: dict[str, Any],
    slot_entry: dict[str, Any],
    prev_motion: str | None = None,
) -> float:
    """Compute [0..1] affinity between a candidate raw clip and a reference narrative slot (embedding + scale + motion continuity)."""
    c_sem = clip_entry.get("shot_semantics", {})
    c_vec = c_sem.get("visual_fingerprint") or []
    s_vec = slot_entry.get("visual_fingerprint") or []

    cos_sim = 0.5
    if len(c_vec) == 32 and len(s_vec) == 32:
        a = np.array(c_vec, dtype=np.float32)
        b = np.array(s_vec, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom > 1e-6:
            cos_sim = float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))

    scale_bonus = 0.0
    c_scale = c_sem.get("shot_scale", "unknown")
    s_scale = slot_entry.get("shot_scale", "unknown")
    if c_scale != "unknown" and s_scale != "unknown":
        if c_scale == s_scale:
            scale_bonus = 0.20
        elif {"extreme_wide_scenic", "wide_establishing"} >= {c_scale, s_scale}:
            scale_bonus = 0.10

    motion_bonus = 0.0
    c_mot = c_sem.get("camera_motion", "static_locked")
    s_mot = slot_entry.get("camera_motion", "static_locked")
    if c_mot == s_mot and c_mot != "static_locked":
        motion_bonus += 0.15
    # Penalize jarring opposite pan reversals on back-to-back cuts
    opposites = {("pan_left", "pan_right"), ("pan_right", "pan_left"), ("tilt_up", "tilt_down"), ("tilt_down", "tilt_up")}
    if prev_motion and (prev_motion, c_mot) in opposites:
        motion_bonus -= 0.18

    return round(float(np.clip(0.65 * cos_sim + scale_bonus + motion_bonus, 0.0, 1.0)), 3)


def _build_a2_sfx_plan(
    slot_assignments: list[dict[str, Any]],
    aperture_curve: dict[str, Any],
    typography_plan: dict[str, Any],
    seq_fps: float,
    vault_path: str = "04_assets/vault_index.json",
    layer5_sfx: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Synthesize Track A2 SFX placements aligned 3-5 frames BEFORE visual cuts, unlocks, title pops & Layer 5 cues."""
    vault_sfx: dict[str, dict[str, Any]] = {}
    vp = Path(vault_path)
    if vp.exists():
        try:
            vd = json.loads(vp.read_text(encoding="utf-8"))
            sfx_list = vd.get("sfx", [])
            if isinstance(sfx_list, list):
                for item in sfx_list:
                    if isinstance(item, dict) and item.get("category"):
                        vault_sfx[item["category"]] = item
        except Exception:
            pass

    whoosh = vault_sfx.get(
        "transition_whoosh",
        {"id": "whoosh_fast_01", "filename": "04_assets/sfx/whoosh_fast_01.wav", "peak_transient_ms": 320, "recommended_gain_db": -14},
    )
    impact = vault_sfx.get(
        "impact_hook",
        {"id": "sub_drop_heavy_01", "filename": "04_assets/sfx/sub_drop_heavy_01.wav", "peak_transient_ms": 110, "recommended_gain_db": -12},
    )
    pop_ui = vault_sfx.get(
        "graphic_pop",
        {"id": "pop_click_ui_01", "filename": "04_assets/sfx/pop_click_ui_01.wav", "peak_transient_ms": 40, "recommended_gain_db": -16},
    )
    riser = vault_sfx.get(
        "tension_riser",
        {"id": "riser_swell_01", "filename": "04_assets/sfx/riser_swell_01.wav", "peak_transient_ms": 1200, "recommended_gain_db": -15},
    )

    pre_cut_lead_sec = 4.0 / max(24.0, seq_fps)  # 4 frames before visual cut (Rule 3 of pacing-and-retention.md)
    placements: list[dict[str, Any]] = []

    # 1. Aperture slit unlock / drop impact
    unlock = aperture_curve.get("slit_unlock")
    if isinstance(unlock, dict) and unlock.get("slit_open_sec") is not None:
        u_sec = float(unlock["slit_open_sec"])
        start_s = snap_time_to_frame(max(0.0, u_sec - impact["peak_transient_ms"] / 1000.0 - pre_cut_lead_sec), seq_fps)
        placements.append(
            {
                "track": "A2",
                "event_type": "aperture_slit_unlock_impact",
                "sfx_id": impact["id"],
                "file_path": impact.get("path") or f"04_assets/sfx/{Path(impact['filename']).name}",
                "visual_sync_sec": u_sec,
                "timeline_start_sec": round(start_s, 3),
                "timeline_start_ticks": seconds_to_premiere_ticks(start_s),
                "gain_db": impact["recommended_gain_db"],
            }
        )

    # 2. Mask transitions & speed-ramp whip cuts
    for seg in slot_assignments:
        t_cut = float(seg["timeline_start_sec"])
        if t_cut <= 0.05:
            continue
        has_mask = bool(seg.get("mask_transitions"))
        has_ramp = bool(seg.get("speed_ramp", {}).get("detected"))
        if has_mask or has_ramp:
            start_s = snap_time_to_frame(max(0.0, t_cut - whoosh["peak_transient_ms"] / 1000.0 - pre_cut_lead_sec), seq_fps)
            placements.append(
                {
                    "track": "A2",
                    "event_type": "mask_or_whip_transition",
                    "slot_id": seg["slot_id"],
                    "sfx_id": whoosh["id"],
                    "file_path": whoosh.get("path") or f"04_assets/sfx/{Path(whoosh['filename']).name}",
                    "visual_sync_sec": t_cut,
                    "timeline_start_sec": round(start_s, 3),
                    "timeline_start_ticks": seconds_to_premiere_ticks(start_s),
                    "gain_db": whoosh["recommended_gain_db"],
                }
            )

    # 3. Kinetic typography pop-in entrances
    for ev in typography_plan.get("events", []):
        t_pop = float(ev.get("start_sec", 0.0))
        start_s = snap_time_to_frame(max(0.0, t_pop - pop_ui["peak_transient_ms"] / 1000.0 - pre_cut_lead_sec), seq_fps)
        placements.append(
            {
                "track": "A2",
                "event_type": f"typography_{ev.get('reveal_effect', 'pop')}",
                "text": ev.get("text"),
                "sfx_id": pop_ui["id"],
                "file_path": pop_ui.get("path") or f"04_assets/sfx/{Path(pop_ui['filename']).name}",
                "visual_sync_sec": t_pop,
                "timeline_start_sec": round(start_s, 3),
                "timeline_start_ticks": seconds_to_premiere_ticks(start_s),
                "gain_db": pop_ui["recommended_gain_db"],
            }
        )

    # 4. Layer 5 Spectrogram SFX cues (risers, whooshes, <80Hz sub-impacts)
    for cue in layer5_sfx or []:
        c_type = str(cue.get("type", ""))
        peak_t = float(cue.get("peak_sec") or cue.get("time_sec") or 0.0)
        if c_type == "frequency_riser":
            asset = riser
        elif c_type == "whoosh_transition":
            asset = whoosh
        elif c_type == "low_sub_impact":
            asset = impact
        else:
            continue
        start_s = snap_time_to_frame(max(0.0, peak_t - float(asset["peak_transient_ms"]) / 1000.0 - pre_cut_lead_sec), seq_fps)
        if any(abs(float(p["timeline_start_sec"]) - start_s) < 0.25 and p["sfx_id"] == asset["id"] for p in placements):
            continue
        placements.append(
            {
                "track": "A2",
                "event_type": f"layer5_{c_type}",
                "sfx_id": asset["id"],
                "file_path": asset.get("path") or f"04_assets/sfx/{Path(asset['filename']).name}",
                "visual_sync_sec": round(peak_t, 3),
                "timeline_start_sec": round(start_s, 3),
                "timeline_start_ticks": seconds_to_premiere_ticks(start_s),
                "gain_db": asset["recommended_gain_db"],
            }
        )

    placements.sort(key=lambda x: x["timeline_start_sec"])
    return placements


def _preload_cache_from_raw_index(raw_idx: dict[str, Any]) -> None:
    """Populate _CLIP_ANALYSIS_CACHE directly from pre-indexed raw_scene_index.json to avoid 4K HEVC re-decode."""
    for c in raw_idx.get("clips", []):
        p_str = c.get("path")
        if not p_str:
            continue
        key = str(Path(p_str).resolve())
        if key in _CLIP_ANALYSIS_CACHE:
            continue
        dur = float(c.get("duration_sec", 5.0))
        fps = float(c.get("fps", 30.0))
        pt = c.get("person_tracking", {})
        samples = pt.get("person_samples", [])
        if len(samples) >= 2:
            times = [float(s.get("time_sec", 0.0)) for s in samples]
            p_covs = [float(s.get("coverage_pct", 0.0)) for s in samples]
            p_aligns = [float(s.get("centered_score", 0.75)) for s in samples]
            p_hm = [float(s.get("top_head_margin_pct", 15.0 if s.get("head_safe", True) else 0.0)) for s in samples]
        else:
            times = list(np.linspace(0.0, max(0.5, dur - 0.1), 8))
            cov_val = float(pt.get("max_person_coverage_pct", 0.0))
            p_covs = [cov_val] * len(times)
            p_aligns = [0.85 if cov_val > 0 else 0.0] * len(times)
            p_hm = [18.0 if cov_val > 0 else 100.0] * len(times)
        n_pts = len(times)
        sem = c.get("shot_semantics", {})
        mot_mag = float(sem.get("motion_magnitude", 2.0))
        stab_val = float(max(0.45, min(0.95, 1.0 - mot_mag / 22.0)))
        _CLIP_ANALYSIS_CACHE[key] = {
            "times": times,
            "frames": [],
            "dur": dur,
            "fps": fps,
            "is_image": bool(c.get("is_image", False)),
            "focus": [0.82] * n_pts,
            "comp": [0.80] * n_pts,
            "exp": [0.85] * n_pts,
            "stab": [stab_val] * n_pts,
            "motion": [mot_mag] * n_pts,
            "person_covs": p_covs,
            "person_aligns": p_aligns,
            "person_head_margins": p_hm,
            "person_computed": not bool(pt.get("skipped", False)),
        }


def build_optimal_timeline_plan(
    style_dna_path: str = "02_analysis/style_dna.json",
    raw_index_path: str = "02_analysis/raw_scene_index.json",
    output_subclips_path: str = "02_analysis/optimal_subclips.json",
    output_plan_path: str = "02_analysis/timeline_plan.json",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map Style DNA slots onto optimal raw footage windows with theme, semantic, and person verification."""
    dna = json.loads(Path(style_dna_path).read_text(encoding="utf-8"))
    raw_idx = json.loads(Path(raw_index_path).read_text(encoding="utf-8"))
    _preload_cache_from_raw_index(raw_idx)

    all_clips = raw_idx.get("clips", [])
    coherence = dna.get("layer_3_aesthetic_typography_and_color", {}).get("visual_coherence_target", {})
    temporal = dna.get("layer_1_temporal_grammar", {})
    slots = dna.get("layer_4_narrative_slots", [])
    masks = temporal.get("mask_transitions", [])
    strips = temporal.get("multi_strip_opening", {})
    allow_reuse = bool(temporal.get("allow_clip_reuse_for_high_cut_density", True))
    seq_fps = float(raw_idx.get("recommended_sequence_fps", 60.0))

    all_greens = [float(c.get("environment", {}).get("green_fraction", 0.0)) for c in all_clips]
    proj_med_green = float(np.median(all_greens)) if all_greens else 0.0

    eligible_clips: list[dict[str, Any]] = []
    excluded_clips: list[dict[str, Any]] = []
    for c in all_clips:
        ok, theme_score = _score_clip_theme_fit(c, coherence, project_median_green=proj_med_green)
        entry = dict(c)
        entry["theme_fit_score"] = theme_score
        if ok:
            eligible_clips.append(entry)
        else:
            excluded_clips.append(
                {
                    "file_name": c["file_name"],
                    "reason": c.get("environment", {}).get("scene_category"),
                    "green_fraction": c.get("environment", {}).get("green_fraction"),
                    "sky_blue_fraction": c.get("environment", {}).get("sky_blue_fraction"),
                }
            )

    if not eligible_clips:
        eligible_clips = [dict(c, theme_fit_score=0.5) for c in all_clips]

    person_clips = sorted(
        [
            c
            for c in eligible_clips
            if c.get("person_tracking", {}).get("has_person")
            and c.get("person_tracking", {}).get("max_person_coverage_pct", 0.0) >= 8.0
        ],
        key=lambda c: (0 if c.get("role") == "b_roll" else 1, -c.get("person_tracking", {}).get("max_person_coverage_pct", 0.0)),
    )
    if not person_clips:
        person_clips = [c for c in eligible_clips if c.get("person_tracking", {}).get("has_person")]

    landscape_clips = [c for c in eligible_clips if c.get("role") == "a_roll"] or list(eligible_clips)

    used_windows: dict[str, list[tuple[float, float]]] = {}
    used_clip_counts: dict[str, int] = {}
    prev_cam_motion: str | None = None

    typo_plan = dna.get("layer_3_aesthetic_typography_and_color", {}).get("typography", {})
    typo_events = typo_plan.get("events", []) if isinstance(typo_plan, dict) else []
    typo_slot_ids: set[int] = set()
    explicit_typo_cutout_ids: set[int] = set()
    for t in typo_events:
        t_s = float(t.get("start_sec", 0.0))
        t_e = float(t.get("end_sec", 0.0))
        t_cut = bool(t.get("is_depth_sandwich") or t.get("depth_sandwich") or t.get("requires_cutout"))
        for sl in slots:
            s_s = float(sl.get("start_sec", 0.0))
            s_e = float(sl.get("end_sec", 0.0))
            if max(s_s, t_s) < min(s_e, t_e) + 1e-4:
                typo_slot_ids.add(int(sl["segment_id"]))
                if t_cut:
                    explicit_typo_cutout_ids.add(int(sl["segment_id"]))

    def _pick_clip(
        pool: list[dict[str, Any]],
        slot_obj: dict[str, Any] | None = None,
        prefer_person: bool = False,
    ) -> tuple[dict[str, Any], float]:
        scored = []
        for c in pool:
            sem_aff = _compute_semantic_slot_affinity(c, slot_obj or {}, prev_motion=prev_cam_motion) if slot_obj else 0.5
            combined = round(0.55 * float(c.get("theme_fit_score", 0.5)) + 0.45 * sem_aff, 4)
            scored.append((c, sem_aff, combined))

        if prefer_person:
            person_candidates = [
                item
                for item in scored
                if item[0].get("person_tracking", {}).get("max_person_coverage_pct", 0.0) >= 2.0
            ]
            cand_pool = person_candidates if person_candidates else scored
            best = sorted(
                cand_pool,
                key=lambda item: (
                    used_clip_counts.get(item[0]["file_name"], 0)
                    if item[0].get("role") == "b_roll"
                    else used_clip_counts.get(item[0]["file_name"], 0) + 1,
                    0 if item[0].get("role") == "b_roll" else 1,
                    -item[0].get("person_tracking", {}).get("max_person_coverage_pct", 0.0),
                    -item[2],
                ),
            )[0]
            return best[0], best[1]

        best = sorted(
            scored,
            key=lambda item: (
                used_clip_counts.get(item[0]["file_name"], 0),
                -item[2],
                -item[0].get("duration_sec", 0.0),
            ),
        )[0]
        return best[0], best[1]

    strip_allocations: list[dict[str, Any]] = []
    if strips.get("detected"):
        strip_dur = float(slots[0]["duration_sec"]) if slots else 3.5
        for st in strips.get("strips", []):
            chosen, _ = _pick_clip(landscape_clips, slot_obj=slots[0] if slots else None)
            opt = analyze_clip_moments(
                chosen["path"],
                target_duration=max(1.5, strip_dur),
                exclude_windows=used_windows.get(chosen["path"], []),
            )
            if opt:
                used_windows.setdefault(chosen["path"], []).append((opt["recommended_in_sec"], opt["recommended_out_sec"]))
                used_clip_counts[chosen["file_name"]] = used_clip_counts.get(chosen["file_name"], 0) + 1
            strip_allocations.append(
                {
                    "strip_index": st["strip_index"],
                    "x_range_px": st["x_range_px"],
                    "enter_sec": snap_time_to_frame(float(st["enter_sec"]), seq_fps),
                    "source_file": chosen["file_name"],
                    "source_path": chosen["path"],
                    "optimal_window": opt,
                }
            )

    slot_assignments: list[dict[str, Any]] = []
    subclips_report: list[dict[str, Any]] = []
    speed_ramp_plan: list[dict[str, Any]] = []
    punch_in_zoom_plan: list[dict[str, Any]] = []

    panel_overlays_by_seg = {
        int(p["segment_id"]): p for p in temporal.get("geometric_panel_overlays", []) if "segment_id" in p
    }
    carry_over_continuity: dict[str, Any] | None = None

    person_scan_active = bool(raw_idx.get("person_scan_active", True))
    for sl in slots:
        seg_id_cur = int(sl["segment_id"])
        panel_info = panel_overlays_by_seg.get(seg_id_cur)
        is_depth_sandwich = (
            bool(sl.get("is_depth_sandwich"))
            or bool(sl.get("mask_transitions"))
            or (seg_id_cur in explicit_typo_cutout_ids)
            or (person_scan_active and bool(person_clips) and (seg_id_cur in typo_slot_ids))
        )
        req_person = is_depth_sandwich or bool(sl.get("require_person", False)) or bool(sl.get("requires_cutout", False))
        slot_dur = max(0.15, float(sl.get("duration_sec", 0.5)))
        opt: dict[str, Any] | None = None

        if carry_over_continuity is not None:
            # Enforce Zero-Jump 1:1 Screen-Space & Time Continuity from preceding panel slot!
            chosen = carry_over_continuity["clip_obj"]
            sem_affinity = carry_over_continuity["sem_affinity"]
            cont_in = float(carry_over_continuity["next_in_sec"])
            cont_out = snap_time_to_frame(min(float(chosen["duration_sec"]), cont_in + slot_dur), float(chosen["fps"]))
            opt = {
                "file_path": chosen["path"],
                "source_duration_sec": chosen["duration_sec"],
                "source_fps": chosen["fps"],
                "recommended_in_sec": round(cont_in, 3),
                "recommended_out_sec": round(cont_out, 3),
                "recommended_in_ticks": seconds_to_premiere_ticks(cont_in),
                "recommended_out_ticks": seconds_to_premiere_ticks(cont_out),
                "target_duration_sec": round(slot_dur, 3),
                "quality_score": carry_over_continuity["quality_score"],
                "metrics": {**carry_over_continuity["metrics"], "continuous_from_prev_panel": True},
            }
            if panel_info and panel_info.get("continuous_1to1_screen_space"):
                carry_over_continuity["next_in_sec"] = round(cont_out, 3)
            else:
                carry_over_continuity = None
        else:
            pool = person_clips if (req_person and person_clips) else landscape_clips
            if not allow_reuse:
                unused = [c for c in pool if used_clip_counts.get(c["file_name"], 0) == 0]
                if unused:
                    pool = unused

            chosen, sem_affinity = _pick_clip(pool, slot_obj=sl, prefer_person=req_person)
            excl = used_windows.get(chosen["path"], [])
            # If this slot is a panel that opens into the next slot, reserve enough duration for both slots!
            need_dur = slot_dur + 0.6 if (panel_info and panel_info.get("continuous_1to1_screen_space")) else slot_dur
            opt = analyze_clip_moments(
                chosen["path"],
                target_duration=need_dur,
                exclude_windows=excl,
                require_person=req_person,
                min_person_pct=2.0 if req_person else 0.0,
            )
            if opt is None:
                for alt in pool:
                    if alt["path"] != chosen["path"]:
                        opt = analyze_clip_moments(
                            alt["path"],
                            target_duration=need_dur,
                            exclude_windows=used_windows.get(alt["path"], []),
                            require_person=req_person,
                        )
                        if opt is not None:
                            chosen = alt
                            break
            if opt and panel_info and panel_info.get("continuous_1to1_screen_space"):
                # Trim current slot's out_sec to slot_dur and pass exact out_sec to next slot!
                in_s = float(opt["recommended_in_sec"])
                out_s = snap_time_to_frame(min(float(chosen["duration_sec"]), in_s + slot_dur), float(chosen["fps"]))
                opt["recommended_out_sec"] = round(out_s, 3)
                opt["recommended_out_ticks"] = seconds_to_premiere_ticks(out_s)
                carry_over_continuity = {
                    "clip_obj": chosen,
                    "sem_affinity": sem_affinity,
                    "next_in_sec": round(out_s, 3),
                    "quality_score": opt["quality_score"],
                    "metrics": opt["metrics"],
                }

        if opt:
            used_windows.setdefault(chosen["path"], []).append((float(opt["recommended_in_sec"]), float(opt["recommended_out_sec"])))
            used_clip_counts[chosen["file_name"]] = used_clip_counts.get(chosen["file_name"], 0) + 1

        prev_cam_motion = chosen.get("shot_semantics", {}).get("camera_motion")
        tl_start = snap_time_to_frame(float(sl["start_sec"]), seq_fps)
        tl_end = snap_time_to_frame(float(sl["end_sec"]), seq_fps)
        tl_dur = round(max(1.0 / seq_fps, tl_end - tl_start), 4)

        sr_info = sl.get("speed_ramp", {"detected": False, "curve_type": "constant_100pct", "speed_points_pct": [100, 100, 100]})
        if sr_info.get("detected"):
            speed_ramp_plan.append(
                {
                    "slot_id": sl["segment_id"],
                    "assigned_clip": chosen["file_name"],
                    "timeline_start_sec": round(tl_start, 3),
                    "timeline_end_sec": round(tl_end, 3),
                    "curve_type": sr_info.get("curve_type"),
                    "speed_points_pct": sr_info.get("speed_points_pct"),
                }
            )

        # Retention visual reset rule (pacing-and-retention.md Rule 1): if a shot holds > 3.2s, schedule a creeping/punch zoom
        if tl_dur >= 3.2 and not strips.get("detected"):
            mid_zoom_t = round(tl_start + tl_dur * 0.48, 3)
            punch_in_zoom_plan.append(
                {
                    "slot_id": sl["segment_id"],
                    "assigned_clip": chosen["file_name"],
                    "trigger_sec": mid_zoom_t,
                    "trigger_ticks": seconds_to_premiere_ticks(mid_zoom_t),
                    "type": "creeping_bezier_zoom",
                    "start_scale_pct": 100.0,
                    "end_scale_pct": 108.0,
                    "interpolation": "bezier_ease_in_out",
                }
            )

        spatial_cfg = dna.get("spatial_geometry", {})
        rec_cfg = spatial_cfg.get("recommended_landscape_adaptation", {})
        ref_fps = float(spatial_cfg.get("container_fps", 30.0) or 30.0)
        t_res = rec_cfg.get("target_resolution", spatial_cfg.get("container_resolution", [1080, 1920]))
        t_w, t_h = max(1, int(t_res[0])), max(1, int(t_res[1]))
        sw_c = int(chosen.get("width") or t_w)
        sh_c = int(chosen.get("height") or t_h)
        is_img = bool(chosen.get("is_image", False))
        wide_photo_in_portrait = is_img and (t_h > t_w) and ((sw_c / max(1, sh_c)) > (t_w / t_h) * 1.25)
        fit_mode = "fit_blur_dual_layer" if wide_photo_in_portrait else "cover_no_stretch"
        enable_ken_burns = is_img or (tl_dur >= 2.4 and not strips.get("detected"))

        # Incorporate Layer 5 micro-effects (digital scale/rotation/shake + soft transition dissolve seams)
        layer5 = dna.get("layer_5_micro_effects_and_vfx", {})
        slot_dt = [d for d in layer5.get("digital_transforms", []) if int(d.get("slot_id", -1)) == int(sl["segment_id"])]
        s_start_pct = 100.0
        s_end_pct = 104.0 if enable_ken_burns else 100.0
        rot_start_deg = 0.0
        rot_end_deg = 0.0
        shake_intensity = None
        for dt_item in slot_dt:
            eff_n = str(dt_item.get("effect", ""))
            if eff_n in ("smooth_scale_in", "smooth_scale_out"):
                s_start_pct = float(dt_item.get("start_scale_pct", float(dt_item.get("start_scale", 1.0)) * 100.0))
                s_end_pct = float(dt_item.get("end_scale_pct", float(dt_item.get("end_scale", 1.0)) * 100.0))
            elif eff_n == "digital_rotation":
                rot_start_deg = float(dt_item.get("start_angle_deg", 0.0))
                rot_end_deg = float(dt_item.get("end_angle_deg", 0.0))
            elif eff_n == "camera_shake_synthetic":
                shake_intensity = str(dt_item.get("intensity", "low"))

        in_seam = next(
            (
                sm
                for sm in layer5.get("transition_seams", [])
                if isinstance(sm.get("between_slots"), list)
                and len(sm["between_slots"]) == 2
                and int(sm["between_slots"][1]) == int(sl["segment_id"])
            ),
            None,
        )
        dissolve_frames = 0
        transition_type = "hard_cut"
        blur_drop = False
        if in_seam:
            transition_type = str(in_seam.get("type", "hard_cut"))
            blur_drop = bool(in_seam.get("blur_variance_drop", False))
            if transition_type in ("cross_dissolve", "dip_to_black", "dip_to_white", "blur_whip_transition") or "dissolve" in transition_type:
                raw_dur_f = int(in_seam.get("duration_frames", 0))
                if raw_dur_f >= 2:
                    dissolve_frames = max(2, int(round(raw_dur_f * (seq_fps / ref_fps))))

        assignment = {
            "slot_id": sl["segment_id"],
            "timeline_start_sec": round(tl_start, 3),
            "timeline_end_sec": round(tl_end, 3),
            "timeline_start_ticks": seconds_to_premiere_ticks(tl_start),
            "timeline_end_ticks": seconds_to_premiere_ticks(tl_end),
            "duration_sec": round(tl_dur, 3),
            "in_expanding_slit": sl.get("in_expanding_slit", False),
            "mask_transitions": sl.get("mask_transitions", []),
            "is_beat_locked": sl.get("is_beat_locked", False),
            "speed_ramp": sr_info,
            "require_person": req_person,
            "is_depth_sandwich": is_depth_sandwich,
            "is_image": is_img,
            "assigned_clip": chosen["file_name"],
            "assigned_role": chosen["role"],
            "source_path": chosen["path"],
            "source_width": sw_c,
            "source_height": sh_c,
            "source_fps": chosen["fps"],
            "has_audio": bool(chosen.get("has_audio", False)),
            "color_transfer": _probe_color_transfer_fast(chosen),
            "shot_scale": chosen.get("shot_semantics", {}).get("shot_scale"),
            "camera_motion": chosen.get("shot_semantics", {}).get("camera_motion"),
            "theme_fit_score": chosen.get("theme_fit_score"),
            "semantic_affinity_score": sem_affinity,
            "recommended_in_sec": opt["recommended_in_sec"] if opt else 0.0,
            "recommended_out_sec": opt["recommended_out_sec"] if opt else round(min(chosen["duration_sec"], slot_dur), 3),
            "recommended_in_ticks": opt["recommended_in_ticks"] if opt else 0,
            "recommended_out_ticks": opt["recommended_out_ticks"] if opt else seconds_to_premiere_ticks(min(chosen["duration_sec"], slot_dur)),
            "quality_score": opt["quality_score"] if opt else 0.0,
            "metrics": opt["metrics"] if opt else {},
            "motion_plan": {
                "fit_mode": fit_mode,
                "scale_start_pct": round(s_start_pct, 2),
                "scale_end_pct": round(s_end_pct, 2),
                "rotation_start_deg": round(rot_start_deg, 2),
                "rotation_end_deg": round(rot_end_deg, 2),
                "synthetic_shake_intensity": shake_intensity,
                "fade_in_frames": 12 if sl["segment_id"] == slots[0]["segment_id"] else 0,
                "fade_out_frames": 20 if sl["segment_id"] == slots[-1]["segment_id"] else 0,
                "dissolve_in_frames": dissolve_frames,
                "transition_in_type": transition_type,
                "blur_variance_drop": blur_drop,
            },
        }
        slot_assignments.append(assignment)
        if opt:
            subclips_report.append(
                {
                    "slot_id": sl["segment_id"],
                    "clip": chosen["file_name"],
                    "is_image": bool(chosen.get("is_image", False)),
                    "is_depth_sandwich": is_depth_sandwich,
                    "role": chosen["role"],
                    "in_sec": opt["recommended_in_sec"],
                    "out_sec": opt["recommended_out_sec"],
                    "duration_sec": round(tl_dur, 3),
                    "require_person": req_person,
                    "semantic_affinity_score": sem_affinity,
                    "quality_score": opt["quality_score"],
                    "metrics": opt["metrics"],
                }
            )

    spatial = dna.get("spatial_geometry", {})
    rec_adapt = spatial.get("recommended_landscape_adaptation", {})
    typo_plan = dna.get("layer_3_aesthetic_typography_and_color", {}).get("typography", {})
    aperture_curve = temporal.get("aperture_animation", {})
    layer5_plan = dna.get("layer_5_micro_effects_and_vfx", {})
    a2_sfx_plan = _build_a2_sfx_plan(
        slot_assignments, aperture_curve, typo_plan, seq_fps, layer5_sfx=layer5_plan.get("sfx_bed")
    )

    # Reverse-chronological cut execution list (strictly descending t_n > ... > t_1 per premiere-dom-invariants.md)
    descending_cut_seconds = sorted(
        {round(float(s["timeline_start_sec"]), 3) for s in slot_assignments if float(s["timeline_start_sec"]) > 0.0},
        reverse=True,
    )

    optimal_manifest = {
        "schema_version": "2.1",
        "excluded_off_theme_clips": excluded_clips,
        "total_slots_planned": len(subclips_report),
        "strip_opening_allocations": strip_allocations,
        "optimized_subclips": subclips_report,
    }
    clip_meta_by_name = {c["file_name"]: c for c in all_clips}
    color_groups_summary = _assign_lighting_groups(slot_assignments, clip_meta_by_name, max_groups=5)

    timeline_plan = {
        "schema_version": "4.0-hybrid-raw",
        "raw_media_linked": True,
        "sequence_config": {
            "target_resolution": rec_adapt.get("target_resolution", spatial.get("container_resolution", [1080, 1920])),
            "target_fps": seq_fps,
            "strip_static_letterbox": rec_adapt.get("strip_static_letterbox", False),
            "scaling_policy": "crop_no_stretch",
            "snap_all_cuts_to_frame_grid": True,
            "premiere_ticks_per_second": 254016000000,
        },
        "reverse_chronological_cut_timestamps_sec": descending_cut_seconds,
        "excluded_off_theme_clips": excluded_clips,
        "multi_strip_opening_plan": strip_allocations,
        "aperture_curve": aperture_curve,
        "mask_transitions_plan": masks,
        "speed_ramp_plan": speed_ramp_plan,
        "punch_in_zoom_plan": punch_in_zoom_plan,
        "typography_plan": typo_plan,
        "layer_5_micro_effects_and_vfx": layer5_plan,
        "audio_plan": dna.get("layer_2_acoustic_architecture", {}),
        "a2_sfx_plan": a2_sfx_plan,
        "color_groups": color_groups_summary,
        "color_grade_plan": {
            "pass_1_strategy": "hero_grouped_lumetri_via_plan_premiere_color_batches",
            "pass_2_strategy": "match_all_broll_and_groups_to_hero_via_copy_effect_values",
            "pass_3_track_v4_lumetri_matrix": dna.get("layer_3_aesthetic_typography_and_color", {}).get("lumetri_matrix", {}),
        },
        "timeline_segments": slot_assignments,
    }

    Path(output_subclips_path).write_text(json.dumps(optimal_manifest, indent=2), encoding="utf-8")
    Path(output_plan_path).write_text(json.dumps(timeline_plan, indent=2), encoding="utf-8")
    return optimal_manifest, timeline_plan


def optimize_all_subclips(
    plan_path: str = "02_analysis/timeline_plan.json",
    output_path: str = "02_analysis/optimal_subclips.json",
    raw_index_path: str = "02_analysis/raw_scene_index.json",
) -> None:
    """Refresh optimal [t_in, t_out] selections for an existing timeline_plan.json."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    raw_idx = json.loads(Path(raw_index_path).read_text(encoding="utf-8")) if Path(raw_index_path).exists() else None
    results = []
    used_windows: dict[str, list[tuple[float, float]]] = {}

    for seg in plan.get("timeline_segments", []):
        clip_name = seg.get("assigned_clip") or seg.get("clip")
        target_dur = float(seg.get("duration_sec", 2.0))
        req_person = bool(seg.get("require_person") or seg.get("mask_transitions"))
        if not clip_name:
            continue
        clip_path = _resolve_clip_path(str(clip_name), raw_idx)
        if not clip_path:
            continue
        res = analyze_clip_moments(
            clip_path,
            target_duration=target_dur,
            exclude_windows=used_windows.get(clip_path, []),
            require_person=req_person,
        )
        if res:
            used_windows.setdefault(clip_path, []).append((res["recommended_in_sec"], res["recommended_out_sec"]))
            res["segment_id"] = seg.get("slot_id") or seg.get("segment_id")
            results.append(res)

    Path(output_path).write_text(json.dumps({"optimized_subclips": results}, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(results)} optimal cinematic windows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize subclip windows and plan coherent Style DNA -> raw footage mapping.")
    parser.add_argument("--style_dna", default="02_analysis/style_dna.json", help="Path to style_dna.json")
    parser.add_argument("--raw_index", default="02_analysis/raw_scene_index.json", help="Path to raw_scene_index.json")
    parser.add_argument("--plan", default=None, help="Existing timeline_plan.json to refresh subclips from")
    parser.add_argument("--output", default="02_analysis/optimal_subclips.json", help="Output optimal_subclips.json path")
    parser.add_argument("--out_plan", default="02_analysis/timeline_plan.json", help="Output timeline_plan.json path")
    args = parser.parse_args()

    if args.plan and Path(args.plan).exists() and not Path(args.style_dna).exists():
        optimize_all_subclips(args.plan, args.output, args.raw_index)
        return

    if Path(args.style_dna).exists() and Path(args.raw_index).exists():
        opt, plan = build_optimal_timeline_plan(args.style_dna, args.raw_index, args.output, args.out_plan)
        print(
            f"[OK] Planned {len(plan['timeline_segments'])} segments, {len(plan.get('a2_sfx_plan', []))} A2 SFX cues, "
            f"& {len(opt['optimized_subclips'])} subclips -> {args.out_plan}"
        )
        if opt["excluded_off_theme_clips"]:
            print(f"     Excluded off-theme clips: {opt['excluded_off_theme_clips']}")
    elif Path(args.plan or "02_analysis/timeline_plan.json").exists():
        optimize_all_subclips(args.plan or "02_analysis/timeline_plan.json", args.output, args.raw_index)
    else:
        raise SystemExit("[ERROR] Need either (--style_dna + --raw_index) or an existing --plan.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
