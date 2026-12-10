"""Hybrid Raw-Linked Final Cut Pro 7 XML (`<xmeml version="4">`) Timeline Builder (v4.0).

Builds a 100% natively editable Premiere Pro sequence directly from `timeline_plan.json`,
`style_dna.json`, and `raw_scene_index.json` with ZERO baked `V1` MP4 proxy rendering:
  - Track V1: Raw `.MOV`/`.MP4` video & `.jpeg`/`.png` stills (`01_raw_media/`) with full source
    handles (`<in>`/`<out>`), `cover_no_stretch` scaling, native `Basic Motion` zoom keyframes,
    `Opacity` fade keyframes, and blurred backgrounds (`Gaussian Blur`) for wide stills.
  - Track V2: Dual-layer sharp photo foregrounds (`fit_blur_dual_layer`) and geometric panel
    overlays (`geometric_panel_overlays`) with native Premiere `Crop`.
  - Track V3: Modular AI subject cutouts (`03_processed_vfx/cutouts/*.mov` ProRes 4444 alpha).
  - Track V4: Modular kinetic typography overlays (`03_processed_vfx/rendered_titles/title_*.mov`)
    or `.mogrt` manifest hints (with `Difference` blend mode filter when specified).
  - Track A1: Original camera `.MOV`/`.MP4` sync audio muted by default (`<enabled>FALSE</enabled>`,
    `-24 dB`) so ambient audio remains recoverable anytime.
  - Track A2: Pre-cut SFX transients (`04_assets/sfx/`).
  - Track A3: Full uncut reference/music bed (`04_assets/music/reference_audio.wav`) with native
    XML `Audio Levels` fade-out keyframes.

Also emits `color_group_manifest.json` (and `mogrt_placement_manifest.json` if `.mogrt` files exist)
next to the output XML for Flash-delegated hero-grouped Premiere Lumetri grading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote
import xml.etree.ElementTree as ET

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _path_to_file_url(p: str | Path) -> str:
    abs_p = Path(p).resolve().as_posix()
    if not abs_p.startswith("/"):
        abs_p = "/" + abs_p
    return "file://localhost" + quote(abs_p, safe="/:")


def _make_motion_filter(
    scale_pct: float = 100.0,
    center_x_norm: float = 0.0,
    center_y_norm: float = 0.0,
    scale_keyframes: list[tuple[int, float]] | None = None,
    rotation_deg: float = 0.0,
    rotation_keyframes: list[tuple[int, float]] | None = None,
    center_keyframes: list[tuple[int, float, float]] | None = None,
) -> ET.Element:
    filt = ET.Element("filter")
    eff = ET.SubElement(filt, "effect")
    ET.SubElement(eff, "name").text = "Basic Motion"
    ET.SubElement(eff, "effectid").text = "basic"
    ET.SubElement(eff, "effectcategory").text = "motion"
    ET.SubElement(eff, "effecttype").text = "motion"
    ET.SubElement(eff, "mediatype").text = "video"

    p_scale = ET.SubElement(eff, "parameter")
    ET.SubElement(p_scale, "parameterid").text = "scale"
    ET.SubElement(p_scale, "name").text = "Scale"
    ET.SubElement(p_scale, "value").text = f"{scale_pct:.2f}"
    if scale_keyframes and len(scale_keyframes) >= 2:
        for kf_frame, kf_val in scale_keyframes:
            kf = ET.SubElement(p_scale, "keyframe")
            ET.SubElement(kf, "when").text = str(int(kf_frame))
            ET.SubElement(kf, "value").text = f"{kf_val:.2f}"

    if abs(rotation_deg) > 1e-3 or (rotation_keyframes and len(rotation_keyframes) >= 2):
        p_rot = ET.SubElement(eff, "parameter")
        ET.SubElement(p_rot, "parameterid").text = "rotation"
        ET.SubElement(p_rot, "name").text = "Rotation"
        ET.SubElement(p_rot, "value").text = f"{rotation_deg:.2f}"
        if rotation_keyframes and len(rotation_keyframes) >= 2:
            for kf_frame, kf_val in rotation_keyframes:
                kf = ET.SubElement(p_rot, "keyframe")
                ET.SubElement(kf, "when").text = str(int(kf_frame))
                ET.SubElement(kf, "value").text = f"{kf_val:.2f}"

    p_center = ET.SubElement(eff, "parameter")
    ET.SubElement(p_center, "parameterid").text = "center"
    ET.SubElement(p_center, "name").text = "Center"
    val = ET.SubElement(p_center, "value")
    ET.SubElement(val, "horiz").text = f"{center_x_norm:.4f}"
    ET.SubElement(val, "vert").text = f"{center_y_norm:.4f}"
    if center_keyframes and len(center_keyframes) >= 2:
        for kf_frame, cx, cy in center_keyframes:
            kf = ET.SubElement(p_center, "keyframe")
            ET.SubElement(kf, "when").text = str(int(kf_frame))
            kval = ET.SubElement(kf, "value")
            ET.SubElement(kval, "horiz").text = f"{cx:.4f}"
            ET.SubElement(kval, "vert").text = f"{cy:.4f}"
    return filt


def _make_transition_item(
    t_id: str,
    start_f: int,
    end_f: int,
    effect_name: str = "Cross Dissolve",
    effect_id: str = "Cross Dissolve",
    fps: int = 30,
) -> ET.Element:
    """Emit FCP7 XML `<transitionitem>` centered on cut boundary for Premiere Dissolve/Fade."""
    tr = ET.Element("transitionitem", id=t_id)
    r = ET.SubElement(tr, "rate")
    ET.SubElement(r, "timebase").text = str(fps)
    ET.SubElement(r, "ntsc").text = "FALSE"
    ET.SubElement(tr, "start").text = str(int(start_f))
    ET.SubElement(tr, "end").text = str(int(max(start_f + 2, end_f)))
    ET.SubElement(tr, "alignment").text = "center"
    eff = ET.SubElement(tr, "effect")
    ET.SubElement(eff, "name").text = effect_name
    ET.SubElement(eff, "effectid").text = effect_id
    ET.SubElement(eff, "effectcategory").text = "Dissolve"
    ET.SubElement(eff, "effecttype").text = "transition"
    ET.SubElement(eff, "mediatype").text = "video"
    return tr


def _make_opacity_filter(
    opacity_pct: float = 100.0,
    keyframes: list[tuple[int, float]] | None = None,
) -> ET.Element:
    filt = ET.Element("filter")
    eff = ET.SubElement(filt, "effect")
    ET.SubElement(eff, "name").text = "Opacity"
    ET.SubElement(eff, "effectid").text = "opacity"
    ET.SubElement(eff, "effectcategory").text = "motion"
    ET.SubElement(eff, "effecttype").text = "motion"
    ET.SubElement(eff, "mediatype").text = "video"
    p = ET.SubElement(eff, "parameter")
    ET.SubElement(p, "parameterid").text = "opacity"
    ET.SubElement(p, "name").text = "Opacity"
    ET.SubElement(p, "value").text = f"{opacity_pct:.2f}"
    if keyframes:
        for kf_frame, kf_val in keyframes:
            kf = ET.SubElement(p, "keyframe")
            ET.SubElement(kf, "when").text = str(int(kf_frame))
            ET.SubElement(kf, "value").text = f"{kf_val:.2f}"
    return filt


def _make_gaussian_blur_filter(blurriness: float = 45.0) -> ET.Element:
    filt = ET.Element("filter")
    eff = ET.SubElement(filt, "effect")
    ET.SubElement(eff, "name").text = "Gaussian Blur"
    ET.SubElement(eff, "effectid").text = "gaussianblur"
    ET.SubElement(eff, "effectcategory").text = "blur"
    ET.SubElement(eff, "effecttype").text = "filter"
    ET.SubElement(eff, "mediatype").text = "video"
    p = ET.SubElement(eff, "parameter")
    ET.SubElement(p, "parameterid").text = "radius"
    ET.SubElement(p, "name").text = "Blurriness"
    ET.SubElement(p, "value").text = f"{blurriness:.2f}"
    return filt


def _make_crop_filter(left_pct: float, right_pct: float, top_pct: float, bottom_pct: float) -> ET.Element:
    filt = ET.Element("filter")
    eff = ET.SubElement(filt, "effect")
    ET.SubElement(eff, "name").text = "Crop"
    ET.SubElement(eff, "effectid").text = "crop"
    ET.SubElement(eff, "effectcategory").text = "motion"
    ET.SubElement(eff, "effecttype").text = "motion"
    ET.SubElement(eff, "mediatype").text = "video"
    for pid, pval in [("left", left_pct), ("right", right_pct), ("top", top_pct), ("bottom", bottom_pct)]:
        p = ET.SubElement(eff, "parameter")
        ET.SubElement(p, "parameterid").text = pid
        ET.SubElement(p, "name").text = pid
        ET.SubElement(p, "value").text = f"{pval:.2f}"
    return filt


def _make_audio_gain_filter(
    level_db: float,
    keyframes_db: list[tuple[int, float]] | None = None,
) -> ET.Element:
    linear = pow(10.0, float(level_db) / 20.0)
    filt = ET.Element("filter")
    eff = ET.SubElement(filt, "effect")
    ET.SubElement(eff, "name").text = "Audio Levels"
    ET.SubElement(eff, "effectid").text = "audiolevels"
    ET.SubElement(eff, "effectcategory").text = "audiolevels"
    ET.SubElement(eff, "effecttype").text = "audiolevels"
    ET.SubElement(eff, "mediatype").text = "audio"
    p = ET.SubElement(eff, "parameter")
    ET.SubElement(p, "parameterid").text = "level"
    ET.SubElement(p, "name").text = "Level"
    ET.SubElement(p, "value").text = f"{linear:.5f}"
    if keyframes_db:
        for kf_frame, db_val in keyframes_db:
            kf = ET.SubElement(p, "keyframe")
            ET.SubElement(kf, "when").text = str(int(kf_frame))
            ET.SubElement(kf, "value").text = f"{pow(10.0, float(db_val) / 20.0):.5f}"
    return filt


def _build_fade_keyframes(inf: int, outf: int, fade_in_f: int, fade_out_f: int) -> list[tuple[int, float]] | None:
    dur_f = max(1, outf - inf)
    kfs: list[tuple[int, float]] = []
    if fade_in_f > 0 and fade_in_f < dur_f:
        kfs.append((inf, 0.0))
        kfs.append((inf + fade_in_f, 100.0))
    if fade_out_f > 0 and fade_out_f < dur_f:
        if not kfs:
            kfs.append((inf, 100.0))
        kfs.append((outf - fade_out_f, 100.0))
        kfs.append((outf, 0.0))
    return kfs or None


def build_editable_fcp7_xml(
    plan_path: str = "02_analysis/timeline_plan.json",
    style_dna_path: str = "02_analysis/style_dna.json",
    raw_index_path: str = "02_analysis/raw_scene_index.json",
    out_xml_path: str = "02_analysis/premiere_editable_timeline.xml",
) -> dict[str, Any]:
    """Generate a raw-linked FCP7 XML sequence with native Motion/Opacity/Audio & modular overlays."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    dna = json.loads(Path(style_dna_path).read_text(encoding="utf-8")) if Path(style_dna_path).exists() else {}
    raw_idx = json.loads(Path(raw_index_path).read_text(encoding="utf-8")) if Path(raw_index_path).exists() else {}

    seq_cfg = plan.get("sequence_config", {})
    res = seq_cfg.get("target_resolution", [1080, 1920])
    W, H = int(res[0]), int(res[1])
    fps = int(round(float(seq_cfg.get("target_fps", 30.0))))

    def _sec_to_f(sec: float) -> int:
        return int(round(float(sec) * fps))

    clip_meta = {c["file_name"]: c for c in raw_idx.get("clips", [])}
    segments = plan.get("timeline_segments", [])
    total_dur_sec = max((float(s.get("timeline_end_sec", 0.0)) for s in segments), default=15.0)
    total_frames = max(1, _sec_to_f(total_dur_sec))

    xmeml = ET.Element("xmeml", version="4")
    seq = ET.SubElement(xmeml, "sequence", id="seq_hybrid_editable")
    ET.SubElement(seq, "name").text = "Hybrid_RawLinked_Editable_Sequence"
    ET.SubElement(seq, "duration").text = str(total_frames)
    rate = ET.SubElement(seq, "rate")
    ET.SubElement(rate, "timebase").text = str(fps)
    ET.SubElement(rate, "ntsc").text = "FALSE"

    media = ET.SubElement(seq, "media")
    video = ET.SubElement(media, "video")
    v_fmt = ET.SubElement(video, "format")
    v_sc = ET.SubElement(v_fmt, "samplecharacteristics")
    v_rate = ET.SubElement(v_sc, "rate")
    ET.SubElement(v_rate, "timebase").text = str(fps)
    ET.SubElement(v_rate, "ntsc").text = "FALSE"
    ET.SubElement(v_sc, "width").text = str(W)
    ET.SubElement(v_sc, "height").text = str(H)

    defined_files: set[str] = set()

    def _add_file_ref(
        ci: ET.Element,
        fid: str,
        fpath: str,
        dur_f: int,
        sw: int = W,
        sh: int = H,
        has_audio: bool = True,
        audio_only: bool = False,
        is_still: bool = False,
    ) -> None:
        if fid in defined_files:
            ET.SubElement(ci, "file", id=fid)
            return
        defined_files.add(fid)
        f_el = ET.SubElement(ci, "file", id=fid)
        ET.SubElement(f_el, "name").text = Path(fpath).name
        ET.SubElement(f_el, "pathurl").text = _path_to_file_url(fpath)
        r_el = ET.SubElement(f_el, "rate")
        ET.SubElement(r_el, "timebase").text = str(fps)
        ET.SubElement(r_el, "ntsc").text = "FALSE"
        ET.SubElement(f_el, "duration").text = str(max(1, dur_f))
        if is_still:
            ET.SubElement(f_el, "still").text = "TRUE"
        m_el = ET.SubElement(f_el, "media")
        if not audio_only:
            ve = ET.SubElement(m_el, "video")
            sc = ET.SubElement(ve, "samplecharacteristics")
            ET.SubElement(sc, "width").text = str(sw)
            ET.SubElement(sc, "height").text = str(sh)
        if has_audio or audio_only:
            asc = ET.SubElement(ET.SubElement(m_el, "audio"), "samplecharacteristics")
            ET.SubElement(asc, "depth").text = "16"
            ET.SubElement(asc, "samplerate").text = "48000"

    track_v1 = ET.SubElement(video, "track")
    v2_photo_fg_items: list[dict[str, Any]] = []
    camera_audio_items: list[dict[str, Any]] = []
    color_manifest_clips: list[dict[str, Any]] = []
    transition_count = 0

    for idx, seg in enumerate(segments, start=1):
        cname = seg["assigned_clip"]
        cpath = seg["source_path"]
        meta = clip_meta.get(cname, {})
        sw = int(seg.get("source_width") or meta.get("width") or W)
        sh = int(seg.get("source_height") or meta.get("height") or H)
        is_still = bool(seg.get("is_image") or meta.get("is_image") or Path(cpath).suffix.lower() in _IMAGE_EXTS)
        has_audio = bool(seg.get("has_audio") if "has_audio" in seg else meta.get("has_audio", not is_still))

        sf = _sec_to_f(float(seg["timeline_start_sec"]))
        ef = max(sf + 1, _sec_to_f(float(seg["timeline_end_sec"])))
        dur_f = ef - sf
        sdur_f = max(dur_f, _sec_to_f(float(meta.get("duration_sec", 30.0))))
        if is_still:
            inf = 0
            outf = dur_f
            sdur_f = max(dur_f, 150)
        else:
            inf = _sec_to_f(float(seg.get("recommended_in_sec", 0.0)))
            outf = inf + dur_f
            if outf > sdur_f:
                inf = max(0, sdur_f - dur_f)
                outf = inf + dur_f

        fid = f"file_{Path(cname).stem}"
        mplan = seg.get("motion_plan", {})
        fit_mode = str(mplan.get("fit_mode") or "cover_no_stretch")
        s_start_mult = float(mplan.get("scale_start_pct", 100.0)) / 100.0
        s_end_mult = float(mplan.get("scale_end_pct", 100.0)) / 100.0
        rot_start = float(mplan.get("rotation_start_deg", 0.0))
        rot_end = float(mplan.get("rotation_end_deg", 0.0))
        shake_int = mplan.get("synthetic_shake_intensity")
        fade_in_f = int(mplan.get("fade_in_frames", 0))
        fade_out_f = int(mplan.get("fade_out_frames", 0))
        dissolve_in_f = int(mplan.get("dissolve_in_frames", 0))
        trans_in_type = str(mplan.get("transition_in_type", "hard_cut"))

        # Emit native Premiere FCP7 <transitionitem> right before incoming clip when Layer 5 detected a dissolve/dip
        if idx >= 2 and dissolve_in_f >= 2 and sf >= dissolve_in_f // 2:
            half_t = max(1, min(dur_f // 2, dissolve_in_f // 2))
            eff_name = "Dip to Black Dissolve" if trans_in_type == "dip_to_black" else ("Dip to White Dissolve" if trans_in_type == "dip_to_white" else "Cross Dissolve")
            track_v1.append(
                _make_transition_item(
                    t_id=f"v1_trans_{idx:02d}",
                    start_f=sf - half_t,
                    end_f=sf + half_t,
                    effect_name=eff_name,
                    effect_id=eff_name,
                    fps=fps,
                )
            )
            transition_count += 1

        scale_cover = max(float(W) / max(1, sw), float(H) / max(1, sh)) * 100.0
        scale_fit = min(float(W) / max(1, sw), float(H) / max(1, sh)) * 100.0
        # Add subtle zoom headroom when rotation or synthetic camera shake is active so borders never expose black
        if abs(rot_end - rot_start) > 0.5 or shake_int:
            scale_cover *= 1.08

        ci = ET.SubElement(track_v1, "clipitem", id=f"v1_seg_{idx:02d}")
        ET.SubElement(ci, "name").text = cname
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(sdur_f)
        r_ci = ET.SubElement(ci, "rate")
        ET.SubElement(r_ci, "timebase").text = str(fps)
        ET.SubElement(r_ci, "ntsc").text = "FALSE"
        ET.SubElement(ci, "start").text = str(sf)
        ET.SubElement(ci, "end").text = str(ef)
        ET.SubElement(ci, "in").text = str(inf)
        ET.SubElement(ci, "out").text = str(outf)
        _add_file_ref(ci, fid, cpath, sdur_f, sw, sh, has_audio=has_audio, is_still=is_still)

        kfs_rot = [(inf, round(rot_start, 2)), (outf, round(rot_end, 2))] if abs(rot_end - rot_start) > 0.25 else None
        kfs_center = None
        if shake_int and dur_f >= 8:
            amp = {"low": 0.006, "medium": 0.012, "high": 0.020}.get(str(shake_int), 0.006)
            step_k = max(2, dur_f // min(12, max(4, dur_f // 4)))
            kfs_center = []
            for kf_i, t_k in enumerate(range(inf, outf + 1, step_k)):
                sign_x = 1.0 if (kf_i % 2 == 0) else -1.0
                sign_y = 1.0 if ((kf_i // 2) % 2 == 0) else -1.0
                kfs_center.append((t_k, round(amp * sign_x, 4), round(amp * 0.7 * sign_y, 4)))

        if fit_mode == "fit_blur_dual_layer":
            # V1 holds soft blurred cover background; V2 holds sharp centered photo + zoom/fade
            ci.append(_make_motion_filter(scale_pct=round(scale_cover, 2)))
            ci.append(_make_gaussian_blur_filter(blurriness=45.0))
            fade_kfs = _build_fade_keyframes(inf, outf, fade_in_f, fade_out_f)
            if fade_kfs:
                scaled_kfs = [(k_t, round(k_v * 0.48, 2)) for k_t, k_v in fade_kfs]
                ci.append(_make_opacity_filter(opacity_pct=48.0, keyframes=scaled_kfs))
            else:
                ci.append(_make_opacity_filter(opacity_pct=48.0))

            v2_photo_fg_items.append(
                {
                    "slot_id": seg.get("slot_id", idx),
                    "name": cname,
                    "fid": fid,
                    "cpath": cpath,
                    "sdur_f": sdur_f,
                    "sw": sw,
                    "sh": sh,
                    "sf": sf,
                    "ef": ef,
                    "inf": inf,
                    "outf": outf,
                    "scale_base": scale_fit,
                    "s_start_mult": s_start_mult,
                    "s_end_mult": s_end_mult,
                    "fade_kfs": fade_kfs,
                }
            )
        else:
            kfs_scale = None
            if abs(s_end_mult - s_start_mult) > 1e-3:
                kfs_scale = [
                    (inf, round(scale_cover * s_start_mult, 2)),
                    (outf, round(scale_cover * s_end_mult, 2)),
                ]
            ci.append(
                _make_motion_filter(
                    scale_pct=round(scale_cover * s_start_mult, 2),
                    scale_keyframes=kfs_scale,
                    rotation_deg=rot_start,
                    rotation_keyframes=kfs_rot,
                    center_keyframes=kfs_center,
                )
            )
            fade_kfs = _build_fade_keyframes(inf, outf, fade_in_f, fade_out_f)
            if fade_kfs:
                ci.append(_make_opacity_filter(opacity_pct=100.0, keyframes=fade_kfs))

        if has_audio and not is_still:
            camera_audio_items.append(
                {
                    "idx": idx,
                    "name": cname,
                    "fid": fid,
                    "cpath": cpath,
                    "sdur_f": sdur_f,
                    "sf": sf,
                    "ef": ef,
                    "inf": inf,
                    "outf": outf,
                }
            )

        color_manifest_clips.append(
            {
                "slot_id": int(seg.get("slot_id", idx)),
                "clip_index_v1": idx - 1,
                "name": cname,
                "source_path": cpath,
                "track": "V2" if fit_mode == "fit_blur_dual_layer" else "V1",
                "is_image": is_still,
                "color_transfer": seg.get("color_transfer", "srgb" if is_still else "bt709"),
                "lighting_group_id": seg.get("lighting_group_id", "default"),
                "is_hero_color_anchor": bool(seg.get("is_hero_color_anchor", False)),
                "timeline_start_sec": round(sf / fps, 3),
                "timeline_end_sec": round(ef / fps, 3),
            }
        )

    # Track V2: Sharp photo foregrounds (fit_blur_dual_layer) and/or geometric panels
    panels = dna.get("layer_1_temporal_grammar", {}).get("geometric_panel_overlays", [])
    if v2_photo_fg_items or panels:
        track_v2 = ET.SubElement(video, "track")
        for fg in v2_photo_fg_items:
            ci = ET.SubElement(track_v2, "clipitem", id=f"v2_photo_fg_{fg['slot_id']}")
            ET.SubElement(ci, "name").text = fg["name"]
            ET.SubElement(ci, "enabled").text = "TRUE"
            ET.SubElement(ci, "duration").text = str(fg["sdur_f"])
            r_ci = ET.SubElement(ci, "rate")
            ET.SubElement(r_ci, "timebase").text = str(fps)
            ET.SubElement(r_ci, "ntsc").text = "FALSE"
            ET.SubElement(ci, "start").text = str(fg["sf"])
            ET.SubElement(ci, "end").text = str(fg["ef"])
            ET.SubElement(ci, "in").text = str(fg["inf"])
            ET.SubElement(ci, "out").text = str(fg["outf"])
            _add_file_ref(ci, fg["fid"], fg["cpath"], fg["sdur_f"], fg["sw"], fg["sh"], has_audio=False, is_still=True)
            kfs_scale = None
            if abs(fg["s_end_mult"] - fg["s_start_mult"]) > 1e-3:
                kfs_scale = [
                    (fg["inf"], round(fg["scale_base"] * fg["s_start_mult"], 2)),
                    (fg["outf"], round(fg["scale_base"] * fg["s_end_mult"], 2)),
                ]
            ci.append(_make_motion_filter(scale_pct=round(fg["scale_base"] * fg["s_start_mult"], 2), scale_keyframes=kfs_scale))
            if fg["fade_kfs"]:
                ci.append(_make_opacity_filter(opacity_pct=100.0, keyframes=fg["fade_kfs"]))

        seg_by_id = {int(s["slot_id"]): s for s in segments if "slot_id" in s}
        for p_idx, p in enumerate(panels, start=1):
            seg = seg_by_id.get(int(p.get("segment_id", 0)))
            if not seg:
                continue
            cname = seg["assigned_clip"]
            cpath = seg["source_path"]
            meta = clip_meta.get(cname, {"width": W, "height": H, "duration_sec": 30.0})
            sw = int(seg.get("source_width") or meta.get("width") or W)
            sh = int(seg.get("source_height") or meta.get("height") or H)
            sdur_f = _sec_to_f(float(meta.get("duration_sec", 30.0)))
            sf = _sec_to_f(float(p["start_sec"]))
            ef = max(sf + 1, _sec_to_f(float(p["end_sec"])))
            inf = _sec_to_f(float(seg.get("recommended_in_sec", 0.0)))
            outf = inf + (ef - sf)
            crop = p.get("premiere_crop_pct", {"left": 15.0, "right": 15.0, "top": 10.0, "bottom": 10.0})

            ci = ET.SubElement(track_v2, "clipitem", id=f"v2_panel_{p_idx:02d}")
            ET.SubElement(ci, "name").text = cname
            ET.SubElement(ci, "enabled").text = "TRUE"
            ET.SubElement(ci, "duration").text = str(sdur_f)
            r_ci = ET.SubElement(ci, "rate")
            ET.SubElement(r_ci, "timebase").text = str(fps)
            ET.SubElement(r_ci, "ntsc").text = "FALSE"
            ET.SubElement(ci, "start").text = str(sf)
            ET.SubElement(ci, "end").text = str(ef)
            ET.SubElement(ci, "in").text = str(inf)
            ET.SubElement(ci, "out").text = str(outf)
            _add_file_ref(ci, f"file_{Path(cname).stem}", cpath, sdur_f, sw, sh)
            scale_cover = max(float(W) / max(1, sw), float(H) / max(1, sh)) * 100.0
            ci.append(_make_motion_filter(scale_pct=round(scale_cover, 2)))
            ci.append(
                _make_crop_filter(
                    float(crop.get("left", 0.0)),
                    float(crop.get("right", 0.0)),
                    float(crop.get("top", 0.0)),
                    float(crop.get("bottom", 0.0)),
                )
            )

    # Track V3: Subject Cutouts (ProRes 4444 alpha overlays)
    track_cutout = ET.SubElement(video, "track")
    cutouts_dir = Path("03_processed_vfx/cutouts")
    cutout_files = sorted(cutouts_dir.glob("cutout_slot_*.mov")) if cutouts_dir.exists() else []
    cutout_count = 0
    for seg in segments:
        slot_id = int(seg.get("slot_id", 0))
        matching_cutouts = [f for f in cutout_files if f"slot_{slot_id:02d}_" in f.name]
        if not matching_cutouts:
            continue
        c_path = matching_cutouts[0]
        sf = _sec_to_f(float(seg["timeline_start_sec"]))
        ef = max(sf + 1, _sec_to_f(float(seg["timeline_end_sec"])))
        dur_f = ef - sf
        ci = ET.SubElement(track_cutout, "clipitem", id=f"v3_cutout_{slot_id:02d}")
        ET.SubElement(ci, "name").text = c_path.name
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(dur_f)
        r_ci = ET.SubElement(ci, "rate")
        ET.SubElement(r_ci, "timebase").text = str(fps)
        ET.SubElement(r_ci, "ntsc").text = "FALSE"
        ET.SubElement(ci, "start").text = str(sf)
        ET.SubElement(ci, "end").text = str(ef)
        ET.SubElement(ci, "in").text = "0"
        ET.SubElement(ci, "out").text = str(dur_f)
        _add_file_ref(ci, f"file_cutout_{slot_id:02d}", str(c_path), dur_f, W, H, has_audio=False)
        cutout_count += 1

    # Track V4: Kinetic Typography Overlays (slot-matched) + MOGRT manifest hooks
    track_typo = ET.SubElement(video, "track")
    typo_events = plan.get("typography_plan", {}).get("events", [])
    titles_dir = Path("03_processed_vfx/rendered_titles")
    title_files = sorted(titles_dir.glob("title_*.mov")) if titles_dir.exists() else []
    title_count = 0
    for t_idx, t_event in enumerate(typo_events, start=1):
        slot_key = int(t_event.get("slot_index", t_idx))
        explicit_mov = t_event.get("mov_path")
        t_path = Path(explicit_mov) if explicit_mov and Path(explicit_mov).exists() else None
        if t_path is None:
            matched = [f for f in title_files if f.name.startswith(f"title_{slot_key:02d}_")]
            if matched:
                t_path = matched[0]
            elif t_idx - 1 < len(title_files):
                t_path = title_files[t_idx - 1]
        if t_path is None or not t_path.exists():
            continue
        sf = _sec_to_f(float(t_event.get("start_sec", 0.0)))
        ef = max(sf + 1, _sec_to_f(float(t_event.get("end_sec", 0.0))))
        dur_f = ef - sf
        ci = ET.SubElement(track_typo, "clipitem", id=f"v4_title_{t_idx:02d}")
        ET.SubElement(ci, "name").text = t_path.name
        ET.SubElement(ci, "enabled").text = "TRUE"
        ET.SubElement(ci, "duration").text = str(dur_f)
        r_ci = ET.SubElement(ci, "rate")
        ET.SubElement(r_ci, "timebase").text = str(fps)
        ET.SubElement(r_ci, "ntsc").text = "FALSE"
        ET.SubElement(ci, "start").text = str(sf)
        ET.SubElement(ci, "end").text = str(ef)
        ET.SubElement(ci, "in").text = "0"
        ET.SubElement(ci, "out").text = str(dur_f)
        _add_file_ref(ci, f"file_title_{t_idx:02d}", str(t_path), dur_f, W, H, has_audio=False)
        if str(t_event.get("blend_mode", "")).lower() == "difference":
            ET.SubElement(ci, "compositemode").text = "difference"
        title_count += 1

    # Audio Track A1: Original Camera Audio (muted by default so ambient remains recoverable)
    audio = ET.SubElement(media, "audio")
    track_a1 = ET.SubElement(audio, "track")
    for a_item in camera_audio_items:
        ai = ET.SubElement(track_a1, "clipitem", id=f"a1_cam_{a_item['idx']:02d}")
        ET.SubElement(ai, "name").text = f"{a_item['name']} (Camera Audio)"
        ET.SubElement(ai, "enabled").text = "FALSE"
        ET.SubElement(ai, "duration").text = str(a_item["sdur_f"])
        r_ai = ET.SubElement(ai, "rate")
        ET.SubElement(r_ai, "timebase").text = str(fps)
        ET.SubElement(r_ai, "ntsc").text = "FALSE"
        ET.SubElement(ai, "start").text = str(a_item["sf"])
        ET.SubElement(ai, "end").text = str(a_item["ef"])
        ET.SubElement(ai, "in").text = str(a_item["inf"])
        ET.SubElement(ai, "out").text = str(a_item["outf"])
        _add_file_ref(ai, a_item["fid"], a_item["cpath"], a_item["sdur_f"], has_audio=True)
        ai.append(_make_audio_gain_filter(-24.0))

    # Audio Track A2: SFX Transients
    track_a2 = ET.SubElement(audio, "track")
    for idx, sfx in enumerate(plan.get("a2_sfx_plan", []), start=1):
        spath = sfx.get("file_path", "")
        if not spath or not Path(spath).exists():
            continue
        sf = _sec_to_f(float(sfx.get("timeline_start_sec", 0.0)))
        df = _sec_to_f(0.50)
        ai = ET.SubElement(track_a2, "clipitem", id=f"a2_sfx_{idx:02d}")
        ET.SubElement(ai, "name").text = Path(spath).name
        ET.SubElement(ai, "enabled").text = "TRUE"
        ET.SubElement(ai, "duration").text = str(df)
        r_ai = ET.SubElement(ai, "rate")
        ET.SubElement(r_ai, "timebase").text = str(fps)
        ET.SubElement(r_ai, "ntsc").text = "FALSE"
        ET.SubElement(ai, "start").text = str(sf)
        ET.SubElement(ai, "end").text = str(sf + df)
        ET.SubElement(ai, "in").text = "0"
        ET.SubElement(ai, "out").text = str(df)
        _add_file_ref(ai, f"file_sfx_{Path(spath).stem}", spath, df, has_audio=True, audio_only=True)
        ai.append(_make_audio_gain_filter(float(sfx.get("gain_db", -14.0))))

    # Audio Track A3: Full Uncut Music Bed with Native XML Fade-Out Keyframes
    track_a3 = ET.SubElement(audio, "track")
    mpath = plan.get("audio_plan", {}).get("cloned_music_track", "04_assets/music/reference_audio.wav")
    if mpath and Path(mpath).exists():
        ai_m = ET.SubElement(track_a3, "clipitem", id="a3_music_bed")
        ET.SubElement(ai_m, "name").text = Path(mpath).name
        ET.SubElement(ai_m, "enabled").text = "TRUE"
        ET.SubElement(ai_m, "duration").text = str(total_frames)
        r_m = ET.SubElement(ai_m, "rate")
        ET.SubElement(r_m, "timebase").text = str(fps)
        ET.SubElement(r_m, "ntsc").text = "FALSE"
        ET.SubElement(ai_m, "start").text = "0"
        ET.SubElement(ai_m, "end").text = str(total_frames)
        ET.SubElement(ai_m, "in").text = "0"
        ET.SubElement(ai_m, "out").text = str(total_frames)
        _add_file_ref(ai_m, "file_music_bed", mpath, total_frames, has_audio=True, audio_only=True)
        fade_f = min(total_frames // 3, int(round(1.2 * fps)))
        music_kfs = [(0, -2.0), (max(1, total_frames - fade_f), -2.0), (total_frames, -48.0)] if fade_f > 2 else None
        ai_m.append(_make_audio_gain_filter(-2.0, keyframes_db=music_kfs))

    ET.indent(xmeml, space="  ")
    xml_str = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n' + ET.tostring(xmeml, encoding="unicode")
    out_p = Path(out_xml_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(xml_str, encoding="utf-8")

    # Emit companion Color Group Manifest for Flash-delegated Lumetri batching
    color_manifest_path = out_p.with_name("color_group_manifest.json")
    color_manifest = {
        "schema_version": "4.0",
        "xml_path": out_p.as_posix(),
        "sequence_resolution": [W, H],
        "sequence_fps": fps,
        "groups": plan.get("color_groups", {}),
        "clips": color_manifest_clips,
    }
    color_manifest_path.write_text(json.dumps(color_manifest, indent=2), encoding="utf-8")

    # Emit MOGRT manifest if .mogrt templates exist in 04_assets/mogrts/
    mogrts_dir = Path("04_assets/mogrts")
    if mogrts_dir.exists():
        mogrts = sorted(mogrts_dir.glob("*.mogrt"))
        if mogrts:
            mogrt_manifest = [
                {
                    "mogrt_path": str(mogrts[min(i, len(mogrts) - 1)].resolve()),
                    "track_index": 3,
                    "start_sec": float(ev.get("start_sec", 0.0)),
                    "end_sec": float(ev.get("end_sec", 2.5)),
                    "text": ev.get("text", ""),
                }
                for i, ev in enumerate(typo_events)
            ]
            out_p.with_name("mogrt_placement_manifest.json").write_text(
                json.dumps(mogrt_manifest, indent=2), encoding="utf-8"
            )

    return {
        "xml_path": out_p.as_posix(),
        "color_manifest_path": color_manifest_path.as_posix(),
        "v1_segments": len(segments),
        "v1_transitions": transition_count,
        "v2_photo_fg": len(v2_photo_fg_items),
        "v2_panels": len(panels),
        "v3_cutouts": cutout_count,
        "v4_titles": title_count,
        "a1_camera_audio": len(camera_audio_items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hybrid raw-linked editable FCP7 XML sequence.")
    parser.add_argument("--plan", default="02_analysis/timeline_plan.json")
    parser.add_argument("--style_dna", default="02_analysis/style_dna.json")
    parser.add_argument("--raw_index", default="02_analysis/raw_scene_index.json")
    parser.add_argument("--out", default="02_analysis/premiere_editable_timeline.xml")
    args = parser.parse_args()

    res = build_editable_fcp7_xml(args.plan, args.style_dna, args.raw_index, args.out)
    print(
        f"[OK] Built hybrid editable FCP7 XML ({res['v1_segments']} V1 raw clips, "
        f"{res['v2_photo_fg']} V2 photo-fg, {res['v3_cutouts']} V3 cutouts, {res['v4_titles']} V4 titles, "
        f"{res['a1_camera_audio']} muted A1 camera audio) -> {res['xml_path']}"
    )


if __name__ == "__main__":
    main()
