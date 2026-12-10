"""Verification tests for Micro-Detail Analysis & Layer 5 Upgrade (Phases 1-5)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
import xml.etree.ElementTree as ET

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_INDEXER = REPO_ROOT / ".agents" / "skills" / "01-multimodal-scene-indexer" / "scripts"
SCRIPTS_SCOPES = REPO_ROOT / ".agents" / "skills" / "balancing-primary-color-and-skins" / "scripts"
SCRIPTS_STYLE = REPO_ROOT / ".agents" / "skills" / "reverse-engineering-style-dna" / "scripts"

for _p in (REPO_ROOT, SCRIPTS_INDEXER, SCRIPTS_SCOPES, SCRIPTS_STYLE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_editable_premiere_xml as bex  # noqa: E402
import extract_style_dna as esd  # noqa: E402
import select_optimal_subclips as sos  # noqa: E402


def _make_textured_plate(w: int, h: int, seed: int, palette: tuple[int, int, int]) -> np.ndarray:
    """Create a rich, high-corner-count textured scene ideal for LK optical flow & SSIM tests."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), palette, dtype=np.uint8)
    for _ in range(95):
        cx = int(rng.integers(30, w - 30))
        cy = int(rng.integers(30, h - 30))
        rad = int(rng.integers(8, 36))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        if rng.random() > 0.5:
            cv2.rectangle(base, (cx - rad, cy - rad), (cx + rad, cy + rad), col, 2)
        else:
            cv2.circle(base, (cx, cy), rad, col, -1)
    # Crisp grid lines ensure strong Harris corners + high baseline Laplacian variance
    for x in range(40, w, 60):
        cv2.line(base, (x, 0), (x, h), (220, 220, 220), 1)
    for y in range(40, h, 60):
        cv2.line(base, (0, y), (w, y), (200, 200, 200), 1)
    return base


def _write_riser_and_sub_impact_wav(wav_path: Path, duration: float = 6.5, sr: int = 22050) -> None:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    sig = 0.015 * np.sin(2.0 * np.pi * 220.0 * t)  # gentle ambient bed

    # 1. Logarithmic frequency riser [0.5s .. 1.6s]: 180Hz -> 4800Hz with growing amplitude
    m_r = (t >= 0.5) & (t <= 1.6)
    tr = t[m_r] - 0.5
    f0, f1, dur_r = 180.0, 4800.0, 1.1
    k = math.log(f1 / f0) / dur_r
    phase = 2.0 * np.pi * f0 * (np.exp(k * tr) - 1.0) / k
    env_r = np.linspace(0.06, 0.72, tr.size)
    sig[m_r] += env_r * np.sin(phase)

    # 2. Isolated <80Hz low sub-impact drop at t = 3.2s
    m_s = (t >= 3.2) & (t < 3.85)
    ts = t[m_s] - 3.2
    env_s = np.exp(-ts * 4.5) * np.minimum(1.0, ts / 0.015)
    sig[m_s] += 0.85 * env_s * np.sin(2.0 * np.pi * 52.0 * ts)

    pcm = (np.clip(sig, -0.95, 0.95) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestLayer5MicroAnalysis(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="layer5_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_layer5_full_pipeline_phases_1_to_5(self) -> None:
        W, H, fps = 640, 360, 30
        plate_a = _make_textured_plate(W, H, seed=1, palette=(35, 95, 45))
        plate_b = _make_textured_plate(W, H, seed=2, palette=(125, 65, 40))
        plate_c = _make_textured_plate(W, H, seed=3, palette=(45, 70, 130))
        plate_d = _make_textured_plate(W, H, seed=4, palette=(90, 90, 35))

        frames: list[np.ndarray] = []

        # Slot 1 [0..39] (40f): static plate A
        for _ in range(40):
            frames.append(plate_a.copy())

        # Transition 1->2 [40..51] (12f): pure linear Cross Dissolve A -> B
        for k in range(12):
            alpha = (k + 1) / 13.0
            blended = cv2.addWeighted(plate_a, 1.0 - alpha, plate_b, alpha, 0.0)
            frames.append(blended)

        # Slot 2 [52..97] (46f): plate B with digital smooth_scale_in (1.00 -> 1.15)
        for k in range(46):
            sc = 1.0 + 0.15 * (k / 45.0)
            m = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), 0.0, sc)
            frames.append(cv2.warpAffine(plate_b, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))

        # Transition 2->3 around f98: hard cut with 5f GaussianBlur whip drop [96..100]
        # Notice frame 96..97 belong to tail of B (blurred), 98..100 belong to head of C (blurred)
        for k in range(2):
            frames[96 + k] = cv2.GaussianBlur(frames[96 + k], (29, 29), 8.0)

        # Slot 3 [98..143] (46f): plate C with digital_rotation (0 -> +8.0 deg)
        for k in range(46):
            ang = 8.0 * (k / 45.0)
            m = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.12)
            fr_c = cv2.warpAffine(plate_c, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            if k < 3:
                fr_c = cv2.GaussianBlur(fr_c, (29, 29), 8.0)
            frames.append(fr_c)

        # Slot 4 [144..189] (46f): plate D with synthetic camera shake (±7px alternating X/Y)
        for k in range(46):
            dx = 7.0 * math.sin(k * 1.9)
            dy = 5.0 * math.cos(k * 2.3)
            m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            frames.append(cv2.warpAffine(plate_d, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))

        wav_p = self.tmp / "ref_sfx.wav"
        _write_riser_and_sub_impact_wav(wav_p, duration=len(frames) / fps, sr=22050)

        ref_vid = self.tmp / "ref_layer5.mp4"
        raw_bytes = b"".join(f.tobytes() for f in frames)
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{W}x{H}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-i",
                str(wav_p),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(ref_vid),
            ],
            input=raw_bytes,
            capture_output=True,
            check=True,
        )

        dna_p = self.tmp / "style_dna.json"
        assets_p = self.tmp / "04_assets"
        dna = esd.extract_style_dna(str(ref_vid), str(dna_p), assets_dir=str(assets_p), frame_stride=5)

        l5 = dna.get("layer_5_micro_effects_and_vfx", {})
        self.assertTrue(l5, "layer_5_micro_effects_and_vfx must exist in style_dna.json")

        # 1. Verify Phase 1 Digital Keyframing detections
        d_transforms = l5["digital_transforms"]
        eff_types = [t["effect"] for t in d_transforms]
        self.assertIn("smooth_scale_in", eff_types, f"Missing smooth_scale_in in {d_transforms}")
        self.assertIn("digital_rotation", eff_types, f"Missing digital_rotation in {d_transforms}")
        self.assertIn("camera_shake_synthetic", eff_types, f"Missing camera_shake_synthetic in {d_transforms}")

        scale_ev = next(t for t in d_transforms if t["effect"] == "smooth_scale_in")
        self.assertGreater(scale_ev["end_scale"], 1.09)
        self.assertLess(scale_ev["end_scale"], 1.22)

        rot_ev = next(t for t in d_transforms if t["effect"] == "digital_rotation")
        self.assertGreater(abs(rot_ev["end_angle_deg"]), 4.5)

        # 2. Verify Phase 2 Cross Dissolve (hidden parabolic SSIM) + Laplacian Blur Drop
        seams = l5["transition_seams"]
        seam_types = [s["type"] for s in seams]
        self.assertIn("cross_dissolve", seam_types, f"Expected cross_dissolve in {seams}")
        cd_seam = next(s for s in seams if s["type"] == "cross_dissolve")
        self.assertGreaterEqual(cd_seam["duration_frames"], 6)
        self.assertLessEqual(cd_seam["duration_frames"], 18)
        self.assertTrue(
            any(s.get("blur_variance_drop") for s in seams),
            f"Expected blur_variance_drop=True at whip seam in {seams}",
        )

        # 3. Verify Phase 3 Mel-Spectrogram SFX detections (riser + <80Hz sub-impact)
        sfx_bed = l5["sfx_bed"]
        sfx_types = [x["type"] for x in sfx_bed]
        self.assertTrue(
            any(t in ("frequency_riser", "whoosh_transition") for t in sfx_types),
            f"Expected riser/whoosh sweep in {sfx_bed}",
        )
        self.assertIn("low_sub_impact", sfx_types, f"Expected <80Hz low_sub_impact in {sfx_bed}")

        # 4. Verify Phase 4 Seam-Strip contact sheet + Subagent VFX Classification Merge CLI
        seam_sheet = Path(l5["seam_strips_sheet"])
        self.assertTrue(seam_sheet.exists(), f"Missing seam strips contact sheet: {seam_sheet}")

        merge_payload = self.tmp / "subagent_seams.json"
        target_pair = seams[-1]["between_slots"]
        merge_payload.write_text(
            json.dumps(
                [
                    {
                        "between_slots": target_pair,
                        "type": "film_burn_light_leak",
                        "duration_frames": 8,
                        "vfx_details": "warm_amber_edge_burn",
                    }
                ]
            ),
            encoding="utf-8",
        )
        merge_res = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_STYLE / "extract_style_dna.py"),
                "--out",
                str(dna_p),
                "--merge_seam_vfx",
                str(merge_payload),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(merge_res.returncode, 0, merge_res.stderr)
        dna_merged = json.loads(dna_p.read_text(encoding="utf-8"))
        merged_seam = next(
            s for s in dna_merged["layer_5_micro_effects_and_vfx"]["transition_seams"] if s["between_slots"] == target_pair
        )
        self.assertEqual(merged_seam["type"], "film_burn_light_leak")
        self.assertEqual(merged_seam["vfx_classification_status"], "verified_by_multimodal_subagent")

        # 5. Verify Phase 5 Downstream Propagation -> select_optimal_subclips.py -> build_editable_premiere_xml.py
        raw_scene_p = self.tmp / "raw_scene_index.json"
        raw_scene_p.write_text(
            json.dumps(
                {
                    "schema_version": "3.0",
                    "person_scan_active": False,
                    "recommended_sequence_fps": 30.0,
                    "clips": [
                        {
                            "clip_id": "a_roll_01",
                            "role": "a_roll",
                            "file_name": ref_vid.name,
                            "path": ref_vid.as_posix(),
                            "is_image": False,
                            "duration_sec": round(len(frames) / fps, 3),
                            "width": W,
                            "height": H,
                            "fps": float(fps),
                            "has_audio": True,
                            "color_transfer": "bt709",
                            "environment": {"scene_category": "outdoor_green_landscape", "green_fraction": 0.25},
                            "shot_semantics": {"shot_scale": "wide_establishing", "camera_motion": "static_locked", "visual_fingerprint": [0.1] * 32},
                            "person_tracking": {"has_person": False, "skipped": True},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        sub_p = self.tmp / "optimal_subclips.json"
        plan_p = self.tmp / "timeline_plan.json"
        _, plan = sos.build_optimal_timeline_plan(str(dna_p), str(raw_scene_p), str(sub_p), str(plan_p))

        # Check motion_plan contains Layer 5 scale, rotation, shake, dissolve
        mplans = [s["motion_plan"] for s in plan["timeline_segments"]]
        self.assertTrue(any(mp["scale_end_pct"] > 108.0 for mp in mplans), f"Expected scale punch-in in {mplans}")
        self.assertTrue(any(abs(mp.get("rotation_end_deg", 0.0)) > 4.0 for mp in mplans), f"Expected rotation in {mplans}")
        self.assertTrue(any(mp.get("synthetic_shake_intensity") for mp in mplans), f"Expected shake hint in {mplans}")
        self.assertTrue(any(mp.get("dissolve_in_frames", 0) >= 4 for mp in mplans), f"Expected dissolve in {mplans}")
        self.assertTrue(any(str(s["event_type"]).startswith("layer5_") for s in plan["a2_sfx_plan"]))

        xml_p = self.tmp / "premiere_editable_timeline.xml"
        xml_stats = bex.build_editable_fcp7_xml(str(plan_p), str(dna_p), str(raw_scene_p), str(xml_p))
        self.assertGreaterEqual(xml_stats["v1_transitions"], 1)
        tree = ET.parse(xml_p)
        root = tree.getroot()
        rot_params = [el.text for el in root.findall(".//parameter/parameterid") if el.text == "rotation"]
        trans_items = root.findall(".//transitionitem")
        self.assertGreaterEqual(len(rot_params), 1, "Expected Rotation keyframes in Premiere XML")
        self.assertGreaterEqual(len(trans_items), 1, "Expected native Cross Dissolve <transitionitem> in Premiere XML")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLayer5MicroAnalysis)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    code = 0 if result.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
