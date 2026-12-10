"""End-to-end test suite for Universal Clip Analysis Phases 1-4 (zero repo pollution)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_INDEXER = REPO_ROOT / ".agents" / "skills" / "01-multimodal-scene-indexer" / "scripts"
SCRIPTS_SCOPES = REPO_ROOT / ".agents" / "skills" / "balancing-primary-color-and-skins" / "scripts"
SCRIPTS_ALPHA = REPO_ROOT / ".agents" / "skills" / "03-bg-removal-compositing" / "scripts"
SCRIPTS_STYLE = REPO_ROOT / ".agents" / "skills" / "reverse-engineering-style-dna" / "scripts"

for _p in (REPO_ROOT, SCRIPTS_INDEXER, SCRIPTS_SCOPES, SCRIPTS_ALPHA, SCRIPTS_STYLE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cloud_proxy_orchestrator as cpo  # noqa: E402
import cloud_worker_server as cws  # noqa: E402
import extract_style_dna as esd  # noqa: E402
import hardware_config as hc  # noqa: E402
import index_raw_media as irm  # noqa: E402
import isolate_subject_alpha as isa  # noqa: E402
import run_pipeline as rp  # noqa: E402
import select_optimal_subclips as sos  # noqa: E402
import virtual_scopes as vs  # noqa: E402


def _make_wav_tone_or_speech(path: Path, kind: str, duration: float = 3.0, sr: int = 16000) -> None:
    import wave

    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
    rng = np.random.default_rng(42)
    if kind == "wind":
        sig = np.convolve(rng.normal(0.0, 0.16, len(t)), np.ones(80) / 80.0, mode="same")
    elif kind == "music":
        sig = 0.25 * (np.sin(2 * np.pi * 220 * t) + 0.8 * np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 660 * t))
    elif kind == "speech_like":
        sig = np.zeros_like(t)
        for s in (0.25, 0.95, 1.75, 2.35):
            mask = (t >= s) & (t < min(duration, s + 0.42))
            sig[mask] = 0.35 * (
                np.sin(2 * np.pi * 170 * t[mask])
                + 0.7 * np.sin(2 * np.pi * 680 * t[mask])
                + 0.4 * np.sin(2 * np.pi * 1850 * t[mask])
            )
    else:
        sig = np.zeros_like(t)

    pcm = (np.clip(sig, -0.95, 0.95) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_synthetic_clip(
    out_video: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration: float = 3.0,
    audio_kind: str | None = None,
    codec: str = "libx264",
    pix_fmt: str = "yuv420p",
    bg_bgr: tuple[int, int, int] = (70, 140, 60),
) -> None:
    out_video.parent.mkdir(parents=True, exist_ok=True)
    wav_tmp = out_video.with_suffix(".tmp.wav")
    n_frames = int(round(duration * fps))
    raw_frames = bytearray()
    for i in range(n_frames):
        fr = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
        cx = int((0.25 + 0.5 * (i / max(1, n_frames - 1))) * width)
        cv2.circle(fr, (cx, height // 2), max(20, height // 10), (40, 200, 220), -1)
        raw_frames.extend(fr.tobytes())

    cmd = [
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
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if audio_kind:
        _make_wav_tone_or_speech(wav_tmp, audio_kind, duration=duration)
        cmd += ["-i", str(wav_tmp), "-c:a", "aac", "-ar", "48000", "-ac", "1"]

    cmd += ["-c:v", codec, "-pix_fmt", pix_fmt, str(out_video)]
    subprocess.run(cmd, input=bytes(raw_frames), capture_output=True, check=True)
    if wav_tmp.exists():
        wav_tmp.unlink()


class TestUniversalClipAnalysisPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="ucap_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_phase3_hardware_detection_and_hwaccel_decode(self) -> None:
        dev = hc.get_torch_device()
        self.assertIn(dev, ("cuda", "mps", "dml", "cpu"))

        hw = hc.get_ffmpeg_hwaccel()
        self.assertIn(hw, ("cuda", "videotoolbox", "qsv", "d3d11va", "vaapi", None))

        nokey_cands = hc.get_ffmpeg_decode_candidates(for_nokey=True)
        for cand in nokey_cands:
            self.assertNotIn("qsv", cand, "nokey path must avoid QSV because QSV ignores -skip_frame nokey")

        prof = hc.probe_system_profile()
        self.assertGreaterEqual(prof["optimal_workers"], 1)
        self.assertEqual(prof["optimal_workers"], max(1, (os.cpu_count() or 2) - 2))

        low_ok, _ = hc.should_recommend_cloud_proxy({"ram_total_gb": 8.0, "cpu_count": 4, "torch_device": "cpu"})
        hi_ok, _ = hc.should_recommend_cloud_proxy({"ram_total_gb": 32.0, "cpu_count": 16, "torch_device": "cuda"})
        self.assertTrue(low_ok)
        self.assertFalse(hi_ok)

        h264_clip = self.tmp_dir / "h264.mp4"
        hevc10_clip = self.tmp_dir / "hevc10.mov"
        _make_synthetic_clip(h264_clip, width=960, height=540, fps=30, duration=1.0, codec="libx264", pix_fmt="yuv420p")
        _make_synthetic_clip(hevc10_clip, width=960, height=540, fps=30, duration=1.0, codec="libx265", pix_fmt="yuv420p10le")

        strided_h264 = list(hc.iter_video_frames_ffmpeg(str(h264_clip), max_short_edge=480, frame_stride=5))
        self.assertGreaterEqual(len(strided_h264), 5)
        self.assertEqual(strided_h264[0][1].shape[0], 480)

        idx_hevc = hc.extract_frames_at_indices_ffmpeg(str(hevc10_clip), [0, 12, 24], max_short_edge=480)
        self.assertEqual(sorted(idx_hevc.keys()), [0, 12, 24])
        self.assertEqual(idx_hevc[12].shape[0], 480)

    def test_phase1_and_2_vad_gating_context_deeplab_and_worker_pool(self) -> None:
        raw_dir = self.tmp_dir / "raw"
        analysis_dir = self.tmp_dir / "analysis"
        _make_synthetic_clip(raw_dir / "a_roll" / "wind_clip.mp4", duration=3.0, audio_kind="wind")
        _make_synthetic_clip(raw_dir / "a_roll" / "music_clip.mp4", duration=3.0, audio_kind="music")
        _make_synthetic_clip(raw_dir / "b_roll" / "talk_clip.mp4", duration=3.0, audio_kind="speech_like")

        dna_no_mask = self.tmp_dir / "dna_nomask.json"
        dna_no_mask.write_text(
            json.dumps(
                {
                    "layer_1_temporal_grammar": {"mask_transitions": []},
                    "layer_3_aesthetic_typography_and_color": {"typography": {"events": [{"text": "HELLO", "start_sec": 0.5, "end_sec": 1.5}]}},
                    "layer_4_narrative_slots": [{"segment_id": 1, "start_sec": 0.0, "end_sec": 2.0, "mask_transitions": []}],
                }
            ),
            encoding="utf-8",
        )

        # Should bypass DeepLabV3 completely AND test Whisper VAD gating on wind/music vs speech
        with mock.patch.object(irm, "_get_whisper_model", return_value=None):
            manifest, transcripts = irm.index_raw_media(
                raw_dir=str(raw_dir),
                analysis_dir=str(analysis_dir),
                style_dna_path=str(dna_no_mask),
            )

        self.assertFalse(manifest["person_scan_active"])
        self.assertEqual(manifest["total_clips"], 3)
        by_name = {c["file_name"]: c for c in manifest["clips"]}
        self.assertTrue(by_name["wind_clip.mp4"]["person_tracking"]["skipped"])
        self.assertFalse(by_name["wind_clip.mp4"]["vad_gate"]["should_transcribe"])
        self.assertFalse(by_name["music_clip.mp4"]["vad_gate"]["should_transcribe"])
        self.assertTrue(by_name["talk_clip.mp4"]["vad_gate"]["should_transcribe"])

        # Cache invalidation test: flip style_dna to require mask_transitions -> must run batched DeepLabV3
        dna_with_mask = self.tmp_dir / "dna_mask.json"
        dna_with_mask.write_text(
            json.dumps(
                {
                    "layer_1_temporal_grammar": {
                        "mask_transitions": [{"type": "mask_on_black", "start_sec": 0.5, "end_sec": 0.8}]
                    },
                    "layer_4_narrative_slots": [{"segment_id": 1, "start_sec": 0.0, "end_sec": 2.0, "mask_transitions": ["mask_on_black"]}],
                }
            ),
            encoding="utf-8",
        )
        with mock.patch.object(irm, "_get_whisper_model", return_value=None):
            manifest2, _ = irm.index_raw_media(
                raw_dir=str(raw_dir),
                analysis_dir=str(analysis_dir),
                style_dna_path=str(dna_with_mask),
            )
        self.assertTrue(manifest2["person_scan_active"])
        by_name2 = {c["file_name"]: c for c in manifest2["clips"]}
        self.assertFalse(by_name2["wind_clip.mp4"]["person_tracking"]["skipped"])
        self.assertGreater(by_name2["wind_clip.mp4"]["person_tracking"].get("batched_frames", 0), 0)

    def test_phase1_3_extract_style_dna_downscaled_strided_ocr(self) -> None:
        # Construct 720x1280 vertical video containing letterboxed 16:9 content [y: 437..843] + crisp title + cut
        ref_path = self.tmp_dir / "ref_letterbox.mp4"
        wav_path = self.tmp_dir / "ref_audio.wav"
        _make_wav_tone_or_speech(wav_path, "music", duration=3.0)

        W, H, fps, n_frames = 720, 1280, 30, 90
        frames_bytes = bytearray()
        for f in range(n_frames):
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            color = (45, 145, 65) if f < 45 else (150, 95, 50)
            canvas[437:843, 0:720] = color
            if 10 <= f <= 40:
                cv2.putText(canvas, "ALPINE TRIP", (150, 650), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 5, cv2.LINE_AA)
            frames_bytes.extend(canvas.tobytes())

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
                str(wav_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(ref_path),
            ],
            input=bytes(frames_bytes),
            capture_output=True,
            check=True,
        )

        out_dna = self.tmp_dir / "style_dna.json"
        assets_dir = self.tmp_dir / "assets"
        dna = esd.extract_style_dna(str(ref_path), str(out_dna), assets_dir=str(assets_dir), frame_stride=5)

        geom = dna["spatial_geometry"]
        self.assertTrue(geom["letterbox_or_pillarbox_detected"])
        ax, ay, aw, ah = geom["active_picture_bounds_xywh"]
        self.assertGreater(ah, 360)
        self.assertLess(ah, 460)
        self.assertGreaterEqual(len(dna["layer_4_narrative_slots"]), 2)
        typo = dna["layer_3_aesthetic_typography_and_color"]["typography"]
        self.assertEqual(typo.get("frame_stride_used"), 5)
        self.assertTrue(typo.get("detected"), f"Expected OCR text detection in 480p strided stream, got: {typo}")
        self.assertTrue((assets_dir / "music" / "reference_audio.wav").exists())

    def test_phase2_3_isolate_subject_batched_equivalence_and_prores_export(self) -> None:
        clip_p = self.tmp_dir / "cutout_src.mp4"
        out_mov = self.tmp_dir / "cutout.mov"
        _make_synthetic_clip(clip_p, width=640, height=360, fps=30, duration=0.5, audio_kind=None)

        # Deterministic mock DeepLab returning clean centered person mask so ProRes 4444 alpha & batching run end-to-end
        import torch

        class _MockDeepLab(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                b, _, hh, ww = x.shape
                logits = torch.full((b, 21, hh, ww), -4.0, dtype=torch.float32)
                logits[:, 0, :, :] = 3.0
                logits[:, 15, int(hh * 0.12) : int(hh * 0.90), int(ww * 0.32) : int(ww * 0.68)] = 6.0
                return {"out": logits}

        from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights

        mock_backend = {
            "type": "deeplab",
            "model": _MockDeepLab().eval(),
            "preprocess": DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT.transforms(),
            "torch": torch,
            "device_name": "cpu",
            "device": torch.device("cpu"),
        }

        with mock.patch.object(isa, "_load_segmentation_backend", return_value=mock_backend):
            res = isa.isolate_subject(
                str(clip_p),
                str(out_mov),
                mode="alpha_cutout",
                batch_size=4,
            )

        self.assertTrue(out_mov.exists())
        self.assertEqual(res["frames"], 15)
        self.assertTrue(res["head_safe"])
        probe = vs.probe_video_stream_info(str(out_mov))
        self.assertIn("yuva444", probe["pix_fmt"])

    def test_phase4_cloud_proxy_roundtrip_and_raw_linked_xml(self) -> None:
        raw_dir = self.tmp_dir / "01_raw_media"
        analysis_dir = self.tmp_dir / "02_analysis"
        assets_dir = self.tmp_dir / "04_assets"
        ref_clip = self.tmp_dir / "ref.mp4"

        _make_synthetic_clip(raw_dir / "a_roll" / "hero_60fps.mp4", width=1280, height=720, fps=60, duration=2.0, audio_kind="speech_like")
        _make_synthetic_clip(raw_dir / "b_roll" / "broll_60fps.mp4", width=1280, height=720, fps=60, duration=2.0, audio_kind="music")
        _make_synthetic_clip(ref_clip, width=1280, height=720, fps=30, duration=2.0, audio_kind="music")

        # Verify interactive low-resource prompt decision logic
        m_yes, _ = rp.select_execution_mode(
            requested_mode="auto",
            profile={"ram_total_gb": 12.0, "cpu_count": 4, "torch_device": "cpu"},
            endpoint_url="http://127.0.0.1:8000/analyze",
            interactive=True,
            input_fn=lambda _: "y",
        )
        m_no, _ = rp.select_execution_mode(
            requested_mode="auto",
            profile={"ram_total_gb": 12.0, "cpu_count": 4, "torch_device": "cpu"},
            endpoint_url="http://127.0.0.1:8000/analyze",
            interactive=True,
            input_fn=lambda _: "n",
        )
        self.assertEqual(m_yes, "cloud")
        self.assertEqual(m_no, "local")

        # Verify 360p / 16kHz proxy transcode specs explicitly
        proxy_dir = self.tmp_dir / "proxies"
        pmap = cpo.transcode_cloud_proxies(raw_dir=str(raw_dir), proxy_dir=str(proxy_dir))
        self.assertEqual(pmap["asset_count"], 2)
        p_meta = vs.probe_video_stream_info(pmap["entries"][0]["proxy_path"])
        self.assertEqual(p_meta["height"], 360)

        # Start real HTTP worker on ephemeral localhost port and run full Cloud Proxy pipeline!
        srv = cws.serve("127.0.0.1", 0, api_token="test-token")
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with mock.patch.object(irm, "_get_whisper_model", return_value=None):
                res = rp.orchestrate_pipeline(
                    raw_dir=str(raw_dir),
                    analysis_dir=str(analysis_dir),
                    ref_path=str(ref_clip),
                    assets_dir=str(assets_dir),
                    mode="cloud",
                    endpoint_url=f"http://127.0.0.1:{port}/analyze",
                    api_key="test-token",
                    build_xml=True,
                    non_interactive=True,
                )
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

        self.assertEqual(res["execution_mode"], "cloud")
        idx_json = json.loads((analysis_dir / "raw_scene_index.json").read_text(encoding="utf-8"))
        self.assertEqual(idx_json["recommended_sequence_fps"], 60.0)
        for clip in idx_json["clips"]:
            self.assertEqual(clip["resolution"], "1280x720")
            self.assertEqual(clip["fps"], 60.0)
            self.assertIn("01_raw_media", clip["path"])
            self.assertNotIn("cloud_proxies", clip["path"])

        xml_path = analysis_dir / "premiere_editable_timeline.xml"
        self.assertTrue(xml_path.exists())
        xml_txt = xml_path.read_text(encoding="utf-8")
        self.assertIn("hero_60fps.mp4", xml_txt)
        self.assertNotIn("proxy360", xml_txt)

    def test_select_optimal_subclips_batched_person_and_image_scaling(self) -> None:
        raw_dir = self.tmp_dir / "raw_hi"
        analysis_dir = self.tmp_dir / "ana_hi"
        (raw_dir / "a_roll").mkdir(parents=True, exist_ok=True)
        # Create a 2400x1600 JPEG image to verify RAM-safe working downscale + exact source width/height preservation
        hi_img = np.full((1600, 2400, 3), (60, 140, 60), dtype=np.uint8)
        cv2.imwrite(str(raw_dir / "a_roll" / "wide_still.jpg"), hi_img)
        _make_synthetic_clip(raw_dir / "a_roll" / "short_vid.mp4", width=1280, height=720, fps=30, duration=1.5)

        dna_no_mask = self.tmp_dir / "dna_simple.json"
        dna_no_mask.write_text(
            json.dumps(
                {
                    "layer_1_temporal_grammar": {"mask_transitions": []},
                    "layer_3_aesthetic_typography_and_color": {"typography": {"events": []}},
                    "layer_4_narrative_slots": [{"segment_id": 1, "start_sec": 0.0, "end_sec": 1.2}],
                }
            ),
            encoding="utf-8",
        )
        manifest, _ = irm.index_raw_media(str(raw_dir), str(analysis_dir), style_dna_path=str(dna_no_mask))
        still_entry = next(c for c in manifest["clips"] if c["file_name"] == "wide_still.jpg")
        self.assertEqual(still_entry["resolution"], "2400x1600")
        self.assertTrue(still_entry["is_image"])

        # Verify select_optimal_subclips._estimate_person_coverage_batch stacks frames in single batch
        fake_frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(4)]
        covs, aligns, hms = sos._estimate_person_coverage_batch(fake_frames)
        self.assertEqual(len(covs), 4)
        self.assertEqual(len(aligns), 4)
        self.assertEqual(len(hms), 4)

    def test_cli_entrypoints_help(self) -> None:
        cli_scripts = [
            REPO_ROOT / "run_pipeline.py",
            REPO_ROOT / "cloud_worker_server.py",
            SCRIPTS_INDEXER / "index_raw_media.py",
            SCRIPTS_INDEXER / "select_optimal_subclips.py",
            SCRIPTS_ALPHA / "isolate_subject_alpha.py",
            SCRIPTS_STYLE / "extract_style_dna.py",
        ]
        for script in cli_scripts:
            res = subprocess.run(
                [sys.executable, str(script), "--help"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{script.name} --help failed: {res.stderr}")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestUniversalClipAnalysisPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    code = 0 if result.wasSuccessful() else 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
