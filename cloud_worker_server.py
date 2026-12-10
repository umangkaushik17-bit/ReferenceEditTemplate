"""Deployable Cloud GPU Worker Server for Cloud Proxy Fallback Mode (Phase 4).

Run this on any remote GPU box (RunPod, Modal, Colab, or Docker CUDA container) to accept
compact 360p/16kHz proxy zip bundles, run Whisper + DeepLabV3 via `index_raw_media`,
and return compact JSON manifests back to the local Premiere Pro orchestrator.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any
import zipfile

_ROOT_DIR = Path(__file__).resolve().parent
_INDEXER_DIR = _ROOT_DIR / ".agents" / "skills" / "01-multimodal-scene-indexer" / "scripts"
for _p in (str(_ROOT_DIR), str(_INDEXER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hardware_config import probe_system_profile  # noqa: E402
from index_raw_media import index_raw_media  # noqa: E402


def process_proxy_zip_bytes(zip_bytes: bytes) -> dict[str, Any]:
    """Unpack zip payload securely into an isolated temp workspace, run indexing, and return JSON manifests."""
    work_dir = Path(tempfile.mkdtemp(prefix="cloud_proxy_job_"))
    try:
        raw_dir = work_dir / "raw"
        analysis_dir = work_dir / "analysis"
        raw_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir.mkdir(parents=True, exist_ok=True)

        req_cfg: dict[str, Any] = {}
        style_dna_path: str | None = None

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            work_resolved = work_dir.resolve()
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = (work_dir / info.filename).resolve()
                if work_resolved not in target.parents:
                    raise ValueError(f"Unsafe zip archive entry rejected: {info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        req_file = work_dir / "proxy_request.json"
        if req_file.exists():
            req_cfg = json.loads(req_file.read_text(encoding="utf-8"))
        dna_file = work_dir / "style_dna.json"
        if dna_file.exists():
            style_dna_path = str(dna_file)

        manifest, transcripts = index_raw_media(
            raw_dir=str(raw_dir),
            analysis_dir=str(analysis_dir),
            scan_person=bool(req_cfg.get("scan_person", True)),
            transcribe_speech=bool(req_cfg.get("transcribe_speech", True)),
            whisper_model=str(req_cfg.get("whisper_model", "base")),
            force_reindex=True,
            style_dna_path=style_dna_path,
        )
        return {
            "status": "COMPLETED",
            "worker_profile": probe_system_profile(),
            "raw_scene_index": manifest,
            "raw_transcript_words": transcripts,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


class CloudWorkerHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP worker supporting GET /health and POST /analyze."""

    required_token: str | None = None

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> bool:
        if not self.required_token:
            return True
        auth = self.headers.get("Authorization", "")
        return auth == f"Bearer {self.required_token}"

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("", "/health"):
            self._send_json(200, {"status": "ok", "profile": probe_system_profile()})
            return
        self._send_json(404, {"error": f"Unknown path {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_auth():
            self._send_json(401, {"error": "Unauthorized"})
            return
        if self.path.rstrip("/") not in ("", "/analyze", "/runsync"):
            self._send_json(404, {"error": f"Unknown path {self.path}"})
            return

        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            self._send_json(400, {"error": "Empty request body; expected zip payload"})
            return
        body = self.rfile.read(length)
        try:
            result = process_proxy_zip_bytes(body)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"status": "FAILED", "error": str(exc)})

    def log_message(self, format: str, *args: Any) -> None:
        return


def serve(host: str = "0.0.0.0", port: int = 8000, api_token: str | None = None) -> ThreadingHTTPServer:
    """Create and return a configured ThreadingHTTPServer ready to serve requests."""
    CloudWorkerHandler.required_token = api_token
    return ThreadingHTTPServer((host, port), CloudWorkerHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Cloud Proxy Analysis GPU HTTP Worker.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--token", default=os.environ.get("CLOUD_WORKER_TOKEN"), help="Optional Bearer auth token")
    args = parser.parse_args()

    prof = probe_system_profile()
    print(
        f"[WORKER] Listening on http://{args.host}:{args.port} "
        f"(torch={prof['torch_device']}, hwaccel={prof['ffmpeg_hwaccel']}, "
        f"ram={prof['ram_total_gb']}GB, cpu={prof['cpu_count']})"
    )
    server = serve(args.host, args.port, api_token=args.token)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
