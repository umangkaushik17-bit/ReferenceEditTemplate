# Universal Clip Analysis: Agent Implementation Plan

This document outlines the step-by-step architectural upgrades required to resolve bottlenecks in the clip analysis pipeline. The goal is to make the system run efficiently on **any device** (Apple Silicon, NVIDIA GPUs, Intel Integrated Graphics, or pure CPU) by utilizing dynamic hardware routing, batching, and intelligent workload bypassing.

## Phase 1: Algorithmic Efficiency & Smart Bypassing (Quick Wins)
**Goal:** Stop executing heavy AI models when the data or edit context does not require it.
**Target Files:** `index_raw_media.py`, `extract_style_dna.py`

1.  **Implement Audio Energy / VAD Gating (`index_raw_media.py`):**
    *   *Task:* Before invoking `faster-whisper` in `_transcribe_words_and_takes`, add a lightweight check.
    *   *Method:* Use `ffmpeg` to check volume levels or integrate `webrtcvad`. If the audio track is purely music, wind noise, or below a specific speech-likelihood threshold, skip the Whisper transcription entirely.
2.  **Context-Aware DeepLabV3 Triggers (`index_raw_media.py`):**
    *   *Task:* Prevent `_scan_person_presence` from running unnecessarily.
    *   *Method:* Parse the active `style_dna.json`. Only instantiate and run the semantic segmentation model if the template explicitly requires subject cutouts, `mask_transitions`, or `is_depth_sandwich`.
3.  **Downscale & Stride OCR Processing (`extract_style_dna.py`):**
    *   *Task:* Optimize the `_scan_video_stream` function.
    *   *Method:* Stop running `np.percentile` and `pytesseract` on full-resolution raw frames. Downscale incoming frames to 480p first. Implement a frame stride (e.g., process every 5th frame) to reduce the number of Tesseract subprocesses by 80% without losing active-picture bounds accuracy.

## Phase 2: Universal Batching & Local Concurrency
**Goal:** Maximize hardware utilization by processing multiple clips in parallel and batching tensor operations, preventing CPU threads from idling.
**Target Files:** `index_raw_media.py`, `isolate_subject_alpha.py`

1.  **Implement the Clip Worker Pool (`index_raw_media.py`):**
    *   *Task:* Move the sequential single-clip processing loop into a concurrent pool.
    *   *Method:* Wrap the primary media indexing loop in a `concurrent.futures.ProcessPoolExecutor` or `ThreadPoolExecutor`. 
    *   *Config:* Set `max_workers = max(1, os.cpu_count() - 2)`. This allows `ffprobe`, `silencedetect`, and OpenCV frame extraction to run concurrently on different clips.
2.  **Batch PyTorch Tensor Operations (`index_raw_media.py`):**
    *   *Task:* Optimize `_scan_person_presence`.
    *   *Method:* Replace the `for` loop that calls `unsqueeze(0)` on individual frames. Preprocess all sample frames for a clip, use `torch.stack(frames)` to create a single `[N, 3, H, W]` tensor, and run the model inference once: `model(batch_tensor)`.
3.  **Apply Batching to Compositing (`isolate_subject_alpha.py`):**
    *   *Task:* Ensure frame-by-frame CPU inference is replaced with batched processing where memory allows, reducing operator dispatch overhead.

## Phase 3: Dynamic Hardware Routing (Device-Agnostic Engine)
**Goal:** Automatically detect and utilize the best available hardware acceleration on the host machine without hardcoded flags.
**New File:** `hardware_config.py` (to be imported by processing scripts)

1.  **Build AI Compute Detection (`hardware_config.py`):**
    *   *Task:* Create a robust `get_torch_device()` function.
    *   *Logic:*
        1.  Check `torch.cuda.is_available()` -> return `'cuda'`
        2.  Check `torch.backends.mps.is_available()` -> return `'mps'`
        3.  Check/Import `torch_directml` -> return `'dml'` (for Intel/AMD Windows)
        4.  Fallback -> return `'cpu'`
2.  **Build Video Decode Detection (`hardware_config.py`):**
    *   *Task:* Create a `get_ffmpeg_hwaccel()` function.
    *   *Logic:* Run `ffmpeg -hwaccels` via subprocess. Parse the output and return the highest priority available engine (`cuda` > `videotoolbox` > `qsv` > `d3d11va` > `vaapi`).
3.  **Integrate Hardware Router:**
    *   *Task:* Refactor `index_raw_media.py` and `isolate_subject_alpha.py` to use `hardware_config.py`. OpenCV `VideoCapture` should be replaced with FFmpeg pipe extraction using the detected `-hwaccel` flag for heavy `.MOV`/HEVC files.

## Phase 4: Cloud Proxy Fallback Engine (For Potato Devices)
**Goal:** Allow low-resource devices to offload heavy AI tasks seamlessly, keeping local edit links intact.
**Target Module:** CLI Entry Point / Pipeline Orchestrator

1.  **Resource Profiling Check:**
    *   *Task:* On startup, evaluate system RAM and CPU core count. If RAM < 16GB and no discrete GPU/MPS is found, prompt the user to enable "Cloud Proxy Mode".
2.  **Proxy Generation & Orchestration:**
    *   *Task:* If Cloud Mode is active, trigger local FFmpeg (fast on any CPU) to transcode `01_raw_media/` into 360p, 16kHz proxy MP4s.
    *   *Task:* Ship proxies to the configured cloud endpoint (e.g., RunPod/Modal) for Whisper and DeepLab processing.
    *   *Task:* Retrieve the generated JSON manifests and save them to `02_analysis/` so the local Premiere Pro XML builder can link them to the original high-res local files.
