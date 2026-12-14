# Third-Party Notices & Model Licenses

`yt_shorts_agent` relies on third-party open-source Python packages, external CLI runtimes, and machine learning model weights.

> **Important Distribution Notice:** Neither the public repository nor the commercial distribution zip bundles third-party AI model weights (`.onnx`, `.safetensors`, `.gguf`) or compiled FFmpeg/Piper binaries. All third-party dependencies, binaries, and model weights are downloaded separately onto the user's machine at install time or runtime under their respective upstream licenses.

---

## 1. AI Models & Local Runtimes

| Component | Purpose | License | Commercial Use Notes |
| :--- | :--- | :--- | :--- |
| **`qwen2.5:7b-instruct`** | Local LLM scripting, clip selection, SEO & compliance audit | **Apache-2.0** | Commercial use permitted with attribution/notice preservation. |
| **`segmind/SSD-1B`** | Commercial-safe default vertical scene image generation (`COMMERCIAL_SAFE_MODE=true`) | **Apache-2.0** | Commercial use permitted. Downloaded via Hugging Face `diffusers` at runtime. |
| **`stabilityai/stable-diffusion-xl-base-1.0`** | Optional commercial-permissive SDXL base image model | **CreativeML Open RAIL++-M** | Commercial use permitted subject to OpenRAIL++-M use-based restrictions. |
| **`stabilityai/sdxl-turbo`** | Optional fast distilled preview model (**non-commercial testing only**) | **Stability AI Non-Commercial Research Community License** | **Non-commercial / personal research only.** Blocked when `COMMERCIAL_SAFE_MODE=true`. |
| **`faster-whisper`** + Whisper weights | Word-level transcription & ASS caption alignment | **MIT License** | Commercial use permitted (CTranslate2 & Whisper weights under MIT). |
| **Ollama / `llama.cpp`** | Local OpenAI-compatible LLM inference server | **MIT License** | Commercial use permitted. Installed separately by user. |
| **Piper (`rhasspy/piper`) & `en_US-lessac-medium.onnx`** | Optional offline neural TTS engine & voice weights | **MIT License** (Piper engine & `piper-voices` Lessac voice) | Standalone Piper releases may bundle `espeak-ng` phonemizer data (GPL-3.0); review specific `piper-voices` model cards when adding other voices. |

---

## 2. Video, Audio & Media Acquisition

| Component | Package / Source | License | Notes |
| :--- | :--- | :--- | :--- |
| **FFmpeg / FFprobe** | System install (`Gyan.FFmpeg`) or runtime `imageio-ffmpeg` wheel | **LGPL-2.1+ / GPL-2.0+ / GPL-3.0** (depending on build flags, e.g. `libx264`) | Not bundled in repo or zip. Users install FFmpeg independently on their workstation. |
| **`imageio-ffmpeg`** | Python wrapper for FFmpeg binary resolution | **BSD-2-Clause** (wrapper) | Prebuilt wheel downloads platform FFmpeg binary on the user's machine under FFmpeg's LGPL/GPL terms. |
| **`yt-dlp`** | Media discovery & bounded VOD slice downloading | **The Unlicense** | Public domain dedication. Users remain responsible for respecting source platform ToS and copyright law. |
| **`edge-tts`** | Default cloud neural TTS client (`TTS_BACKEND=edge`) | **LGPL-3.0-only AND MIT** (per package metadata) | Connects to Microsoft Edge read-aloud service; commercial users requiring offline/non-LGPL TTS can switch to `TTS_BACKEND=piper` or `pyttsx3`. |
| **`pyttsx3`** | Local offline OS SAPI5/nsss TTS fallback | **MPL-2.0** | Commercial use permitted; file-level copyleft applies only to modifications of `pyttsx3` itself. |
| **`av` (PyAV)** | FFmpeg Python bindings (used by `faster-whisper`) | **BSD-3-Clause** | Commercial use permitted. |

---

## 3. Google & YouTube API Client Libraries

| Package | License |
| :--- | :--- |
| `google-api-python-client` | **Apache-2.0** |
| `google-auth` | **Apache-2.0** |
| `google-auth-oauthlib` | **Apache-2.0** |
| `google-auth-httplib2` | **Apache-2.0** |

Use of YouTube Data API v3 and YouTube Analytics API is additionally governed by Google's [API Services Terms of Service](https://developers.google.com/terms) and [YouTube API Services Policies](https://developers.google.com/youtube/terms/api-services-terms-of-service).

---

## 4. Python Core, Diffusion & Web Dashboard Libraries

| Package | License |
| :--- | :--- |
| `diffusers` | **Apache-2.0** |
| `transformers` | **Apache-2.0** |
| `accelerate` | **Apache-2.0** |
| `safetensors` | **Apache-2.0** |
| `torch` (PyTorch runtime) | **BSD-3-Clause** (CUDA runtime libs subject to NVIDIA EULA) |
| `Pillow` | **MIT-CMU** |
| `requests` | **Apache-2.0** |
| `aiohttp` | **Apache-2.0 AND MIT** |
| `python-dotenv` | **BSD-3-Clause** |
| `fastapi` | **MIT** |
| `pydantic` | **MIT** |
| `uvicorn` | **BSD-3-Clause** |
| `httpx` | **BSD-3-Clause** |
| `pytest` | **MIT** |
