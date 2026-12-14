# Windows 11 Setup & Buyer Onboarding Guide (`yt_shorts_agent`)

This guide covers installing `yt_shorts_agent` on Windows 11 (targeted for an 8 GB VRAM NVIDIA GPU such as an RTX 5060 with CPU fallback), configuring commercial-safe AI models, and connecting your own Google Cloud / YouTube OAuth 2.0 credentials.

---

## 1. System Prerequisites (Windows 11)

1. **Python 3.11 – 3.13** (with `pip` and `venv` enabled).
2. **FFmpeg** (automatically resolved via `imageio-ffmpeg` from `requirements.txt`, or install full system FFmpeg + FFprobe via PowerShell):
   ```powershell
   winget install Gyan.FFmpeg
   ```
3. **Local LLM Server (Ollama):**
   - Install Ollama for Windows and pull the default Apache-2.0 model:
     ```powershell
     ollama pull qwen2.5:7b-instruct
     ```
   - Ollama listens at `http://localhost:11434/v1` (or point `LLM_BASE_URL` to a local `llama.cpp` server).
4. **Optional Offline Piper TTS:**
   - The default `TTS_BACKEND=edge` works immediately without extra binaries.
   - If you prefer 100% offline/MIT voice synthesis (`TTS_BACKEND=piper`), download `piper` and a voice model (e.g., `en_US-lessac-medium.onnx` + `.onnx.json`) separately into `./models/` and set `PIPER_BIN` / `PIPER_MODEL_PATH` in `.env`.

---

## 2. Virtual Environment & Dependencies

Open PowerShell inside the `yt_shorts_agent` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Optional structured JSON override:
Copy-Item config.example.json config.json
```

> **Note on CUDA / PyTorch:** If your environment needs CUDA-enabled PyTorch wheels for GPU acceleration (`faster-whisper` / `diffusers`), install the matching PyTorch CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/) inside `.venv`.

---

## 3. Commercial-Safe Image Model Configuration

No Hugging Face or Whisper model weights are bundled inside the zip archive; `diffusers` and `faster-whisper` download weights on demand into your local user cache at first run.

- **Commercial Production Default (`COMMERCIAL_SAFE_MODE=true`):**
  - Uses **`segmind/SSD-1B`** (**Apache-2.0**, `IMAGE_STEPS=25`, `IMAGE_GUIDANCE_SCALE=7.5`, `576x1024`) with `enable_model_cpu_offload()`, attention slicing, and VAE slicing so peak VRAM stays comfortably within the 8 GB envelope alongside Windows DWM.
  - Alternative commercial-permissive option: **`stabilityai/stable-diffusion-xl-base-1.0`** (**CreativeML Open RAIL++-M**).
- **Non-Commercial Local Testing Only (`COMMERCIAL_SAFE_MODE=false`):**
  - `stabilityai/sdxl-turbo` carries a **Stability AI Non-Commercial Research License** and is **blocked** whenever `COMMERCIAL_SAFE_MODE=true`.
  - For personal/non-commercial testing only, set `COMMERCIAL_SAFE_MODE=false` and `IMAGE_MODEL_ID=stabilityai/sdxl-turbo` (`IMAGE_STEPS=4`, `IMAGE_GUIDANCE_SCALE=0.0`).

Review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for all upstream library and model licenses.

---

## 4. Connect Your Own YouTube OAuth 2.0 Credentials

Commercial and community distributions ship **without** pre-authorized Google OAuth secrets or tokens. Each user connects their own Google Cloud project:

1. Open [Google Cloud Console](https://console.cloud.google.com/) and create (or select) a project.
2. Under **APIs & Services -> Library**, enable:
   - **YouTube Data API v3**
   - **YouTube Analytics API** (optional, required for `sync-analytics`)
3. Under **APIs & Services -> OAuth consent screen**:
   - Choose **External** (or Internal for Google Workspace) and fill in basic app info.
   - Add the scopes `youtube.upload`, `youtube.readonly`, and `yt-analytics.readonly`.
   - Under **Test users**, add the Google account(s) that own your target YouTube channel(s).
4. Under **APIs & Services -> Credentials**:
   - Click **Create Credentials -> OAuth client ID**.
   - Select Application type: **Desktop app**.
   - Download the JSON file and save it as:
     ```text
     secrets\client_secrets.json
     ```
5. **First-Run Authorization per Profile:**
   - Profile token paths are defined in `profiles.json` (`secrets/token_kids.json`, `secrets/token_streamers.json`, `secrets/token_comedy.json`) or `YOUTUBE_TOKEN_PATH` for `default`.
   - On your first live run (without `--dry-run`) or `sync-analytics`, a browser window opens to sign in and saves your refresh token locally inside `secrets/`. Never commit or share `secrets/`.

---

## 5. Verify & Run

Run environment health checks and the automated test suite first:

```powershell
python main.py doctor
pytest -v
```

Test each mode safely in `--dry-run` before publishing live:

```powershell
# 1. Kids AI Shorts (Milo & Pip)
python main.py generate --genre auto --profile kids --dry-run

# 2. Big-Streamer Transformative Clipper
python main.py clip-streamer --profile streamers --count 1 --dry-run

# 3. 3D Animal Comedy (Judge Jumbo's Jungle Pitch)
python main.py generate-comedy --profile comedy --dry-run

# 4. YouTube Analytics Sync (requires OAuth token)
python main.py sync-analytics --profile streamers --days 28

# 5. Local Studio Web Dashboard (http://127.0.0.1:8765)
python main.py dashboard
```
