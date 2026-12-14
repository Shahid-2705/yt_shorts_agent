# Local Agentic AI for YouTube Shorts (Own Videos + Transformative Clippings)

A 100% local Python agentic pipeline that ingests your own recordings and long-form clippings, transforms clippings into monetization-safe vertical Shorts (1080x1920, under 60s), runs an automated YouTube Partner Program (YPP) compliance gate, generates SEO metadata, and auto-schedules public releases via the [YouTube Data API v3](https://developers.google.com/youtube/data/reference/rest/v3/videos/insert).

## Architecture

1. **Local Transcription (`faster-whisper`):** Extracts word-level timestamps on your local GPU (CUDA `int8_float16`, with explicit VRAM release and automatic CPU `int8` fallback).
2. **Segment Selector (Ollama / `llama.cpp`):** Picks the highest-retention segment (under 58s) using your recent channel retention metrics stored in SQLite.
3. **Transformative Clipping Workflow (Safe Default):**
   - For `own` videos: Smart 9:16 blurred-fill framing + top hook banner + 4-word dynamic burned-in captions.
   - For `clip` videos: Generates an original analytical commentary script via your local LLM, synthesizes local voiceover narration (`piper` or `pyttsx3`), ducks the original clip audio to 22%, overlays burned-in captions and hook banner, and appends source attribution to the description.
4. **Monetization Compliance Gate:** Blocks and quarantines videos that fail YouTube's [Channel Monetization Policies](https://support.google.com/youtube/answer/1311392?hl=en) (Reused Content & Inauthentic Content rules):
   - Enforces Shorts duration cap (`<= 58s`).
   - Enforces minimum transformative commentary ratio (`>= 0.35`) on clippings.
   - Blocks repetitive/templated uploads via title similarity checks against your SQLite history.
   - Sets `status.containsSyntheticMedia` automatically when realistic AI/synthetic media disclosure is required ([YouTube GenAI Disclosure Policy](https://support.google.com/youtube/answer/14328491?hl=en&co=GENIE.Platform%3DDesktop)).
5. **Auto-Scheduled Publishing (`videos.insert`):** Uploads via OAuth 2.0 resumable chunks with `privacyStatus="private"` and `publishAt="<ISO-8601 UTC>"` so YouTube automatically publishes at your next open local time slot. Default YouTube Data API v3 quotas allow 100 `videos.insert` calls per day and no longer lock unverified projects to private-only viewing ([Quota and Compliance Audits](https://developers.google.com/youtube/data/guides/quota_and_compliance_audits)).

## Quick Start (Windows 11 / Linux / macOS)

### 1. Install System Prerequisites
- **FFmpeg & FFprobe** on `PATH` (Windows: `winget install Gyan.FFmpeg`).
- **Local LLM server:**
  - **Ollama:** `ollama pull qwen2.5:7b-instruct` (serves OpenAI-compatible API at `http://localhost:11434/v1` and fits comfortably in 8 GB VRAM).
  - **Or `llama.cpp`:** `llama-server -m your-model.gguf --port 8080` and set `LLM_BASE_URL=http://localhost:8080/v1` in `.env`.
- **Piper TTS (recommended local voiceover):** Download `piper` + a `.onnx` voice model (e.g., `en_US-lessac-medium.onnx`) into `./models/`, or set `TTS_BACKEND=pyttsx3` in `.env`.

### 2. Install Python Dependencies
> See [SETUP_GUIDE.md](SETUP_GUIDE.md) for the complete Windows 11 walkthrough, OAuth setup, and commercial-safe model configuration (`COMMERCIAL_SAFE_MODE`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional JSON config: cp config.example.json config.json
```

### 3. Configure YouTube Data API v3 OAuth 2.0
1. In Google Cloud Console, create a project and enable **YouTube Data API v3**.
2. Create an **OAuth 2.0 Client ID** (Application type: **Desktop app**).
3. Download the JSON file and save it to `./secrets/client_secrets.json`.
4. Verify your environment:
   ```bash
   python main.py doctor
   ```

### 4. Run the Agent
- **Dry-run (renders, audits compliance, prints scheduled slot without uploading):**
  ```bash
  python main.py run --file inbox/clips/podcast_ep12.mp4 --kind clip --credit "Podcast Ep. 12" --dry-run
  ```
- **Process and auto-schedule a single own video:**
  ```bash
  python main.py run --file inbox/own/my_demo.mp4 --kind own
  ```
- **Batch-process everything in `inbox/own/` and `inbox/clips/`:**
  ```bash
  python main.py batch
  ```
- **View upload history & compliance scores:**
  ```bash
  python main.py history
  ```

### 5. Run Tests
```bash
pytest -v
```

## Licensing

`yt_shorts_agent` is available under a **Dual-License** model (`Copyright 2026 Mohamed Shahid H`, effective for releases going forward):

- **Community / Non-Commercial Edition (Free):** Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) (`PolyForm-Noncommercial-1.0.0`). Free to use, study, and modify for personal projects, hobby channels without monetization/commercial intent, and non-commercial research or education.
  - Note: For non-commercial local image-generation testing only, you may opt into `COMMERCIAL_SAFE_MODE=false` with `stabilityai/sdxl-turbo`.
- **Commercial Edition (Paid):** Required for monetized YouTube channels, commercial creators, businesses, or commercial distribution workflows. Includes commercial-safe model defaults (`COMMERCIAL_SAFE_MODE=true` using Apache-2.0 `segmind/SSD-1B`) and commercial EULA rights as outlined in [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md).
  - Purchase / Inquiry: [Commercial License / Marketplace Listing](#) *(placeholder link — update once live)*

Third-party libraries, tools, and model weights are governed by their respective upstream licenses listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No model weights or GPL FFmpeg binaries are bundled in this repository.
