# ZENO

JARVIS-inspired, offline-capable, voice-controlled Windows desktop AI assistant powered by local Ollama (`qwen3:4b`), local `faster-whisper` speech-to-text, and Windows SAPI5 TTS.

## Quick Start

1. Make sure Ollama is installed, running, and has `qwen3:4b`:
   ```powershell
   ollama pull qwen3:4b
   ollama serve
   ```
2. Activate the virtual environment inside `mangs/`:
   ```powershell
   cd mangs
   .\.venv\Scripts\Activate.ps1
   ```
   *(If setting up fresh: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.)*
3. Optional: copy `.env.example` to `.env` to customize settings (defaults work out of the box with local Ollama):
   - `ZENO_LLM_PROVIDER=ollama`
   - `ZENO_OLLAMA_MODEL=qwen3:4b`
   - `ZENO_OLLAMA_HOST=http://localhost:11434`
   - `ZENO_MIC_INDEX` (or legacy `MANGS_MIC_INDEX`) pins an input microphone index.
   - `ZENO_STT_MODEL` (default `small`), `ZENO_STT_DEVICE` (default `cpu`), `ZENO_STT_COMPUTE_TYPE` (default `int8`), and `ZENO_STT_LANGUAGE` (default `en`) configure local `faster-whisper`.
4. Launch ZENO in **voice-first mode** (default — local `faster-whisper` STT + subtitle overlay + SAPI5 TTS + local Ollama):
   ```powershell
   python main.py
   ```
   Useful options:
   - `python main.py --debug` — show timing diagnostics and recognized speech in console.
   - `python main.py --compact` — launch the particle UI in compact windowed mode (or press `F11` / `Esc` / double-click to toggle fullscreen).
   - `python main.py --no-ui` — disable the subtitle overlay window (or set `ZENO_SUBTITLE_UI=false`).
   - `python main.py --mode text --debug` — explicit text REPL for development/debug without a microphone.
   Say `"Hey Zeno, <command>"`, `"Hey Zeno"` alone for `"Yes, I'm listening."`, or `"Hey Zeno stop"` / `"Zeno stop"` to interrupt speech and return to standby.
5. Optional voice-first environment variables:
   - `ZENO_SUBTITLE_UI` (default `true`) toggles the pure-black sand-particle interface.
   - `ZENO_UI_FULLSCREEN` (default `true`), `ZENO_PARTICLE_COUNT` (default `2600`), `ZENO_UI_TARGET_FPS` (default `33`).
   - `ZENO_PAUSE_MIC_DURING_TTS` (default `true`) pauses mic capture while ZENO speaks to avoid self-echo.
   - `ZENO_MIC_RECONNECT_ATTEMPTS` (default `3`) retries after a mid-session microphone disconnect.

## Microphone Selection & Diagnostics

- **List available input microphones and their indices:**
  ```powershell
  python main.py --list-mics
  ```
- **Select a specific microphone:** pass `--mic-index N` on the command line or set `ZENO_MIC_INDEX=N` in `.env`:
  ```powershell
  python main.py --mode voice --mic-index 1 --debug
  ```
- **Run the standalone microphone + `faster-whisper` test:**
  ```powershell
  python mic_test.py
  python mic_test.py --mic-index 1
  ```
- **Test and tune `"Hey Zeno"` recognition (10 spoken attempts, no LLM calls):**
  ```powershell
  python main.py --mode wake-test
  python main.py --mode wake-test --mic-index 1
  ```
