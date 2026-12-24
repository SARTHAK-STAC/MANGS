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
4. Run in text mode (no microphone needed):
   ```powershell
   python main.py --mode text --debug
   ```
   Example commands:
   - `Hey Zeno, open notepad`
   - `Hey Zeno, how's my battery and CPU?`
   - `Hey Zeno, search for ESP32-S3 pinout`
   - `Hey Zeno, find my resume pdf`
5. Run in voice mode (local `faster-whisper` STT + SAPI5 TTS + local Ollama):
   ```powershell
   python main.py --mode voice --debug
   ```
   Say `"Hey Zeno, <command>"`, `"Hey Zeno"` alone for `"Yes, I'm listening."`, or `"Hey Zeno stop"` / `"Zeno stop"` to interrupt speech and return to idle.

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
