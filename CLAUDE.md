# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MyEditor is a dual-interface transcript refinement tool that processes unstructured text (e.g., speech-to-text transcripts) into formatted output using Google Gemini or OpenAI APIs. It has both a PyQt5 GUI (`main.py`) and a headless CLI (`myeditor-cli.py`).

## Commands

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the GUI application
```bash
python main.py
```

### Run the CLI application
```bash
# From a file
python3 myeditor-cli.py input.txt --style summary --api gemini --model gemini-2.5-flash

# From stdin
cat transcript.txt | python3 myeditor-cli.py --style educational

# Available --style values: balanced, summary, educational, narrative, qa, clean
# Available --api values: gemini (default), openai
```

There are no automated tests or test runner configured.

## Architecture

### Dual-interface design
Both interfaces share the same core logic pattern: load `prompts.json`, split input text into word-count-based chunks, call the AI API for each chunk passing the previous response as context, then concatenate results into an output file. The GUI runs this in a `QThread` (`AIProcessingThread`) to keep the UI responsive; the CLI runs it synchronously.

### Key files
- **`main.py`** — `MainWindow` (PyQt5 UI) + `AIProcessingThread` (QThread processing worker). All GUI logic and API calls live here.
- **`myeditor-cli.py`** — Standalone CLI with `process_gemini()` and `process_openai()` functions. Shares no code with `main.py`; both implement chunking independently.
- **`prompts.json`** — Single source of truth for prompt templates and per-style default chunk sizes. Loaded at runtime; modifying it changes behavior without touching Python code.

### Chunking and context flow
Text is split into word-count chunks (configurable 2000–50000 words; defaults per style in `prompts.json`). Each chunk's API call prepends the previous API response to maintain coherence across chunks. The `[Language]` placeholder in prompts is substituted with `"Russian"` (hardcoded).

### Output naming
Output files are auto-named `<input_basename>_out.txt` in the same directory as the input file. A temporary intermediate file accumulates per-chunk responses during processing and is deleted on completion.

### Legacy multi-video format
The GUI's `split_videos()` function detects the legacy `"Video URL:"` marker to split a concatenated multi-video transcript before processing. This is unused in modern single-file workflows.

## API key management
- **Gemini (CLI):** reads `~/.gemini_key` or `GEMINI_API_KEY` env var.
- **Gemini (GUI):** password-masked input field; also accepts the same env var/file.
- **OpenAI (CLI):** reads `~/.openai_key`.
- **OpenAI (GUI):** password-masked input field at runtime.
- Keys are never written to project files; `.env` is git-ignored.

## Configuration (`prompts.json`)
Prompts and chunk-size defaults are entirely driven by this file. Adding a new processing style requires adding an entry to both `"prompts"` and `"category_chunk_sizes"`. The `"openai_system_prompt"` key is the system message used for all OpenAI calls.

## Dependencies note
`pytube` and `youtube-transcript-api` in `requirements.txt` are legacy remnants from the original YouTube-focused project and are no longer used by the current code.
