#!/usr/bin/env python3
"""
myeditor-cli.py — headless версия MyEditor без GUI.

Использование:
  python3 myeditor-cli.py <input.txt> [--style <стиль>] [--api gemini|openai] [--model <модель>] [--out <файл>]
  cat transcript.txt | python3 myeditor-cli.py --style summary

Стили:
  balanced    Структурированный текст с сохранением всех деталей (по умолчанию)
  summary     Краткое резюме
  educational Учебный формат с пояснением терминов
  narrative   Чистый транскрипт без слов-паразитов
  qa          Вопросы и ответы по содержанию

API:
  gemini  (по умолчанию) — gemini-2.5-flash
  openai  — gpt-4o, ключ из ~/.openai_key
"""

import sys
import os
import json
import argparse
from pathlib import Path

# ── Ключи и пути ──────────────────────────────────────────────────────────────

SCRIPT_DIR       = Path(__file__).parent
PROMPTS_FILE     = SCRIPT_DIR / "prompts.json"
OPENAI_KEY_FILE  = Path.home() / ".openai_key"
GEMINI_KEY_FILE  = Path.home() / ".gemini_key"


def get_gemini_key() -> str:
    """Читает ключ Gemini из ~/.gemini_key или переменной окружения GEMINI_API_KEY."""
    if "GEMINI_API_KEY" in os.environ:
        return os.environ["GEMINI_API_KEY"]
    if GEMINI_KEY_FILE.exists():
        return GEMINI_KEY_FILE.read_text().strip()
    raise RuntimeError(
        "Gemini API key not found.\n"
        "Положи ключ в ~/.gemini_key или задай переменную GEMINI_API_KEY."
    )

STYLE_MAP = {
    "balanced":    "Balanced and Detailed",
    "summary":     "Summary",
    "educational": "Educational",
    "narrative":   "Narrative Rewriting",
    "qa":          "Q&A Generation",
    "clean":       "Clean Transcript",
}

DEFAULT_CHUNK_SIZES = {
    "Balanced and Detailed": 3000,
    "Summary":               10000,
    "Educational":           3000,
    "Narrative Rewriting":   5000,
    "Q&A Generation":        3000,
    "Clean Transcript":      3000,
}

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4.1"
LANGUAGE             = "Russian"


# ── Загрузка промптов ─────────────────────────────────────────────────────────

def load_prompts():
    if not PROMPTS_FILE.exists():
        # Вернуть дефолтный набор из main.py
        from main import DEFAULT_PROMPTS, DEFAULT_CATEGORY_CHUNK_SIZES, DEFAULT_OPENAI_SYSTEM_PROMPT
        return DEFAULT_PROMPTS, DEFAULT_CATEGORY_CHUNK_SIZES, DEFAULT_OPENAI_SYSTEM_PROMPT

    config = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    prompts     = config.get("prompts", {})
    chunk_sizes = config.get("category_chunk_sizes", DEFAULT_CHUNK_SIZES)
    system_p    = config.get("openai_system_prompt", "You are a helpful assistant that processes and refines transcripts.")
    return prompts, chunk_sizes, system_p


# ── Разбивка текста ───────────────────────────────────────────────────────────

def split_into_chunks(text: str, chunk_size: int, min_chunk: int = 500) -> list[str]:
    words = text.split()
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1].split()) < min_chunk:
        chunks[-2] += " " + chunks[-1]
        chunks.pop()
    return chunks


# ── Обработка через API ───────────────────────────────────────────────────────

def process_gemini(text: str, prompt_template: str, model: str, chunk_size: int) -> str:
    import google.generativeai as genai
    genai.configure(api_key=get_gemini_key())
    ai_model = genai.GenerativeModel(model)

    chunks = split_into_chunks(text, chunk_size)
    parts = []
    prev = ""

    for i, chunk in enumerate(chunks):
        log(f"  Gemini чанк {i+1}/{len(chunks)}...")
        ctx = f"Продолжение. Предыдущий ответ:\n{prev}\n\nНовый текст:\n" if prev else ""
        full_prompt = ctx + prompt_template.replace("[Language]", LANGUAGE) + "\n\n" + chunk
        resp = ai_model.generate_content(full_prompt)
        parts.append(resp.text)
        prev = resp.text

    return "\n\n".join(parts)


def process_openai(text: str, prompt_template: str, model: str, chunk_size: int, system_prompt: str) -> str:
    from openai import OpenAI
    api_key = OPENAI_KEY_FILE.read_text().strip()
    client  = OpenAI(api_key=api_key)

    chunks = split_into_chunks(text, chunk_size)
    parts = []
    prev = ""

    for i, chunk in enumerate(chunks):
        log(f"  OpenAI чанк {i+1}/{len(chunks)}...")
        ctx = f"Продолжение. Предыдущий ответ:\n{prev}\n\nНовый текст:\n" if prev else ""
        full_prompt = ctx + prompt_template.replace("[Language]", LANGUAGE) + "\n\n" + chunk
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": full_prompt},
            ]
        )
        parts.append(resp.choices[0].message.content)
        prev = resp.choices[0].message.content

    return "\n\n".join(parts)


# ── Утилиты ───────────────────────────────────────────────────────────────────

def log(msg):
    print(msg, file=sys.stderr, flush=True)


# ── Главная ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MyEditor без GUI")
    parser.add_argument("input", nargs="?", help="Входной .txt файл (или stdin)")
    parser.add_argument("--style",  default="balanced", choices=list(STYLE_MAP), help="Стиль обработки")
    parser.add_argument("--api",    default="openai",   choices=["gemini", "openai"])
    parser.add_argument("--model",  default=None,       help="Модель (по умолчанию: gemini-2.5-flash / gpt-4o)")
    parser.add_argument("--out",    default=None,       help="Файл для результата (по умолчанию: <input>_out.txt или stdout)")
    args = parser.parse_args()

    # Читаем входной текст
    if args.input:
        text = Path(args.input).read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(1)

    prompts, chunk_sizes, system_prompt = load_prompts()
    style_key  = STYLE_MAP[args.style]
    prompt_tpl = prompts.get(style_key, "")
    chunk_size = chunk_sizes.get(style_key, 3000)

    log(f"Стиль: {style_key} | API: {args.api} | Чанк: {chunk_size} слов")
    log(f"Текст: {len(text.split())} слов")

    model = args.model or (DEFAULT_GEMINI_MODEL if args.api == "gemini" else DEFAULT_OPENAI_MODEL)

    if args.api == "gemini":
        result = process_gemini(text, prompt_tpl, model, chunk_size)
    else:
        result = process_openai(text, prompt_tpl, model, chunk_size, system_prompt)

    # Куда писать
    if args.out:
        Path(args.out).write_text(result, encoding="utf-8")
        log(f"✓ Сохранено: {args.out}")
    elif args.input:
        out_path = Path(args.input).with_suffix("").as_posix() + "_out.txt"
        Path(out_path).write_text(result, encoding="utf-8")
        log(f"✓ Сохранено: {out_path}")
    else:
        print(result)


if __name__ == "__main__":
    main()
