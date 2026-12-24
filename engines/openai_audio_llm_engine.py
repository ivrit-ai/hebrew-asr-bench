"""OpenAI audio-capable chat models (Chat Completions with input_audio), for the
"LLMs that take audio" category. Dedicated transcription models stay in openai_api_engine.py.

--model is the chat model plus a prompt variant after "@": gpt-audio-1.5@empty, @en, @he
(default @he). Run every variant and report the mean and the range.
Sampling settings are left at the vendor defaults.

gpt-audio-1.5 returns no text when only text output is requested, so the request asks for text and audio, and the
transcription is the transcript of the spoken answer. Audio output is most of the cost. The audio itself is dropped
from the saved response.

Environment: OPENAI_API_KEY.
"""

import base64
import io
import json
import re
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
import openai
from openai import OpenAI
from retry import retry

PROMPTS = {
    "empty": None,
    "en": "Transcribe this audio.",
    "he": "תמלל את ההקלטה בעברית מילה במילה. החזר רק את התמלול, בלי שום טקסט נוסף.",
}

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_LABEL = re.compile(r"^(transcript(ion)?|תמלול)\s*:\s*", re.IGNORECASE)
_QUOTE_PAIRS = {('"', '"'), ("'", "'"), ("“", "”"), ("“", "“"), ("”", "”"), ("„", "“"), ("„", "”"), ("«", "»")}


def clean_llm_output(text: str) -> str:
    text = (text or "").strip()
    text = _FENCE.sub("", text).strip()
    text = _LABEL.sub("", text).strip()
    if len(text) >= 2 and (text[0], text[-1]) in _QUOTE_PAIRS:
        text = text[1:-1].strip()
    return text


def answer_text(message) -> str:
    """The answer: the transcript of its audio, or the text content if the model sent no audio."""
    audio = getattr(message, "audio", None)
    return getattr(audio, "transcript", None) or message.content or ""


def drop_audio(response) -> None:
    """Empty the base64 audio in the response, which would fill the saved responses file."""
    for choice in response.choices:
        audio = getattr(choice.message, "audio", None)
        if audio is not None:
            audio.data = ""


def _as_json(obj):
    """Usage/metadata objects from SDK responses as a JSON string for the results CSV (None if absent)."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    elif hasattr(obj, "dict") and callable(obj.dict):
        obj = obj.dict()
    return json.dumps(obj, default=str, ensure_ascii=False)


class QuotaExceeded(RuntimeError):
    """The account has no credit left: retrying cannot help."""


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "gpt-audio-1.5"
    model, _, variant = model_path.partition("@")
    variant = variant or "he"
    if variant not in PROMPTS:
        raise ValueError(f"Unknown prompt variant '{variant}'. Use one of: {', '.join(PROMPTS)}")
    prompt = PROMPTS[variant]

    print(f"Initializing OpenAI audio chat model {model}, prompt variant '{variant}'")
    client = OpenAI()

    # Retry rate limits and transient server errors; an empty account (insufficient_quota) fails at once.
    retryable = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)

    @retry(exceptions=retryable, tries=5, delay=2, backoff=2, max_delay=60)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        content = [
            {
                "type": "input_audio",
                "input_audio": {"data": base64.b64encode(wav_buffer.getvalue()).decode(), "format": "wav"},
            }
        ]
        if prompt is not None:
            content.insert(0, {"type": "text", "text": prompt})

        start_time = time.time()
        try:
            response = client.chat.completions.create(
                model=model,
                modalities=["text", "audio"],
                audio={"voice": "alloy", "format": "mp3"},
                messages=[{"role": "user", "content": content}],
            )
        except openai.RateLimitError as exc:
            if getattr(exc, "code", None) == "insufficient_quota" or "no credits" in str(exc).lower():
                raise QuotaExceeded(str(exc)) from exc
            raise
        transcription_time = time.time() - start_time

        text = answer_text(response.choices[0].message)
        drop_audio(response)
        extra = {
            "mode": "chat-audio",
            "usage": _as_json(getattr(response, "usage", None)),
            "model_version": getattr(response, "model", None),
            "finish_reason": getattr(response.choices[0], "finish_reason", None),
            "raw_chars": len(text),
            "raw_response": response,
        }
        return clean_llm_output(text), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
