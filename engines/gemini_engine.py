"""Gemini API engine (google-genai SDK).

Two families, chosen by --model:

* Dedicated transcription models (id contains "transcribe", e.g. gemini-transcribe-1):
  the Interactions API on v1beta (client.interactions.create), with transcription_config language he-IL and
  the default verbatim mode, no prompt. generate_content rejects their transcription config.

* General multimodal models (e.g. gemini-3.8-flash), for the "LLMs that take audio" category.
  Add a prompt variant after "@": gemini-3.8-flash@empty, @en, @he (default @he).
  Run every variant and report the mean and the range, per the leaderboard protocol.
  Sampling settings (temperature, thinking level) are left at the vendor defaults on purpose:
  Google advises against lowering the temperature of Gemini 3 models.

Audio up to INLINE_MAX_BYTES goes inline. Longer audio (the 15-minute huji_corpus calls) would pass the API's 20 MB request
limit, so it is uploaded with the Files API and deleted after the call. The audio is the same WAV either way.

Environment: GEMINI_API_KEY (or GOOGLE_API_KEY).
"""

import base64
import io
import re
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from google import genai
from google.genai import types
from retry import retry

PROMPTS = {
    "empty": None,
    "en": "Transcribe this audio.",
    "he": "תמלל את ההקלטה בעברית מילה במילה. החזר רק את התמלול, בלי שום טקסט נוסף.",
}

# The whole request must stay under 20 MB; leave room for the prompt and the request's encoding.
INLINE_MAX_BYTES = 14 * 1024 * 1024
FILE_POLL_S = 2
FILE_WAIT_S = 600
# The SDK waits forever by default; a 15-minute call takes 1-2 minutes, so a request past this is retried.
REQUEST_TIMEOUT_MS = 900_000

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_LABEL = re.compile(r"^(transcript(ion)?|תמלול)\s*:\s*", re.IGNORECASE)
_QUOTE_PAIRS = {('"', '"'), ("'", "'"), ("“", "”"), ("“", "“"), ("”", "”"), ("„", "“"), ("„", "”"), ("«", "»")}


def clean_llm_output(text: str) -> str:
    """Remove wrappers a chat model may add around the transcript (code fences, a label, quotes)."""
    text = (text or "").strip()
    text = _FENCE.sub("", text).strip()
    text = _LABEL.sub("", text).strip()
    if len(text) >= 2 and (text[0], text[-1]) in _QUOTE_PAIRS:
        text = text[1:-1].strip()
    return text


def parse_model_path(model_path: str):
    model, _, variant = model_path.partition("@")
    return model, (variant or "he")


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "gemini-transcribe-1"
    model, variant = parse_model_path(model_path)
    dedicated = "transcribe" in model

    if dedicated:
        config = {"transcription_config": {"language_codes": ["he-IL"]}}
        prompt = None
        print(f"Initializing Gemini transcription model {model}")
    else:
        if variant not in PROMPTS:
            raise ValueError(f"Unknown prompt variant '{variant}'. Use one of: {', '.join(PROMPTS)}")
        config = None  # vendor defaults
        prompt = PROMPTS[variant]
        print(f"Initializing Gemini model {model}, prompt variant '{variant}'")

    # The transcription models are served on v1beta only.
    http_options = {"timeout": REQUEST_TIMEOUT_MS, **({"api_version": "v1beta"} if dedicated else {})}
    client = genai.Client(http_options=http_options)

    def upload(wav: bytes):
        """Upload through the Files API and wait until the file can be used."""
        uploaded = client.files.upload(file=io.BytesIO(wav), config=types.UploadFileConfig(mime_type="audio/wav"))
        deadline = time.time() + FILE_WAIT_S
        while getattr(uploaded.state, "name", uploaded.state) == "PROCESSING":
            if time.time() > deadline:
                raise TimeoutError(f"{uploaded.name} still processing after {FILE_WAIT_S} s")
            time.sleep(FILE_POLL_S)
            uploaded = client.files.get(name=uploaded.name)
        if getattr(uploaded.state, "name", uploaded.state) == "FAILED":
            raise RuntimeError(f"Files API could not process {uploaded.name}")
        return uploaded

    @retry(tries=5, delay=2, backoff=2, max_delay=60)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        wav = wav_buffer.getvalue()
        uploaded = upload(wav) if len(wav) > INLINE_MAX_BYTES else None

        # Timed from the request, as for inline audio: the upload is not transcription time.
        start_time = time.time()
        try:
            if dedicated:
                if uploaded is not None:
                    audio = {"type": "audio", "uri": uploaded.uri, "mime_type": uploaded.mime_type or "audio/wav"}
                else:
                    audio = {"type": "audio", "data": base64.b64encode(wav).decode(), "mime_type": "audio/wav"}
                response = client.interactions.create(model=model, input=[audio], generation_config=config)
                text = response.output_text or ""
            else:
                if uploaded is not None:
                    audio = types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type or "audio/wav")
                else:
                    audio = types.Part.from_bytes(data=wav, mime_type="audio/wav")
                contents = [audio] if prompt is None else [prompt, audio]
                response = client.models.generate_content(model=model, contents=contents, config=config)
                text = response.text or ""
        finally:
            if uploaded is not None:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception as exc:  # the file expires after 48 h anyway
                    print(f"Warning: could not delete {uploaded.name}: {exc}")
        transcription_time = time.time() - start_time

        extra = {
            "mode": "batch" if dedicated else "chat-audio",
            "model_version": getattr(response, "model" if dedicated else "model_version", None),
            "raw_response": response,
        }
        return (text.strip() if dedicated else clean_llm_output(text)), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
