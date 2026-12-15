import io
import json
import os
import time
from typing import Callable

import assemblyai as aai
import soundfile
from dotenv import load_dotenv
from retry import retry


def _as_json(obj):
    """Usage/metadata objects from SDK responses as a JSON string for the results CSV (None if absent)."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    elif hasattr(obj, "dict") and callable(obj.dict):
        obj = obj.dict()
    return json.dumps(obj, default=str, ensure_ascii=False)


def create_app(**kwargs) -> Callable:
    load_dotenv()

    # e.g. "assemblyai-stt-3-7" or "universal-2"
    model_path = kwargs.get("model_path") or "assemblyai-stt-3-7"

    print(f"Initializing AssemblyAI client, model: {model_path}")

    aai.settings.api_key = os.environ["ASSEMBLYAI_API_KEY"]
    config = aai.TranscriptionConfig(speech_models=[model_path], language_code="he")
    transcriber = aai.Transcriber(config=config)

    @retry(tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")

        start_time = time.time()
        transcript = transcriber.transcribe(wav_buffer.getvalue())
        transcription_time = time.time() - start_time

        # AssemblyAI reports failures as a status, not an exception.
        if transcript.status == aai.TranscriptStatus.error:
            raise RuntimeError(f"AssemblyAI transcription failed: {transcript.error}")

        response = getattr(transcript, "json_response", None) or {}
        extra = {
            "mode": "batch",
            "transcript_id": getattr(transcript, "id", None),
            "speech_model": response.get("speech_model_used") or response.get("speech_model"),
            "billed_duration_s": response.get("audio_duration"),
            "raw_response": response or None,
        }
        return transcript.text or "", transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
