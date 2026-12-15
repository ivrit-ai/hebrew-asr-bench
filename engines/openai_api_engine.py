import io
import json
import soundfile
import pydub
import os
import time
from openai import OpenAI
from typing import Dict, Any, Callable, Tuple
from dotenv import load_dotenv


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

    model_path = kwargs.get("model_path") or "gpt-transcribe"  # whisper-1 and gpt-4o-*-transcribe shut down 2027-02-26
    
    print('Initializing OpenAI client, model_path: ', model_path)

    # Initialize OpenAI client

    client = OpenAI()
    client.api_key = os.environ["OPENAI_API_KEY"]

    def transcribe(entry):
        # Convert audio to MP3 format
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        wav_buffer.seek(0)

        # Convert WAV to MP3
        audio = pydub.AudioSegment.from_file(wav_buffer, format="wav")
        mp3_buffer = io.BytesIO()
        audio.export(mp3_buffer, format="mp3")
        mp3_buffer.seek(0)

        try:
            # Call OpenAI's Whisper API
            start_time = time.time()
            # gpt-transcribe takes a list of language hints ("languages"); older models take "language".
            language_args = {"languages": ["he"]} if model_path.startswith("gpt-transcribe") else {"language": "he"}
            response = client.audio.transcriptions.create(
                model=model_path,
                file=("audio.mp3", mp3_buffer, "audio/mpeg"),
                **language_args,
            )
            transcription_time = time.time() - start_time
            extra = {
                "mode": "batch",
                "usage": _as_json(getattr(response, "usage", None)),
                "raw_response": response,
            }
            return response.text, transcription_time, extra
        except Exception as e:
            print(f"Exception calling OpenAI Whisper API: {e}")
            raise e

    def transcribe_batch(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe(entry) for entry in entries]

    return transcribe_batch
