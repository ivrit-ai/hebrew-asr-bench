import io
import soundfile
import os
import time
from typing import Dict, Any, Callable, Tuple
from elevenlabs import ElevenLabs
from dotenv import load_dotenv


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs.get("model_path") or "scribe_v3"  # scribe_v1 is deprecated
    
    print('Initializing ElevenLabs client, model_path: ', model_path)

    # Initialize ElevenLabs client
    client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])

    def transcribe(entry):
        # Convert audio to WAV format
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        wav_buffer.seek(0)

        try:
            # Call ElevenLabs Speech-to-Text API
            start_time = time.time()
            response = client.speech_to_text.convert(
                model_id=model_path,
                file=wav_buffer,
                language_code="heb",
                tag_audio_events=False
            )
            transcription_time = time.time() - start_time
            extra = {
                "mode": "batch",
                "language_code": getattr(response, "language_code", None),
                "language_probability": getattr(response, "language_probability", None),
                "raw_response": response,
            }
            return response.text, transcription_time, extra
        except Exception as e:
            print(f"Exception calling ElevenLabs API: {e}")
            raise e

    def transcribe_batch(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe(entry) for entry in entries]

    return transcribe_batch
