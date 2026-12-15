import io
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from retry import retry
from speechmatics.batch import Client, FormatType, JobConfig, JobType, TranscriptionConfig

# Melia and Oak are multilingual models: the docs ask for language="multi" plus a language hint.
MULTILINGUAL_MODELS = {"melia-1", "oak-1"}


def create_app(**kwargs) -> Callable:
    load_dotenv()

    # One of "enhanced", "standard", "melia-1", "oak-1"
    model_path = kwargs.get("model_path") or "enhanced"

    print(f"Initializing Speechmatics batch client, model: {model_path}")

    if model_path in MULTILINGUAL_MODELS:
        transcription_config = TranscriptionConfig(language="multi", model=model_path, language_hints=["he"])
    else:
        transcription_config = TranscriptionConfig(language="he", model=model_path)
    job_config = JobConfig(type=JobType.TRANSCRIPTION, transcription_config=transcription_config)

    # Client() reads SPEECHMATICS_API_KEY from the environment.
    client = Client()

    @retry(tries=3, delay=2, backoff=2)
    def plain_text(job_id):
        # The text to score is the server's own plain text; a second download of a finished job is not billed.
        return client.get_transcript(job_id, format_type=FormatType.TXT)

    @retry(tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        wav_buffer.seek(0)

        start_time = time.time()
        result = client.transcribe(wav_buffer, config=job_config, wait=60, format_type=FormatType.JSON)
        transcription_time = time.time() - start_time

        extra = {
            "mode": "batch",
            "job_id": result.job.id,
            "billed_duration_s": result.job.duration,
            "raw_response": result,
        }
        return (plain_text(result.job.id) or "").strip(), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
