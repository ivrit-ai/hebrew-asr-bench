"""Google Cloud Speech-to-Text v1 (model "default", he-IL), through long_running_recognize.

Every clip is uploaded to a GCS bucket first. Environment: GOOGLE_CLOUD_PROJECT, Google application default
credentials, and GOOGLE_SPEECH_GCS_BUCKET, an existing bucket this account can write to (falls back to
CHIRP3_GCS_BUCKET).
"""

import io
import os
import time
import uuid
from typing import Callable

import librosa
import soundfile
from dotenv import load_dotenv
from google.cloud import speech, storage


def create_app(**kwargs) -> Callable:
    load_dotenv()

    bucket_name = os.environ.get("GOOGLE_SPEECH_GCS_BUCKET") or os.environ.get("CHIRP3_GCS_BUCKET")
    if not bucket_name:
        raise RuntimeError("Set GOOGLE_SPEECH_GCS_BUCKET (or CHIRP3_GCS_BUCKET) to an existing GCS bucket")
    speech_client = speech.SpeechClient()
    bucket = storage.Client(project=os.environ.get("GOOGLE_CLOUD_PROJECT")).bucket(bucket_name)

    def transcribe_one(entry):
        # Convert audio to proper format
        audio_data = librosa.resample(entry["audio"]["array"], orig_sr=entry["audio"]["sampling_rate"], target_sr=16000)

        wav_buffer = io.BytesIO()
        soundfile.write(wav_buffer, audio_data, 16000, format="WAV")

        # Upload to GCS
        blob_name = f"audio/{uuid.uuid4()}.wav"
        blob = bucket.blob(blob_name)
        blob.upload_from_string(wav_buffer.getvalue(), content_type="audio/wav")

        gcs_uri = f"gs://{bucket_name}/{blob_name}"
        audio = speech.RecognitionAudio(uri=gcs_uri)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="he-IL",
            model="default",
        )

        start_time = time.time()
        operation = speech_client.long_running_recognize(config=config, audio=audio)
        # Long calls (huji_corpus has 15-minute ones) take longer than the old fixed 90 s.
        response = operation.result(timeout=max(300, 3 * len(audio_data) / 16000))
        transcription_time = time.time() - start_time
        blob.delete()

        text = " ".join(result.alternatives[0].transcript for result in response.results)
        return text, transcription_time, {"mode": "batch", "raw_response": response}

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
