import io
import soundfile
import uuid
import os
import librosa
import time
from typing import Dict, Any, Callable, Tuple
from google.cloud import speech, storage
from dotenv import load_dotenv


def create_app(**kwargs) -> Callable:
    load_dotenv()

    speech_client = speech.SpeechClient()
    storage_client = storage.Client()
    bucket_name = "stt-evaluation-audio-bucket"

    # Ensure bucket exists
    try:
        bucket = storage_client.get_bucket(bucket_name)
    except:
        bucket = storage_client.create_bucket(bucket_name)
        bucket.lifecycle_rules = [{"action": {"type": "Delete"}, "condition": {"age": 2}}]
        bucket.update()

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
        response = operation.result(timeout=90)
        transcription_time = time.time() - start_time
        blob.delete()

        text = " ".join(result.alternatives[0].transcript for result in response.results)
        return text, transcription_time, {"mode": "batch", "raw_response": response}

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
