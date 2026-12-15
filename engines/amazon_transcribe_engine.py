import boto3
import io
import soundfile
import librosa
import time
import requests
import uuid
import asyncio
from typing import Dict, Any, Callable, Tuple
from amazon_transcribe.client import TranscribeStreamingClient
from amazon_transcribe.handlers import TranscriptResultStreamHandler
from amazon_transcribe.model import TranscriptEvent
from dotenv import load_dotenv


def ensure_transcription_bucket(s3_client):
    bucket_name = "stt-evaluation-transcription-bucket"
    try:
        s3_client.head_bucket(Bucket=bucket_name)
    except:
        s3_client.create_bucket(
            Bucket=bucket_name, CreateBucketConfiguration={"LocationConstraint": s3_client.meta.region_name}
        )
        lifecycle_policy = {
            "Rules": [{"ID": "ExpireObjectsAfter2Days", "Prefix": "", "Status": "Enabled", "Expiration": {"Days": 2}}]
        }
        s3_client.put_bucket_lifecycle_configuration(Bucket=bucket_name, LifecycleConfiguration=lifecycle_policy)
    return bucket_name


async def process_stream_audio(audio_bytes, region):
    client = TranscribeStreamingClient(region=region)
    stream = await client.start_stream_transcription(
        language_code="he-IL",
        media_sample_rate_hz=16000,
        media_encoding="pcm",
    )

    transcript = []
    events = []
    audio_start = None

    class EventHandler(TranscriptResultStreamHandler):
        async def handle_transcript_event(self, transcript_event: TranscriptEvent):
            results = transcript_event.transcript.results
            # Same shape as StreamClock.messages() in realtime_common.py: seconds after the first audio chunk.
            t_s = round(time.monotonic() - audio_start, 4) if audio_start is not None else None
            events.append({"t_s": t_s, "message": {"results": results}})
            for result in results:
                if not result.is_partial:
                    for alt in result.alternatives:
                        transcript.append(alt.transcript)

    async def write_chunks():
        nonlocal audio_start
        chunk_size = 1024 * 16
        audio_start = time.monotonic()
        for i in range(0, len(audio_bytes), chunk_size):
            chunk = audio_bytes[i : i + chunk_size]
            await stream.input_stream.send_audio_event(audio_chunk=chunk)
        await stream.input_stream.end_stream()

    handler = EventHandler(stream.output_stream)
    await asyncio.gather(write_chunks(), handler.handle_events())
    return " ".join(transcript), events


def _per_entry(transcribe_one: Callable) -> Callable:
    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_type = kwargs.get("model_path")  # 'batch' or 'stream'
    transcribe_client = boto3.client("transcribe")

    if model_type == "batch":
        s3_client = boto3.client("s3")
        bucket_name = ensure_transcription_bucket(s3_client)

        def transcribe_batch(entry):
            audio_data = librosa.resample(
                entry["audio"]["array"], orig_sr=entry["audio"]["sampling_rate"], target_sr=16000
            )
            if len(audio_data) / 16000 < 0.5:
                return "", 0.0

            wav_buffer = io.BytesIO()
            soundfile.write(wav_buffer, audio_data, 16000, format="WAV")
            audio_bytes = wav_buffer.getvalue()

            object_key = f"audio/{uuid.uuid4()}.wav"
            s3_client.put_object(Bucket=bucket_name, Key=object_key, Body=audio_bytes)

            job_name = f"transcription-job-{uuid.uuid4()}"
            transcribe_client.start_transcription_job(
                TranscriptionJobName=job_name,
                Media={"MediaFileUri": f"s3://{bucket_name}/{object_key}"},
                MediaFormat="wav",
                LanguageCode="he-IL",
            )

            start_time = time.time()
            while True:
                status = transcribe_client.get_transcription_job(TranscriptionJobName=job_name)
                if status["TranscriptionJob"]["TranscriptionJobStatus"] in ["COMPLETED", "FAILED"]:
                    break
                time.sleep(5)

            if status["TranscriptionJob"]["TranscriptionJobStatus"] == "COMPLETED":
                transcript_uri = status["TranscriptionJob"]["Transcript"]["TranscriptFileUri"]
                response = requests.get(transcript_uri)
                transcription_time = time.time() - start_time
                result = response.json()
                extra = {"mode": "batch", "raw_response": result}
                return result["results"]["transcripts"][0]["transcript"], transcription_time, extra
            else:
                raise Exception(f"Transcription job failed: {status}")

        return _per_entry(transcribe_batch)

    elif model_type == "stream":
        stream_region = boto3.session.Session().region_name or "us-west-2"

        def transcribe_stream(entry):
            audio_data = librosa.resample(
                entry["audio"]["array"], orig_sr=entry["audio"]["sampling_rate"], target_sr=16000
            )
            if len(audio_data) / 16000 < 0.5:
                return "", 0.0

            # Streaming takes raw PCM: a WAV header would be read as audio samples.
            pcm_buffer = io.BytesIO()
            soundfile.write(pcm_buffer, audio_data, 16000, format="RAW", subtype="PCM_16")
            audio_bytes = pcm_buffer.getvalue()

            start_time = time.time()
            text, events = asyncio.run(process_stream_audio(audio_bytes, stream_region))
            transcription_time = time.time() - start_time
            return text, transcription_time, {"mode": "stream", "raw_response": events}

        return _per_entry(transcribe_stream)

    else:
        raise ValueError("model_type must be 'stream' or 'batch'")
