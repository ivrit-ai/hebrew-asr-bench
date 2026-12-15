import io
import os
import threading
import time
from typing import Callable

import soundfile
from dotenv import load_dotenv
from retry import retry
from soniox.client import SonioxClient
from soniox.types import CreateTranscriptionConfig, RealtimeSTTConfig

LANGUAGE_HINTS = ["he"]


def create_app(**kwargs) -> Callable:
    load_dotenv()

    model_path = kwargs["model_path"]

    print("Initializing Soniox client")

    api_key = os.environ["SONIOX_API_KEY"]
    client = SonioxClient(api_key=api_key)

    @retry(tries=3, delay=1, backoff=2)
    def transcribe_one(entry):
        wav_buffer = io.BytesIO()
        soundfile.write(
            wav_buffer,
            entry["audio"]["array"],
            entry["audio"]["sampling_rate"],
            format="WAV",
        )
        wav_buffer.seek(0)

        try:
            start_time = time.time()
            result = client.stt.transcribe_and_wait_with_tokens(
                file=wav_buffer,
                model=model_path,
                config=CreateTranscriptionConfig(language_hints=LANGUAGE_HINTS),
                delete_after=True,
            )
            transcription_time = time.time() - start_time

            text = "".join(token.text for token in result.tokens)
            extra = {"mode": "batch", "transcript_id": getattr(result, "id", None), "raw_response": result}
            return text, transcription_time, extra
        except Exception as e:
            print(f"Exception calling Soniox API: {e}")
            raise e

    # Long backoff: short clips can hit the real-time requests-per-minute limit (429).
    @retry(tries=8, delay=2, backoff=2, max_delay=60)
    def transcribe_one_realtime(entry):
        pcm = io.BytesIO()
        soundfile.write(pcm, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="RAW", subtype="PCM_16")
        pcm = pcm.getvalue()
        chunk_bytes = entry["audio"]["sampling_rate"] // 10 * 2  # 100 ms

        marks = {}  # monotonic timestamps: first audio sent, last audio sent

        def paced_chunks():
            # Real-time models need audio at real-time speed; sending faster stalls the connection.
            start = time.monotonic()
            for n, i in enumerate(range(0, len(pcm), chunk_bytes)):
                time.sleep(max(0.0, start + n / 10 - time.monotonic()))
                marks.setdefault("audio_start", time.monotonic())
                yield pcm[i : i + chunk_bytes]
            marks["audio_end"] = time.monotonic()

        config = RealtimeSTTConfig(
            model=model_path,
            language_hints=LANGUAGE_HINTS,
            audio_format="pcm_s16le",
            sample_rate=entry["audio"]["sampling_rate"],
            num_channels=1,
        )

        try:
            start_time = time.time()
            tokens = []
            messages = []  # every server event, with its arrival time
            first_token = first_final = None
            with client.realtime.stt.connect(config=config) as session:
                threading.Thread(target=session.send_bytes, args=(paced_chunks(),), daemon=True).start()
                for event in session.receive_events():
                    if event.error_code is not None:
                        raise RuntimeError(f"{event.error_code}: {event.error_message}")
                    now = time.monotonic()
                    messages.append((now, event))
                    if event.tokens and first_token is None:
                        first_token = now
                    finals = [token.text for token in event.tokens if token.is_final]
                    if finals and first_final is None:
                        first_final = now
                    tokens.extend(finals)
                    if event.finished:
                        break
                else:
                    raise RuntimeError("Session closed before finishing")
                finished = time.monotonic()
            transcription_time = time.time() - start_time

            # Latencies in seconds, measured from the first audio byte sent (time to first token,
            # time to first final token) and from the last audio byte sent (finalization latency).
            audio_start = marks.get("audio_start")
            audio_end = marks.get("audio_end")

            def since(mark, t):
                return round(t - mark, 4) if mark is not None and t is not None else None

            extra = {
                "mode": "realtime",
                "ttft_s": since(audio_start, first_token),
                "time_to_first_final_s": since(audio_start, first_final),
                "finalize_latency_s": since(audio_end, finished),
                "raw_response": [{"t_s": since(audio_start, t), "message": event} for t, event in messages],
            }
            return "".join(tokens), transcription_time, extra
        except Exception as e:
            print(f"Exception in Soniox real-time session: {e}")
            raise e

    if model_path.startswith("stt-rt-"):
        transcribe_one = transcribe_one_realtime

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
