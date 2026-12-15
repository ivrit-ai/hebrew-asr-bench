"""ElevenLabs Scribe real-time speech-to-text over websocket
(elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime).

--model: scribe_v3_live (current) or scribe_v2_realtime.
Manual commit strategy: audio is streamed at real-time pace, then one empty chunk with commit=true
flushes the rest; the transcript is every committed_transcript (the server also auto-commits about
every 36 s of audio). The session ends at the first committed_transcript received after the final commit;
the API gives no way to tell which commit a committed_transcript answers, so an auto-commit that arrives in
the same instant as the final commit would end the session one segment early. Latencies are measured as in
realtime_common.

Environment: ELEVENLABS_API_KEY; optional ELEVENLABS_RT_URL.
"""

import base64
import json
import os
import sys
import threading
import time
from typing import Callable
from urllib.parse import urlencode

from dotenv import load_dotenv
from retry import retry
from websockets.sync.client import connect

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realtime_common as rt  # noqa: E402

DEFAULT_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
SAMPLE_RATE = 16000
CHUNK_MS = 250
ERROR_TYPES = {
    "error", "auth_error", "quota_exceeded", "commit_throttled", "unaccepted_terms", "rate_limited",
    "queue_overflow", "resource_exhausted", "session_time_limit_exceeded", "input_error", "invalid_request",
    "chunk_size_exceeded", "insufficient_audio_activity", "transcriber_error",
}


def session_url(base: str, model: str) -> str:
    params = {
        "model_id": model,
        "language_code": "heb",
        "audio_format": f"pcm_{SAMPLE_RATE}",
        "commit_strategy": "manual",
    }
    return f"{base}?{urlencode(params)}"


def chunk_message(pcm: bytes, commit: bool) -> str:
    return json.dumps(
        {
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(pcm).decode("ascii"),
            "commit": commit,
            "sample_rate": SAMPLE_RATE,
        }
    )


def create_app(**kwargs) -> Callable:
    load_dotenv()
    model = kwargs.get("model_path") or "scribe_v3_live"
    url = session_url(os.environ.get("ELEVENLABS_RT_URL", DEFAULT_URL), model)
    headers = {"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}
    print(f"Initializing ElevenLabs real-time, model: {model}")

    @retry(exceptions=(ConnectionError, OSError), tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        pcm = rt.to_pcm16(entry, SAMPLE_RATE)
        clock = rt.StreamClock()
        final_commit_sent = threading.Event()
        committed = []
        info = {}

        with connect(url, additional_headers=headers, max_size=None) as ws:
            start_time = time.time()

            def send_audio():
                for chunk in rt.paced_chunks(pcm, SAMPLE_RATE, CHUNK_MS, clock):
                    ws.send(chunk_message(chunk, commit=False))
                final_commit_sent.set()
                ws.send(chunk_message(b"", commit=True))

            def on_message(raw):
                msg = rt.loads(raw)
                kind = msg.get("message_type")
                if kind == "session_started":
                    info["session_id"] = msg.get("session_id")
                elif kind == "partial_transcript":
                    if (msg.get("text") or "").strip():
                        clock.text(is_final=False)
                elif kind == "committed_transcript":
                    text = msg.get("text") or ""
                    if text.strip():
                        clock.text(is_final=True)
                    committed.append(text)
                    # The first commit after our final one answers it: all audio is transcribed.
                    return final_commit_sent.is_set()
                elif kind in ERROR_TYPES:
                    raise RuntimeError(f"ElevenLabs {kind}: {msg.get('error')}")
                return False

            rt.run_session(ws, send_audio, on_message, clock, audio_seconds=len(pcm) / 2 / SAMPLE_RATE)
            transcription_time = time.time() - start_time

        extra = {"mode": "realtime", "model": model, "commits": len(committed), **info, **clock.latencies(), "raw_response": clock.messages()}
        return rt.join_text(committed), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
