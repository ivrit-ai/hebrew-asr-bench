"""Deepgram live (streaming) speech-to-text over websocket
(developers.deepgram.com/reference/speech-to-text/listen-streaming).

--model: nova-3 (the only Deepgram model with live Hebrew; hosted Whisper does not stream, Flux has no Hebrew).
Audio is streamed at real-time pace as linear16, then CloseStream flushes the rest; the server sends the
remaining final Results, then Metadata, then closes. The transcript is every is_final Results joined.
Request options match deepgram_engine.py (model and language only) plus interim_results for latency.

Environment: DEEPGRAM_API_KEY.
"""

import json
import os
import sys
import time
from typing import Callable
from urllib.parse import urlencode

from dotenv import load_dotenv
from retry import retry
from websockets.sync.client import connect

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realtime_common as rt  # noqa: E402

BASE_URL = "wss://api.deepgram.com/v1/listen"
SAMPLE_RATE = 16000
CHUNK_MS = 100


def session_url(model: str) -> str:
    params = {
        "model": model,
        "language": "he",
        "encoding": "linear16",
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "interim_results": "true",
    }
    return f"{BASE_URL}?{urlencode(params)}"


def create_app(**kwargs) -> Callable:
    load_dotenv()
    model = kwargs.get("model_path") or "nova-3"
    url = session_url(model)
    headers = {"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}
    print(f"Initializing Deepgram live, model: {model}")

    @retry(exceptions=(ConnectionError, OSError), tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        pcm = rt.to_pcm16(entry, SAMPLE_RATE)
        clock = rt.StreamClock()
        finals = []
        info = {}

        with connect(url, additional_headers=headers, max_size=None) as ws:
            start_time = time.time()

            def send_audio():
                for chunk in rt.paced_chunks(pcm, SAMPLE_RATE, CHUNK_MS, clock):
                    ws.send(chunk)
                ws.send(json.dumps({"type": "CloseStream"}))

            def on_message(raw):
                msg = rt.loads(raw)
                kind = msg.get("type")
                if kind == "Results":
                    alternatives = (msg.get("channel") or {}).get("alternatives") or [{}]
                    text = alternatives[0].get("transcript") or ""
                    is_final = bool(msg.get("is_final"))
                    if text.strip():
                        clock.text(is_final=is_final)
                    if is_final:
                        finals.append(text)
                    model_info = (msg.get("metadata") or {}).get("model_info")
                    if model_info:
                        info["model_info"] = json.dumps(model_info)
                elif kind == "Metadata":
                    # Sent after the last Results once CloseStream is processed.
                    info["request_id"] = msg.get("request_id")
                    info["billed_duration_s"] = msg.get("duration")
                    return True
                elif kind == "Error":
                    raise RuntimeError(f"Deepgram error {msg.get('variant')}: {msg.get('description') or msg.get('message')}")
                return False

            rt.run_session(ws, send_audio, on_message, clock, audio_seconds=len(pcm) / 2 / SAMPLE_RATE)
            transcription_time = time.time() - start_time

        extra = {"mode": "realtime", "model": model, **info, **clock.latencies(), "raw_response": clock.messages()}
        return rt.join_text(finals), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
