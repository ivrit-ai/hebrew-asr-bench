"""AssemblyAI streaming speech-to-text, API v3, over websocket
(assemblyai.com/docs/api-reference/streaming-api/streaming-api).

--model: the streaming speech_model, e.g. assemblyai-stt-3-7-realtime (default), assemblyai-stt-3-7-realtime-agent,
universal-3-6-pro. All code-switch across 32 languages including Hebrew. "+he" after the model (or
ASSEMBLYAI_RT_LANGUAGE_HINT=1) also sends language_codes=he, documented for the Universal-3.x Pro models; without it, short
clips often come back in English. A run with "+he" is listed as its own model.
Audio is streamed at real-time pace as pcm_s16le, then Terminate flushes the last Turn and the server answers with
Termination. Turns are keyed by turn_order; the latest Turn of each order is its transcript.

Environment: ASSEMBLYAI_API_KEY.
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

BASE_URL = "wss://streaming.assemblyai.com/v3/ws"
SAMPLE_RATE = 16000
CHUNK_MS = 100  # the API accepts 20-1000 ms chunks; 50-100 ms recommended


def session_url(model: str, language_hint: bool) -> str:
    params = {"speech_model": model, "sample_rate": SAMPLE_RATE, "encoding": "pcm_s16le"}
    if language_hint:
        params["language_codes"] = "he"
    return f"{BASE_URL}?{urlencode(params)}"


class TooManySessions(RuntimeError):
    """The account's session limit. It also covers new sessions per minute (5 seen on 2026-12-17), so with short clips
    the limit sets the speed, whatever the number of workers."""


def create_app(**kwargs) -> Callable:
    load_dotenv()
    model = kwargs.get("model_path") or "assemblyai-stt-3-7-realtime"
    speech_model = model.removesuffix("+he")
    language_hint = model != speech_model or os.environ.get("ASSEMBLYAI_RT_LANGUAGE_HINT") == "1"
    url = session_url(speech_model, language_hint)
    headers = {"Authorization": os.environ["ASSEMBLYAI_API_KEY"]}  # no "Bearer" prefix
    print(f"Initializing AssemblyAI streaming, model: {model}")

    @retry(exceptions=TooManySessions, tries=80, delay=3, backoff=1.5, max_delay=25, jitter=(0, 3))
    @retry(exceptions=(ConnectionError, OSError), tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        pcm = rt.to_pcm16(entry, SAMPLE_RATE)
        clock = rt.StreamClock()
        turns = {}
        info = {}

        with connect(url, additional_headers=headers, max_size=None) as ws:
            start_time = time.time()

            def send_audio():
                for chunk in rt.paced_chunks(pcm, SAMPLE_RATE, CHUNK_MS, clock):
                    ws.send(chunk)
                ws.send(json.dumps({"type": "Terminate"}))

            def on_message(raw):
                msg = rt.loads(raw)
                kind = msg.get("type")
                if kind == "Begin":
                    info["model_used"] = (msg.get("configuration") or {}).get("model")
                elif kind == "Turn":
                    text = msg.get("transcript") or ""
                    if text.strip():
                        clock.text(is_final=bool(msg.get("end_of_turn")))
                    turns[msg.get("turn_order", len(turns))] = text  # a later Turn supersedes the same order
                elif kind == "Termination":
                    info["billed_duration_s"] = msg.get("audio_duration_seconds")
                    return True
                elif kind == "Error":
                    raise RuntimeError(f"AssemblyAI error {msg.get('error_code')}: {msg.get('error')}")
                return False

            try:
                rt.run_session(ws, send_audio, on_message, clock, audio_seconds=len(pcm) / 2 / SAMPLE_RATE)
            except Exception as exc:
                # Comes as an Error message or only as the close reason, whichever is seen first.
                if "concurrent sessions" in str(exc):
                    raise TooManySessions(str(exc)) from exc
                raise
            transcription_time = time.time() - start_time

        text = rt.join_text(turns[k] for k in sorted(turns))
        extra = {
            "mode": "realtime",
            "model": model,
            "turns": len(turns),
            **info,
            **clock.latencies(),
            "raw_response": clock.messages(),
        }
        return text, transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
