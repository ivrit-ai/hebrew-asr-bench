"""Speechmatics real-time transcription over websocket (docs.speechmatics.com/api-ref/realtime-transcription-websocket).

--model: standard, enhanced, melia-1, oak-1 (sent as transcription_config.model; operating_point is deprecated).
melia-1 / oak-1 are multilingual: language "multi" with language_hints ["he"].
Audio is streamed at real-time pace; latencies are measured as in realtime_common.

Environment: SPEECHMATICS_API_KEY; optional SPEECHMATICS_RT_URL (default the EU endpoint).
"""

import json
import os
import sys
import threading
import time
from typing import Callable

from dotenv import load_dotenv
from retry import retry
from websockets.sync.client import connect

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realtime_common as rt  # noqa: E402

DEFAULT_URL = "wss://eu.rt.speechmatics.com/v2"
SAMPLE_RATE = 16000
CHUNK_MS = 100
MULTILINGUAL_MODELS = {"melia-1", "oak-1"}


class TooManySessions(RuntimeError):
    """The account's limit on open sessions (2). A closed session still counts for a moment, so short clips hit it."""


def segment_text(msg: dict) -> str:
    """Text of an AddTranscript / AddPartialTranscript message, rebuilt from its word results.

    metadata.transcript is used only when there are no results: in multilingual (language "multi")
    sessions it comes back without spaces between words.
    """
    results = msg.get("results")
    if not results:
        return (msg.get("metadata") or {}).get("transcript", "")
    text = ""
    for result in results:
        content = ((result.get("alternatives") or [{}])[0]).get("content", "")
        if not content:
            continue
        attaches = result.get("attaches_to") in ("previous", "both") or (
            result.get("type") == "punctuation" and result.get("attaches_to") != "next"
        )
        text += content if (attaches or not text) else " " + content
    return text


def start_message(model: str) -> dict:
    if model in MULTILINGUAL_MODELS:
        config = {"model": model, "language": "multi", "language_hints": ["he"]}
    else:
        config = {"model": model, "language": "he"}
    config["enable_partials"] = True  # needed to measure time to first token; max_delay left at the default
    return {
        "message": "StartRecognition",
        "audio_format": {"type": "raw", "encoding": "pcm_s16le", "sample_rate": SAMPLE_RATE},
        "transcription_config": config,
    }


def create_app(**kwargs) -> Callable:
    load_dotenv()
    model = kwargs.get("model_path") or "enhanced"
    url = os.environ.get("SPEECHMATICS_RT_URL", DEFAULT_URL)
    headers = {"Authorization": f"Bearer {os.environ['SPEECHMATICS_API_KEY']}"}
    print(f"Initializing Speechmatics real-time, model: {model}, endpoint: {url}")

    @retry(exceptions=TooManySessions, tries=40, delay=1, backoff=1.5, max_delay=10, jitter=(0, 1))
    @retry(exceptions=(ConnectionError, OSError), tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        pcm = rt.to_pcm16(entry, SAMPLE_RATE)
        clock = rt.StreamClock()
        started = threading.Event()
        segments = []
        info = {}

        with connect(url, additional_headers=headers, max_size=None) as ws:
            start_time = time.time()

            def send_audio():
                if not started.wait(15):
                    raise TimeoutError("no RecognitionStarted from Speechmatics")
                frames = 0
                for chunk in rt.paced_chunks(pcm, SAMPLE_RATE, CHUNK_MS, clock):
                    ws.send(chunk)
                    frames += 1
                ws.send(json.dumps({"message": "EndOfStream", "last_seq_no": frames}))

            def on_message(raw):
                msg = rt.loads(raw)
                kind = msg.get("message")
                if kind == "RecognitionStarted":
                    started.set()
                elif kind in ("AddPartialTranscript", "AddTranscript"):
                    text = segment_text(msg)
                    if text.strip():
                        clock.text(is_final=kind == "AddTranscript")
                    if kind == "AddTranscript":
                        segments.append(text)
                elif kind == "Error":
                    raise RuntimeError(f"Speechmatics error {msg.get('type')}: {msg.get('reason')}")
                elif kind == "Warning":
                    print(f"Speechmatics warning {msg.get('type')}: {msg.get('reason')}")
                return kind == "EndOfTranscript"

            try:
                ws.send(json.dumps(start_message(model)))
                rt.run_session(ws, send_audio, on_message, clock, audio_seconds=len(pcm) / 2 / SAMPLE_RATE)
            except Exception as exc:
                # Comes as an Error message or only as the close reason, whichever is seen first. The server can
                # close before our first message, so that send is covered too.
                if "quota_exceeded" in str(exc):
                    raise TooManySessions(str(exc)) from exc
                raise
            transcription_time = time.time() - start_time

        extra = {"mode": "realtime", "model": model, **info, **clock.latencies(), "raw_response": clock.messages()}
        return rt.join_text(segments), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
