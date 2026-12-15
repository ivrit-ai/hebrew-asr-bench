"""OpenAI Realtime API transcription session over websocket
(developers.openai.com/api/docs/guides/realtime-transcription).

--model: the transcription model, e.g. gpt-live-transcribe (recommended), gpt-realtime-whisper, gpt-transcribe.
Session: session.update with type "transcription", 24 kHz PCM16, turn_detection null (gpt-live-transcribe and
gpt-realtime-whisper support no VAD), one manual input_audio_buffer.commit at the end of the clip, then wait for
conversation.item.input_audio_transcription.completed. Latencies are measured as in realtime_common.

Environment: OPENAI_API_KEY.
"""

import base64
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

URL = "wss://api.openai.com/v1/realtime?intent=transcription"
SAMPLE_RATE = 24000  # the only PCM rate the Realtime API accepts
CHUNK_MS = 200
# These take a list of language hints; older models take the single `language` field.
LANGUAGES_LIST_MODELS = ("gpt-live-transcribe", "gpt-transcribe")


def session_update(model: str) -> dict:
    transcription = {"model": model}
    if model.startswith(LANGUAGES_LIST_MODELS):
        transcription["languages"] = ["he"]
    else:
        transcription["language"] = "he"
    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                    "transcription": transcription,
                    "turn_detection": None,
                }
            },
        },
    }


def create_app(**kwargs) -> Callable:
    load_dotenv()
    model = kwargs.get("model_path") or "gpt-live-transcribe"
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    print(f"Initializing OpenAI realtime transcription, model: {model}")

    @retry(exceptions=(ConnectionError, OSError), tries=3, delay=2, backoff=2)
    def transcribe_one(entry):
        pcm = rt.to_pcm16(entry, SAMPLE_RATE)
        clock = rt.StreamClock()
        ready = threading.Event()
        result = {}

        with connect(URL, additional_headers=headers, max_size=None) as ws:
            start_time = time.time()

            def send_audio():
                if not ready.wait(15):
                    raise TimeoutError("OpenAI session was not configured (no session.updated)")
                for chunk in rt.paced_chunks(pcm, SAMPLE_RATE, CHUNK_MS, clock):
                    ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()}))
                ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

            def on_message(raw):
                msg = rt.loads(raw)
                kind = msg.get("type")
                if kind == "session.created":
                    ws.send(json.dumps(session_update(model)))
                elif kind == "session.updated":
                    ready.set()
                elif kind == "conversation.item.input_audio_transcription.delta":
                    if (msg.get("delta") or "").strip():
                        clock.text(is_final=False)
                elif kind == "conversation.item.input_audio_transcription.completed":
                    result["text"] = msg.get("transcript") or ""
                    if result["text"].strip():
                        clock.text(is_final=True)
                    result["usage"] = json.dumps(msg.get("usage")) if msg.get("usage") else None
                    return True  # one manual commit, so one item
                elif kind == "conversation.item.input_audio_transcription.failed":
                    error = msg.get("error") or {}
                    raise RuntimeError(f"OpenAI transcription failed: {error.get('code')}: {error.get('message')}")
                elif kind == "error":
                    error = msg.get("error") or {}
                    raise RuntimeError(f"OpenAI realtime error {error.get('code')}: {error.get('message')}")
                return False

            rt.run_session(ws, send_audio, on_message, clock, audio_seconds=len(pcm) / 2 / SAMPLE_RATE)
            transcription_time = time.time() - start_time

        extra = {
            "mode": "realtime",
            "model": model,
            "usage": result.get("usage"),
            **clock.latencies(),
            "raw_response": clock.messages(),
        }
        return result.get("text", "").strip(), transcription_time, extra

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
