"""TinyASR by Telegram, live: audio goes into a streaming session at real-time pace, on the CPU.

--model: TelegramMessenger/TinyASR, from which the Hebrew model is used. The library and its settings are described in
tinyasr_common.py. Each 100 ms chunk is pushed as it is due. "partial" events are text that may still change;
"commit" events are final words. Once the audio ends, finish() decodes and commits the rest.

Besides the realtime_common latencies (from the first audio chunk), the local-only figures are:
  chunk_compute_*_s   time spent in each push; compute_rtf is their sum, with finish(), over the clip length
  max_backlog_s       the latest a chunk was pushed after it was due, i.e. how far decoding fell behind real time

Environment: TINYASR_LIB (path of the shared library, required), TINYASR_NUM_THREADS (default 1, as in the library).
"""

import os
import sys
import time
from typing import Callable

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realtime_common as rt  # noqa: E402
import tinyasr_common as common  # noqa: E402

CHUNK_MS = 100


def transcribe_one(models: common.Models, entry, hardware: str):
    pcm = rt.to_pcm16(entry, common.SAMPLE_RATE)
    chunk_bytes = common.SAMPLE_RATE * 2 * CHUNK_MS // 1000
    n_chunks = -(-len(pcm) // chunk_bytes)
    clock = rt.StreamClock()
    words: list[dict] = []
    compute: list[float] = []
    backlog, first = 0.0, None

    def handle(events):
        for event in events:
            if event["type"] == "commit":
                words.extend(event["words"])
                if event["words"]:
                    clock.text(is_final=True)
            elif event["type"] == "partial" and (event["open"] or event["tail"]):
                clock.text(is_final=False)

    start_time = time.time()
    with common.LiveSession(models) as session:
        for n, data in enumerate(rt.paced_chunks(pcm, common.SAMPLE_RATE, CHUNK_MS, clock)):
            now = time.monotonic()
            first = first if first is not None else now
            backlog = max(backlog, now - (first + n * CHUNK_MS / 1000))
            if n == n_chunks - 1:
                # When the last chunk was due, not when a late decoder took it, so finalize latency includes any backlog.
                clock.mark("audio_end", at=min(now, first + n * CHUNK_MS / 1000))
            handle(session.push(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768))
            compute.append(time.monotonic() - now)
        finish_start = time.monotonic()
        handle(session.finish())
        finish_s = time.monotonic() - finish_start
    clock.mark("finished")
    elapsed = time.time() - start_time

    audio_s = len(pcm) / 2 / common.SAMPLE_RATE
    extra = {
        "mode": "realtime",
        **models.details(),
        "hardware": hardware,
        **clock.latencies(),
        **rt.stats("chunk_compute", compute),
        "compute_rtf": round((sum(compute) + finish_s) / audio_s, 4) if audio_s else None,
        "max_backlog_s": round(backlog, 4),
    }
    return common.join_words(words), elapsed, extra


def create_app(**kwargs) -> Callable:
    models = common.Models(kwargs.get("model_path"))
    print(f"TinyASR loaded for real-time: {models.details()}")
    with common.LiveSession(models) as session:  # keep the first decode's allocations out of the first clip's latency
        session.push(np.zeros(common.SAMPLE_RATE, dtype=np.float32))
        session.finish()
    hardware = rt.cpu_name()

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(models, entry, hardware) for entry in entries]

    return transcribe
