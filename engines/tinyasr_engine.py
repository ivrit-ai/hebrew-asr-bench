"""TinyASR by Telegram, batch: its full-context pass over a whole recording, on the CPU.

--model: TelegramMessenger/TinyASR, from which the Hebrew model is used (36 MB, int4). The library and its settings
are described in tinyasr_common.py.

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


def create_app(**kwargs) -> Callable:
    models = common.Models(kwargs.get("model_path"))
    print(f"TinyASR loaded: {models.details()}")

    def transcribe_one(entry):
        samples = np.frombuffer(rt.to_pcm16(entry, common.SAMPLE_RATE), dtype="<i2").astype(np.float32) / 32768
        start = time.time()
        words = models.transcribe_file(samples)
        return common.join_words(words), time.time() - start, {"mode": "batch", **models.details()}

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
