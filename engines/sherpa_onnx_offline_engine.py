"""Full-context (offline) zipformer2 transducers with sherpa-onnx, e.g. the offline exports of
ttv20/zipformer2-he-personal-v4, -v5 and -v6. --model layouts and settings: sherpa_onnx_common.py.

The cards ask for long recordings to be split near low-energy points, without giving a length. Clips over 30 s, the
longest the models were trained on, are cut at the quietest moment of the 15 s before that limit. No speech gate, which
is how the v6 card's scores for its offline export were made.

Environment: SHERPA_ONNX_NUM_THREADS (onnxruntime threads per worker, default 4).
"""

import os
import sys
import threading
import time
from typing import Callable

import numpy as np
import sherpa_onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sherpa_onnx_common as common  # noqa: E402

DEFAULT_MODEL = "ttv20/zipformer2-he-personal-v5/s1-wise90-offline"
SAMPLE_RATE = common.SAMPLE_RATE
MAX_PIECE_SECONDS = 30
SEARCH_SECONDS = 15
QUIET_WINDOW_SECONDS = 0.2


def load_audio(entry) -> np.ndarray:
    samples = np.asarray(entry["audio"]["array"], dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if entry["audio"]["sampling_rate"] != SAMPLE_RATE:
        import librosa

        samples = librosa.resample(samples, orig_sr=entry["audio"]["sampling_rate"], target_sr=SAMPLE_RATE)
    return samples


def split_at_quiet(samples: np.ndarray) -> list[np.ndarray]:
    """Pieces of at most MAX_PIECE_SECONDS, cut in the middle of the quietest window before the limit."""
    limit, search = MAX_PIECE_SECONDS * SAMPLE_RATE, SEARCH_SECONDS * SAMPLE_RATE
    window = int(QUIET_WINDOW_SECONDS * SAMPLE_RATE)
    pieces = []
    while len(samples) > limit:
        start = limit - search
        energy = np.concatenate(([0.0], np.cumsum(samples[start:limit].astype(np.float64) ** 2)))
        cut = start + int(np.argmin(energy[window:] - energy[:-window])) + window // 2
        pieces.append(samples[:cut])
        samples = samples[cut:]
    return pieces + [samples]


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device") or "auto"
    num_threads = int(kwargs.get("num_threads") or os.environ.get("SHERPA_ONNX_NUM_THREADS", 4))
    provider = "cuda" if device.startswith("cuda") else "cpu"
    model = common.resolve_model(model_path, "offline")
    tail = np.zeros(round(model.tail_seconds * SAMPLE_RATE), dtype=np.float32)
    print(f"Loading sherpa-onnx offline zipformer2: {model.directory} (provider={provider}, threads={num_threads})")

    def build_recognizer():
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            **model.files(), **model.decoding(), model_type="transducer", num_threads=num_threads, provider=provider
        )

    # One recognizer per worker thread, so --workers N runs N independent decoders.
    local = threading.local()
    local.recognizer = build_recognizer()  # also fails fast on a bad model path

    def decode(piece: np.ndarray) -> str:
        stream = local.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.concatenate([piece, tail]))
        local.recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def transcribe(entries):
        if not hasattr(local, "recognizer"):
            local.recognizer = build_recognizer()
        if not isinstance(entries, list):
            entries = [entries]
        results = []
        for entry in entries:
            samples = load_audio(entry)
            start_time = time.time()
            texts = [decode(piece) for piece in split_at_quiet(samples)]
            seconds = time.time() - start_time
            extra = {
                "model_revision": model.revision,
                "max_active_paths": model.max_active_paths,
                "tail_seconds": model.tail_seconds,
                "n_pieces": len(texts),
            }
            results.append((" ".join(t for t in texts if t), seconds, extra))
        return results

    return transcribe
