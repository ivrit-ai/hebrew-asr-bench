"""The model the harness owns: downloaded at a pinned revision, built once, handed to every framework.

TimedModel wraps it for one session. It forces the run's decode settings on every transcribe call, records what the
framework asked for when that differs, and times each call including the lazy decoding (faster-whisper returns a
generator), so GPU time per audio minute is measured the same way for every framework.
"""

import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .config import SAMPLE_RATE, ModelConfig


def resolve_model_dir(model: ModelConfig) -> tuple[str, Optional[str]]:
    """(local dir, commit) for a Hub id at model.revision; a local dir is used as is (commit None)."""
    if os.path.isdir(model.repo):
        return model.repo, None
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(model.repo, revision=model.revision)
    return local_dir, Path(local_dir).name  # .../snapshots/<commit>


def build_model(model_cls: Callable, model_dir: str, model: ModelConfig):
    """model_cls(dir, device=..., device_index=..., compute_type=..., num_workers=...): faster_whisper.WhisperModel,
    or a framework's own copy of it with the same constructor."""
    device, index = model.resolved_device()
    return model_cls(model_dir, device=device, device_index=index, compute_type=model.resolved_compute_type(),
                     num_workers=model.num_workers)


def effective_compute_type(whisper_model) -> Optional[str]:
    """What CTranslate2 actually runs: 'auto' and fallbacks can differ from what was asked."""
    inner = getattr(whisper_model, "model", None)
    value = getattr(inner, "compute_type", None)
    return value if isinstance(value, str) else None


class TimedModel:
    """Per-session proxy of a shared Whisper model. Anything other than transcribe goes to the model itself."""

    def __init__(self, model, forced: dict, lock: Optional[threading.Lock] = None):
        self._model = model
        self._forced = dict(forced)
        self._lock = lock  # set to serialise calls across sessions; None leaves that to CTranslate2
        self.calls: list[dict] = []  # one per call: start (monotonic), seconds, audio_s
        self.overridden: dict = {}  # kwarg -> what the framework passed, when we replaced it

    @property
    def model(self):
        return getattr(self._model, "model")

    def __getattr__(self, name):
        return getattr(self._model, name)

    def transcribe(self, audio, **kwargs):
        for key, value in self._forced.items():
            if key in kwargs and kwargs[key] != value:
                self.overridden.setdefault(key, kwargs[key])
            kwargs[key] = value
        start = time.monotonic()
        if self._lock is not None:
            with self._lock:
                segments, info = self._decode(audio, kwargs)
        else:
            segments, info = self._decode(audio, kwargs)
        audio_s = len(audio) / SAMPLE_RATE if isinstance(audio, np.ndarray) else None
        self.calls.append({"start": start, "seconds": time.monotonic() - start, "audio_s": audio_s})
        return segments, info

    def _decode(self, audio, kwargs):
        segments, info = self._model.transcribe(audio, **kwargs)
        return (list(segments) if segments is not None else None), info

    def last_call_seconds(self) -> Optional[float]:
        return self.calls[-1]["seconds"] if self.calls else None


def warm_up(model, language: str = "he") -> None:
    """One short decode so CUDA kernels and allocations stay out of the first clip's latency."""
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(2 * SAMPLE_RATE) * 0.01).astype(np.float32)
    segments, _ = model.transcribe(audio, language=language, beam_size=1)
    if segments is not None:
        list(segments)
