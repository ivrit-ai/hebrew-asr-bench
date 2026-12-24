"""What every adapter provides (docs/streaming-whisper-plan.md, section 4). session_runner.run_session relies on it.

A backend loads the shared model once and opens sessions. A session takes int16 frames, never blocks the caller (who
paces them at real time), and reports through the EventLog it was given. Capabilities say what a framework can and
can't report, so the metrics know what to compare: a word-level final is not a segment-level one.
"""

from dataclasses import asdict, dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from .config import RunConfig
from .events import EventLog
from .model import TimedModel


@dataclass(frozen=True)
class Capabilities:
    final_granularity: Literal["word", "segment", "utterance"]
    word_timestamps: Literal["none", "final", "all"]  # on which events
    audio_timestamps: bool  # do events carry stream-relative audio times?
    revises_finals: bool  # can committed text change?
    internal_vad: str  # where VAD sits and what it is
    shares_model: bool  # one model for every session

    def to_dict(self) -> dict:
        return asdict(self)


@runtime_checkable
class StreamingSession(Protocol):
    compute: TimedModel  # this session's view of the shared model: its calls and overrides

    def feed(self, pcm: np.ndarray) -> None: ...  # int16 mono at the session's sample rate; must not block

    def flush(self, timeout_s: float) -> None: ...  # end of stream; returns once the final events are out

    def reset(self) -> None: ...

    def close(self) -> None: ...  # release threads and buffers; safe after a failure


@runtime_checkable
class StreamingBackend(Protocol):
    name: str
    capabilities: Capabilities

    def load(self, config: RunConfig) -> None: ...

    def warm_up(self) -> None: ...

    def describe(self) -> dict: ...  # flat, JSON-serialisable: device, hardware, compute type, revisions, config

    def open_session(self, session_id: str, config: RunConfig, log: EventLog) -> StreamingSession: ...
