"""The event schema every adapter produces, and the transcript the events add up to.

All times are seconds on the session clock: 0 is the first audio byte fed (realtime_common.StreamClock's
audio_start). Event text is a snapshot of its whole segment, never a delta:

  partial   the current guess for an open segment; replaces the previous partial of the same segment
  final     the segment is closed and its text committed
  revision  a change to a segment that was already final. No framework is expected to do this; adapters report it
            when they see it, so it is counted rather than hidden.

The transcript at time t is every segment's latest final (or revision) plus the latest partial of each segment not yet
final, in segment order. Metrics work on that reconstruction, so word-, segment- and utterance-level finals compare.
"""

import dataclasses
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

PARTIAL, FINAL, REVISION = "partial", "final", "revision"
COMMITTED = (FINAL, REVISION)


@dataclass(frozen=True)
class Word:
    w: str
    start: Optional[float] = None
    end: Optional[float] = None
    p: Optional[float] = None


@dataclass(frozen=True)
class StreamEvent:
    seq: int
    type: str
    segment_id: int
    text: str
    emitted_s: float  # when the adapter received it
    audio_fed_s: float  # audio fed by then; lag = audio_fed_s - audio_end_s
    audio_start_s: Optional[float] = None
    audio_end_s: Optional[float] = None
    processing_s: Optional[float] = None  # the inference call that produced it, when known
    words: tuple = ()
    backend_fields: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["words"] = [dataclasses.asdict(w) if isinstance(w, Word) else w for w in self.words]
        return d


class EventLog:
    """One session's events. Thread-safe: frameworks call emit from their own threads.

    Repeats are dropped (frameworks resend unchanged text), so every logged event is a change. A final for a
    segment that is already final, with different text, is logged as a revision.
    """

    def __init__(self, clock, sample_rate: int = 16_000):
        self.clock = clock  # realtime_common.StreamClock
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._events: list[StreamEvent] = []
        self._latest: dict[int, StreamEvent] = {}
        self._fed_samples = 0

    def fed(self, n_samples: int) -> None:
        """Call just before handing n_samples to the framework."""
        with self._lock:
            self._fed_samples += n_samples

    @property
    def audio_fed_s(self) -> float:
        return self._fed_samples / self.sample_rate

    def now_s(self) -> float:
        start = self.clock.get("audio_start")
        return time.monotonic() - start if start is not None else 0.0

    def emit(self, type: str, segment_id: int, text: str, *, audio_start_s=None, audio_end_s=None,
             words: Iterable = (), processing_s=None, **backend_fields) -> Optional[StreamEvent]:
        if type not in (PARTIAL, FINAL, REVISION):
            raise ValueError(f"unknown event type {type!r}")
        text = " ".join((text or "").split())
        with self._lock:
            prev = self._latest.get(segment_id)
            if prev is not None and prev.type in COMMITTED:
                if text == prev.text:
                    return None  # a resend of a committed segment
                type = REVISION  # a changed final, or a partial for a segment that was already final
            elif prev is not None and type == PARTIAL and text == prev.text:
                return None  # the same guess again
            if type == PARTIAL and not text and prev is None:
                return None  # nothing to show yet
            event = StreamEvent(
                seq=len(self._events), type=type, segment_id=segment_id, text=text, emitted_s=round(self.now_s(), 4),
                audio_fed_s=round(self.audio_fed_s, 4), audio_start_s=_r(audio_start_s), audio_end_s=_r(audio_end_s),
                processing_s=_r(processing_s), words=tuple(words), backend_fields=dict(backend_fields),
            )
            self._events.append(event)
            self._latest[segment_id] = event
        if text:
            self.clock.text(is_final=type in COMMITTED)
        return event

    @property
    def events(self) -> list[StreamEvent]:
        with self._lock:
            return list(self._events)

    def open_segments(self) -> list[int]:
        """Segments whose latest event is a partial with text: what a flush still has to commit."""
        with self._lock:
            return [s for s, e in self._latest.items() if e.type == PARTIAL and e.text]


def _r(x):
    return None if x is None else round(float(x), 4)


def transcript_at(events: Iterable[StreamEvent], t: Optional[float] = None) -> str:
    """What a viewer saw at session time t (None = after the last event): finals, plus partials still open."""
    latest: dict[int, StreamEvent] = {}
    for e in events:
        if t is not None and e.emitted_s > t:
            continue
        prev = latest.get(e.segment_id)
        if prev is not None and prev.type in COMMITTED and e.type == PARTIAL:
            continue
        latest[e.segment_id] = e
    return " ".join(latest[s].text for s in sorted(latest) if latest[s].text)


def final_text(events: Iterable[StreamEvent]) -> str:
    """The committed transcript: each segment's latest final or revision, in segment order. Partials are ignored."""
    latest = {}
    for e in events:
        if e.type in COMMITTED:
            latest[e.segment_id] = e
    return " ".join(latest[s].text for s in sorted(latest) if latest[s].text)


def counts(events: Iterable[StreamEvent]) -> dict:
    out = {"n_partials": 0, "n_finals": 0, "n_revisions": 0}
    for e in events:
        out[f"n_{e.type}s"] += 1
    return out
