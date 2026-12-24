"""Run one dataset entry through one streaming session at real-time pace.

The audio goes in as int16 frames of SessionConfig.frame_ms, paced by realtime_common.paced_chunks, so the
StreamClock latencies (ttft_s, time_to_first_final_s, finalize_latency_s) mean what they mean for the API engines and
summarize.py treats them alike. The adapter's session turns framework output into events on an EventLog; everything
else here is bookkeeping for the CSV row and the raw_response.
"""

import time
import uuid

import numpy as np

import realtime_common as rt

from . import events as ev
from .config import RunConfig


def stats(prefix: str, values) -> dict:
    if not values:
        return {f"{prefix}_median_s": None, f"{prefix}_p90_s": None, f"{prefix}_max_s": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_median_s": round(float(np.median(a)), 4),
        f"{prefix}_p90_s": round(float(np.quantile(a, 0.9)), 4),
        f"{prefix}_max_s": round(float(a.max()), 4),
    }


def run_session(backend, entry, config: RunConfig) -> tuple[str, float, dict]:
    """(final text, seconds, extra) for one entry. extra holds summaries; raw_response holds every event."""
    session_cfg = config.session
    pcm = rt.to_pcm16(entry, session_cfg.sample_rate)
    audio_s = len(pcm) / 2 / session_cfg.sample_rate
    clock = rt.StreamClock()
    log = ev.EventLog(clock, session_cfg.sample_rate)
    session = backend.open_session(uuid.uuid4().hex, config, log)

    start_time = time.time()
    backlog = 0.0
    first = None
    try:
        for n, chunk in enumerate(rt.paced_chunks(pcm, session_cfg.sample_rate, session_cfg.frame_ms, clock)):
            now = time.monotonic()
            first = first if first is not None else now
            # How late this frame went in: feed() must not block, so anything here is the harness falling behind.
            backlog = max(backlog, now - (first + n * session_cfg.frame_ms / 1000))
            frame = np.frombuffer(chunk, dtype="<i2")
            log.fed(len(frame))
            session.feed(frame)
        session.flush(session_cfg.flush_timeout_s)
        clock.mark("finished")
    finally:
        session.close()
    seconds = time.time() - start_time

    events = log.events
    calls = session.compute.calls
    audio_start = clock.get("audio_start")
    lags = [e.audio_fed_s - e.audio_end_s for e in events if e.audio_end_s is not None]
    extra = {
        "mode": "realtime",
        "backend": backend.name,
        **backend.describe(),
        **clock.latencies(),
        **ev.counts(events),
        **stats("call_compute", [c["seconds"] for c in calls]),
        "n_calls": len(calls),
        "compute_rtf": round(sum(c["seconds"] for c in calls) / audio_s, 4) if audio_s else None,
        "max_feed_backlog_s": round(backlog, 4),
        "max_lag_s": round(max(lags), 4) if lags else None,
        # Audio the framework threw away before committing it (buffer trims, resets, overflow), as far as we can see.
        "dropped_audio_s": round(getattr(session, "dropped_audio_s", 0.0), 3),
        "decode_overridden": dict(session.compute.overridden) or None,
        "open_segments_at_end": len(log.open_segments()),
        "raw_response": {
            "events": [e.to_dict() for e in events],
            "calls": [{**c, "start": round(c["start"] - audio_start, 4) if audio_start else None} for c in calls],
            "backend_messages": getattr(session, "messages", []),
        },
    }
    return ev.final_text(events), seconds, extra
