"""Shared pieces for real-time (streaming) engines: audio prep, real-time paced sending, latency marks.

Every real-time engine measures the same things, from the moment the first audio byte is sent:
  ttft_s                 first text of any kind (partial or final)
  time_to_first_final_s  first final / committed text
  finalize_latency_s     from the last audio byte sent to the end of the final transcript
  audio_send_s           how long sending took (about the clip length, since audio is paced)
"""

import json
import os
import platform
import threading
import time
from typing import Callable

import numpy as np

# Extra time allowed after the last audio byte for the final transcript to arrive.
FINALIZE_TIMEOUT_S = 30.0


def to_pcm16(entry, target_sr: int) -> bytes:
    """Mono little-endian 16-bit PCM at target_sr."""
    array = np.asarray(entry["audio"]["array"], dtype=np.float32)
    if array.ndim > 1:
        array = array.mean(axis=1)
    sr = entry["audio"]["sampling_rate"]
    if sr != target_sr:
        import librosa

        array = librosa.resample(array, orig_sr=sr, target_sr=target_sr)
    return (np.clip(array, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class StreamClock:
    """Monotonic timestamps of stream events. Thread-safe; each mark keeps its first value."""

    def __init__(self):
        self._marks = {}
        self._messages = []
        self._lock = threading.Lock()

    def mark(self, name: str, at: float | None = None) -> None:
        with self._lock:
            self._marks.setdefault(name, time.monotonic() if at is None else at)

    def get(self, name: str):
        return self._marks.get(name)

    def received(self, message) -> None:
        self._messages.append((time.monotonic(), message))

    def messages(self) -> list:
        """Every server message with its arrival time in seconds after the first audio byte, for raw_response."""
        start = self._marks.get("audio_start")
        return [
            {"t_s": round(t - start, 4) if start is not None else None, "message": loads(message)}
            for t, message in self._messages
        ]

    def text(self, is_final: bool) -> None:
        """Call whenever the server returns non-empty text."""
        self.mark("first_text")
        if is_final:
            self.mark("first_final")

    def latencies(self) -> dict:
        m = self._marks

        def span(a, b):
            return round(m[b] - m[a], 4) if a in m and b in m else None

        return {
            "ttft_s": span("audio_start", "first_text"),
            "time_to_first_final_s": span("audio_start", "first_final"),
            "finalize_latency_s": span("audio_end", "finished"),
            "audio_send_s": span("audio_start", "audio_end"),
        }


def paced_chunks(pcm: bytes, sample_rate: int, chunk_ms: int, clock: StreamClock):
    """Yield chunk_ms slices of 16-bit PCM at real-time pace, marking the first and last audio sent."""
    chunk_bytes = sample_rate * 2 * chunk_ms // 1000
    start = time.monotonic()
    for n, i in enumerate(range(0, len(pcm), chunk_bytes)):
        time.sleep(max(0.0, start + n * chunk_ms / 1000 - time.monotonic()))
        clock.mark("audio_start")
        yield pcm[i : i + chunk_bytes]
    clock.mark("audio_end")


def run_session(ws, send_audio: Callable[[], None], on_message: Callable[[object], bool], clock: StreamClock,
                audio_seconds: float, finalize_timeout: float = FINALIZE_TIMEOUT_S) -> None:
    """Send audio in a thread while reading server messages here, until on_message returns True.

    send_audio() streams the audio and the end-of-stream signal. on_message(msg) handles one message
    (str or bytes) and returns True once the final transcript is complete. Raises on sender errors,
    on the connection closing early, and when the final transcript is late.
    """
    from websockets.exceptions import ConnectionClosed

    errors = []

    def sender():
        try:
            send_audio()
        except Exception as exc:  # surfaced in the receive loop
            errors.append(exc)

    threading.Thread(target=sender, daemon=True).start()
    deadline = time.monotonic() + audio_seconds + finalize_timeout
    while True:
        # When the server closed the connection, its Error message may still be unread and says why: read on until
        # recv reports the close.
        if errors and not isinstance(errors[0], ConnectionClosed):
            raise errors[0]
        if time.monotonic() > deadline:
            raise TimeoutError(f"no final transcript {finalize_timeout:.0f}s after the audio ended")
        try:
            message = ws.recv(timeout=0.5)
        except TimeoutError:
            continue
        except ConnectionClosed as exc:
            if errors:
                raise errors[0] from exc
            raise RuntimeError(f"connection closed before the final transcript: {exc}") from exc
        clock.received(message)
        if on_message(message):
            if errors:  # not all the audio was sent, so the transcript is not complete
                raise errors[0]
            clock.mark("finished")
            return


def loads(message) -> dict:
    return json.loads(message if isinstance(message, str) else message.decode("utf-8"))


def join_text(parts) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def cpu_name() -> str:
    """The CPU model and its core count, for the leaderboard's hardware column."""
    name = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), name)
    except OSError:
        pass
    return f"{name}, {os.cpu_count()} vCPU"


def stats(prefix: str, values: list[float]) -> dict:
    """Median, 90th percentile and maximum of per-chunk times, as result columns."""
    if not values:
        return {f"{prefix}_median_s": None, f"{prefix}_p90_s": None, f"{prefix}_max_s": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_median_s": round(float(np.median(a)), 4),
        f"{prefix}_p90_s": round(float(np.quantile(a, 0.9)), 4),
        f"{prefix}_max_s": round(float(a.max()), 4),
    }
