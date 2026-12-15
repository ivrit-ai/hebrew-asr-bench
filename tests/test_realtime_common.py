import sys

import numpy as np
import pytest

from conftest import ENGINES_DIR, FakeWebSocket, make_entry

sys.path.insert(0, str(ENGINES_DIR))
import realtime_common as rt  # noqa: E402


def test_to_pcm16_resamples_and_clips():
    entry = make_entry(1.0, sr=8000)
    entry["audio"]["array"][0] = 5.0  # out of range: clipped, not wrapped
    pcm = rt.to_pcm16(entry, 16000)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert len(samples) == 16000
    assert samples.max() <= 32767


def test_paced_chunks_marks_start_and_end():
    clock = rt.StreamClock()
    chunks = list(rt.paced_chunks(b"\x00" * 3200 * 3 + b"\x01\x01", 16000, 100, clock))
    assert [len(c) for c in chunks] == [3200, 3200, 3200, 2]
    assert clock.get("audio_start") is not None and clock.get("audio_end") is not None


def test_run_session_measures_latencies():
    clock = rt.StreamClock()
    ws = FakeWebSocket(script=lambda sent: [{"t": "partial"}, {"t": "final"}] if sent == "END" else [])

    def send_audio():
        for chunk in rt.paced_chunks(b"\x00" * 6400, 16000, 100, clock):
            ws.send(chunk)
        ws.send("END")

    def on_message(message):
        kind = rt.loads(message)["t"]
        clock.text(is_final=kind == "final")
        return kind == "final"

    rt.run_session(ws, send_audio, on_message, clock, audio_seconds=0.2)
    lat = clock.latencies()
    assert lat["ttft_s"] is not None and lat["ttft_s"] <= lat["time_to_first_final_s"]
    assert lat["finalize_latency_s"] >= 0


def test_run_session_raises_sender_errors():
    clock = rt.StreamClock()

    def send_audio():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        rt.run_session(FakeWebSocket(), send_audio, lambda m: False, clock, audio_seconds=0.1, finalize_timeout=5)


def test_run_session_times_out_without_final():
    clock = rt.StreamClock()
    with pytest.raises(TimeoutError):
        rt.run_session(FakeWebSocket(), lambda: None, lambda m: False, clock, audio_seconds=0.0, finalize_timeout=1)


def test_run_session_reports_early_close():
    from websockets.exceptions import ConnectionClosedError

    class Closing(FakeWebSocket):
        def recv(self, timeout=None, decode=None):
            raise ConnectionClosedError(None, None)

    with pytest.raises(RuntimeError, match="closed before the final"):
        rt.run_session(Closing(), lambda: None, lambda m: False, rt.StreamClock(), audio_seconds=0.1)
