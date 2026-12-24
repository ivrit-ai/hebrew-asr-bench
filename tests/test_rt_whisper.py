"""engines/rt_whisper: the event schema, transcript reconstruction, run config and TimedModel."""

import sys

import numpy as np
import pytest

from conftest import ENGINES_DIR

sys.path.insert(0, str(ENGINES_DIR))

import realtime_common as rt  # noqa: E402
from rt_whisper import config as cfg  # noqa: E402
from rt_whisper import events as ev  # noqa: E402
from rt_whisper.model import TimedModel  # noqa: E402


def make_log():
    clock = rt.StreamClock()
    clock.mark("audio_start")
    return clock, ev.EventLog(clock)


def test_event_log_drops_repeats_and_flags_revisions():
    clock, log = make_log()
    assert log.emit(ev.PARTIAL, 0, "") is None  # nothing to show yet
    assert log.emit(ev.PARTIAL, 0, " שלום ") is not None
    assert log.emit(ev.PARTIAL, 0, "שלום") is None  # same guess, whitespace aside
    assert log.emit(ev.FINAL, 0, "שלום") is not None
    assert log.emit(ev.FINAL, 0, "שלום") is None  # a resend
    assert log.emit(ev.FINAL, 0, "שלום לכם").type == ev.REVISION
    assert log.emit(ev.PARTIAL, 0, "שלום לכולם").type == ev.REVISION  # a partial can't reopen a final
    assert [e.type for e in log.events] == ["partial", "final", "revision", "revision"]
    assert [e.seq for e in log.events] == [0, 1, 2, 3]
    assert ev.counts(log.events) == {"n_partials": 1, "n_finals": 1, "n_revisions": 2}
    assert clock.get("first_text") is not None and clock.get("first_final") is not None


def test_event_log_records_audio_fed():
    _, log = make_log()
    log.fed(8000)
    e = log.emit(ev.PARTIAL, 0, "א", audio_start_s=0.1, audio_end_s=0.3, words=[ev.Word("א", 0.1, 0.3, 0.9)])
    assert e.audio_fed_s == 0.5 and e.audio_end_s == 0.3
    assert e.to_dict()["words"] == [{"w": "א", "start": 0.1, "end": 0.3, "p": 0.9}]
    with pytest.raises(ValueError):
        log.emit("committed", 0, "x")


def event(seq, type, seg, text, t):
    return ev.StreamEvent(seq=seq, type=type, segment_id=seg, text=text, emitted_s=t, audio_fed_s=t)


def test_transcript_at_and_final_text():
    events = [
        event(0, "partial", 0, "של", 1.0),
        event(1, "partial", 0, "שלום", 1.5),
        event(2, "final", 0, "שלום", 2.0),
        event(3, "partial", 1, "עול", 2.5),
        event(4, "partial", 0, "שלום שלום", 2.6),  # ignored: segment 0 is final
        event(5, "final", 1, "עולם", 3.0),
        event(6, "revision", 0, "שלום לכם", 3.5),
    ]
    assert ev.transcript_at(events, 0.5) == ""
    assert ev.transcript_at(events, 1.2) == "של"
    assert ev.transcript_at(events, 2.7) == "שלום עול"
    assert ev.transcript_at(events) == "שלום לכם עולם"
    assert ev.final_text(events[:4]) == "שלום"
    assert ev.final_text(events) == "שלום לכם עולם"


def test_open_segments():
    _, log = make_log()
    log.emit(ev.FINAL, 0, "א")
    log.emit(ev.PARTIAL, 1, "ב")
    assert log.open_segments() == [1]


def test_run_config_defaults_are_the_controlled_track(monkeypatch):
    monkeypatch.delenv(cfg.CONFIG_ENV, raising=False)
    c = cfg.load_run_config("ivrit-ai/whisper-large-v3-turbo-ct2", "cuda:1")
    assert c.model.resolved_device() == ("cuda", 1) and c.model.resolved_compute_type() == "float16"
    assert c.decode.overrides() == {"language": "he", "beam_size": 5}
    assert c.session.frame_ms == 100 and c.backend_options == {}
    assert cfg.load_run_config("m", "cpu").model.resolved_compute_type() == "int8"


def test_run_config_yaml(tmp_path, monkeypatch):
    path = tmp_path / "run.yaml"
    path.write_text(
        "model: {revision: abc, compute_type: int8_float16}\n"
        "decode: {beam_size: 1, temperature: 0.0, condition_on_previous_text: false}\n"
        "session: {frame_ms: 40}\n"
        "backend_options: {same_output_threshold: 3}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(cfg.CONFIG_ENV, str(path))
    c = cfg.load_run_config("m", "cpu")
    assert c.model.revision == "abc" and c.model.resolved_compute_type() == "int8_float16"
    assert c.decode.overrides() == {"language": "he", "beam_size": 1, "condition_on_previous_text": False,
                                    "temperature": [0.0]}
    assert c.session.frame_ms == 40 and c.backend_options == {"same_output_threshold": 3}
    assert c.to_dict()["model"]["repo"] == "m"

    path.write_text("decode: {beam: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="beam"):
        cfg.load_run_config("m", "cpu")
    with pytest.raises(ValueError, match="--model"):
        cfg.load_run_config("", "cpu")


def test_timed_model_forces_decode_settings_and_times_lazy_decoding():
    class Model:
        def __init__(self):
            self.kwargs = []

        def transcribe(self, audio, **kwargs):
            self.kwargs.append(kwargs)
            return (s for s in ["seg"]), "info"  # a generator, like faster-whisper's

    inner = Model()
    timed = TimedModel(inner, {"language": "he", "beam_size": 5})
    segments, info = timed.transcribe(np.zeros(16000, np.float32), language="en", beam_size=5, vad_filter=True)
    assert segments == ["seg"] and info == "info"
    assert inner.kwargs[0] == {"language": "he", "beam_size": 5, "vad_filter": True}
    assert timed.overridden == {"language": "en"}
    assert len(timed.calls) == 1 and timed.calls[0]["audio_s"] == 1.0
    assert timed.last_call_seconds() is not None
    assert timed.kwargs is inner.kwargs  # everything else goes to the model


def test_timed_model_keeps_none_segments():
    class Model:
        def transcribe(self, audio, **kwargs):
            return None, None  # WhisperLive's transcriber, when VAD finds no speech

    assert TimedModel(Model(), {}).transcribe(np.zeros(10, np.float32)) == (None, None)
