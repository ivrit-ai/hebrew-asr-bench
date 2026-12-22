"""Offline faster-whisper with the settings of the real-time Whisper engines: the quality reference of the streaming
comparison (docs/streaming-whisper-plan.md, section 5.2), not a leaderboard row (models.yaml marks it same_as).

It decodes as faster_whisper_engine.py does, which is how the leaderboard's ivrit-ai Whisper rows were made: the
clip as a WAV buffer, language "he", faster-whisper's defaults, the segment texts joined with spaces. Unlike that
engine it takes the model at a pinned revision and the decode settings from engines/rt_whisper/config.py (the
controlled track: float16 on CUDA, beam 5; RT_WHISPER_CONFIG may change them), through the same TimedModel the
streaming engines use, and keeps word timestamps, as WhisperLive and WhisperLiveKit decode with them. They go into the
raw response (not published), where the latency metrics read them as word timings when no forced alignment is at
hand. On audio longer than one 30 s window they also change the text a little: faster-whisper then moves to the next
window from the last word's end rather than the segment's. decode.word_timestamps: false gives the leaderboard's decode.

--model: a Hub id or local dir of a CTranslate2 Whisper model. --device: auto | cpu | cuda | cuda:N.
"""

import io
import os
import sys
import time
from typing import Callable

import faster_whisper
import soundfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_whisper.config import load_run_config  # noqa: E402
from rt_whisper.model import TimedModel, build_model, effective_compute_type, resolve_model_dir  # noqa: E402
from rt_whisper.provenance import hardware_name, upstream  # noqa: E402


def segment_record(s) -> dict:
    return {
        "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text,
        "avg_logprob": round(s.avg_logprob, 4), "no_speech_prob": round(s.no_speech_prob, 4),
        "words": [{"w": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3), "p": round(w.probability, 4)}
                  for w in (s.words or [])],
    }


def create_app(**kwargs) -> Callable:
    config = load_run_config(kwargs.get("model_path"), kwargs.get("device"))
    model_dir, revision = resolve_model_dir(config.model)
    model = build_model(faster_whisper.WhisperModel, model_dir, config.model)
    device, index = config.model.resolved_device()
    describe = {
        "mode": "offline-reference",
        "device": f"cuda:{index}" if device == "cuda" else "cpu",
        "hardware": hardware_name(device, index),
        "compute_type": effective_compute_type(model) or config.model.resolved_compute_type(),
        "model_revision": revision,
        "upstream": upstream("faster-whisper"),
        "decode": str(config.decode.overrides()),
    }
    print(f"Offline reference: {config.model.repo} rev {revision} on {describe['device']} ({describe['compute_type']})")

    def transcribe_one(entry):
        timed = TimedModel(model, config.decode.overrides())  # per call: its own timing and overrides
        wav = io.BytesIO()
        soundfile.write(wav, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
        wav.seek(0)
        start = time.time()
        segments, info = timed.transcribe(wav, word_timestamps=config.decode.word_timestamps)
        seconds = time.time() - start
        text = " ".join(s.text for s in segments)
        return text, seconds, {**describe, "raw_response": {"segments": [segment_record(s) for s in segments],
                                                            "duration_after_vad": getattr(info, "duration_after_vad", None)}}

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(e) for e in entries]

    return transcribe
