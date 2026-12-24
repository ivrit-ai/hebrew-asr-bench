"""Streaming zipformer2 (sherpa-onnx) run live: audio goes in at real-time pace, the way
github.com/ivrit-ai/live-transcribe runs the same int8 export in the browser.

--model: default thewh1teagle/zipformer2-66m-streaming-he; other layouts in sherpa_onnx_common.py. --device cuda uses
the CUDA execution provider, which needs the CUDA build of sherpa-onnx (README); anything else runs on the CPU.

Each 100 ms chunk is fed as it is due and decoded at once. Greedy search with sherpa's endpoint rules, set here as
live-transcribe sets them; on an endpoint the segment is final and the stream is reset, which keeps encoder state.
An endpoint can fall inside a word: as in live-transcribe, a segment whose first token does not start a word is
joined to the previous one without a space. Once the audio ends, 1.5 s of silence flushes the last chunk.

The ttv20/zipformer2-he-personal streaming exports run as their cards say instead: beam search, no endpoints, 1.6 s of
silence at the end and, for v6, no text until Silero VAD hears speech. Without endpoints nothing is final before the
clip ends, so time_to_first_final_s is about the clip length.

Besides the realtime_common latencies (from the first audio chunk), the local-only figures are:
  token_latency_*_s   for each token, when it first appeared minus when its audio (by sherpa's token timestamp)
                      was fed in
  chunk_compute_*_s   decode time after each chunk that completed an encoder chunk (the model's chunk is longer
                      than 100 ms, so most chunks only buffer audio); compute_rtf is their sum over the clip length
  max_backlog_s       the latest a chunk was fed after it was due, i.e. how far decoding fell behind real time

Environment: SHERPA_ONNX_NUM_THREADS (onnxruntime threads per stream, default 4).
"""

import os
import platform
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy as np
import sherpa_onnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realtime_common as rt  # noqa: E402
import sherpa_onnx_common as common  # noqa: E402

DEFAULT_MODEL = "thewh1teagle/zipformer2-66m-streaming-he"
SAMPLE_RATE = 16_000
CHUNK_MS = 100
# sherpa-onnx's defaults, which live-transcribe's asr.js copies.
ENDPOINT_RULES = {"rule1_min_trailing_silence": 2.4, "rule2_min_trailing_silence": 1.2, "rule3_min_utterance_length": 20.0}


def hardware_name(provider: str, gpu: int) -> str:
    """What the clip ran on, for the leaderboard: the GPU's name, or the CPU model and its core count."""
    if provider == "cuda":
        try:
            out = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            pass
        return f"cuda:{gpu}"
    name = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), name)
    except OSError:
        pass
    return f"{name}, {os.cpu_count()} vCPU"


def join_segments(segments: list[list[str]]) -> str:
    """Join segment tokens; a segment that starts mid-word (no leading space) continues the previous word."""
    text = ""
    for tokens in segments:
        piece = "".join(tokens)
        if text and piece and not piece[0].isspace():
            text += piece
        else:
            text += " " + piece if text else piece
    return " ".join(text.split())


def stats(prefix: str, values: list[float]) -> dict:
    if not values:
        return {f"{prefix}_median_s": None, f"{prefix}_p90_s": None, f"{prefix}_max_s": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_median_s": round(float(np.median(a)), 4),
        f"{prefix}_p90_s": round(float(np.quantile(a, 0.9)), 4),
        f"{prefix}_max_s": round(float(a.max()), 4),
    }


class Session:
    """One clip: feeds chunks, tracks segments, token first-seen times and compute."""

    def __init__(self, recognizer, clock: rt.StreamClock, gate: common.SpeechGate | None = None):
        self.recognizer = recognizer
        self.gate = gate
        if gate:
            gate.reset()
        self.stream = recognizer.create_stream()
        self.clock = clock
        self.segments: list[list[str]] = []
        self.seen = 0  # tokens of the current segment already timed
        self.token_latencies: list[float] = []
        self.compute: list[float] = []

    def decode(self, samples: np.ndarray | None = None) -> None:
        start = time.monotonic()
        if samples is not None:
            if self.gate:
                self.gate.accept(samples)
            self.stream.accept_waveform(SAMPLE_RATE, samples)
        decoded = False
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
            decoded = True
        if decoded:
            self.compute.append(time.monotonic() - start)
        self.update()

    def update(self) -> None:
        if self.gate and not self.gate.open:
            return
        result = self.recognizer.get_result_all(self.stream)
        tokens = list(result.tokens)
        if len(tokens) > self.seen:
            now = time.monotonic()
            audio_start = self.clock.get("audio_start")
            for ts in list(result.timestamps)[self.seen : len(tokens)]:
                self.token_latencies.append(now - (audio_start + result.start_time + ts))
            self.seen = len(tokens)
        if "".join(tokens).strip():
            self.clock.text(is_final=False)

    def end_segment(self) -> None:
        if self.gate and not self.gate.open:
            return
        tokens = list(self.recognizer.get_result_all(self.stream).tokens)
        if "".join(tokens).strip():
            self.segments.append(tokens)
            self.clock.text(is_final=True)
        self.seen = 0


def transcribe_one(recognizer, gate, model: common.Model, entry, device: str, hardware: str, provider: str, num_threads: int):
    pcm = rt.to_pcm16(entry, SAMPLE_RATE)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    chunk = SAMPLE_RATE * CHUNK_MS // 1000
    n_chunks = -(-len(samples) // chunk)
    clock = rt.StreamClock()
    session = Session(recognizer, clock, gate)
    backlog = 0.0

    start_time = time.time()
    first = None
    for n, data in enumerate(rt.paced_chunks(pcm, SAMPLE_RATE, CHUNK_MS, clock)):
        now = time.monotonic()
        first = first if first is not None else now
        backlog = max(backlog, now - (first + n * CHUNK_MS / 1000))
        if n == n_chunks - 1:
            clock.mark("audio_end")  # the last chunk is in; paced_chunks would mark it only after it is decoded
        session.decode(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768)
        if model.endpointing and recognizer.is_endpoint(session.stream):
            session.end_segment()
            recognizer.reset(session.stream)
    if gate:
        gate.accept(np.empty(0, dtype=np.float32), final=True)
    session.stream.accept_waveform(SAMPLE_RATE, np.zeros(round(model.tail_seconds * SAMPLE_RATE), dtype=np.float32))
    session.stream.input_finished()
    session.decode()
    session.end_segment()
    clock.mark("finished")
    transcription_time = time.time() - start_time

    audio_s = len(samples) / SAMPLE_RATE
    extra = {
        "mode": "realtime",
        "device": device,
        "hardware": hardware,
        "provider": provider,
        "num_threads": num_threads,
        "model_revision": model.revision,
        **model.decoding(),
        "tail_seconds": model.tail_seconds,
        "endpointing": model.endpointing,
        "speech_gate": gate is not None,
        **clock.latencies(),
        **stats("token_latency", session.token_latencies),
        **stats("chunk_compute", session.compute),
        "compute_rtf": round(sum(session.compute) / audio_s, 4) if audio_s else None,
        "max_backlog_s": round(backlog, 4),
        "n_segments": len(session.segments),
    }
    return join_segments(session.segments), transcription_time, extra


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device") or "auto"
    num_threads = int(kwargs.get("num_threads") or os.environ.get("SHERPA_ONNX_NUM_THREADS", 4))
    provider = "cuda" if device.startswith("cuda") else "cpu"
    gpu = int(device.split(":")[1]) if provider == "cuda" and ":" in device else 0
    model = common.resolve_model(model_path, "live")
    print(f"Loading sherpa-onnx zipformer2 for real-time: {model.directory} (provider={provider}, threads={num_threads})")

    def build_recognizer():
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            **model.files(),
            model_type="zipformer2",
            num_threads=num_threads,
            provider=provider,
            device=gpu,
            **model.decoding(),
            enable_endpoint_detection=model.endpointing,
            **(ENDPOINT_RULES if model.endpointing else {}),
        )

    def warm_up(recognizer):
        # The first decode is slow (onnxruntime allocations, CUDA kernels); keep it out of the first clip's latency.
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.zeros(int(1.5 * SAMPLE_RATE), dtype=np.float32))
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return recognizer

    def prepare_thread():
        local.recognizer = warm_up(build_recognizer())
        local.gate = common.SpeechGate(model.vad) if model.vad else None

    # One recognizer per worker thread, so --workers N runs N independent live streams.
    local = threading.local()
    prepare_thread()  # also fails fast on a bad model path
    device_label = f"cuda:{gpu}" if provider == "cuda" else "cpu"
    hardware = hardware_name(provider, gpu)

    def transcribe(entries):
        if not hasattr(local, "recognizer"):
            prepare_thread()
        if not isinstance(entries, list):
            entries = [entries]
        return [
            transcribe_one(local.recognizer, local.gate, model, e, device_label, hardware, provider, num_threads)
            for e in entries
        ]

    return transcribe
