"""collabora/WhisperLive, driven in-process: ServeClientFasterWhisper with a stand-in websocket.

Streaming policy (upstream, unchanged): a thread re-decodes all audio since the last commit, back to back, once at
least 1 s is pending. Whisper's closed segments commit; the open last one commits after its text repeats more than
same_output_threshold times. Messages resend the last committed segments plus the open one (completed: false).

What this adapter changes, and why (docs/streaming-whisper-plan.md, sections 1.2 and 6.1):
- The model: create_model is replaced so every session gets the harness-built model (WhisperLive's own vendored
  WhisperModel class, at our compute type and GPU) through a TimedModel. Upstream would pick the compute type itself
  and always use GPU 0.
- Model sharing: like the server's single-model mode, calls are serialised across sessions by one lock, but ours is
  released on an exception (upstream's is not, and one failure would hang every session). backend_options
  serialize_sessions: false lets CTranslate2 queue them instead.
- language "he" and use_vad are always passed; the server default same_output_threshold (10) is used, not the class
  default (7).
- Audio the client trims from its buffer (over 45 s, the oldest 30 s), which upstream doesn't log, is counted here
  as dropped_audio_s when it had not been committed.
"""

import json
import logging
import threading

import numpy as np

from .. import events as ev
from ..config import RunConfig
from ..interface import Capabilities
from ..model import TimedModel, build_model, effective_compute_type, resolve_model_dir, warm_up
from ..provenance import hardware_name, upstream

DEFAULT_OPTIONS = {
    "use_vad": True,
    "vad_parameters": None,  # None = upstream's {"threshold": 0.5}
    "same_output_threshold": 10,  # run_server.py's default; the class default is 7
    "send_last_n_segments": 10,
    "no_speech_thresh": 0.45,
    "avg_logprob_thresh": None,
    "clip_audio": False,
    "serialize_sessions": True,
}


class _Socket:
    """Stands in for the websocket: everything the client sends lands in on_message."""

    def __init__(self, on_message):
        self.on_message = on_message
        self.closed = False

    def send(self, message, *args, **kwargs):
        self.on_message(message)

    def close(self, *args, **kwargs):
        self.closed = True


class _ThreadLogs(logging.Handler):
    """Warnings and errors that WhisperLive logs from one session's threads (it logs to the root logger)."""

    def __init__(self, sink: list, threads: set, clock_s):
        super().__init__(level=logging.WARNING)
        self.sink, self.threads, self.clock_s = sink, threads, clock_s

    def emit(self, record):
        if record.thread in self.threads:
            self.sink.append({"t_s": round(self.clock_s(), 4), "log": record.levelname, "message": record.getMessage()})


class WhisperLiveBackend:
    name = "whisperlive"
    dist_name = "whisper_live"
    capabilities = Capabilities(final_granularity="segment", word_timestamps="all", audio_timestamps=True,
                                revises_finals=False, internal_vad="faster-whisper vad_filter on every decode",
                                shares_model=True)

    def __init__(self):
        self.config: RunConfig | None = None
        self.model = None
        self.options: dict = {}

    def load(self, config: RunConfig) -> None:
        from whisper_live.backend.faster_whisper_backend import ServeClientFasterWhisper
        from whisper_live.transcriber.transcriber_faster_whisper import WhisperModel

        unknown = set(config.backend_options) - set(DEFAULT_OPTIONS)
        if unknown:
            raise ValueError(f"unknown WhisperLive backend_options: {sorted(unknown)}")
        self.config = config
        self.options = {**DEFAULT_OPTIONS, **config.backend_options}
        model_dir, self.revision = resolve_model_dir(config.model)
        self.device, self.device_index = config.model.resolved_device()
        self.model = build_model(WhisperModel, model_dir, config.model)
        self.lock = threading.Lock() if self.options["serialize_sessions"] else None

        class Client(ServeClientFasterWhisper):
            """Gets its model from the harness instead of loading one."""

            def __init__(inner, *args, transcriber, **kwargs):
                inner._injected = transcriber
                super().__init__(*args, **kwargs)

            def create_model(inner, device):
                inner.transcriber = inner._injected

        self.client_cls = Client

    def warm_up(self) -> None:
        warm_up(self.model, self.config.decode.language)

    def describe(self) -> dict:
        model = self.config.model
        return {
            "device": f"{self.device}:{self.device_index}" if self.device == "cuda" else "cpu",
            "hardware": hardware_name(self.device, self.device_index),
            "compute_type": effective_compute_type(self.model) or model.resolved_compute_type(),
            "model_revision": self.revision,
            "upstream": upstream(self.dist_name),
            "final_granularity": self.capabilities.final_granularity,
            "config": json.dumps({**self.config.to_dict(), "backend_options": self.options}, sort_keys=True),
        }

    def open_session(self, session_id: str, config: RunConfig, log: ev.EventLog) -> "WhisperLiveSession":
        return WhisperLiveSession(self, session_id, config, log)


class WhisperLiveSession:
    def __init__(self, backend: WhisperLiveBackend, session_id: str, config: RunConfig, log: ev.EventLog):
        self.log = log
        self.compute = TimedModel(backend.model, config.decode.overrides(), lock=backend.lock)
        self.messages: list[dict] = []  # non-transcript messages and logged warnings, for raw_response
        self.dropped_audio_s = 0.0
        self._seen: dict[str, int] = {}  # committed segment start -> segment id
        self._next_segment = 0
        self._error = None
        threads = {threading.get_ident()}
        self._logs = _ThreadLogs(self.messages, threads, log.now_s)
        logging.getLogger().addHandler(self._logs)

        o = backend.options
        name = config.model.repo.rstrip("/\\")
        if name.endswith("en"):  # upstream forces English for model names ending in "en"
            raise ValueError(f"WhisperLive would force English for a model named {name!r}; rename the dir")
        self.client = backend.client_cls(
            _Socket(self._on_message),
            transcriber=self.compute,
            task="transcribe",
            language=config.decode.language,
            client_uid=session_id,
            model=name,
            initial_prompt=config.decode.initial_prompt,
            vad_parameters=o["vad_parameters"],
            use_vad=o["use_vad"],
            single_model=False,  # the model is shared anyway: every session gets the same one
            send_last_n_segments=o["send_last_n_segments"],
            no_speech_thresh=o["no_speech_thresh"],
            clip_audio=o["clip_audio"],
            same_output_threshold=o["same_output_threshold"],
            word_timestamps=config.decode.word_timestamps,
            avg_logprob_thresh=o["avg_logprob_thresh"],
        )
        if self._error:
            raise RuntimeError(f"WhisperLive refused the session: {self._error}")
        thread = getattr(self.client, "trans_thread", None)
        if thread is not None and thread.ident is not None:
            threads.add(thread.ident)

    # --- audio in ------------------------------------------------------------------------------------------
    def feed(self, pcm: np.ndarray) -> None:
        c = self.client
        before_offset = getattr(c, "frames_offset", 0.0)
        before_committed = getattr(c, "timestamp_offset", 0.0)
        c.add_frames(pcm.astype(np.float32) / 32768.0)
        after_offset = getattr(c, "frames_offset", 0.0)
        if after_offset > before_offset:
            # The buffer passed 45 s and its oldest 30 s went; whatever of it was past the last commit is lost.
            lost = max(0.0, after_offset - max(before_committed, before_offset))
            self.dropped_audio_s += lost
            self.messages.append({"t_s": round(self.log.now_s(), 4), "drop": "buffer_trim",
                                  "trimmed_s": round(after_offset - before_offset, 3), "lost_uncommitted_s": round(lost, 3)})

    def flush(self, timeout_s: float) -> None:
        """End of stream: upstream stops its thread, decodes what is left and completes the open segment."""
        errors = []

        def finish():
            self._logs.threads.add(threading.get_ident())
            try:
                self.client.finish_stream()
                self.client.finalize()
            except Exception as exc:  # re-raised below, in the caller's thread
                errors.append(exc)

        worker = threading.Thread(target=finish, daemon=True)
        worker.start()
        worker.join(timeout_s)
        if worker.is_alive():
            raise TimeoutError(f"WhisperLive did not finish the stream within {timeout_s:.0f}s")
        if errors:
            raise errors[0]

    def reset(self) -> None:
        self.client.request_transcript_reset()

    def close(self) -> None:
        logging.getLogger().removeHandler(self._logs)
        try:
            self.client.cleanup()
        finally:
            thread = getattr(self.client, "trans_thread", None)
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(5)

    # --- messages out --------------------------------------------------------------------------------------
    def _on_message(self, raw) -> None:
        msg = json.loads(raw)
        if "segments" not in msg:
            self.messages.append({"t_s": round(self.log.now_s(), 4), "message": msg})
            if msg.get("status") == "ERROR":
                self._error = msg.get("message")
            return
        processing_s = self.compute.last_call_seconds()
        for seg in msg["segments"]:
            start, end = float(seg["start"]), float(seg["end"])
            words = tuple(
                ev.Word(w["word"].strip(), float(w["start"]), float(w["end"]), w.get("probability"))
                for w in seg.get("words") or ()
            )
            fields = dict(audio_start_s=start, audio_end_s=end, words=words, processing_s=processing_s)
            if seg.get("completed"):
                segment_id = self._seen.get(seg["start"])
                if segment_id is None:  # a new commit; resends of older ones keep their id
                    segment_id = self._seen[seg["start"]] = self._next_segment
                    self._next_segment += 1
                self.log.emit(ev.FINAL, segment_id, seg["text"], **fields)
            else:
                self.log.emit(ev.PARTIAL, self._next_segment, seg["text"], **fields)
