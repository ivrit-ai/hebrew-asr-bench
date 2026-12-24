"""WhisperLive (collabora/WhisperLive) run live on a CTranslate2 Whisper model: audio goes in at real-time pace and
the engine reports what a user of WhisperLive would have seen, and when.

--model: a Hub id or local dir of a CTranslate2 Whisper model (e.g. ivrit-ai/whisper-large-v3-turbo-ct2).
--device: auto | cpu | cuda | cuda:N. The model is built by the harness, not by WhisperLive, and shared by every
session (--workers lanes); see engines/rt_whisper/adapters/whisperlive.py for what is changed from upstream and why.

Settings are the controlled track of docs/streaming-whisper-plan.md: float16 on CUDA (int8 on the CPU), Hebrew
forced, beam 5, no prompt, word timestamps, 100 ms frames. RT_WHISPER_CONFIG may name a YAML file that changes them
(format in engines/rt_whisper/config.py); the resolved settings are in the engine_config column.

Needs WhisperLive installed from git at a pinned commit, in its own environment (scripts/vm_setup_streaming.sh).

Columns, besides the realtime_common latencies (from the first audio byte):
  n_partials / n_finals / n_revisions   events after dropping resends; a revision is a change to committed text
  call_compute_*_s, n_calls, compute_rtf  every transcribe call WhisperLive made, timed by the harness
  max_lag_s            the most audio fed but not yet covered by an event
  dropped_audio_s      uncommitted audio WhisperLive trimmed from its buffer (over 45 s it drops the oldest 30 s)
  open_segments_at_end segments still partial after the flush (should be 0)
The raw response (not published) holds every event, every call and WhisperLive's other messages and warnings.
"""

import os
import sys
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_whisper.adapters.whisperlive import WhisperLiveBackend  # noqa: E402
from rt_whisper.config import load_run_config  # noqa: E402
from rt_whisper.session_runner import run_session  # noqa: E402


def create_app(**kwargs) -> Callable:
    config = load_run_config(kwargs.get("model_path"), kwargs.get("device"))
    backend = WhisperLiveBackend()
    backend.load(config)
    backend.warm_up()
    print(f"WhisperLive real-time: {config.model.repo} rev {backend.revision} on {backend.describe()['device']}")

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [run_session(backend, entry, config) for entry in entries]

    return transcribe
