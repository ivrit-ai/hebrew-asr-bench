# Real-time Hebrew Whisper: plan for comparing WhisperLiveKit, WhisperLive and RealtimeSTT

Status: plan for review, 2026-12-22. Nothing is implemented yet.

Every claim about the three projects comes from reading their source at the pinned commits below (paths are relative
to each repo). I checked the claims that the design depends on directly against the code; they are marked ✔. Nothing
has been installed or run yet. Phase 0 exists to run the checks that reading alone can't settle.

| Repo | Commit (2026-12) | Version | License |
|---|---|---|---|
| QuentinFuxa/WhisperLiveKit (WLK) | `d2fd9307a39c` (12-22) | Python ≥3.11,<3.14 | Apache-2.0 |
| collabora/WhisperLive (WL) | `eb72694a99bc` (12-20) | 0.11.0 | MIT |
| KoljaB/RealtimeSTT (RSTT) | `0fc5ffbdbc70` (12-20) | 1.2.0 (core/ refactor) | Apache-2.0 (≤1.1.2 was MIT) |

| Model | Revision | Notes |
|---|---|---|
| `ivrit-ai/whisper-large-v3-turbo-ct2` | `72ad623a3794` | CT2, 128 mels, `tokenizer.json`, 6 alignment heads (base model's) |
| `ivrit-ai/whisper-large-v3-ct2` | `e9ed4a4a98d7` | CT2, 128 mels, 10 alignment heads |
| `ivrit-ai/whisper-large-v3-turbo` (PyTorch) | `f33172a8c3c6` | Only needed for SimulStreaming (later) |

---

## 1. Technical comparison

### 1.1 Summary

| | WhisperLiveKit | WhisperLive | RealtimeSTT |
|---|---|---|---|
| Streaming policy | **LocalAgreement-2**: a word commits once two consecutive hypotheses agree on it (`local_agreement/online_asr.py:59-86`). Default policy is SimulStreaming; we must select `localagreement`. | **Re-decode the uncommitted tail** in a busy loop. Commits when Whisper closes a segment, or when the last segment repeats more than `same_output_threshold` (10) times (`backend/base.py:649-721`) ✔ | **Utterance-level**: VAD opens an utterance; the whole utterance is re-transcribed every `realtime_processing_pause` (0.2 s) for partials; the final is a separate decode after end of speech (`core/realtime.py:1531-1572`, `core/lifecycle.py`) |
| Re-decodes old audio? | Yes: the whole buffer (≤15 s, cut at Whisper segment ends) every pass (`online_asr.py:230,259-261`) | Yes: everything since the last commit (≥1 s) every pass (`base.py:367-385`) | Yes: the whole utterance every tick, with no length cap |
| Inference cadence | Back to back, as fast as the GPU allows; optional `asr_coalesce_min_s` (`audio_processor.py:804-823`) | Back to back; waits 0.1 s if <1 s is pending (`base.py:176-180`) | Every 0.2 s from the **start** of the previous pass; back to back if slower |
| Granularity of "final" | **Word** (committed tokens, never revised) | **Segment** (`completed: true`) | **Utterance** (`text()` return) |
| Partial | `buffer_transcription` (unstable tail only) | Last segment with `completed: false` | Full utterance text (str); also a stable/unstable split via `on_realtime_text_stabilization_update` |
| VAD / endpoint | Its own Silero v5 VAC in 512-sample windows; silence is never sent to the ASR; thresholds fixed and not exposed (`silero_vad_iterator.py:195-200`, `audio_processor.py:180-182`). A ≥5 s pause resets the processor. | No VAD gate on the faster-whisper path; uses faster-whisper `vad_filter` per decode (`threshold` 0.5) (`faster_whisper_backend.py:101`, `transcriber_faster_whisper.py:830-834`); no explicit endpointer | WebRTC (mode 3) + Silero (prob > 0.6) to start; WebRTC silence ≥0.6 s to end; durations measured in **wall-clock time** (`core/recording.py:386-476`, `core/voice_activity.py`) |
| Context between segments | Last ~200 chars of committed text as `initial_prompt` + `condition_on_previous_text=True` (`online_asr.py:188-230`, `backends.py:129-137`) ✔ | None: a fresh `transcribe` with only the static `initial_prompt` (`faster_whisper_backend.py:261-269`) ✔ | None: only the static `initial_prompt` |
| Word timestamps | Yes (faster-whisper `word_timestamps=True`, always on); on the stream clock; in-process only, not in the JSON | Yes, opt-in `word_timestamps`; `words[]` in the JSON, on the stream clock (`base.py:613-628`) | Finals only, opt-in; relative to the utterance buffer **including the ~1 s pre-roll** |
| Audio timestamps on events | Yes: lines carry start/end (`H:MM:SS.cc` strings); `caption_display` hook gives `(perf_counter, audio_t)` per event | Yes: segment `start`/`end` (seconds as strings) | No: wall clock only; we have to count samples ourselves |
| Model sharing across sessions | Process-wide `TranscriptionEngine` singleton; one `threading.Lock` around `transcribe` (`core.py:57-90,573-579`) | `single_model` mode: one class-level model and one global lock, **not released on exception** (`faster_whisper_backend.py:259-271`) ✔; otherwise one model per client | One recorder = one model (a thread on Linux, a process on Windows/macOS) plus a second realtime model unless `use_main_model_for_realtime`; can share via `transcription_executor` callables |
| Headless PCM input | `AudioProcessor(pcm_input=True)` + `process_audio(bytes)`; `b""` = end of stream; async (`test_harness.py:506-560`) | `ServeClientFasterWhisper(fake_ws, ...)` + `add_frames(float32)`; `finish_stream()`; results via `ws.send(json)` | `AudioToTextRecorder(use_microphone=False)` + `feed_audio(int16 bytes)`; `text()` blocks per utterance |
| Settings hard-coded upstream | `compute_type="auto"`, `device="auto"`, `beam_size=5`, `condition_on_previous_text=True`, drops segments with `no_speech_prob>0.9` (`backends.py:117-144`) ✔ | `compute_type` auto (fp16 on CUDA), device index 0, beam 5, temperature fallback, `condition_on_previous_text=True` (`faster_whisper_backend.py:13-18,185-190`) | Almost everything configurable; only language, beam, prompt, suppress_tokens, vad_filter, word_timestamps, batch_size reach faster-whisper |
| Audio loss it can cause without error | 15 s with no commit → buffer reset (`online_asr.py:245-253`) ✔; session killed if the queue doesn't drain in 30 s | **>45 s buffer → oldest 30 s dropped even if never committed** (`base.py:342-349`) ✔ | Queue >100 chunks (~3.2 s) → oldest audio dropped (`handle_buffer_overflow`, default on) (`core/recording.py:180-198`) ✔ |
| Decode code | Upstream faster-whisper | **Vendored, modified copy** of faster-whisper (`transcriber/transcriber_faster_whisper.py`) | Upstream faster-whisper; `batch_size=16` by default → `BatchedInferencePipeline` |

### 1.2 Per project: what we must change and what can go wrong

**WhisperLiveKit**
- *Loading:* `model_dir=<CT2 dir or repo id>` goes to `snapshot_download` with no revision pin (`model_paths.py:195-215`). A dir counts as CT2 when it has `model.bin` + `vocabulary.*` and its `config.json` has no `model_type: whisper` (`model_paths.py:35-65`) ✔. The ivrit `-ct2` repos fit that, since their `config.json` has no `model_type`. We will pass a local snapshot at the pinned revision.
- *Changes needed (monkeypatches, no fork):*
  - `FasterWhisperASR.load_model` hard-codes `compute_type="auto"`. With CT2, "auto" may pick int8_float16 on GPUs that support it; Phase 0 logs what it actually picked.
  - `beam_size=5` and `condition_on_previous_text=True` are fixed in `FasterWhisperASR.transcribe`. We keep them for the controlled track and patch them for the optimized one.
  - Pass a local `warmup_file`; otherwise warmup downloads an English JFK clip from GitHub, and a failed warmup is fatal (`warmup.py:13-60`).
- *Singleton:* a second `TranscriptionEngine(...)` with a different config is silently ignored (`core.py:57-90`). So: one process per (model, config), or `reset()`.
- *Docs vs code:*
  - `--no-vad` only sets an unused flag (`parse_args.py:279-283`).
  - VAC thresholds can't be configured; `min_silence` is fixed at 100 ms.
  - `sentence` trimming for `he` falls through to wtpsplit (downloads a model). Keep `segment` trimming.
- *SimulStreaming/AlignAtt:* can't run on CT2 alone. CT2 can only be the encoder; the decoder must be PyTorch (`simul_whisper/backend.py:373-377,504-520`). The alignment heads are looked up by OpenAI model name, so a custom path falls back to all upper-half heads unless `--custom-alignment-heads` is given (`whisper/model.py:357-361`). This is feasible with `ivrit-ai/whisper-large-v3-turbo` (PyTorch), but it is a different decoder from the CT2 comparison. That is why it is a later, experimental track.

**WhisperLive**
- *Loading:* a local CT2 dir loads directly; a repo id goes to `snapshot_download` with no revision (`faster_whisper_backend.py:145-190`). A model string ending in `en` forces English (`:98`), so the local dir name must not end in "en".
- *Changes needed:*
  - Inject our own `WhisperModel` (see §3.3), or patch `create_model`, to control `compute_type` and `device_index`.
  - Wrap the single-model lock in `try/finally`, or avoid `single_model`.
  - Always pass `language="he"` and `use_vad` explicitly: `use_vad` is stored on the shared server object (`server.py:598`).
- *Behaviour that affects results:*
  - The repeat rule adds ~11 extra decodes plus 0.1 s sleeps before a trailing segment commits (`base.py:683-715`) ✔, which delays finals by design.
  - A segment committed by the repeat rule starts at `timestamp_offset`, not at speech onset.
  - `max_connection_time` is 300 s in the CLI but 600 s in `run()` and the README; this only matters in server mode.
  - Large-v3-turbo's `no_speech_prob` is always ~0 (their own comment, `base.py:574-577`), so the 0.45 no-speech filter barely works for turbo. Watch for hallucinations in silence.
- *Uses its own copy of the decoder* (`transcriber_faster_whisper.py`, MIT, modified). Its batched path forces `condition_on_previous_text=False`. Same checkpoint does not mean byte-identical decoding code, so we record it as a confound.

**RealtimeSTT**
- *Loading:* `model` goes straight to `WhisperModel(model_size_or_path=...)` with `device`, `compute_type` and `device_index` (`transcription_engines/faster_whisper_engine.py:45-51`) ✔. It also accepts `transcription_executor` / `realtime_transcription_executor` callables, which replace the model process and pipe entirely. We will use those to give it our shared model.
- *Changes needed:*
  - `language="he"`.
  - `batch_size=0`: the default 16 switches to `BatchedInferencePipeline`, a different decoder.
  - `handle_buffer_overflow=False`.
  - Disable `ensure_sentence_ends_with_period` and the uppercase option: `preprocess_output` adds "." to Hebrew finals, since Hebrew letters count as alphanumeric.
  - `no_log_file=True`.
  - Count samples in `on_recorded_chunk` to get stream positions.
  - It sets the global multiprocessing start method to `spawn`.
- *Known bug to avoid:* with `use_main_model_for_realtime=True`, a realtime request that takes more than 5 s returns None without reading the reply, so a later final can read the stale reply (`core/realtime.py:560-580`) ✔. Our executor path avoids the pipe.
- *Wall-clock endpointing:* any stall in the harness, or a CPU-starved Silero thread, moves utterance boundaries. Pacing must be accurate, and a run must not share the machine with other load.
- *Dependencies:* PyAudio, torch and torchaudio are base requirements even without a microphone (`setup.py:173-184`). `requirements-gpu.txt` pins faster-whisper 1.1.1 and numpy<2, which conflict with `requirements.txt` (1.2.1). `RealtimeSTT_server/stt_server.py` pip-installs packages on import, so never import it.
- *Docstring defaults are wrong* for six parameters (e.g. `post_speech_silence_duration`: docs say 0.2, code is 0.6). We record the effective values from the object, not from the docs.

**Licensing.** All three are permissive (Apache-2.0 / MIT / Apache-2.0), and both models are Apache-2.0. Points to check:
- WLK bundles `simul_whisper/`, adapted from ÚFAL SimulStreaming, with no separate license header. Check the upstream SimulStreaming license before relying on it.
- RSTT's optional Porcupine wake-word engine is proprietary. We don't install it.
- We never redistribute any of this code; we pin and install it.

---

## 2. Model compatibility matrix

Legend: ✔ expected to work from the code · ⚠ works with a patch or caveat · ✖ not possible · ? Phase 0 must test.

| | WLK (LocalAgreement) | WLK (SimulStreaming) | WhisperLive | RealtimeSTT |
|---|---|---|---|---|
| Load turbo-ct2 (local dir at pinned rev) | ✔ (`model_dir`) | ✖ decoder must be PyTorch | ✔ (`-fw` / `model`) | ✔ (`model`) |
| Load large-v3-ct2 | ✔ | ✖ | ✔ | ✔ |
| Forced `he` | ✔ `lan="he"` | ✔ | ✔ `language="he"` (required key) | ✔ `language="he"` |
| Set compute type (fp16 / int8_float16) | ⚠ patch `load_model` (hard-coded auto) | ⚠ same | ⚠ inject model (auto: fp16 on CUDA) | ✔ `compute_type` |
| Set beam size | ⚠ patch (hard-coded 5) | ✔ `--beams` (default 1) | ⚠ patch (library default 5) | ✔ `beam_size`, `beam_size_realtime` |
| Initial / static prompt | ⚠ prompt = committed text; static prompt needs a patch | ✔ `--static-init-prompt` | ✔ `initial_prompt` | ✔ `initial_prompt(_realtime)` |
| VAD settings | ⚠ on/off only (`--no-vac`), thresholds fixed | same | ✔ `vad_parameters` (faster-whisper) | ✔ webrtc/silero sensitivities, silences |
| Word timestamps | ✔ (always) | ⚠ needs correct alignment heads | ✔ opt-in | ⚠ finals only |
| 128-mel input (large-v3 family) | ? faster-whisper reads `preprocessor_config.json` | ? | ? the vendored transcriber must read `feature_size` | ? |
| Fine-tune alignment heads | ? base-model heads in `config.json` | ✖ without `--custom-alignment-heads` | ? | ? |
| Shared model across N sessions | ⚠ singleton + lock | ⚠ no lock | ⚠ global lock (fix the exception path) | ⚠ only via executors |

Phase 0 compatibility tests, per (framework × model). Each must pass before any benchmark run:
1. **Loads at the pinned revision from a local dir**, with no network. Run with `HF_HUB_OFFLINE=1`, so a hidden download fails.
2. **The effective compute type is the requested one.** Read `model.model.compute_type`; the risk is CT2 "auto" picking int8.
3. **Language really is forced.** Feed a clip of English speech: the output must be Hebrew-script transliteration or Hebrew, and no language-detection event may appear.
4. **The streaming final equals the offline transcript on easy audio.** On 5 FLEURS clips, streaming final WER vs offline WER on the same clip may differ by at most 2 points absolute.
5. **Word timestamps are monotonic and inside the clip**, and agree with offline faster-whisper word times within 0.3 s (median).
6. **Hebrew text survives the pipeline:** no added ".", no capitalization changes, no RTL or bidi control characters, and maqaf/geresh preserved.
7. **The end-of-stream flush returns all the text.** The last word of each test clip appears in the final transcript.
8. **The no-silent-loss guards hold.** Run a 120 s monologue with no pauses (a reversim stretch) and assert that every buffer drop, reset or overflow is logged, not silent; see the §8 risks. This checks the WL 45 s trim and the WLK 15 s reset.

---

## 3. Architecture and repository layout

### 3.1 Principles applied
- **Fit the harness that exists; don't build a second one.** `run_bench.py` → `evaluate_model.py` → engine → CSV + `run.json` → `summarize.py` already handles real-time engines: pacing (`realtime_common.paced_chunks`), latency marks (`StreamClock`), speech-onset correction (`speech_start_s`), token latency and compute RTF (`sherpa_onnx_rt_engine.py`). Each framework becomes one `*_rt_engine.py` file, so:
  - leaderboard rows come out separate through the `<engine file>::<model id>` keys in `models.yaml`;
  - raw events go to the unpublished `responses.jsonl.gz` through the `raw_response` mechanism;
  - provenance (dataset revision, model, engine) is recorded as it already is.
- **Keep streaming logic and evaluation apart.** Adapters only turn framework output into `StreamEvent`s. All metrics are computed afterwards from the event logs, never inside an adapter.
- **The harness owns the model.** We construct a `WhisperModel` with the controlled settings and hand that same object to each framework (WLK: patched `load_model`; WL: patched `create_model`; RSTT: `transcription_executor`). This gives three things for free: identical load parameters, one place to time every inference call (GPU-seconds per audio minute, measured the same way for all three), and model sharing across concurrent sessions that we control.
- **Don't fork.** Install each upstream at a pinned commit and apply small, named monkeypatches in the adapter. Each patch has a surface check that fails loudly if upstream renames the function (like `tests/test_sdk_surface.py`).

### 3.2 Layout

```
engines/
  realtime_common.py              (existing) to_pcm16, paced_chunks, StreamClock
  rt_whisper/              shared code, imported by path like realtime_common
    events.py                     StreamEvent, Word, EventLog (JSONL), transcript reconstruction
    interface.py                  StreamingBackend / StreamingSession protocols, Capabilities, configs
    model.py                      load_whisper_model(cfg) -> WhisperModel at a pinned revision; TimedModel proxy
    session_runner.py             feeds one entry through a session at real-time pace; collects events and resource samples
    adapters/
      whisperlivekit.py           LocalAgreement adapter (async loop in its own thread)
      whisperlive.py              ServeClientFasterWhisper + fake websocket
      realtimestt.py              AudioToTextRecorder + executors + sample counter
      patches.py                  every monkeypatch, named, each with a surface check
  whisperlivekit_rt_engine.py     thin create_app(): config -> adapter -> (text, seconds, extra)
  whisperlive_rt_engine.py
  realtimestt_rt_engine.py
  faster_whisper_engine.py        (existing) offline reference; add the same decode settings via env
streaming_bench/                  evaluation only: reads event logs, never imports an adapter
  configs/controlled/*.yaml
  configs/optimized/<backend>/*.yaml
  metrics/{accuracy,latency,stability,efficiency}.py
  align.py                        reference word timings (forced alignment), word matching
  concurrency.py                  N-session ramp, NVML/psutil samplers
  probes/build_probes.py          silence/noise/music probe set, pinned sources
  report.py                       tables and plots for the comparison report
scripts/vm_setup_streaming.sh     three venvs on the GPU VM, pinned
tests/
  test_engines.py                 + test_whisperlivekit_rt / test_whisperlive_rt / test_realtimestt_rt (stubbed upstream modules)
  test_streaming_events.py        transcript reconstruction, revision detection
  test_streaming_metrics.py       latency/stability metrics on synthetic event logs
  test_upstream_surface.py        checks that patched upstream functions exist (runs in each framework venv, not in CI)
```

The thin `*_rt_engine.py` files keep the existing `create_app` contract, so `run_bench.py`, `--workers` (concurrent
sessions in thread mode), resumable partial results and `summarize.py` work unchanged. `streaming_bench/` holds the
metrics that don't fit one CSV row per clip: per-word latency, revision traces and concurrency ramps.

### 3.3 Model sharing and concurrency

`model.py` builds a single `WhisperModel(path, device, device_index, compute_type, num_workers=K)`. CTranslate2
allows K calls to run on the model at once (they queue beyond that). `TimedModel` wraps `transcribe` and records each
call: wall time, audio seconds in, which session and which framework. Each framework's own locking stays in place,
because serialisation is part of what we are comparing. The harness only decides whether N sessions share one model
(default for the efficiency track) or each get their own (only to measure VRAM).

---

## 4. Interface and event schema

### 4.1 Python interface

```python
@dataclass(frozen=True)
class ModelConfig:
    repo: str                      # ivrit-ai/whisper-large-v3-turbo-ct2
    revision: str                  # pinned commit; resolved to a local snapshot dir
    device: str = "cuda:0"
    compute_type: str = "float16"  # float16 | int8_float16 | int8 | float32
    num_workers: int = 1

@dataclass(frozen=True)
class DecodeConfig:                # passed to faster-whisper wherever the framework lets us
    language: str = "he"
    beam_size: int = 5
    initial_prompt: str | None = None
    condition_on_previous_text: bool | None = None   # None = framework default
    temperature: tuple[float, ...] | None = None     # None = faster-whisper default
    word_timestamps: bool = True

@dataclass(frozen=True)
class SessionConfig:
    frame_ms: int = 100            # size of each fed frame; pacing is always real time
    sample_rate: int = 16_000
    backend_options: Mapping[str, Any] = field(default_factory=dict)   # framework-specific, never compared directly

@dataclass(frozen=True)
class Capabilities:
    final_granularity: Literal["word", "segment", "utterance"]
    word_timestamps: Literal["none", "final", "all"]
    audio_timestamps: bool         # do events carry stream-relative audio times?
    revises_finals: bool
    internal_vad: str              # e.g. "silero-vac(fixed)", "fw-vad_filter", "webrtc+silero"
    shares_model: bool

class StreamingBackend(Protocol):
    name: str
    capabilities: Capabilities
    def load(self, model: ModelConfig, decode: DecodeConfig) -> None: ...   # builds or injects the shared model
    def warm_up(self) -> None: ...                                          # bundled local Hebrew clip, never downloaded
    def open_session(self, session_id: str, cfg: SessionConfig,
                     on_event: Callable[[StreamEvent], None]) -> "StreamingSession": ...
    def effective_config(self) -> dict: ...  # every setting as the framework actually holds it, for run.json

class StreamingSession(Protocol):
    def feed(self, pcm: np.ndarray) -> None: ...        # int16 mono 16 kHz; non-blocking; the caller paces
    def flush(self, timeout_s: float = 30.0) -> None: ...  # end of stream; returns once the final events are out
    def reset(self) -> None: ...                         # drop state, keep the model (new utterance stream)
    def close(self) -> None: ...                         # release buffers, threads, VAD; idempotent
```

Adapters convert inside the session:
- **WLK:** a private asyncio loop in a thread; `feed` uses `run_coroutine_threadsafe(process_audio)`; events come from the `FrontData` generator plus `caption_display`.
- **WL:** a fake websocket whose `send()` parses the JSON.
- **RSTT:** a feeder; a `text()` loop thread delivers finals, and callbacks deliver partials.

### 4.2 Event schema

All times are seconds on the session clock: 0 = the first audio byte fed (the same origin as `StreamClock`).

```json
{
  "session_id": "fleurs/1234",
  "seq": 17,
  "type": "partial",              // partial | final | revision
  "segment_id": 3,                // the region this event is about; a partial replaces the last partial of its segment
  "text": "שלום לכולם",           // snapshot of the whole segment, not a delta
  "audio_start_s": 4.12,          // null if the framework doesn't say
  "audio_end_s": 5.80,
  "emitted_s": 6.31,              // monotonic, when the adapter received it
  "audio_fed_s": 6.30,            // how much audio had been fed by then (lag = audio_fed_s - audio_end_s)
  "processing_s": 0.21,           // the inference call that produced it, when known (from TimedModel)
  "words": [{"w": "שלום", "start": 4.12, "end": 4.55, "p": 0.98}],   // [] when not available
  "backend": "whisperlivekit",
  "backend_fields": {}            // raw framework fields (stable/unstable split, completed flag, ...)
}
```

Semantics:
- *partial*: the current guess for an open segment. It replaces the previous partial of the same `segment_id`.
- *final*: the segment is closed and its text is committed.
- *revision*: a change to a segment already finalized. No framework is expected to do this, but the adapter emits one if it sees it (e.g. a WL re-send with different committed text), so we can count it instead of hiding it.

The transcript at any time t is all finals so far + the latest partial of each open segment. Every metric below is
computed from that reconstruction, at word level. That keeps word-, segment- and utterance-level finals comparable.

Mapping per framework:
- **WLK:** new committed tokens → `final` (the segment is the line; words from `ASRToken`); `buffer_transcription` → `partial`.
- **WL:** `completed: true` segments, deduplicated by (start, text) → `final`; the trailing `completed: false` segment → `partial`; times parsed from strings.
- **RSTT:** `on_realtime_transcription_update` → `partial` (with `backend_fields.stable` from the stabilizer event); `text()` → `final`; audio times from our sample counter at `on_recording_start/stop`, minus the pre-roll.

Raw events go into `raw_response`, so they land in `<dataset>.responses.jsonl.gz` (not published). Session ids stay
there, as the rule requires. CSV `extra` keeps only scalar summaries.

---

## 5. Benchmark and metrics

### 5.1 Inputs
- **Short utterances:** fleurs (filtered), common_voice_17 (filtered), saspeech, hebrew_speech_kan.
- **Long, uninterrupted:**
  - eval-d1: ~5 min podcast conversations.
  - reversim: tech podcast.
  - huji_corpus: phone conversations.
  - eval-whatsapp: noisy, everyday conditions.
- **Long-form soak:** 60 min of contiguous audio, rebuilt from the reversim source with a build script that pins the source commit (the `scripts/build_reversim.py` pattern). This checks bounded memory, never accuracy alone.
- **Probes** (`probes/build_probes.py`, pinned and licensed sources): 60 s digital silence, 60 s room tone, 60 s music, and speech–silence–speech with gaps of 2, 5, 10 and 30 s.
- **Dev subset for sweeps:** ~30 min, stratified over the sets above. A full pass over every active set is ~19 h of audio, and real-time replay costs that much wall time per configuration divided by the number of lanes.

The replay reuses `realtime_common.to_pcm16` + `paced_chunks` at real-time speed with configurable `frame_ms`
(controlled: 100 ms). Inputs come from the existing loader, so every framework gets identical bytes. Lanes =
`--workers`. Clips of 10 s or more are used for first-text latency, as `summarize.py` already does.

### 5.2 Offline reference
The existing `faster_whisper_engine.py`, run with the **same `ModelConfig`/`DecodeConfig`** (fp16, beam 5, `he`, word
timestamps, no VAD) on the same sets. It gives:
1. The quality ceiling ("degradation vs offline").
2. Word timings for latency when no reference alignment exists.
3. Offline compute RTF, reported separately from streaming latency.

### 5.3 Metrics

All are computed from the event logs after the run (`streaming_bench/metrics`). Distributions are reported as
median/p90/p95, per dataset and pooled.

**Accuracy**
- WER and CER of the final transcript, with the repo's `HebrewTextNormalizer` (unchanged).
- Δ vs offline: WER(stream) − WER(offline) per clip, plus the share of clips where streaming is worse.
- Streaming-induced errors: errors in the stream final at words that offline got right.
- Missing words: deletions in runs of ≥3 (a lost buffer looks like this).
- Duplicated words: insertions that repeat an adjacent n-gram (n ≤ 5). Boundary duplication is the typical failure of segment and agreement commits.
- Semantic error rate: optional. There is no scorer in the repo today; candidates are an embedding SemDist or an LLM judge. It is reported apart from WER and never replaces it (open question Q3).

**Latency** (wall time on the session clock; audio time = the word's audio position)
- Time to first partial: the existing `ttft_s − speech_start_s` (`speech_to_first_text_s`).
- Word emission latency: when a reference word first appears correctly at its aligned position in a reconstructed transcript, minus the word's audio end time.
- Word stabilization latency: when the word appears in its final form and never changes again, minus its audio end time. Also commit latency: the time the word lands in a final.
- End-of-utterance finalization: for each reference pause ≥ 0.8 s, the time of the final that covers the last word before it, minus that word's end. Also the existing `finalize_latency_s` after end of stream.
- *Reference word timings:* forced alignment of the reference text with an aligner independent of the models under test (MMS CTC aligner; Hebrew needs romanisation). It is validated on 20 clips against the offline word timestamps, with Soniox word timestamps as a third, independent check. Fallback: the offline run's word timestamps. The report says which one was used.

**Stability**
- Revision rate: partial→partial changes that alter already-shown words, per minute of audio.
- Revision magnitude: word edit distance between consecutive snapshots of the same segment, over the words that existed before.
- "Flicker": how many times each word changes before it stabilizes.
- Incorrect finals: final words that are errors where some earlier partial had the correct word (the policy committed too early), plus any `revision` events.
- Hallucinations in silence: words emitted (partial or final) in non-speech regions, per minute. Non-speech regions come from reference alignment plus Silero; the probe set is the clean test.

**Efficiency**
- GPU-seconds of inference per audio minute (from `TimedModel`; the same instrument for all three).
- Compute RTF.
- Peak VRAM and mean/p95 GPU utilisation: an NVML sampler at 10 Hz in the runner.
- CPU % and RSS: psutil, per process.
- Backlog: `audio_fed_s − audio_end_s` of the latest event over time. Report its slope (s/min) and maximum. Also count every drop, reset or overflow the framework logs; these are captured from its logger and are never silent in our logs.
- Maximum sustainable concurrent sessions: ramp N = 1, 2, 4, 8, 16… sessions on one shared model. N is sustainable if the backlog slope stays < 0.05 s/min over 10 min, p95 stabilization latency is within 1.5× of N = 1, and there are no drops or timeouts.

Reports keep **end-to-end streaming latency** (word emission, stabilization, finalization: what a user sees) apart
from **offline RTF** (compute per audio second). They always appear as separate columns.

---

## 6. Experimental design

### 6.1 Controlled track
- **Same for all frameworks:** checkpoint at its pinned revision, local dir, the shared harness-built `WhisperModel`, fp16, `he`, beam 5, no initial prompt, `word_timestamps=True`, the GPU, audio bytes, 100 ms frames, one session per GPU lane.
- **Each framework's own default (the streaming strategy under test):** commit policy, inference cadence, buffer and trim, VAD/VAC, context handling. That is exactly what we want to compare.
- **Forced from upstream defaults, and documented as such:**
  - RSTT `batch_size=0` (otherwise a different decoder), `handle_buffer_overflow=False`, no punctuation or case post-processing.
  - WL `use_vad=True` sent explicitly.
  - WLK `backend_policy=localagreement`, `buffer_trimming=segment`.

  None of these is tuning; they align the decoder or stop silent audio loss.
- **Confounds we can't remove, stated in the report:**
  - WL decodes with its vendored transcriber.
  - WLK conditions on previous text; the other two do not.
  - VAD differs in kind: VAC before the ASR, `vad_filter` inside it, or gating by WebRTC+Silero.

### 6.2 Optimized track

Each framework is swept on the dev subset. For each one we report the Pareto front of (WER, p90 stabilization
latency, GPU-s per audio minute) and pick one point by a fixed rule decided in advance: the lowest WER within 1.2× of
the framework's best p90 latency.

| Knob | WLK | WhisperLive | RealtimeSTT |
|---|---|---|---|
| Inference frequency | `asr_coalesce_min_s` 0 / 0.3 / 0.6 / 1.0 | min pending audio (patch 1 s) 0.5 / 1 / 2 | `realtime_processing_pause` 0.1 / 0.2 / 0.4 / 0.8 |
| Buffer length | `buffer_trimming_sec` 8 / 15 / 25 | `MAX_BUFFER_DURATION_S`/`BUFFER_TRIM_DURATION_S` (patch) | utterance cap via `stop()` (ours) 15 / 30 s |
| Beam | 1 / 5 (patch) | 1 / 5 (patch) | main 5, realtime 1 / 3 / 5 |
| Precision | fp16 / int8_float16 (patch) | fp16 / int8_float16 (inject) | fp16 / int8_float16 |
| VAD | VAC on/off, `vac_chunk_size` | `vad_parameters.threshold` 0.3 / 0.5 / 0.7, `min_silence_duration_ms` | `silero_sensitivity`, `webrtc_sensitivity`, `post_speech_silence_duration` 0.3 / 0.6 / 1.0 |
| Endpointing | `pause_segmentation_seconds` | `same_output_threshold` 3 / 6 / 10 | `early_transcription_on_silence`, `min_length_of_recording` |
| Context | committed-text prompt on/off (patch) | static prompt only | static prompt only |

Not directly comparable across frameworks, reported only within a framework:
- inference frequency (back to back vs fixed tick);
- buffer semantics (sliding window vs since-last-commit vs per-utterance);
- VAD thresholds (different models and placements);
- endpointing (repeat counter vs silence duration vs VAC pause).

Beam, precision and prompt are comparable.

**Conflict with a repo rule:** "Keep vendor sampling settings at their defaults; no per-vendor tuning" (CLAUDE.md).
Optimized-track results therefore never become leaderboard rows. They go only in the comparison report (open question Q1).

---

## 7. Dependencies and deployment

- **Venvs:** three, on Python 3.12 (the intersection: RSTT needs ≥3.11 and <3.13, WLK ≥3.11 and <3.14, WL ≥3.9), plus the existing harness group (`--group test`). They sit outside Dropbox, as the existing ones do: `streaming-wlk`, `streaming-wl`, `streaming-rstt`. A shared group isn't possible: WL pins `faster-whisper==1.2.0` and `transformers<5`; RSTT pins `==1.2.1`, `websockets==16.0` and `scipy==1.17.1`; WLK wants `torch>=2.6`.
- **Controlled pins, identical in all three envs:** `faster-whisper==1.2.1`, `ctranslate2==4.9.4` (the VM's `local` env, which made the leaderboard rows and the offline reference; WLK's lockfile has 4.7.1), `av<19` (already a repo pin). WL is installed with its 1.2.0 pin overridden. This is safe because it decodes through its own vendored transcriber and only imports the model class, but Phase 0 test 4 verifies it.
- **Install each upstream from git at its commit,** not from PyPI. List the extra dependencies explicitly instead of the full `requirements.txt`:
  - RSTT: `--no-deps`, then its runtime needs minus `pvporcupine`, `openwakeword` and PyAudio. PyAudio is imported only for microphones; Phase 0 confirms that import is lazy, and the fallback is `apt install portaudio19-dev`.
  - WL: skip openvino and optimum.
  - WLK: no `sentence_tokenizer` extra; add `onnxruntime` for the ONNX Silero.
- **CUDA:** ctranslate2 4.x needs CUDA 12 cuBLAS + cuDNN 9. Install torch from the cu12x index (cu126/cu128/cu129), so torch's bundled libs match. Record the resolved `pip freeze` of each env in `run.json`.
- **Headless Linux:** the existing GPU VM (L4, asia-east1-a; currently stopped). Add a `scripts/vm_setup_streaming.sh` modelled on `vm_setup_sherpa_rt.sh`. Never import WLK's server, WL's PyAudio client or RSTT's `stt_server`.
- **Pinning:** a `streaming_bench/upstreams.lock` (repo, commit, patch list hash) and `HF_HUB_OFFLINE=1` during runs, with models pre-downloaded at their pinned revisions. The engine records the upstream commits, patch names and effective config in `extra`/`run.json`.
- **Config format:** YAML, one file per run. It holds `model`, `decode` and `session` (dataclasses above), `backend` and `backend_options`. The fully resolved config, defaults included, is written next to the results, so a run can be rebuilt from its output dir alone.

---

## 8. Risks, open questions, mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Silent audio loss: WL 45 s trim, WLK 15 s no-commit reset, RSTT overflow drop | Long-form WER looks worse for the wrong reason, or the loss goes unseen | Phase 0 test 8; turn off RSTT overflow; capture framework logs and count drops as a metric; a deletion-run metric |
| CT2 `compute_type="auto"` picks int8 in WLK/WL | The controlled comparison isn't controlled | Inject the harness-built model; Phase 0 test 2 asserts the effective type |
| Fine-tuned model with base-model alignment heads → poor word times | Word latency is biased; WLK's commit uses word times | Use independent forced alignment for reference timings; compare framework word times against it; report the error |
| Wall-clock endpointing (RSTT) and back-to-back decoding (WLK, WL) make results depend on hardware and load | Not reproducible across machines | One GPU type per comparison; record the GPU; no other load on the VM; repeat each controlled run 3× on the dev subset and report run-to-run spread |
| RSTT pipe desync, WL lock deadlock on exception | Wrong text or hung sessions | Executors (no pipe); patch the WL lock to `try/finally`; per-session watchdog → mark the clip failed, never hang a lane |
| WLK singleton ignores a new config | A sweep silently runs the old config | One process per config (thread mode within it); assert `effective_config()` == requested |
| Upstream moves (all three changed in Dec 2026) | Patches break | Pinned commits; surface checks; patches in one file |
| Real-time replay cost (~19 h of audio per pass) | Slow sweeps | Dev subset for sweeps; multi-lane runs; night runs as with the existing real-time lanes |
| Turbo `no_speech_prob` ≈ 0 | Hallucinations in silence (WL) | Probe set; report, don't tune, in the controlled track |
| Semantic scorer unavailable | Gap in the requested metrics | Optional; SemDist first, if wanted (Q3) |

**Decisions (2026-12-22)**
- **Q1. Leaderboard or report:** controlled-track runs become leaderboard rows (one per framework × model, like the sherpa real-time row). The optimized track appears only in a report, because of the "defaults" rule.
- **Q2. Hardware:** the L4 VM for now. If the concurrency ramp needs a bigger GPU, we ask.
- **Q3. Semantic error rate:** later. It is not part of the first phases.
- **Q4. Model injection:** yes. The harness builds the `WhisperModel` and hands it to each framework.
- **Q5. `ivrit` package streaming:** `engines/ivrit_streaming_engine.py` exists, but it is not a real-time engine. It appends 15 s chunks with no pacing and measures no latency. A paced adapter on the `ivrit` session API (`create_session` / `append` / `flush`) is a later, fourth adapter, after RealtimeSTT.

---

## 9. Phased roadmap and acceptance criteria

Recommended order: **WhisperLive → WhisperLiveKit → RealtimeSTT.**
- **WhisperLive** is the cheapest way to prove the harness end to end. It is synchronous, has an explicit `completed` flag and stream-relative times, and needs a single injection point. Its known failure modes (45 s trim, repeat-rule delay) are good test cases for the metrics.
- **WhisperLiveKit** has the highest expected value: the most principled policy (LocalAgreement), the best timing hooks, and the route to SimulStreaming. Its async loop and singleton are moderate work once the harness exists.
- **RealtimeSTT** is the most invasive: wall-clock VAD, threads, the spawn start method, executors, and our own sample counting. It is the least maintainable, so it goes last, when the metrics are already trusted.

| Phase | Scope | Accepted when |
|---|---|---|
| **0. Compatibility spikes** (1–2 d) | Three venvs on the VM, a ~50-line script per framework, the 8 tests of §2 × 2 models | All 8 pass for each (framework × model), or a failure is documented with its fix; effective configs are recorded; the `pip freeze` of each env is committed |
| **1. Core + offline reference** (2–3 d) | `events.py`, `interface.py`, `model.py` (TimedModel), `session_runner.py`; offline runs with the controlled `DecodeConfig` | Unit tests reconstruct transcripts and detect revisions on synthetic logs; offline turbo WER on the active sets matches the existing leaderboard row within 0.3 points; CI stays green with no GPU |
| **2. WhisperLive adapter** (2 d) | `whisperlive.py`, `whisperlive_rt_engine.py`, test with a stubbed `whisper_live` module, `.env.example`, models.yaml/pricing/README rows | `run_bench.py` completes fleurs + eval-d1 on turbo; no silent drops; the final transcript equals the concatenated `completed` segments; summarize shows a row with latency columns |
| **3. Metrics** (3 d) | Accuracy/latency/stability/efficiency modules; forced alignment + validation; NVML/psutil sampler; probe set | Metrics give hand-computed values on 3 synthetic logs (tests); alignment agrees with offline word times within 0.15 s median on 20 clips; probes are built reproducibly |
| **4. WhisperLiveKit adapter** (2–3 d) | `whisperlivekit.py` (async in a thread), patches + surface checks | Same as phase 2, plus: the effective compute type is fp16; the committed-text prompt is visible in the logs; process-per-config enforced |
| **5. RealtimeSTT adapter** (3 d) | `realtimestt.py`, executors, sample counter, post-processing off | Same as phase 2, plus: utterance audio times within 0.1 s of the reference alignment; no pipe use; behaviour unchanged with `__main__` guard/spawn |
| **6. Controlled track** (wall time: ~2 nights per model) | All active sets × 3 frameworks × 2 models; dev subset 3× for spread | Report with every §5.3 metric; run-to-run spread is reported and smaller than the differences we claim; leaderboard rows if Q1 = yes |
| **7. Efficiency / concurrency** (1–2 d) | Ramp N on a shared model per framework; 60 min soak | Max sustainable N per framework × model × precision; soak shows flat RSS/VRAM (growth < 5% after the first 5 min) and no drops |
| **8. Optimized track** | Sweeps of §6.2 on the dev subset; chosen config on the full sets | Pareto plots per framework; the chosen config and the rule that picked it are both stated; non-comparable knobs are flagged |
| **9. SimulStreaming (experimental, optional)** | WLK SimulStreaming with the ivrit PyTorch decoder + CT2 encoder; alignment heads from `scripts/determine_alignment_heads.py` | Passes Phase 0 tests 3–7 on Hebrew; only then added, labelled as a different decoder (PyTorch, not CT2) |

## 10. Status, 2026-12-22

The [plan doc](https://claude.ai/artifact/Cx6yUNvwfvReJVpXNKrhVV) holds the results; its sections 10-13 are newer than this file.

- **Done:** Phase 0 for all three frameworks, `engines/rt_whisper/`, `engines/whisperlive_rt_engine.py`, the offline reference `engines/whisper_reference_engine.py`, and the replay check in `scripts/streaming_phase0.py`. The replay passes for WhisperLiveKit. RealtimeSTT's VAD never fires on a very quiet clip (he_03, -62 dBFS), so it outputs nothing for it.
- **Offline reference vs leaderboard:** within 0.3 points on every set but hanna, where single clips stuck in repetition loops swing the result (turbo +0.5, large-v3 -6.3). The criterion for that is still open.
- **WhisperLive turbo vs the real-time zipformer**, on the zipformer sweep's 53 clips (10-54 s):

| | WER | First text | Final after the end | Compute per stream |
|---|---|---|---|---|
| Zipformer real-time | 19.8% | 1.33 s | 0.07 s | 6% of one CPU core |
| WhisperLive turbo real-time | 18.5% | 0.91 s | 0.38 s | 85% of the L4 |
| Turbo offline | 15.9% | | | |

- **Next:**
  1. The WhisperLiveKit and RealtimeSTT engines.
  2. A four-way table on the 53 clips.
  3. Stream sweeps.
  4. Full runs, turbo first, one framework at a time, each run alone on the GPU VM.

  These are rows rt-whisperlive-gpu, rt-whisperlivekit-gpu and rt-realtimestt-gpu in the status doc's lanes table.
