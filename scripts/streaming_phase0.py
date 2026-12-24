"""Phase 0 compatibility checks of docs/streaming-whisper-plan.md (section 2), for one framework and one model.

Run in that framework's environment (scripts/vm_setup_streaming.sh), on the GPU, from the repo folder:
    HF_HUB_OFFLINE=1 python scripts/streaming_phase0.py --framework wl --model ivrit-ai/whisper-large-v3-turbo-ct2 \
        --revision 72ad623a... --clips <dir> --output <json>

<dir> holds he_00..he_11.wav, en_00.wav, monologue.wav and meta.json (references): 12 Hebrew FLEURS test clips,
one English one, and the 12 Hebrew clips joined into one ~2 minute monologue with no pauses.

wl runs all 8 checks through engines/whisperlive_rt_engine.py. wlk and rstt have no adapter yet: they run checks 1
and 2 through the framework's own loader (the compute type it would pick by itself, and the one we ask for) and one
decode, which also shows that a 128-mel model loads and Hebrew comes out. Then the replay check: he_00 (14.5 s), he_03
(the clip whose last word WhisperLive dropped) and the monologue, each streamed headlessly at real time through the
framework's own pipeline, on our float16 model at the pinned revision, with every decode's kwargs logged. It passes if
every clip shows text before its audio ends and a final after the end of stream:
    wlk   TestHarness (the real AudioProcessor, pcm input), LocalAgreement, faster-whisper backend; EOF is b""
    rstt  AudioToTextRecorder, use_microphone=False, enable_realtime_transcription and use_main_model_for_realtime,
          the model as transcription_executor (in-process: no worker pipe); it has no flush, so 2 s of silence follow
          the clip and a final must arrive within the timeout
"""

import argparse
import difflib
import importlib.util
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import soundfile as sf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "engines"))

BIDI = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
HEBREW = re.compile("[\u05d0-\u05ea]")
LATIN = re.compile("[A-Za-z]")


def normalize(text):
    import evaluate_model

    return evaluate_model.HebrewTextNormalizer()(text)


def wer(ref, hyp):
    import jiwer

    ref, hyp = normalize(ref), normalize(hyp)
    return jiwer.wer(ref, hyp) if ref.strip() else float(bool(hyp.strip()))


def load(clips, name):
    audio, sr = sf.read(os.path.join(clips, name), dtype="float32")
    return audio, sr


def model_dir(model, revision):
    from huggingface_hub import snapshot_download

    return snapshot_download(model, revision=revision)  # with HF_HUB_OFFLINE=1: the cache only (check 1)


def offline_decode(fw_model, audio):
    segments, _ = fw_model.transcribe(audio, language="he", beam_size=5, word_timestamps=True)
    segments = list(segments)
    words = [(w.word.strip(), w.start, w.end) for s in segments for w in (s.words or [])]
    return " ".join(s.text.strip() for s in segments), words


def check(results, name, fn):
    start = time.time()
    try:
        out = fn()
        out.setdefault("pass", None)
    except Exception as exc:
        out = {"pass": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=6)}
    out["seconds"] = round(time.time() - start, 1)
    results[name] = out
    print(f"[{name}] pass={out['pass']} {json.dumps({k: v for k, v in out.items() if k != 'trace'}, ensure_ascii=False)[:600]}",
          flush=True)


def word_time_error(stream_words, offline_words):
    """Median |end difference| over words that match in order after normalisation."""
    a = [normalize(w[0]) for w in offline_words]
    b = [normalize(w[0]) for w in stream_words]
    diffs = []
    for block in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            diffs.append(abs(offline_words[block.a + k][2] - stream_words[block.b + k][2]))
    return (float(np.median(diffs)) if diffs else None), len(diffs)


# --- WhisperLive: everything through the engine ------------------------------------------------------------------
def run_wl(args, meta, results):
    import faster_whisper

    os.environ["RT_WHISPER_CONFIG"] = os.path.join(args.workdir, "phase0.yaml")
    with open(os.environ["RT_WHISPER_CONFIG"], "w", encoding="utf-8") as f:
        f.write(f"model: {{revision: {args.revision}}}\n")
    state = {}

    def c1():
        state["dir"] = model_dir(args.model, args.revision)
        spec = importlib.util.spec_from_file_location("wl_engine", os.path.join(REPO, "engines/whisperlive_rt_engine.py"))
        engine = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(engine)
        state["transcribe"] = engine.create_app(model_path=args.model, device="cuda")
        state["offline"] = faster_whisper.WhisperModel(state["dir"], device="cuda", compute_type="float16")
        return {"pass": True, "dir": state["dir"], "hf_offline": os.environ.get("HF_HUB_OFFLINE")}

    check(results, "1_loads_offline_at_revision", c1)
    if not results["1_loads_offline_at_revision"]["pass"]:
        return

    def stream(name, text=""):
        audio, sr = load(args.clips, name)
        out = state["transcribe"]([{"audio": {"array": audio, "sampling_rate": sr}, "text": text}])[0]
        return audio, out

    def c2():
        audio, (text, _, extra) = stream(meta["hebrew"][0]["file"])
        state["first"] = (audio, text, extra)
        return {"pass": extra["compute_type"] == "float16", "effective": extra["compute_type"],
                "model_revision": extra["model_revision"], "upstream": extra["upstream"]}

    check(results, "2_compute_type", c2)

    def c3():
        # Forcing "he" on English speech can still give English text (Whisper does that), so the check is that the
        # framework did force it: no language detection, and the same output as an offline decode forced to "he".
        audio, (text, _, extra) = stream(meta["english"]["file"])
        off_text, _ = offline_decode(state["offline"], audio)
        lang_msgs = [m for m in extra["raw_response"]["backend_messages"] if "language" in m.get("message", {})]
        import jiwer

        distance = jiwer.wer(off_text, text) if off_text.strip() else None
        return {"pass": not lang_msgs and distance is not None and distance <= 0.3, "text": text, "offline_he": off_text,
                "wer_vs_offline_he": None if distance is None else round(distance, 3),
                "hebrew_letters": len(HEBREW.findall(text)), "latin_letters": len(LATIN.findall(text)),
                "bidi_marks": len(BIDI.findall(text)), "language_messages": len(lang_msgs)}

    check(results, "3_language_forced", c3)

    def c4_to_7():
        rows = []
        for m in meta["hebrew"][:5]:
            audio, (text, _, extra) = stream(m["file"], m["text"])
            off_text, off_words = offline_decode(state["offline"], audio)
            words = [(w["w"], w["start"], w["end"]) for e in extra["raw_response"]["events"] if e["type"] == "final"
                     for w in e["words"]]
            rows.append({"file": m["file"], "ref": m["text"], "stream": text, "offline": off_text,
                         "wer_stream": round(wer(m["text"], text), 4), "wer_offline": round(wer(m["text"], off_text), 4),
                         "words": words, "offline_words": off_words, "audio_s": len(audio) / 16000,
                         "latency": {k: extra[k] for k in ("ttft_s", "time_to_first_final_s", "finalize_latency_s",
                                                            "compute_rtf", "call_compute_median_s", "n_calls")}})
        state["rows"] = rows
        return {"pass": True, "rows": len(rows)}

    check(results, "decode_5_clips", c4_to_7)
    rows = state.get("rows", [])
    if not rows:
        return

    def c4():
        ref = " ".join(r["ref"] for r in rows)
        pooled_s, pooled_o = wer(ref, " ".join(r["stream"] for r in rows)), wer(ref, " ".join(r["offline"] for r in rows))
        return {"pass": abs(pooled_s - pooled_o) <= 0.02, "pooled_wer_stream": round(pooled_s, 4),
                "pooled_wer_offline": round(pooled_o, 4),
                "per_clip": [(r["file"], r["wer_stream"], r["wer_offline"]) for r in rows],
                "texts": [(r["stream"], r["offline"]) for r in rows]}

    check(results, "4_stream_vs_offline_wer", c4)

    def c5():
        out, ok = [], True
        for r in rows:
            starts = [w[1] for w in r["words"]]
            monotonic = all(b >= a - 1e-3 for a, b in zip(starts, starts[1:]))
            inside = all(-0.05 <= w[1] <= w[2] <= r["audio_s"] + 0.5 for w in r["words"])
            err, matched = word_time_error(r["words"], r["offline_words"])
            ok &= bool(r["words"]) and monotonic and inside and err is not None and err <= 0.3
            out.append({"file": r["file"], "n_words": len(r["words"]), "monotonic": monotonic, "inside": inside,
                        "median_end_error_s": None if err is None else round(err, 3), "matched": matched})
        return {"pass": ok, "clips": out}

    check(results, "5_word_timestamps", c5)

    def c6():
        problems = []
        for r in rows:
            s, o = r["stream"], r["offline"]
            if BIDI.search(s):
                problems.append((r["file"], "bidi control character"))
            if s.endswith(".") and not o.endswith("."):
                problems.append((r["file"], "period added"))
            for mark in "\u05be\u05f3\u05f4":  # maqaf, geresh, gershayim
                if mark in o and mark not in s:
                    problems.append((r["file"], f"lost {mark!r}"))
        return {"pass": not problems, "problems": problems}

    check(results, "6_hebrew_text_intact", c6)

    def c7():
        missing = []
        for r in rows:
            last = normalize(r["offline"]).split()[-1:] or [""]
            if last[0] not in normalize(r["stream"]).split()[-3:]:
                missing.append((r["file"], last[0], r["stream"][-40:]))
        return {"pass": not missing, "missing_last_word": missing}

    check(results, "7_flush_returns_the_end", c7)

    def c8():
        m = meta["monologue"]
        audio, (text, _, extra) = stream(m["file"], m["text"])
        off_text, _ = offline_decode(state["offline"], audio)
        msgs = extra["raw_response"]["backend_messages"]
        trims = [x for x in msgs if x.get("drop")]
        logs = [x for x in msgs if x.get("log")]
        import jiwer

        out = jiwer.process_words(normalize(m["text"]), normalize(text))
        return {"pass": True, "audio_s": m["s"], "wer_stream": round(wer(m["text"], text), 4),
                "wer_offline": round(wer(m["text"], off_text), 4), "deletions": out.deletions,
                "insertions": out.insertions, "dropped_audio_s": extra["dropped_audio_s"], "trims": trims,
                "warnings": logs[:10], "n_finals": extra["n_finals"], "max_lag_s": extra["max_lag_s"],
                "latency": {k: extra[k] for k in ("ttft_s", "time_to_first_final_s", "finalize_latency_s", "compute_rtf",
                                                   "call_compute_median_s", "call_compute_max_s", "n_calls")},
                "note": "pass = every trim is visible in dropped_audio_s/trims; read the numbers"}

    check(results, "8_long_monologue_no_silent_loss", c8)
    results["_rows"] = [{k: v for k, v in r.items() if k not in ("words", "offline_words")} for r in rows]


# --- Replay: one Hebrew clip at a time through the framework's own streaming pipeline -----------------------------
REPLAY_CLIPS = ("he_00.wav", "he_03.wav", "monologue.wav")
FRAME_S = 0.1


class KwargsSpy:
    """Under TimedModel: logs the kwargs each decode really got (after our overrides)."""

    def __init__(self, model):
        self._model, self.kwargs = model, []

    def __getattr__(self, name):
        return getattr(self._model, name)

    def transcribe(self, audio, **kwargs):
        logged = {k: v for k, v in kwargs.items() if k != "initial_prompt"}
        prompt = kwargs.get("initial_prompt")
        logged["initial_prompt_chars"] = len(prompt) if isinstance(prompt, str) else prompt
        self.kwargs.append(logged)
        return self._model.transcribe(audio, **kwargs)


def timed_model(base):
    from rt_whisper.config import DecodeConfig
    from rt_whisper.model import TimedModel

    spy = KwargsSpy(base)
    return TimedModel(spy, DecodeConfig().overrides()), spy


def reference_text(meta, clip):
    if clip == "monologue.wav":
        return " ".join(m["text"] for m in meta["hebrew"])
    return next(m["text"] for m in meta["hebrew"] if m["file"] == clip)


def replay_summary(clip, meta, audio_s, updates, end_s, final_text, final_s, timed, spy, n_calls, n_kwargs):
    """updates: (wall s since the first frame, text shown) in order. end_s: wall s when the last frame went in."""
    before_end = [t for t, text in updates if text.strip() and t < end_s]
    kwargs = spy.kwargs[n_kwargs:]
    distinct = sorted({json.dumps(k, sort_keys=True, default=str) for k in kwargs})
    ref = reference_text(meta, clip)
    return {
        "clip": clip, "audio_s": round(audio_s, 2), "feed_end_s": round(end_s, 2),
        "first_text_s": round(before_end[0], 2) if before_end else None, "n_updates": len(updates),
        "partial_before_end": bool(before_end), "final_after_eos": bool(final_text.strip()),
        "eos_to_final_s": None if final_s is None else round(final_s - end_s, 2),
        "final_text": final_text, "wer": round(wer(ref, final_text), 4) if final_text.strip() else None,
        "n_decodes": len(timed.calls) - n_calls, "decode_kwargs": [json.loads(d) for d in distinct],
        "overridden": dict(timed.overridden), "compute_type": timed.model.compute_type,
    }


def replay_check(results, meta, run_clip):
    rows = []

    def c():
        for clip in REPLAY_CLIPS:
            rows.append(run_clip(clip))
            print(f"  replay {clip}: " + json.dumps({k: v for k, v in rows[-1].items() if k != "final_text"},
                                                    ensure_ascii=False, default=str)[:500], flush=True)
        return {"pass": all(r["partial_before_end"] and r["final_after_eos"] for r in rows), "clips": rows}

    check(results, "replay_partial_and_final", c)


def wlk_replay(args, meta, results, base):
    import asyncio

    from whisperlivekit.local_agreement.backends import FasterWhisperASR
    from whisperlivekit.test_harness import TestHarness, load_audio_pcm

    timed, spy = timed_model(base)
    FasterWhisperASR.load_model = lambda self, *a, **k: timed  # the engine builds its ASR around our model
    engine_kwargs = dict(model_dir=model_dir(args.model, args.revision), lan="he", backend="faster-whisper",
                         backend_policy="localagreement")
    results["wlk_engine_kwargs"] = engine_kwargs

    async def session(clip):
        pcm = load_audio_pcm(os.path.join(args.clips, clip))
        n_calls, n_kwargs = len(timed.calls), len(spy.kwargs)
        async with TestHarness(**engine_kwargs) as h:
            updates, t0 = [], time.monotonic()
            h.on_update(lambda st: updates.append((time.monotonic() - t0, st.text)))
            await h.feed_pcm(pcm, speed=1.0, chunk_duration=FRAME_S)
            end_s = time.monotonic() - t0
            final = await h.finish(timeout=120)
            final_s = time.monotonic() - t0
            text = final.committed_text if not final.buffer_transcription else final.text
        return replay_summary(clip, meta, len(pcm) / 32000, updates, end_s, text, final_s, timed, spy, n_calls, n_kwargs)

    replay_check(results, meta, lambda clip: asyncio.run(session(clip)))


def rstt_replay(args, meta, results, engine):
    import threading

    from RealtimeSTT import AudioToTextRecorder

    timed, spy = timed_model(engine.model)
    engine.model = timed  # RealtimeSTT's own decode call (FasterWhisperEngine.transcribe), on our model
    settings = dict(model=model_dir(args.model, args.revision), language="he", use_microphone=False, spinner=False,
                    enable_realtime_transcription=True, use_main_model_for_realtime=True,
                    transcription_executor=engine, device="cuda", compute_type="float16", beam_size=5,
                    no_log_file=True)
    results["rstt_recorder_settings"] = {k: (v if k != "transcription_executor" else type(v).__name__)
                                         for k, v in settings.items()}

    def session(clip):
        audio, sr = load(args.clips, clip)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        updates, finals, t0 = [], [], [None]
        n_calls, n_kwargs = len(timed.calls), len(spy.kwargs)

        def on_update(text):
            if t0[0] is not None:
                updates.append((time.monotonic() - t0[0], text))

        recorder = AudioToTextRecorder(on_realtime_transcription_update=on_update, **settings)
        stop = threading.Event()

        def read_finals():
            while not stop.is_set():
                try:
                    text = recorder.text()
                except Exception:  # shutting down
                    return
                if text and text.strip() and t0[0] is not None:
                    finals.append((time.monotonic() - t0[0], text))

        reader = threading.Thread(target=read_finals, daemon=True)
        reader.start()
        frame = int(FRAME_S * sr)
        t0[0] = time.monotonic()
        sent = [0]

        def feed(samples):  # real-time pace, against the clock of the first frame
            for start in range(0, len(samples), frame):
                recorder.feed_audio(samples[start:start + frame].tobytes(), sr)
                sent[0] += 1
                time.sleep(max(0.0, t0[0] + sent[0] * FRAME_S - time.monotonic()))

        feed(pcm)
        end_s = time.monotonic() - t0[0]
        feed(np.zeros(int(2.0 * sr), dtype=np.int16))  # RealtimeSTT ends an utterance on silence only
        deadline = time.monotonic() + 60
        while not any(t >= end_s for t, _ in finals) and time.monotonic() < deadline:
            time.sleep(0.1)
        stop.set()
        recorder.shutdown()
        reader.join(timeout=10)
        text = " ".join(t for _, t in finals)
        out = replay_summary(clip, meta, len(pcm) / sr, updates, end_s, text,
                             next((t for t, _ in finals if t >= end_s), None),
                             timed, spy, n_calls, n_kwargs)
        out["n_finals"] = len(finals)
        out["finals_s"] = [round(t, 2) for t, _ in finals]
        return out

    replay_check(results, meta, session)


# --- WhisperLiveKit and RealtimeSTT: their own loaders ------------------------------------------------------------
def run_loader_checks(args, meta, results, build_auto, build_fp16, decode):
    state = {}

    def c1():
        state["dir"] = model_dir(args.model, args.revision)
        return {"pass": os.path.isfile(os.path.join(state["dir"], "model.bin")), "dir": state["dir"]}

    check(results, "1_loads_offline_at_revision", c1)

    def c2():
        auto = build_auto(state["dir"])
        auto_type = auto.model.compute_type
        del auto
        state["model"] = build_fp16(state["dir"])
        return {"pass": state["model"].model.compute_type == "float16", "framework_default": auto_type,
                "requested_float16": state["model"].model.compute_type}

    check(results, "2_compute_type", c2)

    def c_decode():
        m = meta["hebrew"][0]
        audio, _ = load(args.clips, m["file"])
        text = decode(state["model"], audio)
        return {"pass": len(HEBREW.findall(text)) > 10, "text": text, "ref": m["text"], "wer": round(wer(m["text"], text), 4)}

    check(results, "decode_one_clip", c_decode)
    return state


def run_wlk(args, meta, results):
    from whisperlivekit.local_agreement.backends import FasterWhisperASR
    import faster_whisper

    def auto(d):
        return FasterWhisperASR(lan="he", model_dir=d).model  # upstream's own load: compute_type "auto"

    def fp16(d):
        return faster_whisper.WhisperModel(d, device="cuda", compute_type="float16")

    def decode(model, audio):
        asr = FasterWhisperASR.__new__(FasterWhisperASR)  # upstream's transcribe call, on our model
        asr.model, asr.original_language, asr.transcribe_kargs = model, "he", {}
        return "".join(w.text for w in asr.ts_words(asr.transcribe(audio)))

    state = run_loader_checks(args, meta, results, auto, fp16, decode)
    if "model" in state:
        wlk_replay(args, meta, results, state["model"])


def run_rstt(args, meta, results):
    import RealtimeSTT  # noqa: F401  (checks the import works without PyAudio)
    from RealtimeSTT.transcription_engines.base import TranscriptionEngineConfig
    from RealtimeSTT.transcription_engines.factory import create_transcription_engine

    def engine(d, compute_type):
        return create_transcription_engine("faster_whisper", TranscriptionEngineConfig(
            model=d, device="cuda", compute_type=compute_type, beam_size=5, batch_size=0))

    def unwrap(e):
        return e.model

    def decode(model, audio):
        segments, _ = model.transcribe(audio, language="he", beam_size=5)
        return " ".join(s.text.strip() for s in segments)

    engines = {}

    def fp16(d):
        engines["fp16"] = engine(d, "float16")
        return unwrap(engines["fp16"])

    run_loader_checks(args, meta, results, lambda d: unwrap(engine(d, "default")), fp16, decode)
    if "fp16" in engines:
        rstt_replay(args, meta, results, engines["fp16"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--framework", choices=["wl", "wlk", "rstt"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    args.workdir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(args.workdir, exist_ok=True)
    with open(os.path.join(args.clips, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    results = {"framework": args.framework, "model": args.model, "revision": args.revision}
    {"wl": run_wl, "wlk": run_wlk, "rstt": run_rstt}[args.framework](args, meta, results)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=str)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
