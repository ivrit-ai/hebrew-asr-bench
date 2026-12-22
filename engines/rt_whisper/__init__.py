"""Shared pieces of the real-time Whisper engines (whisperlive_rt_engine.py and the ones after it).

Loaded by path like realtime_common: an engine adds engines/ to sys.path and imports rt_whisper. The plan, with the
reasons behind every choice here, is docs/streaming-whisper-plan.md.

    config.py          ModelConfig / DecodeConfig / SessionConfig / RunConfig, and the optional YAML that sets them
    interface.py       Capabilities, and the StreamingBackend / StreamingSession protocols
    events.py          the event schema (partial / final / revision), EventLog, transcript reconstruction
    model.py           model download at a pinned revision; TimedModel, which forces decode settings and times calls
    session_runner.py  one dataset entry through one session at real-time pace -> (text, seconds, extra)
    adapters/          one module per framework
"""
