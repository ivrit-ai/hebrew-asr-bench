"""Check that the installed vendor SDKs accept the names and parameters the engines use.

Mocked engine tests can't catch an SDK that renamed or dropped a parameter; these can, without
network or keys. Each test skips if its SDK is not installed (install the `api` group).
"""

import inspect

import pytest


def params(fn):
    return set(inspect.signature(fn).parameters)


def model_fields(cls):
    """Field names of a pydantic model or proto-plus message."""
    if hasattr(cls, "model_fields"):
        return set(cls.model_fields)
    if hasattr(cls, "meta") and hasattr(cls.meta, "fields"):
        return set(cls.meta.fields)
    return set(params(cls))


def test_openai():
    openai = pytest.importorskip("openai")
    from openai.resources.audio.transcriptions import Transcriptions
    from openai.resources.chat.completions import Completions

    transcribe = params(Transcriptions.create)
    assert {"model", "file", "language"} <= transcribe
    chat = params(Completions.create)
    assert {"model", "messages", "modalities", "audio"} <= chat


def test_openai_gpt_transcribe_languages():
    """openai_api_engine passes languages=[...] for gpt-transcribe."""
    pytest.importorskip("openai")
    from openai.resources.audio.transcriptions import Transcriptions

    assert "languages" in params(Transcriptions.create), (
        "this openai SDK has no `languages` parameter; openai_api_engine must send it via extra_body"
    )


def test_google_genai():
    pytest.importorskip("google.genai")
    from google.genai import types

    assert hasattr(types.Part, "from_bytes")
    assert {"data", "mime_type"} <= params(types.Part.from_bytes)
    # Transcription models: the Interactions API, with transcription_config.language_codes.
    from google.genai import Client
    import google.genai.interactions as interactions

    assert hasattr(Client(api_key="x"), "interactions"), "this google-genai has no Interactions API"
    assert {"uri", "data", "mime_type"} <= set(interactions.AudioContentParam.__annotations__)
    assert "language_codes" in interactions.TranscriptionConfigParam.__annotations__
    # Long audio: gemini_engine.py uploads it with the Files API.
    from google.genai.files import Files

    assert {"file", "config"} <= params(Files.upload)
    assert "name" in params(Files.get) and "name" in params(Files.delete)
    assert "mime_type" in model_fields(types.UploadFileConfig)
    assert {"file_uri", "mime_type"} <= params(types.Part.from_uri)
    assert {"PROCESSING", "ACTIVE", "FAILED"} <= {state.name for state in types.FileState}


def test_assemblyai():
    aai = pytest.importorskip("assemblyai")
    sig = params(aai.TranscriptionConfig.__init__)
    assert {"speech_models", "language_code"} <= sig
    assert hasattr(aai.TranscriptStatus, "error")
    assert hasattr(aai.Transcriber, "transcribe")


def test_speechmatics_batch():
    batch = pytest.importorskip("speechmatics.batch")
    for name in ("Client", "FormatType", "JobConfig", "JobType", "TranscriptionConfig"):
        assert hasattr(batch, name), name
    assert hasattr(batch.FormatType, "TXT") and hasattr(batch.FormatType, "JSON")
    assert hasattr(batch.JobType, "TRANSCRIPTION")
    assert {"language", "model"} <= params(batch.TranscriptionConfig)
    assert "language_hints" in params(batch.TranscriptionConfig), "melia-1 needs language_hints"
    assert {"config", "wait", "format_type"} <= params(batch.Client.transcribe)
    assert {"job_id", "format_type"} <= params(batch.Client.get_transcript)
    assert "job" in params(batch.Transcript) and hasattr(batch.Transcript, "transcript_text")
    assert {"id", "duration"} <= params(batch.JobInfo)


def test_elevenlabs():
    pytest.importorskip("elevenlabs")
    from elevenlabs.speech_to_text.client import SpeechToTextClient

    assert {"model_id", "file", "language_code", "tag_audio_events"} <= params(SpeechToTextClient.convert)


def test_deepgram():
    pytest.importorskip("deepgram")
    from deepgram.base_client import BaseClient
    from deepgram.listen.v1.media.client import MediaClient

    assert {"request", "model", "language"} <= params(MediaClient.transcribe_file)
    assert "timeout" in params(BaseClient.__init__)  # DeepgramClient passes **kwargs on to it


def test_soniox():
    pytest.importorskip("soniox")
    from soniox.client import SonioxClient
    from soniox.types import RealtimeSTTConfig

    assert {"model", "audio_format", "sample_rate", "num_channels"} <= model_fields(RealtimeSTTConfig)
    assert SonioxClient is not None


def test_google_cloud_speech_v2():
    pytest.importorskip("google.cloud.speech_v2")
    from google.cloud.speech_v2.types import cloud_speech

    assert {"auto_decoding_config", "language_codes", "model"} <= model_fields(cloud_speech.RecognitionConfig)
    assert {"recognizer", "config", "content"} <= model_fields(cloud_speech.RecognizeRequest)
    assert {"recognizer", "config", "files", "recognition_output_config"} <= model_fields(
        cloud_speech.BatchRecognizeRequest
    )
    assert "inline_response_config" in model_fields(cloud_speech.RecognitionOutputConfig)


def test_sherpa_onnx_online_recognizer():
    """sherpa_onnx_rt_engine passes the endpoint rules and decoding settings by name."""
    sherpa_onnx = pytest.importorskip("sherpa_onnx")

    assert {
        "tokens", "encoder", "decoder", "joiner", "model_type", "num_threads", "provider", "device", "decoding_method",
        "max_active_paths", "enable_endpoint_detection", "rule1_min_trailing_silence", "rule2_min_trailing_silence",
        "rule3_min_utterance_length",
    } <= params(sherpa_onnx.OnlineRecognizer.from_transducer)
    for name in ("create_stream", "is_ready", "decode_stream", "get_result_all", "is_endpoint", "reset"):
        assert hasattr(sherpa_onnx.OnlineRecognizer, name)


def test_sherpa_onnx_offline_recognizer():
    sherpa_onnx = pytest.importorskip("sherpa_onnx")

    assert {
        "tokens", "encoder", "decoder", "joiner", "model_type", "num_threads", "provider", "decoding_method",
        "max_active_paths",
    } <= params(sherpa_onnx.OfflineRecognizer.from_transducer)
    for name in ("create_stream", "decode_stream"):
        assert hasattr(sherpa_onnx.OfflineRecognizer, name)
