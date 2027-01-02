"""Unit tests for every engine, with mocked SDKs and models. No network, no GPU, no API keys.

Each test checks the contract evaluate_model.process_entry relies on (a list of entries in,
a list of (str, float) out, one per entry) and the request parameters that matter for Hebrew.
"""

import io
import json
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest
import torch
import soundfile

from conftest import ENGINES_DIR, assert_contract, fake_librosa, load_engine, make_entry, stub_modules

TWO = [make_entry(1.0), make_entry(0.5, sr=8000)]


def test_every_engine_has_a_test():
    engines = sorted(p.name[: -len("_engine.py")] for p in ENGINES_DIR.glob("*_engine.py"))
    tested = sorted(name[len("test_") :] for name in globals() if name.startswith("test_") and name[5:] in engines)
    assert engines == tested, f"engines without a test: {sorted(set(engines) - set(tested))}"


API_ENGINES = [
    "amazon_transcribe", "assemblyai", "azure_fast_transcription", "deepgram", "elevenlabs", "gemini",
    "google_chirp3", "google_speech", "openai_api", "openai_audio_llm", "runpod_faster_whisper", "soniox",
    "speechmatics", "yoob", "speechmatics_rt", "elevenlabs_rt", "deepgram_rt", "assemblyai_rt", "openai_rt",
]


@pytest.mark.parametrize("name", API_ENGINES)
def test_api_engine_keeps_the_full_response(name):
    """What an API returns can't be fetched again without paying: every API engine must hand it over."""
    assert '"raw_response": ' in (ENGINES_DIR / f"{name}_engine.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", API_ENGINES)
def test_api_engine_loads_dotenv(name):
    """Keys in .env must reach every API engine; a missing load_dotenv() fails only at run time."""
    source = (ENGINES_DIR / f"{name}_engine.py").read_text(encoding="utf-8")
    assert "load_dotenv()" in source


def test_env_example_lists_every_key():
    import re

    keys = set()
    for path in ENGINES_DIR.glob("*_engine.py"):
        keys |= set(re.findall(r'os\.environ(?:\.get\(|\[)"([A-Z0-9_]+)"', path.read_text(encoding="utf-8")))
    keys -= {"SHERPA_ONNX_NUM_THREADS"}  # a tuning knob, not a credential
    keys |= {"SPEECHMATICS_API_KEY", "GEMINI_API_KEY"}  # read by the SDKs themselves
    example = (ENGINES_DIR.parent / ".env.example").read_text(encoding="utf-8")
    listed = set(re.findall(r"^([A-Z0-9_]+)=", example, flags=re.M))
    assert keys <= listed, f"missing from .env.example: {sorted(keys - listed)}"


# --- Commercial APIs -------------------------------------------------------------------------


def test_amazon_transcribe(monkeypatch):
    fakes = {
        **stub_modules("boto3", "requests", "amazon_transcribe.client", "amazon_transcribe.handlers", "amazon_transcribe.model"),
        **fake_librosa(),
    }
    transcribe_client, s3_client = mock.MagicMock(), mock.MagicMock()
    fakes["boto3"].client.side_effect = lambda name: {"transcribe": transcribe_client, "s3": s3_client}[name]
    transcribe_client.get_transcription_job.return_value = {
        "TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED", "Transcript": {"TranscriptFileUri": "https://x"}}
    }
    fakes["requests"].get.return_value.json.return_value = {"results": {"transcripts": [{"transcript": "שלום"}]}}

    _, transcribe = load_engine("amazon_transcribe", fakes, model_path="batch")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    job = transcribe_client.start_transcription_job.call_args.kwargs
    assert job["LanguageCode"] == "he-IL"
    # A clip shorter than 0.5 s is skipped without a call.
    assert_contract(transcribe([make_entry(0.2)]), 1, [""])


def test_assemblyai(monkeypatch):
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "k")
    fakes = stub_modules("assemblyai")
    aai = fakes["assemblyai"]
    aai.TranscriptStatus.error = "error"
    aai.Transcriber.return_value.transcribe.return_value = NS(status="completed", text="שלום", error=None)

    _, transcribe = load_engine("assemblyai", fakes, model_path="universal-2")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert aai.TranscriptionConfig.call_args.kwargs == {"speech_models": ["universal-2"], "language_code": "he"}
    assert aai.settings.api_key == "k"


def test_assemblyai_error_status_raises(monkeypatch):
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "k")
    fakes = stub_modules("assemblyai")
    aai = fakes["assemblyai"]
    aai.TranscriptStatus.error = "error"
    aai.Transcriber.return_value.transcribe.return_value = NS(status="error", text=None, error="bad audio")

    _, transcribe = load_engine("assemblyai", fakes, model_path="universal-2")
    with pytest.raises(RuntimeError, match="bad audio"):
        transcribe([make_entry()])


@pytest.mark.parametrize(
    "model,expected",
    [
        ("fast", {"locales": ["he-IL"]}),
        ("llm-speech", {"locales": ["he-IL"], "enhancedMode": {"enabled": True, "task": "transcribe"}}),
        ("MAI-Transcribe-2.5", {"locales": ["he"], "enhancedMode": {"enabled": True, "model": "MAI-Transcribe-2.5"}}),
    ],
)
def test_azure_fast_transcription(monkeypatch, model, expected):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "k")
    monkeypatch.setenv("AZURE_SPEECH_ENDPOINT", "https://r.cognitiveservices.azure.com/")
    fakes = stub_modules("requests")
    post = fakes["requests"].Session.return_value.post
    post.return_value = NS(status_code=200, json=lambda: {"combinedPhrases": [{"text": "שלום"}, {"text": "עולם"}]})

    _, transcribe = load_engine("azure_fast_transcription", fakes, model_path=model)
    assert_contract(transcribe(TWO), 2, ["שלום עולם"] * 2)
    url = post.call_args.args[0]
    assert url == "https://r.cognitiveservices.azure.com/speechtotext/transcriptions:transcribe?api-version=2025-10-15"
    assert post.call_args.kwargs["headers"] == {"Ocp-Apim-Subscription-Key": "k"}
    assert json.loads(post.call_args.kwargs["files"]["definition"][1]) == expected


def test_azure_http_error_raises(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "k")
    monkeypatch.setenv("AZURE_SPEECH_ENDPOINT", "https://r")
    fakes = stub_modules("requests")
    fakes["requests"].Session.return_value.post.return_value = NS(status_code=401, text="denied")
    _, transcribe = load_engine("azure_fast_transcription", fakes, model_path="fast")
    with pytest.raises(RuntimeError, match="401"):
        transcribe([make_entry()])


def test_azure_unknown_model_rejected(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "k")
    monkeypatch.setenv("AZURE_SPEECH_ENDPOINT", "https://r")
    with pytest.raises(ValueError):
        load_engine("azure_fast_transcription", stub_modules("requests"), model_path="nope")


def test_deepgram(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    fakes = stub_modules("deepgram")
    transcribe_file = fakes["deepgram"].DeepgramClient.return_value.listen.v1.media.transcribe_file
    transcribe_file.return_value = NS(results=NS(channels=[NS(alternatives=[NS(transcript="שלום")])]))

    _, transcribe = load_engine("deepgram", fakes, model_path="nova-3")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert transcribe_file.call_args.kwargs["model"] == "nova-3"
    assert transcribe_file.call_args.kwargs["language"] == "he"
    assert fakes["deepgram"].DeepgramClient.call_args.kwargs["timeout"] == 600


def test_deepgram_retries_rate_limits_and_accepts_no_alternatives(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    fakes = stub_modules("deepgram")
    transcribe_file = fakes["deepgram"].DeepgramClient.return_value.listen.v1.media.transcribe_file
    rate_limited = RuntimeError("rate limited")
    rate_limited.status_code = 429
    transcribe_file.side_effect = [rate_limited, NS(results=NS(channels=[NS(alternatives=[])]))]

    _, transcribe = load_engine("deepgram", fakes, model_path="whisper-large")
    assert_contract(transcribe(TWO[:1]), 1, [""])
    assert transcribe_file.call_count == 2

    unauthorized = RuntimeError("bad key")
    unauthorized.status_code = 401
    transcribe_file.side_effect = unauthorized
    with pytest.raises(RuntimeError, match="bad key"):
        transcribe(TWO[:1])
    assert transcribe_file.call_count == 3


def test_elevenlabs(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    fakes = stub_modules("elevenlabs")
    convert = fakes["elevenlabs"].ElevenLabs.return_value.speech_to_text.convert
    convert.return_value = NS(text="שלום")

    _, transcribe = load_engine("elevenlabs", fakes, model_path="scribe_v3")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert convert.call_args.kwargs["model_id"] == "scribe_v3"
    assert convert.call_args.kwargs["language_code"] == "heb"


def _gemini_fakes(text):
    fakes = stub_modules("google.genai.types")
    client = fakes["google.genai"].Client.return_value
    client.models.generate_content.return_value = NS(text=text)
    client.interactions.create.return_value = NS(output_text=text, model="gemini-transcribe-1")
    return fakes


def test_gemini(monkeypatch):
    fakes = _gemini_fakes("```\nתמלול: “שלום עולם”\n```")
    module, transcribe = load_engine("gemini", fakes, model_path="gemini-3.8-flash@en")
    assert_contract(transcribe(TWO), 2, ["שלום עולם"] * 2)
    call = fakes["google.genai"].Client.return_value.models.generate_content.call_args.kwargs
    assert call["model"] == "gemini-3.8-flash"
    assert call["config"] is None  # vendor default sampling
    assert call["contents"][0] == "Transcribe this audio."
    part_kwargs = fakes["google.genai.types"].Part.from_bytes.call_args.kwargs
    assert part_kwargs["mime_type"] == "audio/wav"
    assert soundfile.info(io.BytesIO(part_kwargs["data"])).samplerate == 8000


def test_gemini_long_audio_goes_through_the_files_api(monkeypatch):
    fakes = _gemini_fakes("שלום")
    client = fakes["google.genai"].Client.return_value
    client.files.upload.return_value = NS(name="files/a", uri="https://x/files/a", mime_type="audio/wav", state=NS(name="PROCESSING"))
    client.files.get.return_value = NS(name="files/a", uri="https://x/files/a", mime_type="audio/wav", state=NS(name="ACTIVE"))
    module, transcribe = load_engine("gemini", fakes, model_path="gemini-transcribe-1")
    monkeypatch.setattr(module, "INLINE_MAX_BYTES", 100)
    monkeypatch.setattr(module, "FILE_POLL_S", 0)
    assert_contract(transcribe([make_entry()]), 1, ["שלום"])
    types = fakes["google.genai.types"]
    assert types.UploadFileConfig.call_args.kwargs == {"mime_type": "audio/wav"}
    audio = client.interactions.create.call_args.kwargs["input"][0]
    assert audio == {"type": "audio", "uri": "https://x/files/a", "mime_type": "audio/wav"}
    client.files.delete.assert_called_once_with(name="files/a")

    # A chat model gets the uploaded file as a Part.
    module, transcribe = load_engine("gemini", fakes, model_path="gemini-3.8-flash@he")
    monkeypatch.setattr(module, "INLINE_MAX_BYTES", 100)
    monkeypatch.setattr(module, "FILE_POLL_S", 0)
    transcribe([make_entry()])
    assert types.Part.from_uri.call_args.kwargs == {"file_uri": "https://x/files/a", "mime_type": "audio/wav"}


def test_gemini_dedicated_transcription_model():
    fakes = _gemini_fakes(" שלום ")
    _, transcribe = load_engine("gemini", fakes, model_path="gemini-transcribe-1")
    assert_contract(transcribe([make_entry()]), 1, ["שלום"])
    genai = fakes["google.genai"]
    assert genai.Client.call_args.kwargs == {"http_options": {"timeout": 900_000, "api_version": "v1beta"}}
    call = genai.Client.return_value.interactions.create.call_args.kwargs
    assert call["model"] == "gemini-transcribe-1"
    assert call["generation_config"] == {"transcription_config": {"language_codes": ["he-IL"]}}
    [audio] = call["input"]  # audio only, no prompt
    assert audio["type"] == "audio" and audio["mime_type"] == "audio/wav" and audio["data"]
    genai.Client.return_value.models.generate_content.assert_not_called()


@pytest.mark.parametrize("variant,n_contents", [("empty", 1), ("en", 2), ("he", 2), ("", 2)])
def test_gemini_prompt_variants(variant, n_contents):
    fakes = _gemini_fakes("שלום")
    model_path = "gemini-3.8-flash" + (f"@{variant}" if variant else "")
    _, transcribe = load_engine("gemini", fakes, model_path=model_path)
    transcribe([make_entry()])
    call = fakes["google.genai"].Client.return_value.models.generate_content.call_args.kwargs
    assert len(call["contents"]) == n_contents


def test_gemini_unknown_variant_rejected():
    with pytest.raises(ValueError, match="variant"):
        load_engine("gemini", _gemini_fakes(""), model_path="gemini-3.8-flash@fr")


@pytest.mark.parametrize(
    "raw,clean",
    [
        ("שלום", "שלום"),
        ("Transcript: שלום", "שלום"),
        ("תמלול: שלום", "שלום"),
        ('"שלום"', "שלום"),
        ("“שלום”", "שלום"),
        ("„שלום”", "שלום"),
        ("“שלום“", "שלום"),
        ("```text\nשלום\n```", "שלום"),
        (None, ""),
        ("צה\"ל", "צה\"ל"),  # gershayim inside a word stays
    ],
)
def test_clean_llm_output(raw, clean):
    for name in ("gemini", "openai_audio_llm"):
        fakes = _gemini_fakes("") if name == "gemini" else stub_modules("openai")
        module, _ = load_engine(name, fakes, model_path=None)
        assert module.clean_llm_output(raw) == clean


def _chirp3_fakes():
    fakes = stub_modules(
        "google.api_core.client_options", "google.cloud.speech_v2.types", "google.cloud.storage"
    )
    fakes["google.cloud.speech_v2.types"].cloud_speech = mock.MagicMock()
    client = fakes["google.cloud.speech_v2"].SpeechClient.return_value
    client.recognize.return_value = NS(results=[NS(alternatives=[NS(transcript=" שלום ")]), NS(alternatives=[])])
    return fakes, client


def test_google_chirp3(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    monkeypatch.delenv("CHIRP3_GCS_BUCKET", raising=False)
    fakes, client = _chirp3_fakes()
    _, transcribe = load_engine("google_chirp3", fakes, model_path="chirp_3")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    endpoint = fakes["google.api_core.client_options"].ClientOptions.call_args.kwargs["api_endpoint"]
    assert endpoint == "eu-speech.googleapis.com"
    cloud_speech = fakes["google.cloud.speech_v2.types"].cloud_speech
    assert cloud_speech.RecognitionConfig.call_args.kwargs["language_codes"] == ["iw-IL"]
    assert cloud_speech.RecognizeRequest.call_args.kwargs["recognizer"] == "projects/proj/locations/eu/recognizers/_"


def test_google_chirp3_long_clip_needs_bucket(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    monkeypatch.delenv("CHIRP3_GCS_BUCKET", raising=False)
    fakes, _ = _chirp3_fakes()
    _, transcribe = load_engine("google_chirp3", fakes, model_path="chirp_3")
    with pytest.raises(RuntimeError, match="CHIRP3_GCS_BUCKET"):
        transcribe([make_entry(56, sr=1000)])


def test_google_chirp3_long_clip_batch(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    monkeypatch.setenv("CHIRP3_GCS_BUCKET", "bkt")
    fakes, client = _chirp3_fakes()
    bucket = fakes["google.cloud.storage"].Client.return_value.bucket.return_value
    bucket.name = "bkt"
    blob = NS(name=None, upload_from_string=mock.MagicMock(), delete=mock.MagicMock())

    def make_blob(name):
        blob.name = name
        return blob

    bucket.blob.side_effect = make_blob

    class AnyUri(dict):
        def __getitem__(self, uri):
            assert uri == f"gs://bkt/{blob.name}"
            return NS(transcript=NS(results=[NS(alternatives=[NS(transcript="ארוך")])]))

    response = client.batch_recognize.return_value.result.return_value = NS(results=AnyUri())
    _, transcribe = load_engine("google_chirp3", fakes, model_path="chirp_3")
    (extra,) = assert_contract(transcribe([make_entry(56, sr=1000)]), 1, ["ארוך"])
    assert extra["raw_response"] is response  # whole, with the per-file metadata and errors
    blob.delete.assert_called_once()
    client.recognize.assert_not_called()


def test_google_speech(monkeypatch):
    monkeypatch.setenv("GOOGLE_SPEECH_GCS_BUCKET", "b")
    fakes = {**stub_modules("google.cloud.speech", "google.cloud.storage"), **fake_librosa()}
    speech = fakes["google.cloud.speech"]
    speech.SpeechClient.return_value.long_running_recognize.return_value.result.return_value = NS(
        results=[NS(alternatives=[NS(transcript="שלום")]), NS(alternatives=[NS(transcript="עולם")])]
    )
    bucket = fakes["google.cloud.storage"].Client.return_value.bucket.return_value
    _, transcribe = load_engine("google_speech", fakes, model_path="default")
    assert_contract(transcribe(TWO), 2, ["שלום עולם"] * 2)
    assert speech.RecognitionConfig.call_args.kwargs["language_code"] == "he-IL"
    wav = bucket.blob.return_value.upload_from_string.call_args.args[0]
    assert soundfile.info(io.BytesIO(wav)).samplerate == 16000
    fakes["google.cloud.storage"].Client.return_value.bucket.assert_called_with("b")


def test_google_speech_needs_bucket(monkeypatch):
    monkeypatch.delenv("GOOGLE_SPEECH_GCS_BUCKET", raising=False)
    monkeypatch.delenv("CHIRP3_GCS_BUCKET", raising=False)
    fakes = {**stub_modules("google.cloud.speech", "google.cloud.storage"), **fake_librosa()}
    with pytest.raises(RuntimeError, match="GOOGLE_SPEECH_GCS_BUCKET"):
        load_engine("google_speech", fakes, model_path="default")


def test_openai_api(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    fakes = {**stub_modules("openai", "pydub")}
    create = fakes["openai"].OpenAI.return_value.audio.transcriptions.create
    create.return_value = NS(text="שלום")

    _, transcribe = load_engine("openai_api", fakes, model_path="whisper-1")
    extras = assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert extras[0] == {"mode": "batch", "usage": None, "raw_response": create.return_value}
    assert create.call_args.kwargs["language"] == "he"
    assert "languages" not in create.call_args.kwargs


def test_openai_api_gpt_transcribe_uses_language_list(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    fakes = stub_modules("openai", "pydub")
    create = fakes["openai"].OpenAI.return_value.audio.transcriptions.create
    create.return_value = NS(text="שלום")
    _, transcribe = load_engine("openai_api", fakes, model_path="gpt-transcribe")
    transcribe([make_entry()])
    assert create.call_args.kwargs["languages"] == ["he"]
    assert "language" not in create.call_args.kwargs


@pytest.mark.parametrize("variant,has_prompt", [("empty", False), ("en", True), ("he", True)])
def test_openai_audio_llm(variant, has_prompt):
    fakes = stub_modules("openai")
    create = fakes["openai"].OpenAI.return_value.chat.completions.create
    usage = mock.MagicMock()
    usage.model_dump.return_value = {"prompt_tokens_details": {"audio_tokens": 120}}
    create.side_effect = lambda **_: NS(
        choices=[NS(message=NS(content=None, audio=NS(transcript="Transcript: שלום", data="QUJD")), finish_reason="stop")],
        usage=usage, model="gpt-audio-1.5-x")

    _, transcribe = load_engine("openai_audio_llm", fakes, model_path=f"gpt-audio-1.5@{variant}")
    extras = assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert json.loads(extras[0]["usage"]) == {"prompt_tokens_details": {"audio_tokens": 120}}
    assert extras[0]["model_version"] == "gpt-audio-1.5-x"
    assert extras[0]["finish_reason"] == "stop"
    assert extras[0]["raw_response"].choices[0].message.audio.data == "", "the audio must not be saved"
    call = create.call_args.kwargs
    assert call["model"] == "gpt-audio-1.5"
    assert call["modalities"] == ["text", "audio"]
    assert {"voice", "format"} == set(call["audio"])
    assert "temperature" not in call
    content = call["messages"][0]["content"]
    assert (content[0]["type"] == "text") == has_prompt
    assert content[-1]["type"] == "input_audio"
    assert content[-1]["input_audio"]["format"] == "wav"


def _openai_with_errors():
    fakes = stub_modules("openai")
    errors = {name: type(name, (Exception,), {}) for name in
              ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")}
    for name, cls in errors.items():
        setattr(fakes["openai"], name, cls)
    return fakes, errors


def test_openai_audio_llm_no_retry_without_credit():
    fakes, errors = _openai_with_errors()
    quota = errors["RateLimitError"]("Error code: 429 - You have no credits remaining.")
    quota.code = "insufficient_quota"
    create = fakes["openai"].OpenAI.return_value.chat.completions.create
    create.side_effect = quota
    module, transcribe = load_engine("openai_audio_llm", fakes, model_path="gpt-audio-1.5@he")
    with pytest.raises(module.QuotaExceeded):
        transcribe([make_entry()])
    assert create.call_count == 1


def test_openai_audio_llm_retries_rate_limits():
    fakes, errors = _openai_with_errors()
    create = fakes["openai"].OpenAI.return_value.chat.completions.create
    create.side_effect = [errors["RateLimitError"]("slow down"), NS(choices=[NS(message=NS(content="שלום"))])]
    _, transcribe = load_engine("openai_audio_llm", fakes, model_path="gpt-audio-1.5@he")
    assert_contract(transcribe([make_entry()]), 1, ["שלום"])
    assert create.call_count == 2


def test_openai_audio_llm_none_content():
    fakes = stub_modules("openai")
    fakes["openai"].OpenAI.return_value.chat.completions.create.return_value = NS(
        choices=[NS(message=NS(content=None))]
    )
    _, transcribe = load_engine("openai_audio_llm", fakes, model_path="gpt-audio-1.5@he")
    assert_contract(transcribe([make_entry()]), 1, [""])


def test_runpod_faster_whisper(monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setenv("RUNPOD_ENDPOINT", "ep")
    fakes = stub_modules("runpod", "pydub")
    run_sync = fakes["runpod"].Endpoint.return_value.run_sync
    run_sync.return_value = [{"result": [{"text": "שלום"}, {"text": "עולם"}]}]
    _, transcribe = load_engine("runpod_faster_whisper", fakes, model_path="ivrit-ai/whisper-large-v3-turbo-ct2")
    assert_contract(transcribe(TWO), 2, ["שלום עולם"] * 2)
    assert run_sync.call_args.args[0]["model"] == "ivrit-ai/whisper-large-v3-turbo-ct2"


def test_soniox(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "k")
    fakes = stub_modules("soniox.client", "soniox.types")
    stt = fakes["soniox.client"].SonioxClient.return_value.stt
    stt.transcribe_and_wait_with_tokens.return_value = NS(tokens=[NS(text="של"), NS(text="ום")])
    _, transcribe = load_engine("soniox", fakes, model_path="stt-async-v4")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert stt.transcribe_and_wait_with_tokens.call_args.kwargs["model"] == "stt-async-v4"
    assert fakes["soniox.types"].CreateTranscriptionConfig.call_args.kwargs == {"language_hints": ["he"]}


def test_soniox_realtime(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "k")
    fakes = stub_modules("soniox.client", "soniox.types")
    session = fakes["soniox.client"].SonioxClient.return_value.realtime.stt.connect.return_value.__enter__.return_value
    sent = []
    session.send_bytes.side_effect = lambda chunks: sent.extend(chunks)

    def events():
        yield NS(error_code=None, tokens=[NS(text="של", is_final=True), NS(text="x", is_final=False)], finished=False)
        yield NS(error_code=None, tokens=[NS(text="ום", is_final=True)], finished=True)

    session.receive_events.side_effect = lambda: events()
    _, transcribe = load_engine("soniox", fakes, model_path="stt-rt-v4")
    (extra,) = assert_contract(transcribe([make_entry(0.3)]), 1, ["שלום"])
    assert extra["mode"] == "realtime"
    assert extra["ttft_s"] is not None and extra["ttft_s"] <= extra["time_to_first_final_s"]
    assert extra["finalize_latency_s"] is not None
    config = fakes["soniox.types"].RealtimeSTTConfig.call_args.kwargs
    assert config["audio_format"] == "pcm_s16le" and config["sample_rate"] == 16000
    assert config["language_hints"] == ["he"]


def test_soniox_realtime_unfinished_session_raises(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "k")
    fakes = stub_modules("soniox.client", "soniox.types")
    session = fakes["soniox.client"].SonioxClient.return_value.realtime.stt.connect.return_value.__enter__.return_value
    session.receive_events.side_effect = lambda: iter([NS(error_code=None, tokens=[], finished=False)])
    _, transcribe = load_engine("soniox", fakes, model_path="stt-rt-v4")
    with pytest.raises(RuntimeError, match="before finishing"):
        transcribe([make_entry(0.1)])


@pytest.mark.parametrize(
    "model,expected",
    [
        ("enhanced", {"language": "he", "model": "enhanced"}),
        ("melia-1", {"language": "multi", "model": "melia-1", "language_hints": ["he"]}),
    ],
)
def test_speechmatics(model, expected):
    fakes = stub_modules("speechmatics.batch")
    batch = fakes["speechmatics.batch"]
    client = batch.Client.return_value
    client.transcribe.return_value = NS(job=NS(id="job-1", duration=1.0), results=[{"content": "שלום"}])
    client.get_transcript.return_value = " שלום \n"  # the scored text is still the server's plain text
    _, transcribe = load_engine("speechmatics", fakes, model_path=model)
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert batch.TranscriptionConfig.call_args.kwargs == expected
    assert client.transcribe.call_args.kwargs["format_type"] == batch.FormatType.JSON
    assert client.transcribe.call_count == 2
    assert client.get_transcript.call_args.args == ("job-1",)
    assert client.get_transcript.call_args.kwargs["format_type"] == batch.FormatType.TXT


def test_speechmatics_failed_text_download_does_not_resubmit():
    fakes = stub_modules("speechmatics.batch")
    client = fakes["speechmatics.batch"].Client.return_value
    client.transcribe.return_value = NS(job=NS(id="job-1", duration=1.0), transcript_text="שלום")
    client.get_transcript.side_effect = RuntimeError("503")
    _, transcribe = load_engine("speechmatics", fakes, model_path="enhanced")
    (extra,) = assert_contract(transcribe([make_entry()]), 1, ["שלום"])
    assert extra["text_source"] == "json"
    assert client.transcribe.call_count == 1  # the job is paid for once


def test_yoob(monkeypatch):
    monkeypatch.setenv("YOOB_API_KEY", "k")
    fakes = stub_modules("openai")
    create = fakes["openai"].OpenAI.return_value.audio.transcriptions.create
    create.return_value = NS(text=" שלום ")
    _, transcribe = load_engine("yoob", fakes, model_path="yoob-asr")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert fakes["openai"].OpenAI.call_args.kwargs["base_url"] == "https://tts-api.yoob.com/v1"
    assert create.call_args.kwargs["language"] == "he"


# --- Local models --------------------------------------------------------------------------------


def test_faster_whisper():
    fakes = stub_modules("faster_whisper")
    model = fakes["faster_whisper"].WhisperModel.return_value
    model.transcribe.return_value = ([NS(text="שלום"), NS(text="עולם")], None)
    _, transcribe = load_engine("faster_whisper", fakes, model_path="m", device="cuda:1")
    assert_contract(transcribe(TWO), 2, ["שלום עולם"] * 2)
    assert fakes["faster_whisper"].WhisperModel.call_args.kwargs == {"device": "cuda", "device_index": 1}
    assert model.transcribe.call_args.kwargs["language"] == "he"


def test_whisper_reference(tmp_path, monkeypatch):
    """Decodes as faster_whisper_engine does (WAV buffer, "he", texts joined), with the controlled settings forced and
    word timestamps kept for the raw response only."""
    monkeypatch.delenv("RT_WHISPER_CONFIG", raising=False)
    fakes = stub_modules("faster_whisper")
    model = fakes["faster_whisper"].WhisperModel.return_value
    model.model = NS(compute_type="float16")
    word = NS(word=" שלום", start=0.0, end=0.4, probability=0.9)
    segments = [NS(text=" שלום", start=0.0, end=0.4, avg_logprob=-0.2, no_speech_prob=0.01, words=[word]),
                NS(text=" עולם", start=0.4, end=0.9, avg_logprob=-0.3, no_speech_prob=0.02, words=[])]
    model.transcribe.return_value = (iter(segments), NS(duration_after_vad=0.9))
    _, transcribe = load_engine("whisper_reference", fakes, model_path=str(tmp_path), device="cuda:1")
    (extra,) = assert_contract(transcribe([make_entry()]), 1, [" שלום  עולם"])  # the same join as faster_whisper_engine
    assert fakes["faster_whisper"].WhisperModel.call_args.kwargs == {
        "device": "cuda", "device_index": 1, "compute_type": "float16", "num_workers": 1}
    args, kwargs = model.transcribe.call_args
    assert isinstance(args[0], io.BytesIO)
    assert kwargs == {"word_timestamps": True, "language": "he", "beam_size": 5}
    assert extra["mode"] == "offline-reference" and extra["compute_type"] == "float16" and extra["device"] == "cuda:1"
    assert extra["raw_response"]["segments"][0]["words"] == [{"w": "שלום", "start": 0.0, "end": 0.4, "p": 0.9}]
    assert "words" not in extra  # word timings are not a published column


def test_faster_whisper_loads_a_hub_subfolder(tmp_path):
    fakes = stub_modules("faster_whisper", "huggingface_hub")
    download = fakes["huggingface_hub"].snapshot_download
    download.return_value = "snap"
    with mock.patch.dict("sys.modules", {"huggingface_hub": fakes["huggingface_hub"]}):
        module, _ = load_engine("faster_whisper", fakes, model_path="owner/repo/ct2", device="cpu")
        loaded = fakes["faster_whisper"].WhisperModel.call_args.args[0]
        assert loaded.replace("\\", "/") == "snap/ct2"
        assert download.call_args.args == ("owner/repo",)
        assert download.call_args.kwargs == {"allow_patterns": "ct2/*"}
        download.reset_mock()
        local = tmp_path / "a" / "b"
        local.mkdir(parents=True)
        for path in ("owner/repo", "large-v3", str(local), local.as_posix(), "/missing/local/model", "./x/y/z"):
            assert module.resolve_model(path) == path
        download.assert_not_called()


def test_ivrit_streaming():
    fakes = stub_modules("ivrit")
    session = fakes["ivrit"].load_model.return_value.create_session.return_value
    session.get_full_text.return_value = "שלום"
    _, transcribe = load_engine("ivrit_streaming", fakes, model_path="m", device="cpu")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    session.flush.assert_called()


@pytest.mark.parametrize("as_tuple", [False, True])
def test_nemo(as_tuple):
    fakes = {**stub_modules("nemo.collections.asr.models"), **fake_librosa()}
    model = fakes["nemo.collections.asr.models"].ASRModel.from_pretrained.return_value
    hyps = [NS(text=" שלום "), "עולם"]
    model.transcribe.return_value = (hyps, hyps) if as_tuple else hyps
    _, transcribe = load_engine("nemo", fakes, model_path="org/parakeet-he", device="cpu")
    assert_contract(transcribe(TWO), 2, ["שלום", "עולם"])
    audios = model.transcribe.call_args.args[0]
    assert [len(a) for a in audios] == [16000, 8000]  # 8 kHz clip resampled to 16 kHz


def test_nemo_retries_a_single_clip_with_sdpa_when_out_of_memory():
    fakes = {**stub_modules("nemo.collections.asr.models"), **fake_librosa()}
    model = fakes["nemo.collections.asr.models"].ASRModel.from_pretrained.return_value
    attention = NS(use_pytorch_sdpa=False)
    model.modules.return_value = [attention, NS()]
    used = []

    def fake_transcribe(audios, **kwargs):
        used.append(attention.use_pytorch_sdpa)
        if not attention.use_pytorch_sdpa:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [NS(text="שלום")]

    model.transcribe.side_effect = fake_transcribe
    _, transcribe = load_engine("nemo", fakes, model_path="org/parakeet-he", device="cpu")
    assert transcribe([make_entry()])[0][0] == "שלום"
    assert used == [False, True]
    assert attention.use_pytorch_sdpa is False  # the next clip starts with the model's own setting

    with pytest.raises(torch.cuda.OutOfMemoryError):  # a batch is left for gpu_eval.py to split
        transcribe([make_entry(), make_entry()])
    assert used == [False, True, False]


def test_nemo_language_prompt_and_pieces():
    fakes = {**stub_modules("nemo.collections.asr.models"), **fake_librosa()}
    model = fakes["nemo.collections.asr.models"].ASRModel.from_pretrained.return_value
    model.transcribe.return_value = [NS(text="שלום"), NS(text="עולם"), NS(text="כן")]
    module, _ = load_engine("nemo", fakes, model_path="org/other", device="cpu")
    settings = {"target_lang": "he-IL", "pieces": True}
    with mock.patch.dict("sys.modules", fakes), mock.patch.dict(module.MODEL_SETTINGS, {"org/prompted": settings}):
        transcribe = module.create_app(model_path="org/prompted", device="cpu")
    extras = assert_contract(transcribe([make_entry(seconds=40), make_entry()]), 2, ["שלום עולם", "כן"])
    assert extras[0] == {**settings, "n_pieces": 2}
    assert model.transcribe.call_args.kwargs["target_lang"] == "he-IL"


def test_nemo_streaming():
    fakes = {
        **stub_modules(
            "nemo.collections.asr.models",
            "nemo.collections.asr.parts.utils.streaming_utils",
            "nemo.collections.asr.parts.submodules.rnnt_decoding",
        ),
        **fake_librosa(),
    }
    model = fakes["nemo.collections.asr.models"].ASRModel.from_pretrained.return_value
    model.encoder.get_initial_cache_state.return_value = (0, 0, 0)
    model.encoder.streaming_cfg.drop_extra_pre_encoded = 2
    model.conformer_stream_step.side_effect = [
        ("p1", [NS(text="שלום")], 1, 1, 1, "h1"),
        ("p2", [NS(text="שלום עולם ")], 2, 2, 2, "h2"),
    ]
    buffer = fakes["nemo.collections.asr.parts.utils.streaming_utils"].CacheAwareStreamingAudioBuffer.return_value
    buffer.__iter__.return_value = iter([(torch.zeros(1, 2), 2), (torch.zeros(1, 2), 2)])
    module, _ = load_engine("nemo", fakes, model_path="org/other", device="cpu")
    settings = {"target_lang": "he-IL", "att_context": [56, 0]}
    with mock.patch.dict("sys.modules", fakes), mock.patch.dict(module.MODEL_SETTINGS, {"org/stream": settings}):
        transcribe = module.create_app(model_path="org/stream", device="cpu")
        assert_contract(transcribe([make_entry()]), 1, ["שלום עולם"])
    model.encoder.set_default_att_context_size.assert_called_once_with(att_context_size=[56, 0])
    model.set_inference_prompt.assert_called_once_with("he-IL")
    first, second = [call.kwargs for call in model.conformer_stream_step.call_args_list]
    assert (first["drop_extra_pre_encoded"], second["drop_extra_pre_encoded"]) == (0, 2)
    assert (second["previous_hypotheses"], second["cache_last_channel"]) == ("h1", 1)


def test_nemo_local_file():
    fakes = {**stub_modules("nemo.collections.asr.models"), **fake_librosa()}
    asr = fakes["nemo.collections.asr.models"].ASRModel
    asr.restore_from.return_value.transcribe.return_value = ["שלום"]
    load_engine("nemo", fakes, model_path="model.nemo", device="cpu")
    asr.restore_from.assert_called_once_with("model.nemo", map_location="cpu")


def test_nemo_checkpoint_in_a_hub_repo():
    fakes = {**stub_modules("nemo.collections.asr.models", "huggingface_hub"), **fake_librosa()}
    fakes["huggingface_hub"].hf_hub_download.return_value = "/cache/v4.nemo"
    with mock.patch.dict("sys.modules", fakes):
        load_engine("nemo", fakes, model_path="org/repo/v4.nemo", device="cpu")
    fakes["huggingface_hub"].hf_hub_download.assert_called_once_with("org/repo", "v4.nemo")
    asr = fakes["nemo.collections.asr.models"].ASRModel
    asr.restore_from.assert_called_once_with("/cache/v4.nemo", map_location="cpu")


def test_qwen_asr():
    fakes = {**stub_modules("qwen_asr.inference.utils"), **fake_librosa()}
    languages = fakes["qwen_asr.inference.utils"].SUPPORTED_LANGUAGES = ["English"]
    model = fakes["qwen_asr"].Qwen3ASRModel.from_pretrained.return_value
    model.transcribe.return_value = [NS(text=" שלום "), NS(text="עולם")]
    _, transcribe = load_engine("qwen_asr", fakes, model_path="OzLabs/Caspi-1.7B", device="cpu")
    assert languages == ["English", "Hebrew"]  # the package refuses languages that are not in its list
    assert fakes["qwen_asr"].Qwen3ASRModel.from_pretrained.call_args.kwargs["max_new_tokens"] >= 4096  # 5-minute clips
    assert_contract(transcribe(TWO), 2, ["שלום", "עולם"])
    call = model.transcribe.call_args.kwargs
    assert call["language"] == "Hebrew"
    assert [(len(array), sr) for array, sr in call["audio"]] == [(16000, 16000), (8000, 16000)]


def test_qwen_asr_in_pieces():
    fakes = {**stub_modules("qwen_asr.inference.utils"), **fake_librosa()}
    fakes["qwen_asr.inference.utils"].SUPPORTED_LANGUAGES = ["Hebrew"]
    pretrained = fakes["qwen_asr"].Qwen3ASRModel.from_pretrained
    pretrained.return_value.transcribe.return_value = [NS(text="שלום"), NS(text=" עולם"), NS(text="כן")]
    _, transcribe = load_engine("qwen_asr", fakes, model_path="OzLabs/Caspi-1.7B+30s", device="cpu")
    assert pretrained.call_args.args == ("OzLabs/Caspi-1.7B",)
    assert "max_new_tokens" not in pretrained.call_args.kwargs  # the default is enough for 30 s, and stops loops
    extras = assert_contract(transcribe([make_entry(seconds=40), make_entry()]), 2, ["שלום עולם", "כן"])
    assert [e["n_pieces"] for e in extras] == [2, 1]
    audio = pretrained.return_value.transcribe.call_args.kwargs["audio"]
    assert all(len(array) <= 30 * 16000 for array, _ in audio)
    assert sum(len(array) for array, _ in audio) == 41 * 16000  # nothing lost


def test_gigaam(tmp_path):
    repo = tmp_path / "abc123"
    repo.mkdir()
    (repo / "longform.py").write_text(
        "import soundfile\n"
        "def transcribe_long(model, path):\n"
        "    audio, sr = soundfile.read(path)\n"
        "    return f' {len(audio)} {sr} '\n"
    )
    fakes = {**stub_modules("gigaam", "huggingface_hub"), **fake_librosa()}
    fakes["huggingface_hub"].snapshot_download.return_value = str(repo)
    _, transcribe = load_engine("gigaam", fakes, model_path="asfberlin/fast-hebrew-asr", device="cpu")
    extras = assert_contract(transcribe(TWO), 2, ["16000 16000", "8000 16000"])
    assert extras[0] == {"model_revision": "abc123"}


def test_vibevoice():
    import numpy as np

    fakes = {**stub_modules("transformers"), **fake_librosa()}
    processor = fakes["transformers"].AutoProcessor.from_pretrained.return_value
    processor.feature_extractor.sampling_rate = 24000
    inputs = processor.apply_transcription_request.return_value.to.return_value
    inputs.keys.return_value = []
    inputs.__getitem__.return_value = np.zeros((2, 3))
    pretrained = fakes["transformers"].VibeVoiceAsrForConditionalGeneration.from_pretrained.return_value
    pretrained.to.return_value.eval.return_value.generate.return_value = np.arange(10).reshape(2, 5)
    processor.decode.return_value = ['assistant\n[{"Start":0,"End":1,"Speaker":0,"Content":"שלום "}]\n', "[]"]
    _, transcribe = load_engine("vibevoice", fakes, model_path="microsoft/VibeVoice-ASR-HF", device="cpu")
    assert_contract(transcribe(TWO), 2, ["שלום", ""])
    assert [len(a) for a in processor.apply_transcription_request.call_args.kwargs["audio"]] == [24000, 12000]
    assert processor.decode.call_args.args[0].tolist() == [[3, 4], [8, 9]]  # without the prompt
    assert processor.decode.call_args.kwargs == {"skip_special_tokens": True}


@pytest.mark.parametrize(
    "output, text",
    [
        ('[{"Start":0,"End":1,"Speaker":0,"Content":"שלום"},{"Start":1,"End":2,"Speaker":1,"Content":"עולם"}]', "שלום עולם"),
        ('[{"Start":0,"End":1,"Content":"[Noise]"},{"Start":1,"End":2}]', "[Noise]"),
        ('[{"Start":0,"End":1,"Speaker":0,"Content":"חיילי צה"ל, ודובר צה"ל"},{"Start":1,"Content":"כן"}]', 'חיילי צה"ל, ודובר צה"ל כן'),
        ('[{"Start":0,"Content":"אמר \\"כן\\" וגם צה"ל","End":1}]', 'אמר "כן" וגם צה"ל'),
        ('[{"Start":0,"End":1,"Speaker":0,"Content":"שלום"},{"Start":1,"End":2,"Speaker":0,"Content":"לה לה לה', "שלום לה לה לה"),
        ('[{"Start":0,"End":1,"Speak', ""),  # never the JSON itself
        ("שלום עולם", "שלום עולם"),
    ],
)
def test_vibevoice_invalid_json(output, text):
    module, _ = load_engine("vibevoice", {**stub_modules("transformers"), **fake_librosa()}, device="cpu")
    assert module.spoken_text(output) == text


def test_precision_override():
    fakes = stub_modules("faster_whisper")
    load_engine("faster_whisper", fakes, model_path="m", device="cuda", precision="fp16")
    assert fakes["faster_whisper"].WhisperModel.call_args.kwargs == {"device": "cuda", "compute_type": "float16"}


@pytest.mark.parametrize("suffix, lookahead", [("", "default"), ("+lookahead13", "13")])
def test_nemotron_asr(suffix, lookahead):
    fakes = stub_modules("transformers")
    processor = fakes["transformers"].AutoProcessor.from_pretrained.return_value
    processor.return_value.to.return_value = {}
    processor.decode.side_effect = [[" שלום "], "עולם", "כן"]  # a list or a string, depending on the processor
    _, transcribe = load_engine("nemotron_asr", fakes, model_path="nvidia/nemotron" + suffix, device="cpu")
    assert fakes["transformers"].AutoModelForRNNT.from_pretrained.call_args.args == ("nvidia/nemotron",)
    assert [c.args for c in processor.set_num_lookahead_tokens.call_args_list] == ([(13,)] if suffix else [])
    extras = assert_contract(transcribe([make_entry(seconds=40), make_entry()]), 2, ["שלום עולם", "כן"])
    assert [e["n_pieces"] for e in extras] == [2, 1]
    assert extras[0]["lookahead"] == lookahead
    assert processor.call_args.kwargs["language"] == "he-IL"


def test_mms():
    fakes = stub_modules("transformers")
    processor = fakes["transformers"].AutoProcessor.from_pretrained.return_value
    processor.return_value.to.return_value = {}
    processor.decode.side_effect = ["שלום", " עולם ", "כן"]
    model = fakes["transformers"].Wav2Vec2ForCTC.from_pretrained
    model.return_value.to.return_value.eval.return_value.return_value = NS(logits=torch.zeros(1, 4, 5))
    _, transcribe = load_engine("mms", fakes, model_path=None, device="cpu")
    extras = assert_contract(transcribe([make_entry(seconds=40), make_entry()]), 2, ["שלום עולם", "כן"])
    assert [e["n_pieces"] for e in extras] == [2, 1]
    assert model.call_args.kwargs["target_lang"] == "heb"


def test_seamless():
    fakes = stub_modules("transformers")
    processor = fakes["transformers"].AutoProcessor.from_pretrained.return_value
    processor.return_value.to.return_value = {}
    processor.decode.side_effect = ["שלום", "עולם", "כן"]
    loaded = fakes["transformers"].SeamlessM4Tv2ForSpeechToText.from_pretrained.return_value
    model = loaded.to.return_value.eval.return_value
    model.generation_config = NS(max_new_tokens=4, max_length=20)
    model.generate.side_effect = [torch.tensor([[2, 5, 3]]), torch.tensor([[2, 5, 6, 7]]), torch.tensor([[2, 3]])]
    _, transcribe = load_engine("seamless", fakes, model_path=None, device="cpu")
    extras = assert_contract(transcribe([make_entry(seconds=40), make_entry()]), 2, ["שלום עולם", "כן"])
    assert extras[0] == {"language": "heb", "n_pieces": 2, "pieces_at_token_limit": 1}
    assert model.generate.call_args.kwargs["tgt_lang"] == "heb"


@pytest.mark.parametrize("card, pieces", [("omniASR_LLM_Unlimited_3B_v2", 1), ("omniASR_CTC_1B_v2", 2)])
def test_omnilingual(card, pieces):
    fakes = stub_modules("omnilingual_asr.models.inference.pipeline", "omnilingual_asr.models.wav2vec2_llama.model")
    pipeline = fakes["omnilingual_asr.models.inference.pipeline"].ASRInferencePipeline.return_value
    pipeline.transcribe.side_effect = lambda paths, lang, batch_size: ["שלום"] * len(paths)
    _, transcribe = load_engine("omnilingual", fakes, model_path=card, device="cpu")
    assert_contract(transcribe([make_entry(seconds=45)]), 1, [" ".join(["שלום"] * pieces)])
    assert pipeline.transcribe.call_args.kwargs["lang"] == ["heb_Hebr"] * pieces


def test_amazon_transcribe_stream_sends_raw_pcm(monkeypatch):
    fakes = {
        **stub_modules("boto3", "requests", "amazon_transcribe.client", "amazon_transcribe.handlers", "amazon_transcribe.model"),
        **fake_librosa(),
    }
    fakes["boto3"].session.Session.return_value.region_name = "eu-west-1"
    module, transcribe = load_engine("amazon_transcribe", fakes, model_path="stream")
    sent = {}

    async def fake_stream(audio_bytes, region):
        sent.update(n=len(audio_bytes), region=region)
        return "שלום", []

    monkeypatch.setattr(module, "process_stream_audio", fake_stream)
    assert_contract(transcribe([make_entry(1.0)]), 1, ["שלום"])
    assert sent == {"n": 16000 * 2, "region": "eu-west-1"}  # 16-bit samples only, no WAV header


def test_amazon_transcribe_stream_keeps_arrival_times():
    import asyncio

    fakes = {
        **stub_modules("boto3", "requests", "amazon_transcribe.client", "amazon_transcribe.handlers", "amazon_transcribe.model"),
        **fake_librosa(),
    }

    class Handler:
        def __init__(self, stream):
            self.stream = stream

        async def handle_events(self):
            await self.stream.started.wait()
            for text, partial in (("של", True), ("שלום", False)):
                result = NS(is_partial=partial, alternatives=[NS(transcript=text)])
                await self.handle_transcript_event(NS(transcript=NS(results=[result])))

    class Stream:
        def __init__(self):
            self.started = asyncio.Event()
            self.output_stream = self.input_stream = self

        async def send_audio_event(self, audio_chunk):
            self.started.set()

        async def end_stream(self):
            pass

    async def start(**kwargs):
        return Stream()

    fakes["amazon_transcribe.handlers"].TranscriptResultStreamHandler = Handler
    fakes["amazon_transcribe.client"].TranscribeStreamingClient.return_value.start_stream_transcription = start
    _, transcribe = load_engine("amazon_transcribe", fakes, model_path="stream")
    (extra,) = assert_contract(transcribe([make_entry(1.0)]), 1, ["שלום"])
    events = extra["raw_response"]
    assert len(events) == 2 and all(e["t_s"] >= 0 for e in events)
    assert events[1]["message"]["results"][0].alternatives[0].transcript == "שלום"


@pytest.mark.parametrize("device", [None, "auto"])
def test_openai_whisper_device(device):
    fakes = stub_modules("whisper", "transformers", "pydub")
    load_engine("openai_whisper", fakes, model_path="large-v3", device=device)
    to = fakes["whisper"].load_model.return_value.to
    if device is None:
        to.assert_not_called()
    else:
        assert to.call_args.args[0] in ("cpu", "cuda")


def test_openai_whisper(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fakes = stub_modules("whisper", "transformers", "pydub")
    exported = []

    def export(path, format):
        exported.append(path)
        open(path, "wb").close()

    fakes["pydub"].AudioSegment.from_file.return_value.export.side_effect = export
    fakes["whisper"].load_model.return_value.transcribe.return_value = {"text": "שלום"}
    _, transcribe = load_engine("openai_whisper", fakes, model_path="large-v3", device=None)
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert len(set(exported)) == 2  # one temp file per call, not a shared "temp.mp3"
    assert list(tmp_path.iterdir()) == []  # nothing left in the working directory
    assert fakes["whisper"].load_model.return_value.transcribe.call_args.kwargs["language"] == "he"


def test_sherpa_onnx_streaming(tmp_path):
    fakes = {**stub_modules("sherpa_onnx", "huggingface_hub"), **fake_librosa()}
    recognizer = fakes["sherpa_onnx"].OnlineRecognizer.from_transducer.return_value
    recognizer.is_ready.return_value = False
    recognizer.get_result.return_value = " שלום "
    _, transcribe = load_engine("sherpa_onnx_streaming", fakes, model_path=str(tmp_path), device="cpu")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    fakes["huggingface_hub"].snapshot_download.assert_not_called()  # local dir used as is


def test_sherpa_onnx_rt(tmp_path):
    """Live decoding: an endpoint inside a word joins the next segment without a space; latency fields filled."""
    fakes = {**stub_modules("sherpa_onnx", "huggingface_hub"), **fake_librosa()}

    class FakeRecognizer:
        # Segment 1 ends mid-word ("שלו"), segment 2 continues it ("ם") and adds a word.
        SEGMENTS = [[" של", "ו"], ["ם", " עולם"]]

        def __init__(self):
            self.fed = self.decoded = 0
            self.segment = 0

        def create_stream(self):
            stream = mock.MagicMock()
            stream.accept_waveform.side_effect = lambda sr, x: setattr(self, "fed", self.fed + 1)
            return stream

        def is_ready(self, stream):
            return self.decoded < self.fed

        def decode_stream(self, stream):
            self.decoded += 1

        def get_result_all(self, stream):
            tokens = self.SEGMENTS[self.segment][: min(self.decoded, 2)] if self.segment < 2 else []
            return mock.Mock(tokens=tokens, timestamps=[0.0, 0.04][: len(tokens)], start_time=0.0)

        def is_endpoint(self, stream):
            return self.segment == 0 and self.decoded >= 3

        def reset(self, stream):
            self.segment += 1
            self.decoded = self.fed = 0

    recognizers = []
    fakes["sherpa_onnx"].OnlineRecognizer.from_transducer.side_effect = lambda **kw: recognizers.append(kw) or FakeRecognizer()
    _, transcribe = load_engine("sherpa_onnx_rt", fakes, model_path=str(tmp_path), device="cpu")
    (extra,) = assert_contract(transcribe([make_entry(seconds=0.5)]), 1, ["שלום עולם"])
    assert extra["mode"] == "realtime" and extra["device"] == "cpu" and extra["n_segments"] == 2
    for key in ("ttft_s", "time_to_first_final_s", "finalize_latency_s", "audio_send_s", "token_latency_median_s",
                "chunk_compute_p90_s", "compute_rtf", "max_backlog_s"):
        assert extra[key] is not None, key
    kw = recognizers[0]
    assert kw["enable_endpoint_detection"] and kw["decoding_method"] == "greedy_search" and kw["provider"] == "cpu"
    assert (kw["rule1_min_trailing_silence"], kw["rule2_min_trailing_silence"], kw["rule3_min_utterance_length"]) == (2.4, 1.2, 20.0)
    fakes["huggingface_hub"].snapshot_download.assert_not_called()


def write_folder_export(folder, chunk=""):
    folder.mkdir(parents=True)
    for part in ("encoder", "decoder", "joiner"):
        (folder / f"{part}-epoch-1-avg-1{chunk}.int8.onnx").write_bytes(b"x")
    (folder / "tokens.txt").write_text("a 0")
    return folder


def write_zip_export(path, mode="live", bad=None, **settings):
    import hashlib
    import zipfile

    cfg = {"mode": mode, "max_active_paths": 16, "tail_seconds": 1.6, "encoder": "encoder-x.onnx",
           "decoder": "decoder-x.onnx", "joiner": "joiner-x.onnx", "tokens": "tokens.txt", **settings}
    files = {cfg[k]: k.encode() for k in ("encoder", "decoder", "joiner", "tokens")}
    files |= {"settings.json": json.dumps(cfg).encode(), "silero_vad.onnx": b"vad", "stream.py": b"raise SystemExit"}
    manifest = "".join(f"{hashlib.sha256(b'?' if n == bad else data).hexdigest()}  {n}\n" for n, data in files.items())
    with zipfile.ZipFile(path, "w") as z:
        for name, data in {**files, "manifest.sha256": manifest.encode()}.items():
            z.writestr(name, data)
    return path


def sherpa_common():
    import sys

    sys.path.insert(0, str(ENGINES_DIR))
    try:
        import sherpa_onnx_common
    finally:
        sys.path.remove(str(ENGINES_DIR))
    return sherpa_onnx_common


def test_sherpa_onnx_offline(tmp_path):
    """The card's settings, and clips over 30 s cut at the quietest point."""
    fakes = {**stub_modules("sherpa_onnx", "huggingface_hub"), **fake_librosa()}
    root = tmp_path / "snapshots" / "abc123"
    write_folder_export(root / "wise85-offline")
    fakes["huggingface_hub"].snapshot_download.return_value = str(root)
    build = fakes["sherpa_onnx"].OfflineRecognizer.from_transducer
    fed = []

    def create_stream():
        stream = mock.MagicMock()
        stream.accept_waveform.side_effect = lambda sr, x: fed.append(x)
        stream.result.text = " שלום "
        return stream

    build.return_value.create_stream.side_effect = create_stream
    _, transcribe = load_engine("sherpa_onnx_offline", fakes, model_path="org/repo/wise85-offline", device="cpu")
    extras = assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert extras[0] == {"model_revision": "abc123", "max_active_paths": 4, "tail_seconds": 0.5, "n_pieces": 1}
    fakes["huggingface_hub"].snapshot_download.assert_called_once_with("org/repo", allow_patterns=["wise85-offline/*"])
    kw = build.call_args.kwargs
    assert kw["decoding_method"] == "modified_beam_search" and kw["model_type"] == "transducer"
    assert kw["encoder"].endswith("encoder-epoch-1-avg-1.int8.onnx") and kw["joiner"].endswith("joiner-epoch-1-avg-1.int8.onnx")
    assert [len(x) for x in fed] == [16000 + 8000, 8000 + 8000]  # 0.5 s of padding

    fed.clear()
    long = make_entry(40.0)
    long["audio"]["array"][20 * 16000 : 21 * 16000] = 0
    (extra,) = assert_contract(transcribe([long]), 1, ["שלום שלום"])
    assert extra["n_pieces"] == 2 and sum(len(x) - 8000 for x in fed) == 40 * 16000
    assert 20 * 16000 <= len(fed[0]) - 8000 <= 21 * 16000


def test_sherpa_onnx_rt_card_settings(tmp_path, monkeypatch):
    """A v6-style zip: beam 16, no endpoints, 1.6 s of silence, and no text until the gate opens."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    fakes = {**stub_modules("sherpa_onnx", "huggingface_hub", "onnxruntime"), **fake_librosa()}
    fed, scores = [], [0.0]
    fakes["onnxruntime"].InferenceSession.return_value.run.side_effect = lambda _, inputs: (
        np.array([[scores[0]]]), inputs["state"])
    recognizer = fakes["sherpa_onnx"].OnlineRecognizer.from_transducer.return_value
    recognizer.is_ready.return_value = False
    recognizer.create_stream.return_value.accept_waveform.side_effect = lambda sr, x: fed.append(len(x))
    recognizer.get_result_all.return_value = NS(tokens=[" שלום"], timestamps=[0.0], start_time=0.0)
    path = write_zip_export(tmp_path / "live.zip")
    _, transcribe = load_engine("sherpa_onnx_rt", fakes, model_path=str(path), device="cpu")
    kw = fakes["sherpa_onnx"].OnlineRecognizer.from_transducer.call_args.kwargs
    assert kw["decoding_method"] == "modified_beam_search" and kw["max_active_paths"] == 16
    assert kw["enable_endpoint_detection"] is False and "rule1_min_trailing_silence" not in kw

    (extra,) = assert_contract(transcribe([make_entry(0.5)]), 1, [""])  # no speech heard
    assert extra["ttft_s"] is None and extra["speech_gate"] is True and extra["endpointing"] is False
    assert fed[-1] == 25600
    scores[0] = 0.9
    (extra,) = assert_contract(transcribe([make_entry(0.5)]), 1, ["שלום"])
    assert extra["ttft_s"] is not None and extra["n_segments"] == 1 and extra["tail_seconds"] == 1.6
    recognizer.is_endpoint.assert_not_called()


def test_sherpa_onnx_common_layouts(tmp_path):
    common = sherpa_common()
    folder = write_folder_export(tmp_path / "wise90-c64", "-chunk-64-left-256")
    model = common.resolve_model(str(folder), "live")
    assert (model.max_active_paths, model.tail_seconds, model.endpointing, model.vad) == (4, 1.6, False, None)
    with pytest.raises(ValueError, match="live export"):
        common.resolve_model(str(folder), "offline")

    cache = str(tmp_path / "cache")
    target = common.extract_zip(str(write_zip_export(tmp_path / "a.zip")), cache)
    assert common.extract_zip(str(tmp_path / "a.zip"), cache) == target
    import os

    assert "stream.py" not in os.listdir(target) and os.listdir(cache) == [os.path.basename(target)]
    with pytest.raises(ValueError, match="checksum"):
        common.extract_zip(str(write_zip_export(tmp_path / "b.zip", bad="encoder-x.onnx")), cache)
    spelled = common.extract_zip(str(write_zip_export(tmp_path / "c.zip", spelling="s.json")), cache)
    with pytest.raises(ValueError, match="spelling"):
        common.resolve_model(spelled, "live")


class FakeModels:
    made = []


def fake_whisper_live(trim_after_s=None):
    """Stand-ins for whisper_live's client and its vendored WhisperModel.

    The client sends what upstream sends: an open segment (completed: false), then commits that resend the earlier
    committed segments. With trim_after_s it drops buffer audio the way add_frames does past 45 s, unlogged.
    """
    import json as _json

    fakes = stub_modules("whisper_live.backend.faster_whisper_backend", "whisper_live.transcriber.transcriber_faster_whisper")
    built = []
    FakeModels.made = []

    class FakeWhisperModel:
        def __init__(self, path, **kwargs):
            built.append({"path": path, **kwargs})
            FakeModels.made.append(self)
            self.calls = []

        def transcribe(self, audio, **kwargs):
            self.calls.append(kwargs)
            return iter([mock.Mock(text="x")]), mock.Mock(language="he")

    def seg(start, end, text, completed, words=None):
        s = {"start": f"{start:.3f}", "end": f"{end:.3f}", "text": text, "completed": completed}
        if words:
            s["words"] = words
        return s

    class FakeClient:
        def __init__(self, websocket, task="transcribe", device=None, language=None, client_uid=None, model="small.en",
                     initial_prompt=None, vad_parameters=None, use_vad=True, single_model=False, send_last_n_segments=10,
                     no_speech_thresh=0.45, clip_audio=False, same_output_threshold=7, cache_path="", translation_queue=None,
                     hotwords=None, diarization=None, word_timestamps=False, avg_logprob_thresh=None):
            self.websocket, self.language, self.kwargs = websocket, language, dict(
                use_vad=use_vad, same_output_threshold=same_output_threshold, word_timestamps=word_timestamps,
                single_model=single_model, model=model)
            self.frames, self.frames_offset, self.timestamp_offset = 0, 0.0, 0.0
            self.create_model("cpu")
            self.trans_thread = None
            websocket.send(_json.dumps({"uid": client_uid, "message": "SERVER_READY", "backend": "faster_whisper"}))

        def add_frames(self, frame):
            assert frame.dtype == np.float32
            self.frames += len(frame)
            if self.frames == 3200:  # 0.2 s in: the first decode, an open segment
                self.transcriber.transcribe(frame, language=self.language, vad_filter=True)
                self.websocket.send(_json.dumps({"uid": "u", "segments": [seg(0, 0.4, " שלום", False)]}))
            if trim_after_s and self.frames / 16000 > trim_after_s and not self.frames_offset:
                self.frames_offset = 0.3  # timestamp_offset is still 0: 0.3 s of uncommitted audio gone

        def finish_stream(self):
            self.transcriber.transcribe(np.zeros(16000, np.float32), language=self.language, vad_filter=True)
            words = [{"word": " שלום", "start": "0.000", "end": "0.400", "probability": 0.9}]
            first = seg(0, 0.4, " שלום", True, words)
            for message in ([first, seg(0.4, 0.9, " עול", False)], [first, seg(0.4, 0.9, " עולם", True)]):
                self.websocket.send(_json.dumps({"uid": "u", "segments": message}))

        def finalize(self):
            pass

        def request_transcript_reset(self):
            pass

        def cleanup(self):
            self.exited = True

    fakes["whisper_live.backend.faster_whisper_backend"].ServeClientFasterWhisper = FakeClient
    fakes["whisper_live.transcriber.transcriber_faster_whisper"].WhisperModel = FakeWhisperModel
    return fakes, built


def test_whisperlive_rt(tmp_path, monkeypatch):
    """Commits are deduplicated across resends, the harness's model is injected, decode settings are forced."""
    monkeypatch.delenv("RT_WHISPER_CONFIG", raising=False)
    fakes, built = fake_whisper_live()
    model_dir = tmp_path / "whisper-large-v3-turbo-ct2"
    model_dir.mkdir()
    _, transcribe = load_engine("whisperlive_rt", fakes, model_path=str(model_dir), device="cpu")
    (extra,) = assert_contract(transcribe([make_entry(seconds=0.5)]), 1, ["שלום עולם"])

    assert built == [{"path": str(model_dir), "device": "cpu", "device_index": 0, "compute_type": "int8", "num_workers": 1}]
    (model,) = FakeModels.made
    assert model.calls[0] == {"language": "he", "beam_size": 1}  # the warm-up
    assert model.calls[1] == {"language": "he", "vad_filter": True, "beam_size": 5}  # beam forced by the harness
    assert extra["mode"] == "realtime" and extra["backend"] == "whisperlive" and extra["device"] == "cpu"
    assert (extra["n_partials"], extra["n_finals"], extra["n_revisions"]) == (2, 2, 0)
    assert extra["open_segments_at_end"] == 0 and extra["dropped_audio_s"] == 0
    assert extra["n_calls"] == 2 and extra["compute_rtf"] is not None
    assert extra["decode_overridden"] is None  # WhisperLive already sent language "he"
    for key in ("ttft_s", "time_to_first_final_s", "finalize_latency_s", "audio_send_s", "call_compute_p90_s", "max_lag_s"):
        assert extra[key] is not None, key
    config = json.loads(extra["config"])
    assert config["decode"]["beam_size"] == 5 and config["backend_options"]["same_output_threshold"] == 10

    raw = extra["raw_response"]
    assert [e["type"] for e in raw["events"]] == ["partial", "final", "partial", "final"]
    assert [e["segment_id"] for e in raw["events"]] == [0, 0, 1, 1]
    assert raw["events"][1]["words"] == [{"w": "שלום", "start": 0.0, "end": 0.4, "p": 0.9}]
    assert raw["backend_messages"][0]["message"]["message"] == "SERVER_READY"
    assert len(raw["calls"]) == 2


def test_whisperlive_rt_forces_decode_settings_and_counts_trims(tmp_path, monkeypatch):
    monkeypatch.delenv("RT_WHISPER_CONFIG", raising=False)
    fakes, _ = fake_whisper_live(trim_after_s=0.3)
    model_dir = tmp_path / "model-ct2"
    model_dir.mkdir()
    _, transcribe = load_engine("whisperlive_rt", fakes, model_path=str(model_dir), device="cpu")
    (extra,) = assert_contract(transcribe([make_entry(seconds=0.5)]), 1, ["שלום עולם"])
    assert extra["dropped_audio_s"] == 0.3
    assert any(m.get("drop") == "buffer_trim" for m in extra["raw_response"]["backend_messages"])


def test_whisperlive_rt_refuses_model_names_ending_in_en(tmp_path, monkeypatch):
    monkeypatch.delenv("RT_WHISPER_CONFIG", raising=False)
    fakes, _ = fake_whisper_live()
    model_dir = tmp_path / "whisper-small-en"
    model_dir.mkdir()
    _, transcribe = load_engine("whisperlive_rt", fakes, model_path=str(model_dir), device="cpu")
    with pytest.raises(ValueError, match="force English"):
        transcribe([make_entry(seconds=0.2)])


def test_sherpa_onnx_rt_join_segments():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("sherpa_rt_join", ENGINES_DIR / "sherpa_onnx_rt_engine.py")
    m = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stub_modules("sherpa_onnx", "huggingface_hub")):
        spec.loader.exec_module(m)
    assert m.join_segments([[" וה", "פ"], ["עולות", " שמ"], [" אז"]]) == "והפעולות שמ אז"
    assert m.join_segments([]) == ""


@pytest.mark.parametrize("device,expected", [("auto", None), ("cpu", "cpu")])
def test_transformers(device, expected):
    fakes = {**stub_modules("transformers"), **fake_librosa()}
    tf = fakes["transformers"]
    model = tf.WhisperForConditionalGeneration.from_pretrained.return_value
    tf.WhisperProcessor.from_pretrained.return_value.batch_decode.return_value = ["שלום"]
    _, transcribe = load_engine("transformers", fakes, model_path="ivrit-ai/whisper", device=device)
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    (target,) = model.to.call_args.args
    assert target != "auto"  # "auto" is not a torch device
    if expected:
        assert target == expected
    assert model.generate.call_args.kwargs["language"] == "he"


def test_transformers_pipeline():
    fakes = {**stub_modules("transformers"), **fake_librosa()}
    asr = fakes["transformers"].pipeline.return_value
    asr.feature_extractor.sampling_rate = 16000
    asr.side_effect = lambda inputs, batch_size: [{"text": f" t{i} "} for i in range(len(inputs))]
    _, transcribe = load_engine("transformers_pipeline", fakes, model_path="org/m", device="cpu")
    assert_contract(transcribe(TWO), 2, ["t0", "t1"])
    inputs = asr.call_args.args[0]
    # Resampled here: the pipeline needs torchaudio for that, which the hf-new group does not install.
    assert [(i["sampling_rate"], len(i["raw"])) for i in inputs] == [(16000, 16000), (16000, 8000)]
    assert set(asr.call_args.kwargs) == {"batch_size"}  # no Whisper or per-model settings for other models


def test_transformers_pipeline_whisper_card_settings():
    fakes = {**stub_modules("transformers"), **fake_librosa()}
    asr = fakes["transformers"].pipeline.return_value
    asr.feature_extractor.sampling_rate = 16000
    asr.model.config.model_type = "whisper"
    asr.side_effect = lambda inputs, batch_size, **kw: [{"text": " שלום "} for _ in inputs]
    _, transcribe = load_engine(
        "transformers_pipeline", fakes, model_path="portal-daf-yomi/whisper-large-v3-turbo", device="cpu"
    )
    extras = assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    kwargs = asr.call_args.kwargs
    assert kwargs["generate_kwargs"] == {"language": "he", "task": "transcribe"}
    assert kwargs["chunk_length_s"] == 10 and kwargs["return_timestamps"] is True  # required by the model card
    assert extras[0] == {"chunk_length_s": 10, "return_timestamps": True, "language": "he"}


def test_kolstream(tmp_path):
    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    fakes = stub_modules("huggingface_hub", "kolstream")
    fakes["huggingface_hub"].snapshot_download.return_value = str(snapshot)
    model = fakes["kolstream"].KolStream.from_pretrained.return_value
    model.transcribe.side_effect = lambda audio, sample_rate: f" שלום {sample_rate} "
    _, transcribe = load_engine("kolstream", fakes, model_path="MaorB/kolstream", device="cpu")
    extras = assert_contract(transcribe(TWO), 2, ["שלום 16000", "שלום 8000"])  # the model resamples itself
    assert extras == [{"model_revision": "abc123"}] * 2
    fakes["kolstream"].KolStream.from_pretrained.assert_called_once_with(str(snapshot), device="cpu")
    assert model.transcribe.call_args.args[0].dtype == "float32"


def test_kolstream_local_dir(tmp_path):
    fakes = stub_modules("huggingface_hub", "kolstream")
    fakes["kolstream"].KolStream.from_pretrained.return_value.transcribe.return_value = "שלום"
    _, transcribe = load_engine("kolstream", fakes, model_path=str(tmp_path), device="cpu")
    assert assert_contract(transcribe([make_entry()]), 1, ["שלום"]) == [{}]
    fakes["huggingface_hub"].snapshot_download.assert_not_called()


class FakeTinyASR:
    """The C library as ctypes sees it: functions that return bytes, and a handle per file or session."""

    def __init__(self, version=10, pieces=(), pushes=(), finish=(), load=1):
        self.calls, pieces, pushes = [], list(pieces), iter(pushes)
        dump = lambda value: json.dumps(value, ensure_ascii=False).encode()  # noqa: E731

        def add(name, result):
            def function(*args):
                self.calls.append((name, args))
                return result(*args)

            setattr(self, f"tinyasr_{name}", function)

        def load_models(*args):
            args[4].value = b"" if load else b"corrupted file"
            return load

        add("version", lambda: version)
        add("load", load_models)
        add("session_new", lambda *a: 7)
        add("session_push", lambda *a: dump(next(pushes, [])))
        add("session_finish", lambda *a: dump(list(finish)))
        add("file_new", lambda *a: 9)
        add("file_next", lambda *a: dump(pieces.pop(0)) if pieces and self.count("file_finish") else None)
        for name in ("free", "set_threads", "session_free", "file_push", "file_finish", "file_free"):
            add(name, lambda *a: None)

    def count(self, name):
        return sum(called == name for called, _ in self.calls)

    def args(self, name):
        return next(args for called, args in self.calls if called == name)


def load_tinyasr(name, lib, tmp_path, monkeypatch):
    import ctypes
    import gzip

    path = tmp_path / "model.gz"
    path.write_bytes(gzip.compress(b"weights"))
    fakes = stub_modules("huggingface_hub")
    fakes["huggingface_hub"].hf_hub_download.return_value = str(path)
    monkeypatch.setenv("TINYASR_LIB", "/opt/libtinyasr-abc.so")
    monkeypatch.delenv("TINYASR_NUM_THREADS", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: lib)
    return fakes, load_engine(name, fakes, model_path="TelegramMessenger/TinyASR", device="cpu")[1]


def word(text, **extra):
    return {"text": text, "start": 0.1, "end": 0.4, **extra}


def test_tinyasr(tmp_path, monkeypatch):
    lib = FakeTinyASR(pieces=[[word("שלום"), word(",", join=True)], [word("עולם")]])
    fakes, transcribe = load_tinyasr("tinyasr", lib, tmp_path, monkeypatch)
    (extra,) = assert_contract(transcribe([make_entry()]), 1, ["שלום, עולם"])
    assert extra["library"] == "libtinyasr-abc.so" and extra["num_threads"] == 1
    assert lib.args("file_new")[1:3] == (b"he", 0)  # Hebrew, the library's default beam
    assert lib.count("file_free") == 1
    names = [c.args[1] for c in fakes["huggingface_hub"].hf_hub_download.call_args_list]
    assert names == ["models/he.tzf.gz", "models/silero_vad.onnx.gz"]


def test_tinyasr_errors(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="corrupted file"):
        load_tinyasr("tinyasr", FakeTinyASR(load=0), tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="API version 11"):
        load_tinyasr("tinyasr", FakeTinyASR(version=11), tmp_path, monkeypatch)


def test_tinyasr_rt(tmp_path, monkeypatch):
    partial = [{"type": "partial", "open": [word("שלו")], "tail": []}]
    commit = [{"type": "commit", "words": [word("שלום")]}, {"type": "eou", "at": 0.3, "p": 0.9}]
    # The first push is the warm-up at load.
    lib = FakeTinyASR(pushes=[[], [], partial, commit], finish=[{"type": "commit", "words": [word("עולם")]}])
    _, transcribe = load_tinyasr("tinyasr_rt", lib, tmp_path, monkeypatch)
    lib.calls.clear()
    entry = make_entry()
    (extra,) = assert_contract(transcribe([entry]), 1, ["שלום עולם"])
    audio = entry["audio"]
    assert lib.count("session_push") == -(-len(audio["array"]) * 10 // audio["sampling_rate"])  # 100 ms each
    assert lib.args("session_new")[1] == b"he" and lib.count("session_free") == 1
    assert extra["mode"] == "realtime" and extra["hardware"]
    assert 0 <= extra["ttft_s"] <= extra["time_to_first_final_s"]
    assert extra["finalize_latency_s"] >= 0 and extra["max_backlog_s"] >= 0 and extra["compute_rtf"] >= 0


def test_tinyasr_rt_finalize_latency_includes_the_backlog(tmp_path, monkeypatch):
    lib = FakeTinyASR(pushes=[], finish=[{"type": "commit", "words": [word("שלום")]}])
    _, transcribe = load_tinyasr("tinyasr_rt", lib, tmp_path, monkeypatch)
    # On a simulated clock, the first 100 ms chunk takes 0.5 s to decode, so the later ones are pushed late.
    now, delays, push = [100.0], [0.5], lib.tinyasr_session_push

    def sleep(seconds):
        now[0] += seconds

    def slow_push(*args):
        sleep(delays.pop() if delays else 0)
        return push(*args)

    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr("time.sleep", sleep)
    lib.tinyasr_session_push = slow_push
    ((_, _, extra),) = transcribe([make_entry(seconds=0.3)])
    assert extra["max_backlog_s"] == pytest.approx(0.4)
    assert extra["finalize_latency_s"] == pytest.approx(0.3)  # the last chunk was due at 0.2 s, decoded at 0.5 s


def cohere_asr_v2_fakes(languages, generated):
    fakes = stub_modules("transformers")
    proc = fakes["transformers"].AutoProcessor.from_pretrained.return_value
    proc.chat_template = f"{{%- set languages = {languages} -%}}"
    proc.tokenizer.eos_token_id = 3
    proc.tokenizer.decode.side_effect = lambda ids, skip_special_tokens: {10: " שלום ", 11: " עולם ", 3: ""}[ids[0]]
    rows = len(generated)
    proc.apply_transcription_request.return_value = {
        "input_features": torch.zeros(rows, 10, 128),
        "attention_mask": torch.ones(rows, 10, dtype=torch.long),
        "decoder_input_ids": torch.tensor([[1, 2, 7]] * rows),
    }
    model = fakes["transformers"].AutoModelForSpeechSeq2Seq.from_pretrained.return_value
    model.to.return_value = model
    model.eval.return_value = model
    model.generate.return_value = torch.tensor([[1, 2, 7, *row] for row in generated])
    return fakes, proc, model


def test_cohere_asr_v2():
    # Long audio comes back as several rows; the second one fills the token limit without an end token.
    fakes, proc, model = cohere_asr_v2_fakes(["fr", "he"], [[10, 3, 2], [11, 12, 13]])
    _, transcribe = load_engine("cohere_asr_v2", fakes, model_path="some/hebrew", device="cpu", max_new_tokens=3)
    extras = assert_contract(transcribe(TWO), 2, ["שלום עולם", "שלום עולם"])
    assert extras == [{"chunks": 2, "chunks_at_token_limit": 1}] * 2
    assert proc.apply_transcription_request.call_args.kwargs["language"] == "he"
    assert model.generate.call_args.kwargs["max_new_tokens"] == 3


def test_cohere_asr_v2_rejects_a_model_without_hebrew():
    fakes, _, _ = cohere_asr_v2_fakes(["en", "fr"], [[10, 3, 2]])
    with pytest.raises(ValueError, match="Hebrew fine-tune"):
        load_engine("cohere_asr_v2", fakes, model_path="CohereLabs/cohere-transcribe-2.0", device="cpu")


def test_whisper_cpp():
    fakes = stub_modules("ivrit", "pydub")
    fakes["ivrit"].load_model.return_value.transcribe.return_value = {"text": "שלום"}
    _, transcribe = load_engine("whisper_cpp", fakes, model_path="m", device="cpu")
    assert_contract(transcribe(TWO), 2, ["שלום", "שלום"])
    assert fakes["ivrit"].load_model.call_args.kwargs == {"engine": "whisper-cpp", "model": "m", "device": "cpu"}


# --- Real-time (websocket) engines -----------------------------------------------------------

LATENCY_KEYS = {"ttft_s", "time_to_first_final_s", "finalize_latency_s", "audio_send_s"}


def _rt_engine(name, model_path, ws, monkeypatch, env):
    """Load a websocket engine with `connect` replaced by one returning `ws`; returns (transcribe, calls)."""
    from conftest import fake_connect

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    calls = []
    fakes = stub_modules("websockets.sync.client")
    fakes["websockets.sync.client"].connect = fake_connect(ws, calls)
    _, transcribe = load_engine(name, fakes, model_path=model_path)
    return transcribe, calls


def _first_audio(predicate):
    """A script step: reply once, on the first client message matching predicate."""
    state = {"done": False}

    def step(sent):
        if not state["done"] and predicate(sent):
            state["done"] = True
            return True
        return False

    return step


def _check_latencies(extra):
    assert extra["mode"] == "realtime"
    assert LATENCY_KEYS <= set(extra)
    assert extra["raw_response"] and all(set(m) == {"t_s", "message"} for m in extra["raw_response"])
    assert extra["ttft_s"] is not None and extra["time_to_first_final_s"] is not None


def test_speechmatics_rt(monkeypatch):
    first_audio = _first_audio(lambda s: isinstance(s, bytes))

    def script(sent):
        if isinstance(sent, bytes):
            return [{"message": "AddPartialTranscript", "metadata": {"transcript": "של"}}] if first_audio(sent) else []
        msg = json.loads(sent)
        if msg["message"] == "StartRecognition":
            return [{"message": "RecognitionStarted", "id": "sess-1"}]
        if msg["message"] == "EndOfStream":
            # Multilingual sessions send metadata.transcript without spaces: the text must come from results.
            words = [
                {"type": "word", "alternatives": [{"content": "שלום"}]},
                {"type": "word", "alternatives": [{"content": "עולם"}]},
                {"type": "punctuation", "attaches_to": "previous", "alternatives": [{"content": "."}]},
            ]
            return [
                {"message": "AddTranscript", "metadata": {"transcript": "שלוםעולם."}, "results": words},
                {"message": "AddTranscript", "metadata": {"transcript": ""}, "results": []},
                {"message": "EndOfTranscript"},
            ]
        return []

    from conftest import FakeWebSocket

    ws = FakeWebSocket(script)
    transcribe, calls = _rt_engine("speechmatics_rt", "melia-1", ws, monkeypatch, {"SPEECHMATICS_API_KEY": "k"})
    extras = assert_contract(transcribe([make_entry(0.5)]), 1, ["שלום עולם."])
    assert calls[0]["url"] == "wss://eu.rt.speechmatics.com/v2"
    assert calls[0]["headers"]["Authorization"] == "Bearer k"
    start, end = ws.json_sent()[0], ws.json_sent()[-1]
    assert start["transcription_config"]["model"] == "melia-1"
    assert start["transcription_config"]["language"] == "multi"
    assert start["transcription_config"]["language_hints"] == ["he"]
    assert start["audio_format"] == {"type": "raw", "encoding": "pcm_s16le", "sample_rate": 16000}
    assert end == {"message": "EndOfStream", "last_seq_no": sum(isinstance(m, bytes) for m in ws.sent)}
    assert len(ws.audio_sent()) == 16000  # 0.5 s of 16-bit 16 kHz
    _check_latencies(extras[0])
    assert extras[0]["raw_response"][0]["message"]["id"] == "sess-1"


def test_speechmatics_rt_language_for_monolingual_models():
    import importlib.util

    spec = importlib.util.spec_from_file_location("smrt", ENGINES_DIR / "speechmatics_rt_engine.py")
    with mock.patch.dict("sys.modules", {**stub_modules("websockets.sync.client", "dotenv")}):
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    config = module.start_message("enhanced")["transcription_config"]
    assert config["language"] == "he" and "language_hints" not in config


def test_elevenlabs_rt(monkeypatch):
    import base64

    from conftest import FakeWebSocket

    import threading

    first_audio = _first_audio(lambda s: not json.loads(s)["commit"])

    def drained():
        # Mid-stream messages reach the receiver long before the clip ends in a live session; here the
        # sender is not paced, so wait for the receiver to handle them before the next chunk.
        while ws._queue:
            threading.Event().wait(0.01)
        threading.Event().wait(0.05)

    def script(sent):
        msg = json.loads(sent)
        if msg["commit"]:
            return [{"message_type": "committed_transcript", "text": "עולם"}]
        if first_audio(sent):
            # A server auto-commit mid-stream is kept, not mistaken for the answer to our final commit.
            return [{"message_type": "partial_transcript", "text": "של"}, {"message_type": "committed_transcript", "text": "שלום"}]
        drained()
        return []

    ws = FakeWebSocket(script, opening=[{"message_type": "session_started", "session_id": "s1"}])
    transcribe, calls = _rt_engine("elevenlabs_rt", "scribe_v3_live", ws, monkeypatch, {"ELEVENLABS_API_KEY": "k"})
    extras = assert_contract(transcribe([make_entry(0.5)]), 1, ["שלום עולם"])
    assert calls[0]["headers"]["xi-api-key"] == "k"
    url = calls[0]["url"]
    assert url.startswith("wss://api.elevenlabs.io/v1/speech-to-text/realtime?")
    for param in ("model_id=scribe_v3_live", "language_code=heb", "audio_format=pcm_16000", "commit_strategy=manual"):
        assert param in url
    chunks = ws.json_sent()
    assert chunks[-1] == {"message_type": "input_audio_chunk", "audio_base_64": "", "commit": True, "sample_rate": 16000}
    assert sum(len(base64.b64decode(c["audio_base_64"])) for c in chunks) == 16000
    _check_latencies(extras[0])
    assert extras[0]["commits"] == 2
    assert extras[0]["raw_response"][0]["message"]["session_id"] == "s1"


def test_elevenlabs_rt_raises_on_error(monkeypatch):
    from conftest import FakeWebSocket

    ws = FakeWebSocket(opening=[{"message_type": "quota_exceeded", "error": "no credits"}])
    transcribe, _ = _rt_engine("elevenlabs_rt", "scribe_v3_live", ws, monkeypatch, {"ELEVENLABS_API_KEY": "k"})
    with pytest.raises(RuntimeError, match="quota_exceeded"):
        transcribe([make_entry(0.5)])


def test_deepgram_rt(monkeypatch):
    from conftest import FakeWebSocket

    first_audio = _first_audio(lambda s: isinstance(s, bytes))

    def results(text, is_final):
        return {"type": "Results", "is_final": is_final, "channel": {"alternatives": [{"transcript": text}]},
                "metadata": {"model_info": {"name": "general-nova-3"}}}

    def script(sent):
        if isinstance(sent, bytes):
            return [results("של", False), results("שלום", True)] if first_audio(sent) else []
        if json.loads(sent) == {"type": "CloseStream"}:
            return [results("עולם", True), {"type": "Metadata", "request_id": "r1", "duration": 0.5}]
        return []

    ws = FakeWebSocket(script)
    transcribe, calls = _rt_engine("deepgram_rt", "nova-3", ws, monkeypatch, {"DEEPGRAM_API_KEY": "k"})
    extras = assert_contract(transcribe([make_entry(0.5, sr=8000)]), 1, ["שלום עולם"])
    assert calls[0]["headers"]["Authorization"] == "Token k"
    url = calls[0]["url"]
    for param in ("model=nova-3", "language=he", "encoding=linear16", "sample_rate=16000", "interim_results=true"):
        assert param in url
    assert len(ws.audio_sent()) == 16000  # resampled from 8 kHz
    _check_latencies(extras[0])
    assert extras[0]["raw_response"][-1]["message"]["request_id"] == "r1" and extras[0]["billed_duration_s"] == 0.5


def test_assemblyai_rt(monkeypatch):
    from conftest import FakeWebSocket

    first_audio = _first_audio(lambda s: isinstance(s, bytes))

    def turn(order, text, end):
        return {"type": "Turn", "turn_order": order, "transcript": text, "end_of_turn": end}

    def script(sent):
        if isinstance(sent, bytes):
            # Turn 0 is superseded by its final version; only the latest per turn_order counts.
            return [turn(0, "של", False), turn(0, "שלום", True)] if first_audio(sent) else []
        if json.loads(sent) == {"type": "Terminate"}:
            return [turn(1, "עולם", True), {"type": "Termination", "audio_duration_seconds": 0.5}]
        return []

    ws = FakeWebSocket(script, opening=[{"type": "Begin", "id": "s1", "configuration": {"model": "assemblyai-stt-3-7-realtime"}}])
    transcribe, calls = _rt_engine("assemblyai_rt", None, ws, monkeypatch, {"ASSEMBLYAI_API_KEY": "k"})
    extras = assert_contract(transcribe([make_entry(0.5)]), 1, ["שלום עולם"])
    assert calls[0]["headers"]["Authorization"] == "k"  # no Bearer prefix
    url = calls[0]["url"]
    assert url.startswith("wss://streaming.assemblyai.com/v3/ws?")
    for param in ("speech_model=assemblyai-stt-3-7-realtime", "sample_rate=16000", "encoding=pcm_s16le"):
        assert param in url
    assert "language_codes" not in url
    # Chunks must be 20-1000 ms; the last one may be shorter only if the clip is.
    assert all(len(m) == 3200 for m in ws.sent if isinstance(m, bytes))
    _check_latencies(extras[0])
    assert extras[0]["turns"] == 2 and extras[0]["model_used"] == "assemblyai-stt-3-7-realtime"


def test_assemblyai_rt_hebrew_hint(monkeypatch):
    from conftest import FakeWebSocket

    ws = FakeWebSocket(lambda sent: [] if isinstance(sent, bytes) else [{"type": "Termination"}])
    model = "assemblyai-stt-3-7-realtime+he"
    transcribe, calls = _rt_engine("assemblyai_rt", model, ws, monkeypatch, {"ASSEMBLYAI_API_KEY": "k"})
    extras = assert_contract(transcribe([make_entry(0.2)]), 1, [""])
    assert calls[0]["url"].endswith("?speech_model=assemblyai-stt-3-7-realtime&sample_rate=16000&encoding=pcm_s16le&language_codes=he")
    assert extras[0]["model"] == model


def test_speechmatics_rt_waits_for_the_session_limit(monkeypatch):
    from conftest import FakeWebSocket

    monkeypatch.setenv("SPEECHMATICS_API_KEY", "k")
    limit = {"message": "Error", "type": "quota_exceeded", "reason": "Concurrent Quota Exceeded"}

    def script(sent):
        if isinstance(sent, bytes):
            return []
        if json.loads(sent)["message"] == "StartRecognition":
            return [{"message": "RecognitionStarted"}]
        word = {"type": "word", "alternatives": [{"content": "שלום"}]}
        return [{"message": "AddTranscript", "results": [word]}, {"message": "EndOfTranscript"}]

    closed = FakeWebSocket()  # closed by the server before StartRecognition could be sent

    def refuse(_):
        raise RuntimeError("received 4005 (private use) quota_exceeded")

    closed.send = refuse
    sockets = [FakeWebSocket(opening=[limit]), closed, FakeWebSocket(script)]
    fakes = stub_modules("websockets.sync.client")
    fakes["websockets.sync.client"].connect = lambda *args, **kwargs: sockets.pop(0)
    _, transcribe = load_engine("speechmatics_rt", fakes, model_path="melia-1")
    assert_contract(transcribe([make_entry(0.2)]), 1, ["שלום"])
    assert not sockets


def test_assemblyai_rt_waits_for_the_session_limit(monkeypatch):
    from conftest import FakeWebSocket

    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "k")
    limit = {"type": "Error", "error_code": 1008, "error": "Unauthorized Connection: Too many concurrent sessions"}

    def script(sent):
        if isinstance(sent, bytes):
            return []
        return [{"type": "Turn", "turn_order": 0, "transcript": "שלום", "end_of_turn": True}, {"type": "Termination"}]

    # The limit can also come only as the reason the server closed, seen when sending or when reading.
    reason = "received 1008 (policy violation) Unauthorized Connection: Too many concurrent sessions"
    failed_send, failed_read = FakeWebSocket(), FakeWebSocket()

    def fail(*args, **kwargs):
        raise RuntimeError(reason)

    failed_send.send = fail
    failed_read.recv = fail
    sockets = [FakeWebSocket(opening=[limit]), failed_send, failed_read, FakeWebSocket(script)]
    fakes = stub_modules("websockets.sync.client")
    fakes["websockets.sync.client"].connect = lambda *args, **kwargs: sockets.pop(0)
    _, transcribe = load_engine("assemblyai_rt", fakes, model_path="assemblyai-stt-3-7-realtime")
    assert_contract(transcribe([make_entry(0.2)]), 1, ["שלום"])
    assert not sockets


def test_openai_rt(monkeypatch):
    import base64

    from conftest import FakeWebSocket

    first_audio = _first_audio(lambda s: json.loads(s)["type"] == "input_audio_buffer.append")
    item = "conversation.item.input_audio_transcription"

    def script(sent):
        kind = json.loads(sent)["type"]
        if kind == "session.update":
            return [{"type": "session.updated"}]
        if kind == "input_audio_buffer.append":
            return [{"type": f"{item}.delta", "delta": "של"}] if first_audio(sent) else []
        if kind == "input_audio_buffer.commit":
            return [{"type": "input_audio_buffer.committed", "item_id": "i1"},
                    {"type": f"{item}.completed", "item_id": "i1", "transcript": "שלום עולם",
                     "usage": {"type": "duration", "seconds": 0.5}}]
        return []

    ws = FakeWebSocket(script, opening=[{"type": "session.created"}])
    transcribe, calls = _rt_engine("openai_rt", "gpt-live-transcribe", ws, monkeypatch, {"OPENAI_API_KEY": "k"})
    extras = assert_contract(transcribe([make_entry(0.5)]), 1, ["שלום עולם"])
    assert calls[0]["url"] == "wss://api.openai.com/v1/realtime?intent=transcription"
    assert calls[0]["headers"]["Authorization"] == "Bearer k"
    sent = ws.json_sent()
    audio_input = sent[0]["session"]["audio"]["input"]
    assert sent[0]["session"]["type"] == "transcription"
    assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
    assert audio_input["transcription"] == {"model": "gpt-live-transcribe", "languages": ["he"]}
    assert audio_input["turn_detection"] is None
    assert sent[-1] == {"type": "input_audio_buffer.commit"}
    audio = b"".join(base64.b64decode(m["audio"]) for m in sent if m["type"] == "input_audio_buffer.append")
    assert len(audio) == 24000  # 0.5 s at 24 kHz, 16-bit
    _check_latencies(extras[0])
    assert json.loads(extras[0]["usage"]) == {"type": "duration", "seconds": 0.5}


def test_openai_rt_single_language_models_and_failures(monkeypatch):
    from conftest import FakeWebSocket

    def script(sent):
        if json.loads(sent)["type"] == "session.update":
            return [{"type": "session.updated"}]
        if json.loads(sent)["type"] == "input_audio_buffer.commit":
            return [{"type": "conversation.item.input_audio_transcription.failed",
                     "error": {"code": "audio_unintelligible", "message": "x"}}]
        return []

    ws = FakeWebSocket(script, opening=[{"type": "session.created"}])
    transcribe, _ = _rt_engine("openai_rt", "gpt-realtime-whisper", ws, monkeypatch, {"OPENAI_API_KEY": "k"})
    with pytest.raises(RuntimeError, match="audio_unintelligible"):
        transcribe([make_entry(0.5)])
    assert ws.json_sent()[0]["session"]["audio"]["input"]["transcription"] == {"model": "gpt-realtime-whisper", "language": "he"}
