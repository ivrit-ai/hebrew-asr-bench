"""Generic NVIDIA NeMo ASR engine, for Hebrew NeMo checkpoints such as Parakeet fine-tunes.

--model is one of:
  - a Hugging Face / NGC model id, loaded with ASRModel.from_pretrained. NeMo then picks <repo name>.nemo;
  - "owner/repo/file.nemo", for a Hub repo that holds several checkpoints;
  - a path to a local .nemo file.

MODEL_SETTINGS holds what a model needs to run correctly, recorded as engine_* columns:
  target_lang    the language prompt of a prompt-conditioned model; without it NeMo uses the "auto" prompt
  pieces         cut clips over 30 s at quiet points (audio_pieces.py)
  att_context    cache-aware streaming with this [left, right] context instead of one pass over the whole clip

Needs nemo_toolkit[asr], which is not in requirements.txt because it pins its own
torch and transformers versions. Install it in a separate environment.
"""

import contextlib
import gc
import os
import sys
import time
from typing import Callable

import librosa
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import join_pieces, split_at_quiet  # noqa: E402

TARGET_SR = 16000
MODEL_SETTINGS = {
    # The card: trained with the Hebrew prompt, and "long audio should be chunked".
    "notmax123/nemotron-3.5-asr-hebrew-streaming-0.6b": {"target_lang": "he-IL", "pieces": True},
}
MAX_BATCH = 16
AUTOCAST_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def resolve_nemo_file(model_path: str) -> str:
    """Local path of a .nemo file; "owner/repo/file.nemo" is downloaded from the Hub."""
    parts = model_path.split("/")
    if os.path.exists(model_path) or len(parts) < 3 or "" in parts or parts[0] in (".", "..", "~"):
        return model_path
    from huggingface_hub import hf_hub_download

    return hf_hub_download("/".join(parts[:2]), "/".join(parts[2:]))


@contextlib.contextmanager
def sdpa_attention(model):
    """Compute the model's attention with torch's SDPA: the same formula and weights, with fewer full-size score matrices."""
    modules = [module for module in model.modules() if hasattr(module, "use_pytorch_sdpa")]
    before = [module.use_pytorch_sdpa for module in modules]
    for module in modules:
        module.use_pytorch_sdpa = True
    try:
        yield
    finally:
        for module, value in zip(modules, before):
            module.use_pytorch_sdpa = value


def stream_transcribe(model, samples) -> str:
    """One clip through the encoder chunk by chunk, as NeMo's speech_to_text_cache_aware_streaming_infer.py does."""
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer

    buffer = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
    buffer.append_audio(samples, stream_id=-1)
    channel, last_time, channel_len = model.encoder.get_initial_cache_state(batch_size=1)
    hypotheses = pred_out = texts = None
    for step, (chunk, lengths) in enumerate(buffer):
        pred_out, texts, channel, last_time, channel_len, hypotheses = model.conformer_stream_step(
            processed_signal=chunk.to(torch.float32),
            processed_signal_length=lengths,
            cache_last_channel=channel,
            cache_last_time=last_time,
            cache_last_channel_len=channel_len,
            keep_all_outputs=buffer.is_buffer_empty(),
            previous_hypotheses=hypotheses,
            previous_pred_out=pred_out,
            drop_extra_pre_encoded=model.encoder.streaming_cfg.drop_extra_pre_encoded if step else 0,
            return_transcription=True,
        )
    return hypothesis_text(texts[0]) if texts else ""


def hypothesis_text(hypothesis) -> str:
    return (hypothesis.text if hasattr(hypothesis, "text") else str(hypothesis)).strip()


def create_app(**kwargs) -> Callable:
    from nemo.collections.asr.models import ASRModel

    model_path = kwargs["model_path"]
    device = kwargs.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading NeMo model {model_path} on {device}")
    if model_path.endswith(".nemo"):
        model = ASRModel.restore_from(resolve_nemo_file(model_path), map_location=device)
    else:
        model = ASRModel.from_pretrained(model_path, map_location=device)
    model.eval()
    settings = MODEL_SETTINGS.get(model_path, {})
    options = {"target_lang": settings["target_lang"]} if settings.get("target_lang") else {}
    if settings.get("att_context"):
        model.encoder.set_default_att_context_size(att_context_size=settings["att_context"])
        # As the script does: streaming keeps one hypothesis per clip, which fused batches don't support.
        from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig

        model.change_decoding_strategy(RNNTDecodingConfig(fused_batch_size=-1))
        if options:
            model.set_inference_prompt(options["target_lang"])
            model.decoding.set_strip_lang_tags(True)
    # The checkpoint's own precision, unless --precision of scripts/gpu_eval.py asks for autocast.
    dtype = AUTOCAST_DTYPES.get(kwargs.get("precision"))

    def autocast():
        return torch.autocast(device.split(":")[0], dtype=dtype) if dtype else contextlib.nullcontext()

    def to_16k(entry):
        array = np.asarray(entry["audio"]["array"], dtype=np.float32)
        sr = entry["audio"]["sampling_rate"]
        if sr != TARGET_SR:
            array = librosa.resample(array, orig_sr=sr, target_sr=TARGET_SR)
        return array

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        clips = [to_16k(entry) for entry in entries]
        if settings.get("att_context"):
            results = []
            for clip in clips:
                start_time = time.time()
                with torch.inference_mode(), autocast():
                    text = stream_transcribe(model, clip)
                results.append((text, time.time() - start_time, dict(settings)))
            return results
        pieces = [split_at_quiet(clip) if settings.get("pieces") else [clip] for clip in clips]
        audios = [piece for clip in pieces for piece in clip]

        def run():
            start_time = time.time()
            with torch.inference_mode(), autocast():
                result = model.transcribe(audios, batch_size=min(len(audios), MAX_BATCH), verbose=False, **options)
            return result, time.time() - start_time

        hypotheses = None
        try:
            hypotheses, elapsed = run()
        except torch.cuda.OutOfMemoryError:
            if len(audios) > 1:
                raise  # scripts/gpu_eval.py retries the batch in halves
        if hypotheses is None:
            # A 15-minute call needs over 22 GB with NeMo's own attention code. Retried outside the except block:
            # the traceback keeps the failed attempt's tensors alive.
            print("Out of GPU memory with one clip; retrying it with SDPA attention", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            with sdpa_attention(model):
                hypotheses, elapsed = run()

        # Some NeMo versions return (best, all) for RNNT/TDT models.
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        texts = iter([hypothesis_text(h) for h in hypotheses])
        joined = [join_pieces([next(texts) for _ in clip]) for clip in pieces]
        # A batch's time is shared equally between its clips or, when they were cut, its pieces.
        seconds = [elapsed * len(clip) / len(audios) for clip in pieces]
        if not settings:
            return list(zip(joined, seconds))
        return [(t, s, {**settings, "n_pieces": len(c)}) for t, s, c in zip(joined, seconds, pieces)]

    return transcribe
