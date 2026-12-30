"""Cohere Transcribe 2.0 (cohere_asr_v2) local engine via Hugging Face Transformers.

Supports Hebrew-adapted checkpoints such as `gorilassss/cohere-transcribe-2.0-hebrew-bf16`
as well as standard `CohereLabs/cohere-transcribe-2.0`.

Needs the `cohere-asr-v2` dependency group (`transformers>=5.27.0`) in its own environment.
"""

import math
import threading
import time
from typing import Callable

import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_MODEL = "gorilassss/cohere-transcribe-2.0-hebrew-bf16"
TARGET_SR = 16000


def _to_16k_mono(audio: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return wav


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    language = kwargs.get("language", "he")
    max_new_tokens = int(kwargs.get("max_new_tokens", 220))
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32

    print(f"Loading Cohere Transcribe 2.0 model {model_path} on {device} ({dtype})")
    processor = AutoProcessor.from_pretrained(model_path)
    if getattr(processor, "chat_template", None) and "'he'" not in processor.chat_template:
        processor.chat_template = processor.chat_template.replace("'fr',", "'fr', 'he',")

    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, dtype=dtype).to(device).eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    lock = threading.Lock()

    def transcribe_one(entry):
        wav = _to_16k_mono(entry["audio"]["array"], int(entry["audio"]["sampling_rate"]))
        with lock:
            start_time = time.time()
            inputs = processor.apply_transcription_request(wav, language=language, transcript_mode="verbatim")
            feats = inputs["input_features"].to(device, dtype=dtype)
            amask = inputs["attention_mask"].to(device)
            dec_in = inputs["decoder_input_ids"].to(device)
            with torch.no_grad():
                gen = model.generate(
                    input_features=feats,
                    attention_mask=amask,
                    decoder_input_ids=dec_in,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            prompt_len = dec_in.shape[1]
            chunks = [
                processor.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
                for row in gen.cpu().tolist()
            ]
            text = " ".join(c for c in chunks if c).strip()
            elapsed = time.time() - start_time
        return text, elapsed

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
