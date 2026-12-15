"""Hugging Face transformers ASR pipeline engine, for models that transformers_engine.py
(Whisper only) does not cover, e.g. TDT/Parakeet ports or CTC models, and Whisper fine-tunes
whose model card asks for chunked or timestamped decoding.

Several of these models need a newer transformers than the one pinned in requirements.txt,
so run this engine in a separate environment with the transformers version the model card asks for.

--model is the Hugging Face model id.

Whisper models are decoded in Hebrew (language="he", task="transcribe"). Settings that a model card
requires for correct output are listed in MODEL_SETTINGS and recorded as engine_* columns.
"""

import time
from typing import Callable

import numpy as np
import torch
from transformers import pipeline

# Pipeline settings that a model card requires, keyed by Hub id.
MODEL_SETTINGS = {
    # The card: trained only with timestamps (it never saw <|notimestamps|>), and dense Talmud speech can
    # exceed Whisper's 224 tokens per 30 s window, so decode in 10 s chunks with timestamps on.
    "portal-daf-yomi/whisper-large-v3-turbo": {"chunk_length_s": 10, "return_timestamps": True},
}


def create_app(**kwargs) -> Callable:
    model_path = kwargs["model_path"]
    device = kwargs.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading transformers ASR pipeline {model_path} on {device}")
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_path,
        device=device,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    )

    call_kwargs = dict(MODEL_SETTINGS.get(model_path, {}))
    extra = dict(call_kwargs)
    if getattr(asr.model.config, "model_type", None) == "whisper":
        call_kwargs["generate_kwargs"] = {"language": "he", "task": "transcribe"}
        extra["language"] = "he"

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        inputs = [
            {"raw": np.asarray(e["audio"]["array"], dtype=np.float32), "sampling_rate": e["audio"]["sampling_rate"]}
            for e in entries
        ]

        start_time = time.time()
        outputs = asr(inputs, batch_size=len(inputs), **call_kwargs)
        elapsed = time.time() - start_time

        per_entry_time = elapsed / len(entries)
        if extra:
            return [(out["text"].strip(), per_entry_time, dict(extra)) for out in outputs]
        return [(out["text"].strip(), per_entry_time) for out in outputs]

    return transcribe
