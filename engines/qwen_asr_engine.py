"""Qwen3-ASR fine-tunes for Hebrew, e.g. OzLabs/Caspi-1.7B and flowty1/qwen-asr-0.6b-he.

--model is the Hugging Face model id. Uses the authors' qwen-asr package (transformers backend, bf16, greedy).
Needs the `qwen-asr` dependency group in its own environment, since the package pins its transformers version.
"""

import time
from typing import Callable

import librosa
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference import utils as qwen_utils

LANGUAGE = "Hebrew"
SAMPLE_RATE = 16000
# The package reads up to 20 minutes in one pass, so its default of 512 tokens (256 in Caspi's example) would cut off
# the 5-minute clips. This is the package's own default for its vLLM backend.
MAX_NEW_TOKENS = 4096


def create_app(**kwargs) -> Callable:
    model_path = kwargs["model_path"]
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # The package checks the language against the base model's list, which has no Hebrew, and so refuses the language
    # these models were fine-tuned for.
    if LANGUAGE not in qwen_utils.SUPPORTED_LANGUAGES:
        qwen_utils.SUPPORTED_LANGUAGES.append(LANGUAGE)

    print(f"Loading Qwen3-ASR model {model_path} on {device}")
    model = Qwen3ASRModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map=device,
        max_inference_batch_size=-1,  # the batch is whatever transcribe() receives
        max_new_tokens=MAX_NEW_TOKENS,
    )

    def to_16k(entry):
        array = np.asarray(entry["audio"]["array"], dtype=np.float32)
        sr = entry["audio"]["sampling_rate"]
        if sr != SAMPLE_RATE:
            array = librosa.resample(array, orig_sr=sr, target_sr=SAMPLE_RATE)
        return array, SAMPLE_RATE

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        audios = [to_16k(entry) for entry in entries]
        start_time = time.time()
        results = model.transcribe(audio=audios, language=LANGUAGE)
        per_entry_time = (time.time() - start_time) / len(entries)
        return [(result.text.strip(), per_entry_time, {"language": "he"}) for result in results]

    return transcribe
