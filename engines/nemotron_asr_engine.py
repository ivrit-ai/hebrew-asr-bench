"""NVIDIA's multilingual Nemotron 3.5 ASR (nvidia/nemotron-3.5-asr-streaming-0.6b) through transformers.

One pass over the whole clip with the Hebrew prompt, as the model card's offline example. The card lists Hebrew among
the languages that need fine-tuning before full use. Fine-tunes published as .nemo files run in nemo_engine.py.

Needs transformers>=5.13 (the `hf-new` group).
"""

import os
import sys
import time
from typing import Callable

import torch
from transformers import AutoModelForRNNT, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import SAMPLE_RATE, load_audio  # noqa: E402

DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
LANGUAGE = "he-IL"


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Nemotron ASR model {model_path} on {device}")
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForRNNT.from_pretrained(model_path).to(device).eval()

    def transcribe_one(entry):
        samples = load_audio(entry)
        start_time = time.time()
        inputs = processor(samples, sampling_rate=SAMPLE_RATE, language=LANGUAGE).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            output = model.generate(**inputs, return_dict_in_generate=True)
        text = processor.decode(output.sequences, skip_special_tokens=True)
        text = text[0] if isinstance(text, list) else text
        return text.strip(), time.time() - start_time, {"language": LANGUAGE}

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
