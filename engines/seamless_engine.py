"""Meta SeamlessM4T v2 (facebook/seamless-m4t-v2-large), speech to Hebrew text.

Default generation settings. Clips over 30 s are cut at quiet points (audio_pieces.py); `engine_pieces_at_token_limit`
counts pieces whose output reached the model's own length limit, so their text may be cut short. fp16 on a GPU.
Needs the `hf-new` group.
"""

import os
import sys
import time
from typing import Callable

import torch
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import SAMPLE_RATE, join_pieces, load_audio, split_at_quiet  # noqa: E402

DEFAULT_MODEL = "facebook/seamless-m4t-v2-large"
LANGUAGE = "heb"


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32

    print(f"Loading SeamlessM4T model {model_path} on {device} ({dtype})")
    processor = AutoProcessor.from_pretrained(model_path)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(model_path, dtype=dtype).to(device).eval()
    limit = model.generation_config.max_new_tokens or model.generation_config.max_length

    def transcribe_piece(samples):
        inputs = processor(audio=samples, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device, dtype)
        with torch.inference_mode():
            tokens = model.generate(**inputs, tgt_lang=LANGUAGE)[0].tolist()
        return processor.decode(tokens, skip_special_tokens=True), len(tokens) >= limit

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        results = []
        for entry in entries:
            pieces = split_at_quiet(load_audio(entry))
            start_time = time.time()
            outputs = [transcribe_piece(piece) for piece in pieces]
            seconds = time.time() - start_time
            extra = {
                "language": LANGUAGE,
                "n_pieces": len(pieces),
                "pieces_at_token_limit": sum(at_limit for _, at_limit in outputs),
            }
            results.append((join_pieces([text for text, _ in outputs]), seconds, extra))
        return results

    return transcribe
