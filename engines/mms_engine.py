"""Meta MMS (facebook/mms-1b-all): a wav2vec2 CTC model with one adapter and vocabulary per language.

Greedy CTC decoding with the Hebrew adapter, as in the model card. Clips over 30 s are cut at quiet points
(audio_pieces.py). Needs the `hf-new` group.
"""

import os
import sys
import time
from typing import Callable

import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import SAMPLE_RATE, join_pieces, load_audio, split_at_quiet  # noqa: E402

DEFAULT_MODEL = "facebook/mms-1b-all"
LANGUAGE = "heb"


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading MMS model {model_path} ({LANGUAGE}) on {device}")
    processor = AutoProcessor.from_pretrained(model_path, target_lang=LANGUAGE)
    model = Wav2Vec2ForCTC.from_pretrained(model_path, target_lang=LANGUAGE, ignore_mismatched_sizes=True)
    model = model.to(device).eval()

    def transcribe_piece(samples):
        inputs = processor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
        with torch.inference_mode():
            logits = model(**inputs).logits
        return processor.decode(torch.argmax(logits, dim=-1)[0])

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        results = []
        for entry in entries:
            pieces = split_at_quiet(load_audio(entry))
            start_time = time.time()
            text = join_pieces([transcribe_piece(piece) for piece in pieces])
            results.append((text, time.time() - start_time, {"language": LANGUAGE, "n_pieces": len(pieces)}))
        return results

    return transcribe
