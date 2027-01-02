"""NVIDIA's multilingual Nemotron 3.5 ASR (nvidia/nemotron-3.5-asr-streaming-0.6b) through transformers.

Hebrew prompt. The model takes at most 5000 encoder frames (400 s), so clips over 30 s are cut at quiet points
(audio_pieces.py), as for its Hebrew fine-tune in nemo_engine.py. The card lists Hebrew among the languages that need
fine-tuning before full use.

--model is the Hugging Face model id. The encoder sees a few 80 ms frames ahead: 3 by default, as in the card's offline
example. "+lookahead13" after the id sets the longest the card lists, which is more accurate and was used for the
June 2026 run in the old leaderboard. The two are separate rows.

Needs transformers>=5.13 (the `hf-new` group).
"""

import os
import sys
import time
from typing import Callable

import torch
from transformers import AutoModelForRNNT, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import SAMPLE_RATE, join_pieces, load_audio, split_at_quiet  # noqa: E402

DEFAULT_MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
LANGUAGE = "he-IL"
LOOKAHEAD_MARK = "+lookahead"


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    model_path, _, lookahead = model_path.partition(LOOKAHEAD_MARK)
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Nemotron ASR model {model_path} on {device}")
    processor = AutoProcessor.from_pretrained(model_path)
    if lookahead:
        processor.set_num_lookahead_tokens(int(lookahead))
    model = AutoModelForRNNT.from_pretrained(model_path).to(device).eval()

    def transcribe_piece(samples):
        inputs = processor(samples, sampling_rate=SAMPLE_RATE, language=LANGUAGE).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            output = model.generate(**inputs, return_dict_in_generate=True)
        text = processor.decode(output.sequences, skip_special_tokens=True)
        return text[0] if isinstance(text, list) else text

    def transcribe_one(entry):
        samples = load_audio(entry)
        start_time = time.time()
        pieces = split_at_quiet(samples)
        text = join_pieces([transcribe_piece(piece) for piece in pieces])
        return text, time.time() - start_time, {
            "language": LANGUAGE,
            "n_pieces": len(pieces),
            "lookahead": lookahead or "default",
        }

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
