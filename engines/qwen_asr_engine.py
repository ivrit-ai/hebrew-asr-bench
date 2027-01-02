"""Qwen3-ASR fine-tunes for Hebrew, e.g. OzLabs/Caspi-1.7B and flowty1/qwen-asr-0.6b-he.

--model is the Hugging Face model id. With "+30s" after it (OzLabs/Caspi-1.7B+30s), clips over 30 s are cut at quiet
points (audio_pieces.py): in one pass these models lose or repeat most of a long recording. Without it the package gets
the whole recording, as it does by default. The two are separate rows on the leaderboard. Uses the authors' qwen-asr
package (transformers backend, bf16, greedy).
Needs the `qwen-asr` dependency group in its own environment, since the package pins its transformers version.
"""

import os
import sys
import time
from typing import Callable

import librosa
import numpy as np
import torch
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference import utils as qwen_utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import join_pieces, split_at_quiet  # noqa: E402

LANGUAGE = "Hebrew"
SAMPLE_RATE = 16000
PIECES_SUFFIX = "+30s"
MAX_PIECES_PER_BATCH = 16
# The package reads up to 20 minutes in one pass, so its default of 512 tokens (256 in Caspi's example) would cut off
# the 5-minute clips. This is the package's own default for its vLLM backend. Pieces keep the default of 512: 30 s of
# Hebrew is rarely over 200 tokens, and a piece that repeats itself would otherwise run to 4096.
MAX_NEW_TOKENS = 4096


def create_app(**kwargs) -> Callable:
    model_path = kwargs["model_path"]
    in_pieces = model_path.endswith(PIECES_SUFFIX)
    model_path = model_path.removesuffix(PIECES_SUFFIX)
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
        **({} if in_pieces else {"max_new_tokens": MAX_NEW_TOKENS}),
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
        if in_pieces:
            return transcribe_pieces([samples for samples, _ in audios])
        start_time = time.time()
        results = model.transcribe(audio=audios, language=LANGUAGE)
        per_entry_time = (time.time() - start_time) / len(entries)
        return [(result.text.strip(), per_entry_time, {"language": "he"}) for result in results]

    def transcribe_pieces(clips):
        pieces = [split_at_quiet(samples) for samples in clips]
        flat = [(piece, SAMPLE_RATE) for clip in pieces for piece in clip]
        start_time = time.time()
        texts = []
        for i in range(0, len(flat), MAX_PIECES_PER_BATCH):
            results = model.transcribe(audio=flat[i : i + MAX_PIECES_PER_BATCH], language=LANGUAGE)
            texts += [result.text for result in results]
        per_piece_time = (time.time() - start_time) / len(flat)
        out, texts = [], iter(texts)
        for clip in pieces:
            text = join_pieces([next(texts) for _ in clip])
            out.append((text, per_piece_time * len(clip), {"language": "he", "n_pieces": len(clip)}))
        return out

    return transcribe
