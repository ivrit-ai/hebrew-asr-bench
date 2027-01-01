"""Meta Omnilingual ASR. --model is a model card name such as omniASR_CTC_1B_v2 or omniASR_LLM_3B_v2.

The pipeline refuses clips of 40 s and more, except with the omniASR_LLM_Unlimited_* cards. For the others, clips over
30 s are cut at quiet points (audio_pieces.py). Needs the `omnilingual` group in its own environment.
"""

import os
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Tuple

import soundfile

from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from omnilingual_asr.models.wav2vec2_llama.model import Wav2Vec2LlamaBeamSearchConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_pieces import SAMPLE_RATE, join_pieces, load_audio, split_at_quiet  # noqa: E402

MAX_PIECES_PER_BATCH = 4


def transcribe_batch(
    pipeline: ASRInferencePipeline, entries: list[Dict[str, Any]], lang: str
) -> list[Tuple[str, float]]:
    temp_paths = []
    for entry in entries:
        # Handle audio loading if it's a path string
        if isinstance(entry["audio"], str):
            audio_array, sampling_rate = soundfile.read(entry["audio"])
            entry["audio"] = {"array": audio_array, "sampling_rate": sampling_rate}
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
            temp_path = temp_wav.name
            soundfile.write(temp_path, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
            temp_paths.append(temp_path)
    
    try:
        start_time = time.time()
        langs = [lang] * len(temp_paths)
        transcriptions = pipeline.transcribe(temp_paths, lang=langs, batch_size=len(temp_paths))
        transcription_time = time.time() - start_time
        results = [(t, transcription_time / len(temp_paths)) for t in transcriptions]
        return results
    finally:
        for path in temp_paths:
            if os.path.exists(path):
                os.unlink(path)


def create_app(**kwargs) -> Callable:
    model_card = kwargs.get("model_path", "omniASR_LLM_Unlimited_7B_v2") # model path is the model card name
    lang = kwargs.get("lang", "heb_Hebr")

    device: str = kwargs.get("device", "cuda")

    print(f'Loading omnilingual-asr model: {model_card} for language: {lang} on device: {device}')
    beam_search_config = Wav2Vec2LlamaBeamSearchConfig(nbest = 5)
    pipeline = ASRInferencePipeline(model_card=model_card, device=device, beam_search_config=beam_search_config)
    
    def in_pieces(entry):
        pieces = split_at_quiet(load_audio(entry))
        entries = [{"audio": {"array": piece, "sampling_rate": SAMPLE_RATE}} for piece in pieces]
        results = []
        for i in range(0, len(entries), MAX_PIECES_PER_BATCH):
            results += transcribe_batch(pipeline, entries[i : i + MAX_PIECES_PER_BATCH], lang)
        return join_pieces([t for t, _ in results]), sum(s for _, s in results), {"n_pieces": len(pieces)}

    def transcribe_fn(entries):
        if not isinstance(entries, list):
            entries = [entries]
        if "Unlimited" in model_card:
            return transcribe_batch(pipeline, entries, lang)
        return [in_pieces(entry) for entry in entries]

    return transcribe_fn
