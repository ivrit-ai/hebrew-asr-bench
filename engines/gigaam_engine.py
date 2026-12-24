"""GigaAM-He: asfberlin/fast-hebrew-asr, a 220M character CTC model on the GigaAM encoder.

--model is the Hugging Face repo id. The model was trained on segments of up to 20 s, so clips go through the repo's own
longform.py, which cuts at silences; its card's eval-whatsapp score was made the same way.

This runs code from the model repo and unpickles its checkpoint, much like trust_remote_code. The commit that was run is
recorded in the `engine_model_revision` column. Needs the `gigaam` dependency group in its own environment.
"""

import importlib.util
import io
import time
from pathlib import Path
from typing import Callable

import gigaam
import librosa
import numpy as np
import soundfile
import torch
from huggingface_hub import snapshot_download

DEFAULT_MODEL = "asfberlin/fast-hebrew-asr"
CHECKPOINT = "gigaam-he-twostage.ckpt"
SAMPLE_RATE = 16000


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # snapshot_download returns .../snapshots/<commit hash>
    model_dir = Path(snapshot_download(model_path, allow_patterns=[CHECKPOINT, "longform.py", "*.json"]))
    spec = importlib.util.spec_from_file_location("gigaam_he_longform", model_dir / "longform.py")
    longform = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(longform)

    print(f"Loading GigaAM model {model_path} ({model_dir.name}) on {device}")
    model = gigaam.load_model(str(model_dir / CHECKPOINT), device=device)
    extra = {"model_revision": model_dir.name}

    def transcribe_one(entry):
        array = np.asarray(entry["audio"]["array"], dtype=np.float32)
        sr = entry["audio"]["sampling_rate"]
        if sr != SAMPLE_RATE:
            array = librosa.resample(array, orig_sr=sr, target_sr=SAMPLE_RATE)
        # longform.py reads its input with soundfile, which also takes a file object.
        wav = io.BytesIO()
        soundfile.write(wav, array, SAMPLE_RATE, format="WAV", subtype="FLOAT")
        wav.seek(0)
        start_time = time.time()
        text = longform.transcribe_long(model, wav)
        return text.strip(), time.time() - start_time, dict(extra)

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
