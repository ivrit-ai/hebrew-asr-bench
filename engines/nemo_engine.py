"""Generic NVIDIA NeMo ASR engine, for Hebrew NeMo checkpoints such as Parakeet fine-tunes.

--model is one of:
  - a Hugging Face / NGC model id, loaded with ASRModel.from_pretrained. NeMo then picks <repo name>.nemo;
  - "owner/repo/file.nemo", for a Hub repo that holds several checkpoints;
  - a path to a local .nemo file.

Needs nemo_toolkit[asr], which is not in requirements.txt because it pins its own
torch and transformers versions. Install it in a separate environment.
"""

import contextlib
import os
import time
from typing import Callable

import librosa
import numpy as np
import torch

TARGET_SR = 16000
AUTOCAST_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def resolve_nemo_file(model_path: str) -> str:
    """Local path of a .nemo file; "owner/repo/file.nemo" is downloaded from the Hub."""
    parts = model_path.split("/")
    if os.path.exists(model_path) or len(parts) < 3 or "" in parts or parts[0] in (".", "..", "~"):
        return model_path
    from huggingface_hub import hf_hub_download

    return hf_hub_download("/".join(parts[:2]), "/".join(parts[2:]))


def create_app(**kwargs) -> Callable:
    from nemo.collections.asr.models import ASRModel

    model_path = kwargs["model_path"]
    device = kwargs.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading NeMo model {model_path} on {device}")
    if model_path.endswith(".nemo"):
        model = ASRModel.restore_from(resolve_nemo_file(model_path), map_location=device)
    else:
        model = ASRModel.from_pretrained(model_path, map_location=device)
    model.eval()
    # The checkpoint's own precision, unless --precision of scripts/gpu_eval.py asks for autocast.
    dtype = AUTOCAST_DTYPES.get(kwargs.get("precision"))

    def autocast():
        return torch.autocast(device.split(":")[0], dtype=dtype) if dtype else contextlib.nullcontext()

    def to_16k(entry):
        array = np.asarray(entry["audio"]["array"], dtype=np.float32)
        sr = entry["audio"]["sampling_rate"]
        if sr != TARGET_SR:
            array = librosa.resample(array, orig_sr=sr, target_sr=TARGET_SR)
        return array

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        audios = [to_16k(entry) for entry in entries]

        start_time = time.time()
        with torch.inference_mode(), autocast():
            hypotheses = model.transcribe(audios, batch_size=len(audios), verbose=False)
        elapsed = time.time() - start_time

        # Some NeMo versions return (best, all) for RNNT/TDT models.
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        per_entry_time = elapsed / len(entries)
        texts = [h.text if hasattr(h, "text") else str(h) for h in hypotheses]
        return [(text.strip(), per_entry_time) for text in texts]

    return transcribe
