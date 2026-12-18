"""Generic NVIDIA NeMo ASR engine, for Hebrew NeMo checkpoints such as Parakeet fine-tunes.

--model is one of:
  - a Hugging Face / NGC model id, loaded with ASRModel.from_pretrained. NeMo then picks <repo name>.nemo;
  - "owner/repo/file.nemo", for a Hub repo that holds several checkpoints;
  - a path to a local .nemo file.

Needs nemo_toolkit[asr], which is not in requirements.txt because it pins its own
torch and transformers versions. Install it in a separate environment.
"""

import contextlib
import gc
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


@contextlib.contextmanager
def sdpa_attention(model):
    """Compute the model's attention with torch's SDPA: the same formula and weights, with fewer full-size score matrices."""
    modules = [module for module in model.modules() if hasattr(module, "use_pytorch_sdpa")]
    before = [module.use_pytorch_sdpa for module in modules]
    for module in modules:
        module.use_pytorch_sdpa = True
    try:
        yield
    finally:
        for module, value in zip(modules, before):
            module.use_pytorch_sdpa = value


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

        def run():
            start_time = time.time()
            with torch.inference_mode(), autocast():
                result = model.transcribe(audios, batch_size=len(audios), verbose=False)
            return result, time.time() - start_time

        hypotheses = None
        try:
            hypotheses, elapsed = run()
        except torch.cuda.OutOfMemoryError:
            if len(audios) > 1:
                raise  # scripts/gpu_eval.py retries the batch in halves
        if hypotheses is None:
            # A 15-minute call needs over 22 GB with NeMo's own attention code. Retried outside the except block:
            # the traceback keeps the failed attempt's tensors alive.
            print("Out of GPU memory with one clip; retrying it with SDPA attention", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            with sdpa_attention(model):
                hypotheses, elapsed = run()

        # Some NeMo versions return (best, all) for RNNT/TDT models.
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        per_entry_time = elapsed / len(entries)
        texts = [h.text if hasattr(h, "text") else str(h) for h in hypotheses]
        return [(text.strip(), per_entry_time) for text in texts]

    return transcribe
