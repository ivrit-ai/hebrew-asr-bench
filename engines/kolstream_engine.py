"""KolStream: MaorB/embeddinggemma-2-asr-hebrew-english-streaming, a Hebrew + English transducer on the
EmbeddingGemma 2 audio encoder.

--model is the Hugging Face repo id (default below) or a local copy of it.

The inference code is not on PyPI: it ships inside the model repo as the `kolstream/` package. This engine
downloads the repo and imports that package from it, so running it executes code from the model repo, much like
trust_remote_code. The commit that was run is recorded in the `engine_model_revision` column.

This is the full-context (batch) decoder with the repo's default beam. The repo also has streaming modes
("accurate" and "fast"); they are not run here.

Needs the `kolstream` dependency group (transformers>=5.19, soxr, sentencepiece) in its own environment.
The base encoder, google/embeddinggemma-2, is downloaded from the Hub on first load.
"""

import importlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from huggingface_hub import snapshot_download

DEFAULT_MODEL = "MaorB/embeddinggemma-2-asr-hebrew-english-streaming"


def _resolve_model_dir(model_path: str) -> tuple[str, str | None]:
    """Local dir as is; a repo id is downloaded. Returns (dir, commit hash or None)."""
    if os.path.isdir(model_path):
        return model_path, None
    local_dir = snapshot_download(model_path)
    # snapshot_download returns .../snapshots/<commit hash>
    return local_dir, Path(local_dir).name


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_dir, revision = _resolve_model_dir(model_path)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    KolStream = importlib.import_module("kolstream").KolStream

    print(f"Loading KolStream model {model_path} ({revision or 'local'}) on {device}")
    model = KolStream.from_pretrained(model_dir, device=device)
    # One model object is shared by --workers threads; its decoder keeps state, so calls are serialized.
    lock = threading.Lock()
    extra = {"model_revision": revision} if revision else {}

    def transcribe_one(entry):
        audio = np.asarray(entry["audio"]["array"], dtype=np.float32)
        with lock:
            start_time = time.time()
            text = model.transcribe(audio, sample_rate=entry["audio"]["sampling_rate"])
            elapsed = time.time() - start_time
        return text.strip(), elapsed, dict(extra)

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe_one(entry) for entry in entries]

    return transcribe
