import io
import os
import time
from typing import Any, Callable, Dict, Tuple

import faster_whisper
import soundfile


def transcribe(model, entry: Dict[str, Any]) -> Tuple[str, float]:
    wav_buffer = io.BytesIO()
    soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
    wav_buffer.seek(0)

    start_time = time.time()
    texts = []
    segs, dummy = model.transcribe(wav_buffer, language="he")
    for s in segs:
        texts.append(s.text)
    transcription_time = time.time() - start_time

    return " ".join(texts), transcription_time


def get_device_and_index(device: str) -> tuple[str, int | None]:
    if len(device.split(":")) == 2:
        device, device_index = device.split(":")
        device_index = int(device_index)
        return device, device_index

    return device, None


def resolve_model(model_path: str) -> str:
    """A Hub id with a subfolder ("owner/repo/ct2") is downloaded, since faster-whisper only loads the repo root.
    Anything else (a local path, "owner/repo", a size such as "large-v3") is passed on as is."""
    parts = model_path.split("/")
    if os.path.exists(model_path) or len(parts) < 3 or "" in parts or parts[0] in (".", "..", "~"):
        return model_path
    from huggingface_hub import snapshot_download

    subfolder = "/".join(parts[2:])
    root = snapshot_download("/".join(parts[:2]), allow_patterns=f"{subfolder}/*")
    return os.path.join(root, *parts[2:])


# --precision of scripts/gpu_eval.py -> CTranslate2 compute type. Without it, the precision the weights are saved in.
COMPUTE_TYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path")
    device: str = kwargs.get("device", "auto")
    device_index = None

    if len(device.split(",")) > 1:
        device_indexes = []
        base_device = None
        for device_instance in device.split(","):
            device, device_index = get_device_and_index(device_instance)
            base_device = base_device or device
            if base_device != device:
                raise ValueError("Multiple devices must be instances of the same base device (e.g cuda:0, cuda:1 etc.)")
            device_indexes.append(device_index)
        device = base_device
        device_index = device_indexes
    else:
        device, device_index = get_device_and_index(device)

    args = { 'device' : device }
    if device_index:
        args['device_index'] = device_index
    if kwargs.get("precision"):
        args['compute_type'] = COMPUTE_TYPES[kwargs["precision"]]

    print(f'Loading faster-whisper model: {model_path} on {device} with index: {device_index or 0}')
    model = faster_whisper.WhisperModel(resolve_model(model_path), **args)

    def transcribe_fn(entries):
        if not isinstance(entries, list):
            entries = [entries]
        return [transcribe(model, entry) for entry in entries]

    return transcribe_fn
