"""Microsoft VibeVoice-ASR (microsoft/VibeVoice-ASR-HF), a multilingual model that also labels speakers and times.

Only the transcribed text is kept. The model takes no language setting: it detects the language itself.
Needs the `hf-new` dependency group (transformers>=5.3). The weights are about 17 GB in bf16, so a 24 GB GPU has little
room to spare: use --batch_size 1.
"""

import json
import re
import time
from typing import Callable

import librosa
import numpy as np
import torch
from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration

DEFAULT_MODEL = "microsoft/VibeVoice-ASR-HF"
# A Content value in invalid JSON: up to the quote that ends the field, or the end of a cut-off output.
CONTENT = re.compile(r'"Content"\s*:\s*"(.*?)(?:"\s*(?=\}|,\s*"(?:Start|End|Speaker|Content)"|\Z)|\Z)', re.S)


def spoken_text(output: str) -> str:
    """The text of one output, a JSON list such as [{"Start":0,"End":5.2,"Speaker":0,"Content":"text"}].

    The model writes the JSON itself, so it can be invalid (an unescaped quote in an acronym, or cut off at the token
    limit). transformers' own parser then raises, or returns the JSON as if it were the transcript."""
    output = output.strip().removeprefix("assistant").strip()
    try:
        segments = json.loads(output, strict=False)
        parts = [segment["Content"] for segment in segments if segment.get("Content")]
        return " ".join(part.strip() for part in parts)
    except (ValueError, TypeError, AttributeError):
        parts = [re.sub(r"\\[nrt]", " ", part).replace('\\"', '"') for part in CONTENT.findall(output)]
    if not parts and not output.startswith(("[", "{")):
        return output  # plain text
    return " ".join(part.strip() for part in parts)


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or DEFAULT_MODEL
    device = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading VibeVoice-ASR model {model_path} on {device}")
    processor = AutoProcessor.from_pretrained(model_path)
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16).to(device).eval()
    sample_rate = processor.feature_extractor.sampling_rate

    def resampled(entry):
        array = np.asarray(entry["audio"]["array"], dtype=np.float32)
        sr = entry["audio"]["sampling_rate"]
        return array if sr == sample_rate else librosa.resample(array, orig_sr=sr, target_sr=sample_rate)

    def transcribe(entries):
        if not isinstance(entries, list):
            entries = [entries]
        audios = [resampled(entry) for entry in entries]
        start_time = time.time()
        inputs = processor.apply_transcription_request(audio=audios).to(model.device, model.dtype)
        with torch.inference_mode():
            output_ids = model.generate(**inputs)
        new_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        texts = [spoken_text(output) for output in processor.decode(new_ids, skip_special_tokens=True)]
        per_entry_time = (time.time() - start_time) / len(entries)
        return [(text, per_entry_time) for text in texts]

    return transcribe
