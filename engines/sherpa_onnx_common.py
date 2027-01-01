"""Shared pieces for the sherpa-onnx transducer engines: finding a model's files, the settings its card gives, and the
speech gate some packages use.

--model is a Hub id or a local path, in one of three layouts:
  org/repo             sherpa-onnx/{encoder,decoder,joiner}.int8.onnx and tokens.txt (thewh1teagle/zipformer2-66m-
                       streaming-he): greedy search with sherpa's endpoint rules, as live-transcribe runs it
  org/repo/<folder>    one export per folder (ttv20/zipformer2-he-personal-v4 and -v5): beam 4, no endpoints, as the
                       repo's transcribe.py decodes them
  org/repo/<file>.zip  one export per zip (ttv20/zipformer2-he-personal-v6), with beam and end padding in settings.json.
                       Extracted once into the Hugging Face cache and checked against its manifest.sha256. The Python
                       files in the zip are not extracted.
"""

import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
# transcribe.py of ttv20/zipformer2-he-personal-v4 and -v5.
FOLDER_BEAM = 4
FOLDER_TAIL_SECONDS = {"live": 1.6, "offline": 0.5}


@dataclasses.dataclass
class Model:
    directory: str
    mode: str  # "live" (streaming export) or "offline" (full context)
    encoder: str
    decoder: str
    joiner: str
    tokens: str
    decoding_method: str
    max_active_paths: int
    tail_seconds: float
    endpointing: bool = False
    vad: str | None = None  # silero_vad.onnx, if the package gates its live text on speech
    revision: str | None = None

    def files(self) -> dict:
        return {k: os.path.join(self.directory, getattr(self, k)) for k in ("tokens", "encoder", "decoder", "joiner")}

    def decoding(self) -> dict:
        """Recognizer arguments for the search. max_active_paths is left out of greedy search, which ignores it."""
        if self.decoding_method == "greedy_search":
            return {"decoding_method": self.decoding_method}
        return {"decoding_method": self.decoding_method, "max_active_paths": self.max_active_paths}


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while data := f.read(1 << 20):
            digest.update(data)
    return digest.hexdigest()


def _snapshot_revision(path: str) -> str | None:
    """The commit in a Hugging Face cache path (.../snapshots/<commit>/...)."""
    parts = Path(path).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts[:-1] else None


def extract_zip(zip_path: str, cache: str | None = None) -> str:
    """Extract a model zip once, into a folder named after its hash; safe when several processes start together."""
    cache = cache or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "extracted")
    target = os.path.join(cache, _sha256(zip_path))
    if os.path.isdir(target):
        return target
    os.makedirs(cache, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=cache)
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = [n for n in z.namelist() if not n.endswith((".py", "/"))]
            if any(os.path.basename(n) != n for n in names):
                raise ValueError(f"{zip_path}: expected files only at the top level")
            for name in names:
                z.extract(name, tmp)
        for line in Path(tmp, "manifest.sha256").read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            if name in names and _sha256(os.path.join(tmp, name)) != expected:
                raise ValueError(f"{zip_path}: checksum mismatch on {name}")
        try:
            os.rename(tmp, target)
        except OSError:  # another process finished first
            if not os.path.isdir(target):
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return target


def _download(model_path: str) -> tuple[str, str | None]:
    """(local directory, Hub commit) of a model id or local path."""
    revision = None
    if not os.path.exists(model_path):
        import huggingface_hub

        repo, sub = "/".join(model_path.split("/")[:2]), "/".join(model_path.split("/")[2:])
        if sub.endswith(".zip"):
            model_path = huggingface_hub.hf_hub_download(repo, sub)
        else:
            root = huggingface_hub.snapshot_download(repo, allow_patterns=[f"{sub or 'sherpa-onnx'}/*"])
            model_path = os.path.join(root, sub) if sub else root
        revision = _snapshot_revision(os.path.join(model_path, ""))
    if model_path.endswith(".zip"):
        model_path = extract_zip(model_path)
    return model_path, revision


def resolve_model(model_path: str, mode: str) -> Model:
    """The model's files and settings. `mode` is what the engine can run: "live" or "offline"."""
    directory, revision = _download(model_path)
    settings_path = os.path.join(directory, "settings.json")
    encoders = sorted(Path(directory).glob("encoder-*.onnx"))
    if os.path.exists(settings_path):
        cfg = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        unsupported = {"lm", "spelling"} & set(cfg)
        if unsupported:
            raise ValueError(f"{model_path}: settings this harness does not apply: {sorted(unsupported)}")
        vad = os.path.join(directory, "silero_vad.onnx")
        model = Model(
            directory, cfg["mode"], cfg["encoder"], cfg["decoder"], cfg["joiner"], cfg["tokens"],
            decoding_method="modified_beam_search", max_active_paths=cfg["max_active_paths"],
            tail_seconds=cfg["tail_seconds"], vad=vad if os.path.exists(vad) else None,
        )
    elif encoders:
        name = encoders[0].name
        found = "live" if "-chunk-" in name else "offline"
        model = Model(
            directory, found, name, name.replace("encoder", "decoder"), name.replace("encoder", "joiner"), "tokens.txt",
            decoding_method="modified_beam_search", max_active_paths=FOLDER_BEAM, tail_seconds=FOLDER_TAIL_SECONDS[found],
        )
    else:
        sherpa_dir = os.path.join(directory, "sherpa-onnx")
        model = Model(
            sherpa_dir if os.path.isdir(sherpa_dir) else directory, "live",
            "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt",
            decoding_method="greedy_search", max_active_paths=1, tail_seconds=1.5, endpointing=True,
        )
    if model.mode != mode:
        raise ValueError(f"{model_path} is a {model.mode} export; this engine runs {mode} exports")
    model.revision = revision
    return model


class SpeechGate:
    """Opens once Silero VAD hears speech and the samples are not constant, as presence.py in the v6 zips does.

    It only hides text; the audio goes to the recognizer unchanged.
    """

    THRESHOLD = 0.20
    FRAME, CONTEXT = 512, 64

    def __init__(self, vad_path: str):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = onnxruntime.InferenceSession(vad_path, options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.buffer = np.zeros(self.CONTEXT, dtype=np.float32)
        self.low, self.high = float("inf"), float("-inf")
        self.speech = self.open = False

    def _hears_speech(self, samples: np.ndarray, final: bool) -> bool:
        buf = np.concatenate((self.buffer, samples))
        if final:
            buf = np.pad(buf, (0, -(len(buf) - self.CONTEXT) % self.FRAME))
        while len(buf) >= self.CONTEXT + self.FRAME:
            score, self.state = self.net.run(None, {
                "input": buf[None, : self.CONTEXT + self.FRAME], "state": self.state,
                "sr": np.array(SAMPLE_RATE, dtype=np.int64),
            })
            if float(score[0, 0]) >= self.THRESHOLD:
                return True
            buf = buf[self.FRAME :]
        self.buffer = buf.copy()
        return False

    def accept(self, samples: np.ndarray, final: bool = False) -> bool:
        if self.open:
            return True
        if samples.size:
            self.low, self.high = min(self.low, float(samples.min())), max(self.high, float(samples.max()))
        self.speech = self.speech or self._hears_speech(samples, final)
        self.open = self.speech and self.high > self.low
        return self.open
