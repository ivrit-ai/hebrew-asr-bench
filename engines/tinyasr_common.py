"""TinyASR (github.com/dkaraush/tinyasr, by Telegram) through its C API, for the batch and the real-time engine.

The library is not on PyPI: the package of that name is a third-party binding whose live sessions stop after five
minutes. scripts/vm_setup_tinyasr.sh builds it as a shared library at a pinned commit; TINYASR_LIB is its path. The
models come from Hugging Face at a pinned revision, and are read into memory.

One Models object serves every worker thread. The library's sessions are not thread-safe, so each clip opens its own.
"""

import ctypes
import gzip
import json
import os

import numpy as np

DEFAULT_MODEL = "TelegramMessenger/TinyASR"
MODEL_REVISION = "e536ec4abc61625b162a37275b9bdb6b23c1cc5d"
LANGUAGE = "he"
SAMPLE_RATE = 16_000
API_VERSION = 10
ERR_LEN = 512

_P, _S, _U32, _SIZE = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_size_t
_PCM = ctypes.POINTER(ctypes.c_float)
# name: (result, arguments), from include/tinyasr.h
SIGNATURES = {
    "tinyasr_version": (_U32, []),
    "tinyasr_load": (_P, [_S, _SIZE, _S, _SIZE, _S, _SIZE]),
    "tinyasr_free": (None, [_P]),
    "tinyasr_set_threads": (None, [_P, _U32]),
    "tinyasr_session_new": (_P, [_P, _S, _P, _U32, ctypes.c_int, _S, _SIZE]),
    "tinyasr_session_push": (_S, [_P, _PCM, _SIZE]),
    "tinyasr_session_finish": (_S, [_P]),
    "tinyasr_session_free": (None, [_P]),
    "tinyasr_file_new": (_P, [_P, _S, _U32, _S, _SIZE]),
    "tinyasr_file_push": (None, [_P, _PCM, _SIZE]),
    "tinyasr_file_finish": (None, [_P]),
    "tinyasr_file_next": (_S, [_P]),
    "tinyasr_file_free": (None, [_P]),
}


def load_library(path: str):
    lib = ctypes.CDLL(path)
    for name, (restype, argtypes) in SIGNATURES.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    version = lib.tinyasr_version()
    if version != API_VERSION:
        raise RuntimeError(f"{path} has TinyASR API version {version}; this engine was written for {API_VERSION}")
    return lib


def _pcm(samples: np.ndarray):
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    return samples.ctypes.data_as(_PCM), len(samples), samples  # the array is returned so that it outlives the call


def join_words(words: list[dict]) -> str:
    return "".join(("" if w.get("join") else " ") + w["text"] for w in words).strip()


class Models:
    """The Hebrew recognizer and Silero VAD, with the library's defaults (beam 4 for full-context passes)."""

    def __init__(self, model_path: str | None = None):
        from huggingface_hub import hf_hub_download

        repo = model_path or DEFAULT_MODEL
        self.library = os.environ["TINYASR_LIB"]
        self.num_threads = int(os.environ.get("TINYASR_NUM_THREADS") or 1)
        self.lib = load_library(self.library)
        data = []
        for name in (f"models/{LANGUAGE}.tzf.gz", "models/silero_vad.onnx.gz"):
            with gzip.open(hf_hub_download(repo, name, revision=MODEL_REVISION)) as f:
                data.append(f.read())
        asr, vad = data
        err = ctypes.create_string_buffer(ERR_LEN)
        self.handle = self._checked(self.lib.tinyasr_load(asr, len(asr), vad, len(vad), err, ERR_LEN), err)
        self.lib.tinyasr_set_threads(self.handle, self.num_threads)

    @staticmethod
    def _checked(handle, err):
        if not handle:
            raise RuntimeError(f"TinyASR: {err.value.decode('utf-8', 'replace')}")
        return handle

    def details(self) -> dict:
        return {
            "device": "cpu",
            "library": os.path.basename(self.library),
            "model_revision": MODEL_REVISION,
            "num_threads": self.num_threads,
        }

    def transcribe_file(self, samples: np.ndarray, chunk_seconds: int = 10) -> list[dict]:
        """The words of a whole recording: the full-context pass, fed in chunks as the integration guide does."""
        lib, err, words = self.lib, ctypes.create_string_buffer(ERR_LEN), []
        file = self._checked(lib.tinyasr_file_new(self.handle, LANGUAGE.encode(), 0, err, ERR_LEN), err)

        def drain():
            while (piece := lib.tinyasr_file_next(file)) is not None:
                words.extend(json.loads(piece))

        try:
            step = chunk_seconds * SAMPLE_RATE
            for i in range(0, len(samples), step):
                pointer, n, _keep = _pcm(samples[i : i + step])
                lib.tinyasr_file_push(file, pointer, n)
                drain()
            lib.tinyasr_file_finish(file)
            drain()
        finally:
            lib.tinyasr_file_free(file)
        return words


class LiveSession:
    """One live clip. push() and finish() return the library's events."""

    def __init__(self, models: Models):
        self.lib = models.lib
        err = ctypes.create_string_buffer(ERR_LEN)
        self.handle = models._checked(
            self.lib.tinyasr_session_new(models.handle, LANGUAGE.encode(), None, 0, 0, err, ERR_LEN), err
        )

    def push(self, samples: np.ndarray) -> list[dict]:
        pointer, n, _keep = _pcm(samples)
        return json.loads(self.lib.tinyasr_session_push(self.handle, pointer, n) or b"[]")

    def finish(self) -> list[dict]:
        return json.loads(self.lib.tinyasr_session_finish(self.handle) or b"[]")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.tinyasr_session_free(self.handle)
