"""Audio loading and splitting shared by the engines of models that can't take long recordings in one pass."""

import numpy as np

SAMPLE_RATE = 16000
MAX_PIECE_SECONDS = 30
SEARCH_SECONDS = 15
QUIET_WINDOW_SECONDS = 0.2


def load_audio(entry) -> np.ndarray:
    """Mono float32 samples of a dataset entry at SAMPLE_RATE."""
    samples = np.asarray(entry["audio"]["array"], dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if entry["audio"]["sampling_rate"] != SAMPLE_RATE:
        import librosa

        samples = librosa.resample(samples, orig_sr=entry["audio"]["sampling_rate"], target_sr=SAMPLE_RATE)
    return samples


def split_at_quiet(samples: np.ndarray) -> list[np.ndarray]:
    """Pieces of at most MAX_PIECE_SECONDS, cut in the middle of the quietest window before the limit."""
    limit, search = MAX_PIECE_SECONDS * SAMPLE_RATE, SEARCH_SECONDS * SAMPLE_RATE
    window = int(QUIET_WINDOW_SECONDS * SAMPLE_RATE)
    pieces = []
    while len(samples) > limit:
        start = limit - search
        energy = np.concatenate(([0.0], np.cumsum(samples[start:limit].astype(np.float64) ** 2)))
        cut = start + int(np.argmin(energy[window:] - energy[:-window])) + window // 2
        pieces.append(samples[:cut])
        samples = samples[cut:]
    return pieces + [samples]


def join_pieces(texts) -> str:
    return " ".join(t for t in (text.strip() for text in texts) if t)
