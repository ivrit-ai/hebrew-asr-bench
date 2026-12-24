"""Run configuration of a real-time Whisper engine.

The defaults are the controlled track of docs/streaming-whisper-plan.md (section 6.1): fp16, Hebrew forced, beam 5,
no initial prompt, word timestamps, 100 ms frames. RT_WHISPER_CONFIG may name a YAML file that overrides any of it:

    model:   {revision: 72ad623a3794..., compute_type: int8_float16, num_workers: 1}
    decode:  {beam_size: 1, initial_prompt: null, condition_on_previous_text: null, temperature: null}
    session: {frame_ms: 100}
    backend_options: {same_output_threshold: 10}     # framework-specific, never compared across frameworks

--model and --device always come from the command line. The resolved config, defaults included, goes into every
clip's extra (engine_config), so a run can be rebuilt from its output.
"""

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Optional

CONFIG_ENV = "RT_WHISPER_CONFIG"
SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class ModelConfig:
    repo: str  # Hub id or local dir of a CTranslate2 Whisper model
    revision: Optional[str] = None  # Hub commit; None = the current main, resolved and recorded at load
    device: str = "auto"  # auto | cpu | cuda | cuda:N
    compute_type: Optional[str] = None  # None = float16 on CUDA, int8 on the CPU
    num_workers: int = 1  # CTranslate2 calls that may run at once on the shared model

    def resolved_device(self) -> tuple[str, int]:
        """("cuda", index) or ("cpu", 0). auto picks CUDA when CTranslate2 sees a GPU."""
        device = self.device or "auto"
        if device == "auto":
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        if device.startswith("cuda"):
            return "cuda", int(device.split(":")[1]) if ":" in device else 0
        return "cpu", 0

    def resolved_compute_type(self) -> str:
        if self.compute_type:
            return self.compute_type
        return "float16" if self.resolved_device()[0] == "cuda" else "int8"


@dataclass(frozen=True)
class DecodeConfig:
    """Passed to every transcribe call by TimedModel. None = leave the framework's own value."""

    language: str = "he"
    beam_size: Optional[int] = 5
    initial_prompt: Optional[str] = None
    condition_on_previous_text: Optional[bool] = None
    temperature: Optional[tuple] = None
    word_timestamps: bool = True  # set through each framework's own option, not forced on every call

    def overrides(self) -> dict:
        """The transcribe kwargs TimedModel forces on every call."""
        forced = {"language": self.language}
        for key in ("beam_size", "initial_prompt", "condition_on_previous_text", "temperature"):
            value = getattr(self, key)
            if value is not None:
                forced[key] = list(value) if key == "temperature" else value
        return forced


@dataclass(frozen=True)
class SessionConfig:
    frame_ms: int = 100  # audio fed per call; pacing is always real time
    sample_rate: int = SAMPLE_RATE
    flush_timeout_s: float = 60.0


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    backend_options: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, values: dict, where: str):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}")
    if cls is DecodeConfig and values.get("temperature") is not None:
        t = values["temperature"]
        values = {**values, "temperature": tuple(t) if isinstance(t, (list, tuple)) else (t,)}
    return cls(**values)


def load_run_config(model_path: str, device: Optional[str] = None, path: Optional[str] = None,
                    overrides: Optional[dict[str, Any]] = None) -> RunConfig:
    """The run's config: defaults, then the YAML at `path` (or $RT_WHISPER_CONFIG), then `overrides`."""
    if not model_path:
        raise ValueError("--model is required: a Hub id or local dir of a CTranslate2 Whisper model")
    data: dict = {}
    path = path or os.environ.get(CONFIG_ENV)
    if path:
        import yaml

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        unknown = set(data) - {"model", "decode", "session", "backend_options"}
        if unknown:
            raise ValueError(f"unknown sections in {path}: {sorted(unknown)}")
    for section, values in (overrides or {}).items():
        data[section] = {**data.get(section, {}), **values}

    model_values = {**data.get("model", {}), "repo": model_path}
    if device:
        model_values["device"] = device
    return RunConfig(
        model=_build(ModelConfig, model_values, "model"),
        decode=_build(DecodeConfig, data.get("decode", {}), "decode"),
        session=_build(SessionConfig, data.get("session", {}), "session"),
        backend_options=dict(data.get("backend_options", {})),
    )
