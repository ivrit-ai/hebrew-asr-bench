import importlib.util
import json
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENGINES_DIR = REPO_ROOT / "engines"

sys.path.insert(0, str(REPO_ROOT))

import evaluate_model  # noqa: E402


def stub_modules(*names):
    """Return {module_name: MagicMock} for each dotted name and its parents, with children linked as attributes.

    Put the result in sys.modules so `import a.b` and `from a.b import c` resolve to mocks.
    """
    mods = {}
    for name in names:
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            mods.setdefault(".".join(parts[:i]), mock.MagicMock(name=".".join(parts[:i])))
    for name, module in mods.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(mods[parent], child, module)
    return mods


def fake_librosa():
    """librosa stand-in: resample returns zeros of the right length."""
    mods = stub_modules("librosa")

    def resample(y, orig_sr, target_sr):
        return np.zeros(int(round(len(y) * target_sr / orig_sr)), dtype=np.float32)

    mods["librosa"].resample.side_effect = resample
    return mods


def fake_dotenv():
    """Keep tests from reading a developer's real .env file."""
    return stub_modules("dotenv")


def make_entry(seconds=1.0, sr=16000, text="שלום עולם"):
    rng = np.random.default_rng(0)
    return {
        "audio": {"array": (rng.standard_normal(int(seconds * sr)) * 0.01).astype(np.float32), "sampling_rate": sr},
        "text": text,
    }


def load_engine(name, fakes=None, model_path=None, **kwargs):
    """Import engines/<name>_engine.py with `fakes` in sys.modules, then call create_app().

    The engine's globals keep their references to the fakes after the patch is undone.
    """
    fakes = {**fake_dotenv(), **(fakes or {})}
    path = ENGINES_DIR / f"{name}_engine.py"
    before = set(sys.modules)
    with mock.patch.dict(sys.modules, fakes):
        spec = importlib.util.spec_from_file_location(f"engine_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        transcribe = module.create_app(model_path=model_path, **kwargs)
        # Real modules first imported here (e.g. torch) must survive the patch: torch can't be imported twice.
        real = {k: v for k, v in sys.modules.items() if k not in before and k not in fakes}
    sys.modules.update(real)
    return module, transcribe


def assert_contract(results, n, texts=None):
    """The contract evaluate_model.process_entry relies on: a list with one (str, float) or
    (str, float, dict) per entry. Returns the extra dicts."""
    assert isinstance(results, list), f"expected list, got {type(results).__name__}"
    assert len(results) == n
    extras = []
    for result in results:
        assert isinstance(result, tuple) and len(result) in (2, 3)
        text, seconds = result[0], result[1]
        assert isinstance(text, str)
        assert isinstance(seconds, float)
        assert seconds >= 0
        extra = result[2] if len(result) == 3 else {}
        assert isinstance(extra, dict)
        # extra becomes columns of the published CSVs; request, job and session ids belong in raw_response only.
        ids = [k for k in extra if k == "id" or k.endswith("_id")]
        assert not ids, f"provider ids in the published columns: {ids}"
        raw = extra.get("raw_response")
        if raw is not None:
            json.dumps(evaluate_model.to_jsonable(raw), ensure_ascii=False)
        json.dumps({k: v for k, v in extra.items() if k != "raw_response"})  # must be serializable into the results CSV
        extras.append(extra)
    if texts is not None:
        assert [r[0] for r in results] == texts
    return extras


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """`retry` and polling loops call time.sleep; tests never need to wait."""
    monkeypatch.setattr(time, "sleep", lambda *_: None)


class FakeWebSocket:
    """Stand-in for a websockets sync connection.

    `script(sent)` is called for every client message (str or bytes) and returns server messages to
    queue (dicts are sent as JSON). `opening` messages are queued at connect time.
    """

    def __init__(self, script=None, opening=()):
        import threading

        self.sent = []
        self.closed = False
        self._queue = []
        self._cond = threading.Condition()
        self._script = script or (lambda sent: [])
        for message in opening:
            self._push(message)

    def _push(self, message):
        with self._cond:
            self._queue.append(json.dumps(message) if isinstance(message, dict) else message)
            self._cond.notify_all()

    def send(self, message, text=None):
        self.sent.append(message)
        for reply in self._script(message) or []:
            self._push(reply)

    def recv(self, timeout=None, decode=None):
        with self._cond:
            if not self._queue:
                self._cond.wait(timeout)
            if not self._queue:
                raise TimeoutError
            return self._queue.pop(0)

    def close(self, *args, **kwargs):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def json_sent(self):
        """Client text messages decoded from JSON."""
        return [json.loads(m) for m in self.sent if isinstance(m, str)]

    def audio_sent(self):
        return b"".join(m for m in self.sent if isinstance(m, (bytes, bytearray)))


def fake_connect(ws, calls):
    """A replacement for websockets.sync.client.connect that records (url, headers) and returns ws."""

    def connect(url, additional_headers=None, **kwargs):
        calls.append({"url": url, "headers": dict(additional_headers or {}), **kwargs})
        return ws

    return connect
