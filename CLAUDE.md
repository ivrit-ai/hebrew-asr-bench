# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Evaluation harness and results behind the ivrit.ai Hebrew transcription leaderboard. README.md has the full engine/model/credential table, dataset list and results layout.

## Commands

```bash
# Test env (what CI uses, Python 3.12). Dependencies are PEP 735 groups, not extras; there is no installable package.
uv venv --python 3.12
uv pip install --torch-backend cpu torch
uv pip install --group test --group api

pytest                                            # full suite, a few minutes; no network, GPU or keys
pytest tests/test_engines.py::test_deepgram       # one test
pytest tests/test_engines.py -k "rt"              # subset

# Smoke-test an engine on one dataset (runs the whole split, and calls the real, billed API)
python evaluate_model.py --engine engines/<file> --model <model> \
    --dataset google/fleurs:test:transcription --name he_il --output /tmp/out.csv --workers 1

# Full suite for one model, then rebuild the leaderboard file
python run_bench.py --engine engines/<file> --model <model> --output-dir results/<run-name>
python summarize.py                               # writes results/summary.json

python publish_results.py --stage publish/        # stage only; --push <repo> uploads
python site/build.py                              # leaderboard page from results/summary.json -> site/dist/ (Hebrew) and site/dist/en/
python scripts/deploy_site.py                     # build to a temp folder, diff with the deploy repo; --apply commits, --check checks live
```

- `--dataset` is `hf_id:split:text_column`; `--name` is the HF config.
- `evaluate_model.py` silently reuses an existing output CSV unless given `--overwrite`. Rows are saved to `<output>.partial.jsonl` as they arrive; rerun the same command without `--overwrite` to resume an interrupted run, including an `--overwrite` run (`--overwrite` starts over). `interrupted_run` in `run_bench.py` must recognise the header `PartialResults` writes.
- `nemo` and `hf-new` groups conflict with the `local` pins: one env each. If the checkout is in a synced folder such as Dropbox, keep the venv outside it.
- The live leaderboard page is on xhost and is updated by hand (README, "The leaderboard page"); the `release` skill (`.claude/skills/release/`) has the full order from results to deploy. `site/build.py --out` deletes every file in its target, `.git` included: never point it at the deploy repo.
- New page text goes into `site/strings.yaml` in both languages (Hebrew is the key; README, "The leaderboard page"); the build fails on Hebrew without English.
- The OCR page (`/ocr/`) is built in the same `site/build.py` run from `results/ocr/summary.json`, which ocr-eval exports; never edit that file by hand (README, "The OCR page").
- Formatting config is black with line length 120 and isort's black profile; CI runs only pytest.

## Architecture

Data flow: `run_bench.py` → (subprocess per dataset) `evaluate_model.py` → engine → `results/<run>/<dataset>.csv` + `run.json` → `summarize.py` → `results/summary.json` (read by the leaderboard page), and separately → `publish_results.py` → HF dataset repo with per-clip outputs.

**Engines** are standalone files loaded by path, not a package. `create_app(model_path=..., device=..., **kwargs)` returns `transcribe(entries)`: a list of dataset entries in, a list of `(text, seconds)` or `(text, seconds, extra)` out, even for batch size 1. Keys of the `extra` dict become `engine_<key>` CSV columns and must be JSON-serializable. The exception is `raw_response`, the provider's full response as any SDK object: `evaluate_model.py` converts it and saves it to `<dataset>.responses.jsonl.gz`, which is not published. Every API engine must return it. Request, job and session ids belong only there, since the CSVs are published; tests reject `*_id` keys in `extra`. Because they are loaded by path, `*_rt_engine.py` files add their own directory to `sys.path` to import `realtime_common`.

**Parallelism** has two modes. `thread` shares one `transcribe` across `--workers` threads, so engines must be thread-safe. `process` spawns one worker per entry in `--devices`; each imports the engine and loads the dataset itself, to avoid inheriting a CUDA context.

**Provenance**: `run_bench.py` resolves each dataset's current Hub commit, passes it as `--revision`, and records it in `run.json`. One output dir holds one model+engine; it refuses to mix them without `--overwrite`. A dataset that is inaccessible or fails is skipped; the run continues, lists what is missing at the end and exits 1.

**Scoring**: `summarize.py` ignores the WER columns in the CSVs and recomputes WER from raw texts with the current normalizer. The CSV `model` column wins over `run.json`. Category and display name come from `results/models.yaml`; a key `<engine file>::<model id>` wins over the bare id, and an `engine:` field restricts an entry to that engine. This is how batch and real-time runs of the same id get separate rows. `same_as: <model id>` leaves a run out of the summary, for a vendor that returned another model's output.

**Audio LLMs** (`gemini_engine.py` chat models, `openai_audio_llm_engine.py`) take a prompt variant in the model id: `@empty`, `@en`, `@he` (default `he`). Run all three; `summarize.py` aggregates mean/min/max using the latest run of each variant, and the leaderboard page shows the prompt with the best mean over the active sets.

**Real-time engines** use `realtime_common.py`: `paced_chunks` sends at real-time speed, `run_session` sends in a thread while reading server messages until `on_message` returns True, and `StreamClock` produces the latency fields. Raw engine times count from the first audio byte; `summarize.py` subtracts `speech_start_s` (measured in `evaluate_model.py`) and uses only clips of 10 s or more for first-text times. Each vendor signals end of stream differently; the engine docstrings describe it.

## Adding an engine

Tests enforce 1 and 2, and the `load_dotenv()` call in 3 once the engine is listed:
1. `test_<name>` in `tests/test_engines.py` for `engines/<name>_engine.py`, using `load_engine`, `assert_contract`, and `FakeWebSocket` for real-time (all in `tests/conftest.py`).
2. Every `os.environ` key it reads listed in `.env.example`.
3. For API engines, call `load_dotenv()` and add the name to `API_ENGINES` in that test file.
4. Entries in `results/models.yaml` (otherwise the category is `unknown`) and `results/pricing.yaml` (with a source; `null` if unchecked), and a row in the README table.
5. If it uses a vendor SDK, a check in `tests/test_sdk_surface.py` for the parameters it passes: mocks can't catch SDK renames.

## Adding a dataset

1. An entry in `DATASETS` in `run_bench.py`, and the counts in `tests/test_run_bench.py`.
2. An entry in `site/datasets.yaml`. Keep it `legacy` until every model has been run on it: a model that lacks an `active` set gets no mean.
3. A row in the README table. If clips must be dropped or corrected, use a build script that pins the source commit and lists every change, as `scripts/build_hanna.py` does.

## Rules

- Don't change `HebrewTextNormalizer` or its two helper functions in `evaluate_model.py`. A sha256 of their source is pinned in `tests/test_evaluate.py` (even a comment edit breaks it), because published WERs must stay comparable.
- Keep vendor sampling settings at their defaults; no per-vendor tuning.
- Real-time audio must be paced at real-time speed, or the latency numbers mean nothing.
- No real API calls in tests or CI.
