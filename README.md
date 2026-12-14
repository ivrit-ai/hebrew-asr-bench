# hebrew-asr-bench

Evaluation code and results for the [ivrit.ai Hebrew transcription leaderboard](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard).

Moved out of [ivrit-ai/asr-training](https://github.com/ivrit-ai/asr-training) with its history. The text normalizer
(`HebrewTextNormalizer` in `evaluate_model.py`) is unchanged, so new scores stay comparable with the old ones;
`tests/test_evaluate.py` pins it and fails if it changes.

## Install

Dependencies are split into groups (pip >= 25.1 or uv):

| Group | For |
| --- | --- |
| `core` | the harness: datasets, jiwer, the normalizer, torch |
| `api` | commercial API engines (vendor SDKs) |
| `local` | faster-whisper, whisper.cpp, HF Whisper, sherpa-onnx (pins `transformers==4.48.1`) |
| `nemo` | `nemo_engine.py`; use a separate env |
| `hf-new` | `transformers_pipeline_engine.py` with models that need a newer transformers; use a separate env |
| `test` | `core` plus pytest |

```bash
pip install --group core --group api
# or
uv venv && uv pip install --group core --group api
```

API keys can go in a `.env` file in the repo root (gitignored); the API engines load it.

## Running the bench

`run_bench.py` runs every dataset in the suite with one engine and model:

```bash
python run_bench.py \
    --engine engines/faster_whisper_engine.py \
    --model /path-to-your-ct2-whisper-model \
    --output-dir results/<run-name> \
    --overwrite
```

It writes one CSV per dataset plus `run.json` (model, engine, date, the Hub revision of each dataset) and `machine.json`.

To try an engine on a few clips first, call `evaluate_model.py` on one dataset:

```bash
python evaluate_model.py --engine engines/<file> --model <model> \
    --dataset google/fleurs:test:transcription --name he_il --output /tmp/<name>.csv --workers 1
```

### Engine contract

`create_app(model_path=..., device=..., **kwargs)` returns `transcribe(entries)`, which takes a **list** of dataset
entries and returns a **list** of `(text, seconds)`, one per entry. `evaluate_model.process_entry` always passes a list,
even with `--batch-size 1`. `tests/test_engines.py` checks this for every engine.

### Commercial APIs and audio LLMs

| Engine file | `--model` examples | Credentials |
| --- | --- | --- |
| `assemblyai_engine.py` | `assemblyai-stt-3-7`, `universal-2` | `ASSEMBLYAI_API_KEY` |
| `speechmatics_engine.py` | `enhanced`, `standard`, `melia-1` | `SPEECHMATICS_API_KEY` |
| `azure_fast_transcription_engine.py` | `fast`, `llm-speech`, `MAI-Transcribe-2.5` | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_ENDPOINT` |
| `google_chirp3_engine.py` | `chirp_3` | `GOOGLE_CLOUD_PROJECT` + ADC, `CHIRP3_GCS_BUCKET` for clips over 55 s |
| `google_speech_engine.py` | (STT v1) | ADC |
| `gemini_engine.py` | `gemini-3.5-transcribe`, `gemini-3.8-flash@he` | `GEMINI_API_KEY` |
| `openai_api_engine.py` | `gpt-transcribe`, `whisper-1` | `OPENAI_API_KEY` |
| `openai_audio_llm_engine.py` | `gpt-audio-1.5@he` | `OPENAI_API_KEY` |
| `elevenlabs_engine.py` | `scribe_v3` | `ELEVENLABS_API_KEY` |
| `deepgram_engine.py` | `nova-3` | `DEEPGRAM_API_KEY` |
| `soniox_engine.py` | `stt-async-v4`, `stt-rt-v4` | `SONIOX_API_KEY` |
| `yoob_engine.py` | Yoob model id | `YOOB_API_KEY` |
| `amazon_transcribe_engine.py` | `batch`, `stream` | AWS credentials |
| `runpod_faster_whisper_engine.py` | CT2 model id | `RUNPOD_API_KEY`, `RUNPOD_ENDPOINT` |

For general audio LLMs (Gemini Flash, gpt-audio) the part after `@` picks the prompt: `empty` (audio only), `en` or `he`.
Run all three and report the mean and the range; sampling settings are left at each vendor's defaults.

### Local models

- `faster_whisper_engine.py`, `whisper_cpp_engine.py`, `ivrit_streaming_engine.py`, `transformers_engine.py`, `openai_whisper_engine.py`: Whisper variants.
- `sherpa_onnx_streaming_engine.py`, `nemotron_asr_engine.py`, `omnilingual_engine.py`: other open models.
- `nemo_engine.py`: NeMo checkpoints (a Hugging Face id or a local `.nemo` file). Needs the `nemo` group in its own env.
- `transformers_pipeline_engine.py`: any `automatic-speech-recognition` pipeline model, e.g. TDT or CTC ports.

## Datasets in the suite

| Label | Dataset | Split | Text column | Config |
| --- | --- | --- | --- | --- |
| ivrit_ai_eval_d1 | [ivrit-ai/eval-d1](https://huggingface.co/datasets/ivrit-ai/eval-d1) | test | text | - |
| ivrit_ai_eval_whatsapp | [ivrit-ai/eval-whatsapp](https://huggingface.co/datasets/ivrit-ai/eval-whatsapp) | test | text | - |
| saspeech | [upai-inc/saspeech](https://huggingface.co/datasets/upai-inc/saspeech) | test | text | - |
| fleurs | [google/fleurs](https://huggingface.co/datasets/google/fleurs) | test | transcription | he_il |
| hebrew_speech_kan | [imvladikon/hebrew_speech_kan](https://huggingface.co/datasets/imvladikon/hebrew_speech_kan) | validation | sentence | - |

## Results and the leaderboard

```
results/
  models.yaml              category per model: open | commercial | audio-llm
  <run-name>/              one run_bench.py --output-dir
    <dataset>.csv
    run.json
  summary.json             built by summarize.py, read by the leaderboard page
```

```bash
python summarize.py            # writes results/summary.json
```

`summary.json` has one entry per run (model, engine, category, prompt variant, date, and per dataset: WER, a 95%
bootstrap CI over utterances, utterance and word counts, and the dataset's Hub revision), plus `aggregates` with the
mean, min and max over prompt variants for audio LLMs (one run per variant, the latest if a variant was run twice).
WER is recomputed from the raw texts with the pinned normalizer; `normalizer_sha` changes if the normalizer source or
the versions of openai-whisper, hebrew or jiwer change.

One output directory holds one model: `run_bench.py` refuses to write another model's results into it unless you
pass `--overwrite`. In `models.yaml`, give generic ids such as `enhanced` or `fast` an `engine:` field so another
vendor's model with the same id isn't mislabelled.

### Where things live

- **Datasets:** the Hugging Face Hub. `run_bench.py` pins each dataset to its current Hub commit, passes it to
  `evaluate_model.py --revision`, and records it in `run.json`, so every score points to exact data.
- **Summary:** `results/summary.json` and the run metadata in this repo; the leaderboard page reads `summary.json`.
- **Per-clip outputs:** an HF dataset repo, via `publish_results.py`:

```bash
python publish_results.py --stage publish/                                   # stage and check only
python publish_results.py --stage publish/ --push ivrit-ai/hebrew-asr-bench-results
```

The ivrit.ai test sets (`ivrit-ai/eval-d1`, `ivrit-ai/eval-whatsapp`) are private. Their references are never
published: by default those sets get no per-clip file at all (the aggregate WER is in `summary.json`), and
`--private-outputs` adds model outputs only, without references, error counts or metadata. The script refuses to
upload if any staged file breaks this.

### Engine metadata and timing

An engine may return `(text, seconds, extra)`; `extra` is a dict stored as `engine_<key>` columns. API engines
report the mode, token usage or billed duration and the model version when the API returns them. Real-time engines
report `ttft_s` (first token after the first audio byte), `time_to_first_final_s` and `finalize_latency_s` (from the
last audio byte to the final result). List prices per model and mode are in `results/pricing.yaml`.

## Tests

```bash
pip install --group test --group api
pytest
```

Engines are tested with mocked clients and models: no network, GPU or API keys. `tests/test_sdk_surface.py` checks
that the installed vendor SDKs still accept the parameters the engines pass; it skips SDKs that are not installed.

## Common problems

### `Unable to load any of {libcudnn_ops.so.9.1.0, ...}` with faster-whisper

CTranslate2 needs cuDNN on the library path. The pip-installed copy is usually there but not on the path:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:`python3 -c 'import os; import nvidia.cublas.lib; import nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))'`
```
