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
| `kolstream` | `kolstream_engine.py` (transformers>=5.19); use a separate env |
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

It writes to the output directory:

- `<dataset>.csv`: one row per clip with the texts, scores, timings and `finished_at`.
- `<dataset>.responses.jsonl.gz`: the provider's full response for each clip (word timings, confidence and so on, as far
  as the API returns them by default); for real-time engines, every server message with its arrival time. API engines only.
- `run.json`: model, engine, and per dataset the date, Hub revision, start and end time, workers, code commit and all
  installed package versions.
- `machine.json`: the machine of the last run that transcribed something.

If a run is interrupted, run the same command again without `--overwrite`: finished datasets are reused, and the
interrupted one continues from `<dataset>.csv.partial.jsonl`, which holds every clip already transcribed, on the dataset
revision it began with. This also finishes an interrupted `--overwrite` run; until it is complete, the old CSV stays.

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
| `assemblyai_rt_engine.py` | `assemblyai-stt-3-7-realtime`, `assemblyai-stt-3-7-realtime-agent`, `universal-3-6-pro` | `ASSEMBLYAI_API_KEY` |
| `speechmatics_engine.py` | `enhanced`, `standard`, `melia-1`, `oak-1` | `SPEECHMATICS_API_KEY` |
| `speechmatics_rt_engine.py` | `enhanced`, `standard`, `melia-1`, `oak-1` | `SPEECHMATICS_API_KEY` |
| `azure_fast_transcription_engine.py` | `fast`, `llm-speech`, `MAI-Transcribe-2.5` | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_ENDPOINT` |
| `google_chirp3_engine.py` | `chirp_3` | `GOOGLE_CLOUD_PROJECT` + ADC, `CHIRP3_GCS_BUCKET` for clips over 55 s |
| `google_speech_engine.py` | (STT v1) | ADC |
| `gemini_engine.py` | `gemini-transcribe-1`, `gemini-3.5-transcribe`, `gemini-3.8-flash@he` | `GEMINI_API_KEY` |
| `openai_api_engine.py` | `gpt-transcribe` (`whisper-1`, `gpt-4o-transcribe` until 2027-02-26) | `OPENAI_API_KEY` |
| `openai_rt_engine.py` | `gpt-live-transcribe`, `gpt-realtime-whisper` | `OPENAI_API_KEY` |
| `openai_audio_llm_engine.py` | `gpt-audio-1.5@he` | `OPENAI_API_KEY` |
| `elevenlabs_engine.py` | `scribe_v3`, `scribe_v2` | `ELEVENLABS_API_KEY` |
| `elevenlabs_rt_engine.py` | `scribe_v3_live`, `scribe_v2_realtime` | `ELEVENLABS_API_KEY` |
| `deepgram_engine.py` | `nova-3`, `whisper-large` | `DEEPGRAM_API_KEY` |
| `deepgram_rt_engine.py` | `nova-3` (Deepgram's Whisper does not stream; Flux has no Hebrew) | `DEEPGRAM_API_KEY` |
| `soniox_engine.py` | `stt-async-v6`, `stt-rt-v6` | `SONIOX_API_KEY` |
| `yoob_engine.py` | Yoob model id | `YOOB_API_KEY` |
| `amazon_transcribe_engine.py` | `batch`, `stream` | AWS credentials |
| `runpod_faster_whisper_engine.py` | CT2 model id | `RUNPOD_API_KEY`, `RUNPOD_ENDPOINT` |

Real-time engines (`*_rt_engine.py`, and `stt-rt-*` in `soniox_engine.py`) stream audio at real-time pace over the
vendor's websocket and add `ttft_s`, `time_to_first_final_s`, `finalize_latency_s` and `audio_send_s` to each row
(see `engines/realtime_common.py`). Batch engines add request ids, billed duration and the model version where
the API returns them.

For general audio LLMs (Gemini Flash, gpt-audio) the part after `@` picks the prompt: `empty` (audio only), `en` or `he`.
Run all three and report the mean and the range; sampling settings are left at each vendor's defaults.

### Local models

- `faster_whisper_engine.py`, `whisper_cpp_engine.py`, `ivrit_streaming_engine.py`, `transformers_engine.py`, `openai_whisper_engine.py`: Whisper variants.
- `sherpa_onnx_streaming_engine.py`, `nemotron_asr_engine.py`, `omnilingual_engine.py`: other open models.
- `nemo_engine.py`: NeMo checkpoints (a Hugging Face id or a local `.nemo` file). Needs the `nemo` group in its own env.
- `transformers_pipeline_engine.py`: any `automatic-speech-recognition` pipeline model, e.g. TDT or CTC ports, and
  Whisper fine-tunes whose card requires chunked or timestamped decoding (`MODEL_SETTINGS` in the engine).
- `kolstream_engine.py`: MaorB's EmbeddingGemma 2 transducer. It imports the inference code from the model repo, so
  it runs code downloaded from the Hub; the commit is recorded in `engine_model_revision`. Needs the `kolstream` group.

### Hugging Face models added 2026-12

`examples/run_hf_models_2026_12.sh` has the `run_bench.py` command for each. Gated models need `HF_TOKEN` from an
account that has been granted access on the model page.

| Model | Engine | Env | Notes |
| --- | --- | --- | --- |
| `showf/hebstt-he-v11-ct2` | `faster_whisper_engine.py` | `local` | Apache-2.0. Fine-tune of ivrit-ai turbo on ~75 h of private phone audio; run with the same decoding as the other CT2 models (the card suggests `vad_filter=True`, not used here). |
| `Mighty1234/whisper-small-hebrew/ct2` | `faster_whisper_engine.py` | `local` | The repo's CTranslate2 weights, which its card's scores use (`transformers_engine.py` hears only the first 30 s of a clip). No license on the card. Training data not stated; the card says its evaluation suites were reused during development. |
| `portal-daf-yomi/whisper-large-v3-turbo` | `transformers_pipeline_engine.py` | `hf-new` | Gated, CC-BY-4.0. Talmud fine-tune; 10 s chunks with timestamps, as the card requires. |
| `Hebrish/Nemotron-Speech-Streaming-EN-0.6B-English-Hebrew-Codeswitching` | `nemo_engine.py` | `nemo` | Gated, NVIDIA Open Model License. Cache-aware streaming model, run offline with its default attention context. |
| `MaorB/embeddinggemma-2-asr-hebrew-english-streaming` | `kolstream_engine.py` | `kolstream` | Apache-2.0. Trained on ivrit-ai audio-v2 (eval-d1's podcast excluded, per the card), crowd-transcribe-v5, crowd-recital and Knesset; check eval-whatsapp's sources for overlap before publishing. Batch decoding only. |

`Ivreet/zpe-hebrew-asr` is not included: its weights are not published (the repo holds only a README), it is used
through the IvreetMeet service, and its license, "ivreetmeet-terms-of-use", is not linked from the card.

## Datasets in the suite

| Label | Dataset | Split | Text column | Config |
| --- | --- | --- | --- | --- |
| ivrit_ai_eval_d1 | [ivrit-ai/eval-d1](https://huggingface.co/datasets/ivrit-ai/eval-d1) | test | text | - |
| ivrit_ai_eval_whatsapp | [ivrit-ai/eval-whatsapp](https://huggingface.co/datasets/ivrit-ai/eval-whatsapp) | test | text | - |
| saspeech | [upai-inc/saspeech](https://huggingface.co/datasets/upai-inc/saspeech) | test | text | - |
| fleurs | [google/fleurs](https://huggingface.co/datasets/google/fleurs) | test | transcription | he_il |
| hebrew_speech_kan | [imvladikon/hebrew_speech_kan](https://huggingface.co/datasets/imvladikon/hebrew_speech_kan) | validation | sentence | - |

### Pending sets

Listed in `site/datasets.yaml` with `status: pending`, not yet in `run_bench.py`. The page ignores their scores.

| Label | Dataset | Split | Text column | What blocks it |
| --- | --- | --- | --- | --- |
| hanna | [MosheLm/hanna](https://huggingface.co/datasets/MosheLm/hanna) | train (the only split) | transcript | see below |
| hcsh | HUJI Corpus of Spoken Hebrew (not on the Hub) | - | - | transcripts need normalizing |

**hanna** (Hebrew child speech, MIT): 171 clips, 55.6 minutes. 111 are WhatsApp voice notes from a 6-year-old girl
(54.1 minutes), 60 are a 6-year-old boy reading out times and numbers (1.4 minutes). Before it can be scored as is:

- One clip, `PTT-20261009-WA0006.opus`, is 10.9 minutes of music with the transcript `מוזיקה`, and 5 clips have empty
  transcripts. `evaluate_model.py` passes every reference to jiwer, which rejects empty ones.
- `PTT-20260428-WA0020.opus` (2.7 minutes) is transcribed for its first 35 seconds only (`notes` column), and the card
  says long recordings may be partly transcribed. Untranscribed speech counts as insertions.
- The 60 clips of the boy (`speaker == "yosef"`) were transcribed by ivrit.ai's `whisper-large-v3-turbo` with light
  fixes (`notes` column). Scoring models against them, ivrit.ai's above all, measures agreement with that model.
- References keep a child's spelling of drawn-out words (`אבאאאא`, `מאוווווד`), some joined words (`בפעםהבאה`) and
  runs of `...` or `---`; some clips seem to include other speakers (a sibling, a parent's message).
- The card says the set is meant for model training. Once a model trains on it, its score here means little;
  ask whether a held-out test split can be kept apart.

Likely path: score the girl's clips with a non-empty transcript other than the music clip (about 105 clips, 43
minutes), as a cleaned test split on the Hub or a filter in the harness, and leave the boy's clips out until they are
hand-checked.

**hcsh** (HUJI Corpus of Spoken Hebrew, Hebrew University): recordings of spontaneous Hebrew conversations with
linguistic transcripts. Used with the corpus team's permission; access is through the corpus site, not the Hub. Its
transcripts follow linguistic conventions and need to be normalized to plain text before WER means anything. Hours
not measured yet.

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
- **Per-clip outputs:** an HF dataset repo, via `publish_results.py`. It does not upload the `*.responses.jsonl.gz` files,
  which can hold account details such as upload URLs; they are also gitignored:

```bash
python publish_results.py --stage publish/                                   # stage only
python publish_results.py --stage publish/ --push ivrit-ai/hebrew-asr-bench-results
```

### The leaderboard page

`site/` builds a static page from `results/summary.json` and `results/pricing.yaml`, and
`.github/workflows/pages.yml` publishes it to GitHub Pages at leaderboard.ivrit.ai whenever either file, or `site/`,
changes on `main`. It uses the design tokens, font and logo of www.ivrit.ai (copied into `site/assets`).

```bash
python site/build.py                       # results/summary.json -> site/dist/
python site/build.py --summary tests/fixtures/site/summary.json --samples tests/fixtures/site/samples --demo
```

- `site/datasets.yaml`: column order, Hebrew names and `status` of each dataset label. When a cleaned version of a set
  is ready, add it as a new label and set the old one to `legacy`: it is then hidden unless the reader asks for it,
  and left out of the mean.
  A set marked `pending` is not ready to score: the page drops its results and leaves it out of the mean.
- The table shows one row per model and engine (the latest run), audio LLMs as the mean over prompt variants, and the
  list price per audio hour from `pricing.yaml` matched by provider, model id and mode (batch, real-time).
- The chart plots WER against price or real-time latency (`timing` in `summary.json`).
- `site/samples/*.json`: example clips with every model's output, made with `site/make_sample.py`; see
  `site/samples/README.md`.
- Slices: if a dataset entry in `summary.json` has `"slices": {"<name>": {"wer": ..., "n_utterances": ...}}`, the
  page adds a table of WER per slice. `summarize.py` does not write slices yet.
- The build also writes `leaderboard.json`, `leaderboard.csv` and `llms.txt`, and fails on unknown categories, a
  negative WER or a WER above 5.

### Engine metadata and timing

An engine may return `(text, seconds, extra)`; `extra` is a dict stored as `engine_<key>` columns. API engines
report the mode, token usage or billed duration and the model version when the API returns them. Request, job and
session ids are not columns, since the CSVs are published; they are only in `raw_response`. Real-time engines
report `ttft_s` (first token after the first audio byte), `time_to_first_final_s` and `finalize_latency_s` (from the
last audio byte to the final result). `evaluate_model.py` adds `speech_start_s`, where speech starts in the clip.

For real-time runs `summary.json` has a `timing` object per dataset (`null` for other runs) with the median, 90th
percentile and clip count of:

- `speech_to_first_text_s` and `speech_to_first_final_s`: on clips of 10 s or more, counted from the start of speech so
  leading silence is not charged to the model. Shorter clips are left out: their text may come only when the audio ends.
- `finalize_latency_short_s` and `finalize_latency_long_s`: end of audio to final transcript, under 10 s and from 10 s.

List prices per model and mode are in `results/pricing.yaml`.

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
