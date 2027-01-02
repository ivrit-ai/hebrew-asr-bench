# hebrew-asr-bench

Evaluation code and results for the [ivrit.ai Hebrew transcription leaderboard](https://leaderboard.ivrit.ai). It replaces
the first leaderboard, a [Hugging Face Space](https://huggingface.co/spaces/ivrit-ai/hebrew-transcription-leaderboard),
which now shows a notice pointing here (source and push script: `scripts/hf_space_notice/`).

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
| `qwen-asr` | `qwen_asr_engine.py` (the package pins its own transformers); use a separate env |
| `gigaam` | `gigaam_engine.py`; use a separate env |
| `cohere-asr-v2` | `cohere_asr_v2_engine.py` (transformers>=5.27); use a separate env |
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

A clip the provider never answers, however often it is sent, counts as a failed transcription: an empty transcript (every
word an error), with the reason in the `engine_failed` column and no transcription time. Without it the dataset would get
no CSV, and the model no mean. So far this is two clips, both `chirp_3`: `13701706937244368169.wav` in `fleurs` (a clip the
manual review rejected, so it is not in `fleurs_clean`) and `HCSH022` in `huji_corpus`. The rows were added by hand.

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
| `assemblyai_rt_engine.py` | `assemblyai-stt-3-7-realtime`, `assemblyai-stt-3-7-realtime-agent`, `universal-3-6-pro`; `+he` after the id sends a Hebrew hint | `ASSEMBLYAI_API_KEY` |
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
Run all three; the leaderboard shows the prompt with the best mean. Sampling settings are left at each vendor's defaults.

### Local models

- `faster_whisper_engine.py`, `whisper_cpp_engine.py`, `ivrit_streaming_engine.py`, `transformers_engine.py`, `openai_whisper_engine.py`: Whisper variants.
- `sherpa_onnx_streaming_engine.py`: the streaming zipformer2, decoding whole files.
- `nemotron_asr_engine.py`: NVIDIA's multilingual Nemotron 3.5 ASR with the Hebrew prompt. Clips over 30 s are cut at quiet points. `+lookahead13` after the model id uses the longest lookahead instead of the default. Needs the `hf-new` group.
- `mms_engine.py`, `seamless_engine.py`, `omnilingual_engine.py`: Meta's MMS, SeamlessM4T v2 (both `hf-new`) and
  Omnilingual ASR (`omnilingual`). Clips over 30 s are cut at the quietest moment of the 15 s before that limit
  (`engines/audio_pieces.py`), since these models don't take long recordings.
- `sherpa_onnx_rt_engine.py`: the streaming zipformer2 run live, as ivrit-ai/live-transcribe runs it in the browser:
  100 ms chunks fed at real-time pace, greedy search, sherpa's endpoint rules. Besides the real-time latency fields it
  adds `token_latency_*_s` (when each token appeared, minus when its audio was fed), `chunk_compute_*_s`,
  `compute_rtf`, `max_backlog_s`, `device` and `hardware`. It runs on the CPU, as live-transcribe does. `--device cuda`
  works with the CUDA build of sherpa-onnx (`scripts/vm_setup_sherpa_rt.sh`) but is not used: onnxruntime runs the
  int8 operators on the CPU anyway, so on the L4 it was 7× slower than the CPU alone (below). The leaderboard shows
  one row for it, and a latency line per device if it ever runs on more than one.
  The streaming exports of ttv20/zipformer2-he-personal run as their cards say instead: beam search, no endpoints,
  1.6 s of silence at the end and, for v6, a Silero speech gate. Model id layouts are in `sherpa_onnx_common.py`.
- `tinyasr_engine.py`, `tinyasr_rt_engine.py`: Telegram's TinyASR on the CPU, as files and live (100 ms chunks at
  real-time pace). They call the library's C API; `scripts/vm_setup_tinyasr.sh` builds it at a pinned commit and sets
  `TINYASR_LIB`. The script is for Linux; on Windows point `TINYASR_LIB` at a DLL built from the same commit.
- `sherpa_onnx_offline_engine.py`: full-context zipformer2 exports (ttv20/zipformer2-he-personal). Clips over 30 s are
  cut at the quietest moment of the 15 s before that limit; the cards ask for such a split but give no length.
- `whisperlive_rt_engine.py`: a CTranslate2 Whisper model (e.g. `ivrit-ai/whisper-large-v3-turbo-ct2`) run live through
  collabora/WhisperLive, in-process, with 100 ms frames fed at real-time pace. The harness builds the model and hands it
  to WhisperLive (float16 on CUDA, Hebrew forced, beam 5), times every inference call, and records each partial and
  final as an event in the raw response. It adds `n_partials`/`n_finals`/`n_revisions`, `call_compute_*_s`,
  `compute_rtf`, `max_lag_s` and `dropped_audio_s` (uncommitted audio WhisperLive trimmed from its buffer).
  `RT_WHISPER_CONFIG` may name a YAML file that changes the settings (`engines/rt_whisper/config.py`). It needs
  WhisperLive installed from git at a pinned commit, in its own env. It is the first of three frameworks compared in
  `docs/streaming-whisper-plan.md`.
- `whisper_reference_engine.py`: the offline reference of that comparison. It decodes as `faster_whisper_engine.py` does
  (so its WER should match the leaderboard's ivrit-ai Whisper rows), but with the model at a pinned revision, the
  real-time engines' decode settings and word timestamps, which go into the raw response. `models.yaml` marks it
  `same_as`, so it never becomes a leaderboard row.
- `nemo_engine.py`: NeMo checkpoints (a Hugging Face id, `owner/repo/file.nemo` or a local `.nemo` file). Needs the `nemo` group in its own env.
- `transformers_pipeline_engine.py`: any `automatic-speech-recognition` pipeline model, e.g. TDT or CTC ports, and
  Whisper fine-tunes whose card requires chunked or timestamped decoding (`MODEL_SETTINGS` in the engine).
- `kolstream_engine.py`: MaorB's EmbeddingGemma 2 transducer. It imports the inference code from the model repo, so
  it runs code downloaded from the Hub; the commit is recorded in `engine_model_revision`. Needs the `kolstream` group.

- `qwen_asr_engine.py`: Qwen3-ASR fine-tunes such as `OzLabs/Caspi-1.7B`. Needs the `qwen-asr` group. `+30s` after the
  model id cuts clips over 30 s in the same way, as a row of its own.
- `gigaam_engine.py`: `asfberlin/fast-hebrew-asr`. Runs code from the model repo. Needs the `gigaam` group.
- `cohere_asr_v2_engine.py`: Hebrew fine-tunes of Cohere Transcribe 2.0. Needs the `cohere-asr-v2` group.
- `vibevoice_engine.py`: `microsoft/VibeVoice-ASR-HF`, about 17 GB of weights. Needs the `hf-new` group.

### Hugging Face models added 2026-12

`examples/run_hf_models_2026_12.sh` has the `run_bench.py` command for each. Gated models need `HF_TOKEN` from an
account that has been granted access on the model page.

| Model | Engine | Env | Notes |
| --- | --- | --- | --- |
| `showf/hebstt-he-v11-ct2` | `faster_whisper_engine.py` | `local` | Apache-2.0. Fine-tune of ivrit-ai turbo on ~75 h of private phone audio; run with the same decoding as the other CT2 models (the card suggests `vad_filter=True`, not used here). |
| `Mighty1234/whisper-small-hebrew/ct2` | `faster_whisper_engine.py` | `local` | The repo's CTranslate2 weights, which its card's scores use (`transformers_engine.py` hears only the first 30 s of a clip). No license on the card. Training data not stated; the card says its evaluation suites were reused during development. |
| `large-v3`, `large-v3-turbo`, `large-v2`, `medium`, `small` | `faster_whisper_engine.py` | `local` | MIT. OpenAI's own multilingual Whisper weights (the Systran CTranslate2 conversions faster-whisper downloads for these names), the baselines for the Hebrew fine-tunes. List: `scripts/gpu_models_round3.txt`. |
| `portal-daf-yomi/whisper-large-v3-turbo` | `transformers_pipeline_engine.py` | `hf-new` | Gated, CC-BY-4.0. Talmud fine-tune; 10 s chunks with timestamps, as the card requires. |
| `Hebrish/Nemotron-Speech-Streaming-EN-0.6B-English-Hebrew-Codeswitching` | `nemo_engine.py` | `nemo` | Gated, NVIDIA Open Model License. Cache-aware streaming model, run offline with its default attention context. |
| `TelegramMessenger/TinyASR` | `tinyasr_engine.py`, `tinyasr_rt_engine.py` | `scripts/vm_setup_tinyasr.sh` | Apache-2.0. Hebrew model of 36 MB (int4), trained mainly on YODAS. CPU only. |
| `gorilassss/cohere-transcribe-2.0-hebrew-bf16` | `cohere_asr_v2_engine.py` | `cohere-asr-v2` | Apache-2.0. 2B parameters; trained on packed 16-28 s windows, and the author reports many inserted words on 1-2 s clips (110.65% on hanna). |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | `nemotron_asr_engine.py` | `hf-new` | NVIDIA's license. The card lists Hebrew among the languages that need fine-tuning before full use. |
| `facebook/mms-1b-all` | `mms_engine.py` | `hf-new` | CC-BY-NC-4.0. wav2vec2 CTC with the Hebrew adapter. |
| `facebook/seamless-m4t-v2-large` | `seamless_engine.py` | `hf-new` | CC-BY-NC-4.0. |
| `omniASR_CTC_1B_v2`, `omniASR_LLM_3B_v2` | `omnilingual_engine.py` | `omnilingual` | Apache-2.0. The 7B cards need more memory than the L4 VM has. |
| `MaorB/embeddinggemma-2-asr-hebrew-english-streaming` | `kolstream_engine.py` | `kolstream` | Apache-2.0. Trained on ivrit-ai audio-v2 (eval-d1's podcast excluded, per the card), crowd-transcribe-v5, crowd-recital and Knesset; check eval-whatsapp's sources for overlap before publishing. Batch decoding only. |
| `ttv20/zipformer2-he-personal-v4/wise85-offline`, `…/wise90-c64` | `sherpa_onnx_offline_engine.py`, `sherpa_onnx_rt_engine.py` | `local` | CC-BY-4.0. Fine-tune of zipformer2-66m on ~57 h of private dictation, calls and voice messages with automatic transcripts. Beam 4. Not on the leaderboard. |
| `ttv20/zipformer2-he-personal-v5/s1-wise90-offline`, `…/s1-wise85-c64` | same | `local` | CC-BY-4.0. As v4, ~81 h with more speakers. Beam 4. Not on the leaderboard. |
| `ttv20/zipformer2-he-personal-v6/v6-zip-general-e20d90-offline-int8.zip`, `…/v6-zip-live-e20d90-int8.zip` | same | `local` | Non-commercial research (CoSIH terms). ~134 h. The card lists MosheLm/hanna, the source of our `hanna` set, as training data, and its variant was chosen by scores on eval-d1, eval-whatsapp, SASpeech, Kan, Common Voice 17 and FLEURS. Beam 16. |

`Ivreet/zpe-hebrew-asr` is not included: its weights are not published (the repo holds only a README), it is used
through the IvreetMeet service, and its license, "ivreetmeet-terms-of-use", is not linked from the card.

### Running the GPU models on Google Cloud

`scripts/` runs the local models in `scripts/gpu_models.txt` on one NVIDIA L4 VM and keeps the results in a bucket.
Settings (project, zones, bucket) are in `scripts/gcp_env.sh`.

| Script | Where | What |
| --- | --- | --- |
| `upload_to_gcs.sh` | your machine | exports the eval splits (`export_datasets.py`) and uploads them with the code; `--code-only` for code changes |
| `gcp_create_vm.sh` | your machine | creates the VM, trying several zones; Google stops it after `MAX_RUN_DURATION` (16h) whatever happens |
| `gcp_copy_token.sh` | your machine | copies only `HF_TOKEN` to the VM |
| `vm_setup.sh` | VM | one virtualenv per dependency group, and the audio |
| `run_all_evals.sh` | VM, in tmux | every model in its own process; uploads after each, resumes, then shuts the VM down |
| `gpu_eval.py` | VM | one model: sorted batches, WER, CER, RTF, peak GPU memory |
| `result_is_current.py` | VM | used by `run_all_evals.sh`: does a result cover the current datasets? |
| `aggregate_results.py` | anywhere | comparison table (Markdown and CSV), ranked by the mean WER over all the datasets |

- `run_all_evals.sh` takes `--dry-run` (20 clips per model, in its own folder), `--force`, `--no-shutdown`, `--only a,b`
  and `--precision`. Non-native precision has its own folder, `<name>-<precision>`.
- When a dataset is added or changed, run `upload_to_gcs.sh`, then `vm_setup.sh` (it fetches the audio) and
  `run_all_evals.sh` on the VM: finished models run only on what is new. `--force` runs everything again. It first copies the old result to `results/full-backup/<name>/`, and
  deletes that copy only once the new result is complete and uploaded.
- `scripts/gpu_models_round4.txt` (the ttv20 zipformer) runs with `DEVICE=cpu`.
- `scripts/gpu_models_round2.txt` is a second group of models; pass it to `vm_setup.sh` and to
  `run_all_evals.sh --models`. Both groups end up in the same comparison table.
- Results are in `gs://<bucket>/asr-eval/results/full/<name>/`. `<name>_metrics.json` is uploaded last, so a model counts
  as done only if its run was complete. The folder has the same CSVs and `run.json` as `run_bench.py` writes: copy it to
  `results/` to include it in `summarize.py`.
- Precision is each engine's own unless `--precision` is given. Only the NeMo and transformers pipeline engines batch;
  faster-whisper's batched mode is a different decoding algorithm, so it is not used.
- RTF depends on the batch size, so compare it between models with that in mind.

### The real-time zipformer on the VM

Each stream is paced, so a clip takes as long as it lasts. `scripts/zipformer_rt_sweep.py` finds how many streams the
machine runs at once before latency suffers:

```bash
scripts/vm_setup_sherpa_rt.sh                     # after vm_setup.sh; the venv (its check also tries the GPU)
source ~/venvs/sherpa-rt/env.sh
python scripts/zipformer_rt_sweep.py subset --out ~/asr-eval/rt-subset          # 12 clips of 10-60 s per set
python scripts/zipformer_rt_sweep.py run --subset ~/asr-eval/rt-subset --device cpu --streams 1,4,8 --out rt-sweep
# full suite with the stream count the sweep recommends (rt-sweep/recommended_streams.json)
SHERPA_ONNX_NUM_THREADS=1 python run_bench.py --engine engines/sherpa_onnx_rt_engine.py \
    --model thewh1teagle/zipformer2-66m-streaming-he --device cpu --workers 8 --output-dir results/zipformer-rt-cpu
```

Sweep of 2026-12-22 on the L4 VM (g2-standard-8), 53 clips of 10-60 s, in `gs://<bucket>/asr-eval/results/rt-sweep`:

| Device, streams | Token latency, median | Backlog p90 | Compute, share of real time |
| --- | --- | --- | --- |
| CPU, 1 (8 threads) | 0.84 s | 0.01 s | 0.05 |
| CPU, 8 (1 thread each) | 0.85 s | 0.00 s | 0.06 |
| L4 GPU, 1 | 1.25 s | 0.42 s | 0.39 |
| L4 GPU, 8 | 13.9 s | 38.6 s | 2.47 |

The token latency is mostly the model's own 1.28 s encoder chunk. On the GPU the int8 graph is split between the CUDA
and CPU providers, with copies at every boundary; past one stream it cannot keep up, and the backlog grows with the
clip. The full run is therefore on the CPU only, 8 streams.

- Threads per stream are `SHERPA_ONNX_NUM_THREADS`, by default vCPUs ÷ streams in the sweep and 4 in `run_bench.py`.
  Set it for the full run to the sweep's figure.
- onnxruntime's threads spin while they wait, so the CPU % in `resources.json` overstates the work done; `compute_rtf`
  is the measure of compute.
- Backlog is never zero: an encoder call holds up the next 100 ms chunk. The sweep picks the most streams whose p90
  backlog stays within 0.1 s of one stream's and whose median token latency stays within 10%.

## Datasets in the suite

| Label | Dataset | Split | Text column | Config |
| --- | --- | --- | --- | --- |
| ivrit_ai_eval_d1 | [ivrit-ai/eval-d1](https://huggingface.co/datasets/ivrit-ai/eval-d1) | test | text | - |
| ivrit_ai_eval_whatsapp | [ivrit-ai/eval-whatsapp](https://huggingface.co/datasets/ivrit-ai/eval-whatsapp) | test | text | - |
| saspeech | [upai-inc/saspeech](https://huggingface.co/datasets/upai-inc/saspeech) | test | text | - |
| fleurs | [google/fleurs](https://huggingface.co/datasets/google/fleurs) | test | transcription | he_il |
| hebrew_speech_kan | [imvladikon/hebrew_speech_kan](https://huggingface.co/datasets/imvladikon/hebrew_speech_kan) | validation | sentence | - |
| common_voice_17 | [ivrit-ai/common-voice-17-he-test](https://huggingface.co/datasets/ivrit-ai/common-voice-17-he-test) (private) | test | sentence | - |
| hanna | [ivrit-ai/hanna-he-test](https://huggingface.co/datasets/ivrit-ai/hanna-he-test) (private) | test | transcript | - |
| huji_corpus | [ivrit-ai/huji-corpus-he-test](https://huggingface.co/datasets/ivrit-ai/huji-corpus-he-test) (private) | test | text | - |
| reversim | [ivrit-ai/reversim-he-test](https://huggingface.co/datasets/ivrit-ai/reversim-he-test) (private) | test | text | - |

`common_voice_17` is the 260-clip Hebrew test split of Common Voice 17.0, the one the first leaderboard scored. Mozilla
removed Common Voice from the Hub in October 2025, so the suite uses a private copy. To rebuild it from a Common Voice
download (23.0 has all the clips), run `python scripts/build_common_voice.py --corpus <download>/he --push <repo>`. It
checks every clip against `scripts/common_voice_17_he_test.tsv`; don't use a later release's own `test.tsv`, which holds
other clips. Only one clip is longer than 10 s, so real-time runs get a WER on this set but no useful first-text time.

`fleurs` and `common_voice_17` are also scored on the clips that a manual review kept, as `fleurs_clean` (500 of 792
clips) and `common_voice_17_clean` (186 of 260). Every clip was listened to. Clips were left out for reading mistakes, a
reader with weak reading skills, broken right-to-left text in the reference, very formal or archaic Hebrew, or bad audio.
`scripts/clean_clips.tsv` lists every clip with its decision and reason, and
`python scripts/build_clean_lists.py --decisions <decisions.jsonl>` rebuilds it from the review tool's export.
`summarize.py` scores the kept clips from each run's existing CSV, so nothing is transcribed again. A run whose CSV lacks
any kept clip gets no clean score.

The leaderboard's mean covers nine sets, the `active` ones in `site/datasets.yaml`: `ivrit_ai_eval_d1`,
`ivrit_ai_eval_whatsapp`, `saspeech`, `fleurs_clean`, `hebrew_speech_kan`, `common_voice_17_clean`, `hanna_numbers`,
`huji_corpus` and `reversim`. The other scorings (`fleurs`, `common_voice_17`, `hanna`, `huji_corpus_polished`,
`reversim_hebrew`) are of the same clips, so they are only in the JSON and CSV files. A model without a result on all nine
gets no mean and no rank.

`hanna` is child speech: 151 of the 171 clips (29 minutes) of [MosheLm/hanna](https://huggingface.co/datasets/MosheLm/hanna),
91 family WhatsApp messages of a 6-year-old girl and 60 clips of a 6-year-old boy saying the numbers 1 to 60.
The references spell the numbers out, so a model that writes "21" for עשרים ואחד gets them wrong. `summarize.py` therefore
also scores the set as `hanna_numbers`: `scripts/hanna_digits.tsv` has the same numbers as digits (the 60 number clips and 4
of the messages), each clip counts the fewer errors of the two references, and the words of the original reference stay the
divisor for every model. `hanna_numbers` replaces `hanna` in the mean.
`python scripts/build_hanna.py --push <repo>` rebuilds it from a pinned commit of the source.
`scripts/hanna_excluded.tsv` lists the 20 clips left out and why: no transcript, music, or a transcript with gaps or
only part of the speech. Four of them were left out by a rule (30 s or longer, under 0.75 words per second), not by
listening. `scripts/hanna_corrections.tsv` lists the typos and stretched words corrected in the transcripts; some unclear
wording remains. When reading the scores, note that:

- The boy's references were generated by ivrit-ai Whisper large-v3-turbo and lightly corrected, which favours that
  model family. They are only about 105 words.
- Some clips marked `hannah` are a parent replying.
- The source is public and meant for training, so newer models may have seen it.
- It is small, with few speakers, so the confidence intervals are wide.

`huji_corpus` is natural conversation: the 30 phone calls (3.9 hours) of the audio archive of the
[HUJI Corpus of Spoken Hebrew](https://huji-corpus.huji.ac.il), recorded in 2020-2022 and transcribed by linguists at the
Hebrew University. For the license see the corpus license on the website. Each call is one row of 5 to 15 minutes.
`python scripts/build_huji_corpus.py --work <folder> --push <repo>` (group `huji`) rebuilds it from the website's audio and
PDF transcripts. It removes the GAT2 notation (pauses, prosody, overlaps, notes) and fails on notation it doesn't know.
`scripts/huji_corpus_fixes.tsv` lists the typos corrected in the notation.

Every transcription is scored twice, and `summarize.py` lists both: `huji_corpus` against everything that was said, and
`huji_corpus_polished` against the same text without hesitations (אה, אמ, ממ), listener sounds (מהמ, אהא) and cut-off words,
and with drawn-out prefixes attached to their word ("ו:: אני" becomes "ואני"). Only `huji_corpus` is `active`: with both, the calls would count twice in the mean.
When reading the scores, note that:

- About 18% of the words are on lines with overlapping or unclear speech, and the speakers share one audio channel. The
  text follows the order of the transcript's lines, so a model that orders an overlap differently gets errors. Compare
  models with each other, not this WER with that of other sets.
- The corpus replaced names with pseudonyms in the transcripts and muffled them in the audio, so every model misses them.
- English words are in Hebrew letters, as the corpus writes them.
- With 30 rows the confidence intervals are wide, and there are few latency measurements.
- Engines need to handle 15 minutes: `transformers_engine.py` hears only the first 30 s, `google_chirp3_engine.py` needs
  `CHIRP3_GCS_BUCKET`, and `google_speech_engine.py` waits only 90 s for the result. `summarize.py` warns about transcripts
  that look cut off.

`reversim` is technical conversation with many English words: three episodes of the Hebrew software podcast
[Reversim](https://www.reversim.com) (רברס עם פלטפורמה), 1.8 hours, used with the podcast's permission:
[463](https://www.reversim.com/2023/07/463-synthetic-data-generation-at.html),
[473](https://www.reversim.com/2024/07/473-product-thinking-for-devs-with-with.html) and
[475](https://www.reversim.com/2024/08/475-jamba-with-hofit-from-ai21.html). The transcripts on the site were made by hand
by Ofer Forer. Each of the 24 rows is one section of an episode, from half a minute to 13 minutes.
`python scripts/build_reversim.py --work <folder> --push <repo>` rebuilds it from the episode pages. It removes speaker
names, the transcriber's notes and formatting, and fails on notation it doesn't know. `scripts/reversim_segments.tsv` has the
exact times of the cuts, and `scripts/reversim_fixes.tsv` the corrections, which are of formatting only.

Every transcription is scored twice, and `summarize.py` lists both: `reversim` against the text as published, with English
words in Latin letters ("ה-Context"), and `reversim_hebrew` against the same text with them in Hebrew letters ("הקונטקסט"),
from `scripts/reversim_terms.tsv`. Acronyms (GPU, MVP) stay in Latin letters in both. Only `reversim` is
`active`: with both, the clips would count twice in the mean.

The Hebrew spellings follow these rules, and the whole list was reviewed by hand before the upload:

- An English word is written as it is said in Hebrew speech, not translated: Violation is ויוליישן, not ויולציה.
- Hebrew prefixes and suffixes join the word: "ה-Context" is הקונטקסט and "Token-ים" is טוקנים, with final letters
  corrected. Where a plural is not regular, the list has its own entry, such as Data-אות → דאטות.
- Acronyms, model codes and numbers with letters stay in Latin letters: GPU, KPIs, R&D, 256K, AI21. A name made of a word
  and an acronym keeps the acronym: ChatGPT is צ'אט GPT and OpenAI is אופן AI.
- A word the transcriber misspelled is listed as published (`accurecy`), so the build reads the page unchanged.
- An English word that is not in the list stops the build, so a new or changed page can't leave Latin letters in
  `text_hebrew` unnoticed.

The cuts were checked by transcribing the first and last 15 seconds of every row with Soniox: each row begins and ends
with the words of its text. Some rows have a few extra words at an edge that the transcript leaves out (such as
"נהדר, יופי" at the start of `473_04`), and `463_10` and `463_11` share 0.17 seconds because their words run together.

When reading the scores, note that:

- The published text is edited: repetitions and hesitations are left out and some sentences are reworded. A model that writes
  exactly what was said gets errors for it, so compare models with each other, not this WER with that of other sets.
- A model that writes some English words in Latin and others in Hebrew letters gets errors against both references.
- With 24 rows and six speakers in all, the confidence intervals are wide.
- Engines need to handle 13 minutes, with the same limits as for `huji_corpus` above.

## Results and the leaderboard

```
results/
  models.yaml              category per model: open | commercial | audio-llm
  gpu_comparison.yaml      speed of one Whisper model on several GPUs, from the first leaderboard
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
A run of `scripts/gpu_eval.py` also gets a `gpu` block from its `<name>_metrics.json`: GPU name, speed relative to
real time, peak GPU memory, batch size and precision.
WER is recomputed from the raw texts with the pinned normalizer; `normalizer_sha` changes if the normalizer source or
the versions of openai-whisper, hebrew or jiwer change.

One output directory holds one model: `run_bench.py` refuses to write another model's results into it unless you
pass `--overwrite`. In `models.yaml`, give generic ids such as `enhanced` or `fast` an `engine:` field so another
vendor's model with the same id isn't mislabelled.

### Where things live

- **Datasets:** the Hugging Face Hub. `run_bench.py` pins each dataset to its current Hub commit, passes it to
  `evaluate_model.py --revision`, and records it in `run.json`, so every score points to exact data.
- **Summary:** `results/summary.json` and the run metadata in this repo; the leaderboard page reads `summary.json`.
- **Per-clip outputs:** in the HF dataset repo [ivrit-ai/hebrew-asr-bench-results](https://huggingface.co/datasets/ivrit-ai/hebrew-asr-bench-results), staged and uploaded by `publish_results.py`:
  each text once, for the runs in `summary.json`. `references/<set>.csv` has each clip's reference, normalized, with
  its word count and second references; `predictions/<set>/<run>.csv` has the prediction, normalized, and WER with its
  counts, recomputed with the current normalizer as `summarize.py` does; `predictions/<set>.csv` has every run's output
  side by side; `raw/<run>/` keeps the run CSVs without their text columns, with local paths cut to file names (staging
  fails if any path is left). About 400 MB. It does not upload the `*.responses.jsonl.gz` files, which can hold account
  details such as upload URLs; they are also gitignored:

```bash
python publish_results.py --stage publish/                                   # stage only
python publish_results.py --stage publish/ --push ivrit-ai/hebrew-asr-bench-results
```

### A model that returns another model's output

`same_as: <model id>` in `results/models.yaml` leaves a run out of `summary.json`. It is set for Speechmatics `oak-1`,
which returned the output of `melia-1` on these sets: the same words on 6,108 of 6,109 clips, nearly always with identical
word times and confidences.

### The leaderboard page

`site/` builds a static page from `results/summary.json` and `results/pricing.yaml`, in Hebrew (the site root) and
English (`en/`) in one run. A first visit to the Hebrew page from a browser that asks for no Hebrew goes to `en/`; the
language switch in the header is remembered. The Hebrew text is the key of its English: `tr("...")` in `site/build.py`
and `site/assets/leaderboard.js`, `<t>...</t>` in `site/template.html`, with the English in `site/strings.yaml`. Content
files carry their own: `name_en`/`domain_en`/`credit_en`/`short_en` in `site/datasets.yaml`, `{he:, en:}` notes in
`site/notes.yaml`, `title_en`/`audio_license_en` in the samples and `unclear_en` in `results/pricing.yaml`. A Hebrew
text without English fails the build, and a test fails on an entry of `strings.yaml` nothing uses. It uses the design tokens, font and
logo of www.ivrit.ai (copied into `site/assets`). Its speed-on-GPU section lists the runs that have a `gpu` block,
fastest first. Each run keeps its own batch size, which changes both speed and peak memory, so the table shows it.
Below it, one Whisper model on six GPUs, from `results/gpu_comparison.yaml`: figures measured for the first leaderboard
(the Hugging Face Space) and copied by hand, with their source. They are percentiles by clip length, while the `gpu`
block is one speed over all the clips, so the same model on the same GPU has different numbers in the two tables; the
page says why.

The page is live at https://leaderboard.ivrit.ai, hosted on xhost (also reachable at
https://hebrew-asr-leaderboard-yanirmr.xhostd.app). Updates there are manual. `scripts/deploy_site.py` builds into a
temporary folder, lists what changed against a local clone of the xhost repo (`LEADERBOARD_DEPLOY_REPO` in `.env`) and,
with `--apply`, copies and commits; then push that repo and deploy, and `--check` compares the live files with it.
`site/build.py --out` deletes every file in its target folder, `.git` included, so don't point it at that repo. The
whole release order (summary, PR, Hugging Face upload, page) is in `.claude/skills/release/SKILL.md`. The page also offers per-set and per-model result files
(`results/by-set/`, `results/by-model/`) next to `leaderboard.csv` and `leaderboard.json`.

`.github/workflows/pages.yml` only checks that the page builds; it publishes nothing.

```bash
python site/build.py                       # results/summary.json -> site/dist/
python site/build.py --summary tests/fixtures/site/summary.json --samples tests/fixtures/site/samples --demo
```

- `site/datasets.yaml`: column order, Hebrew names and `status` of each dataset label. When a cleaned version of a set
  is ready, add it as a new label and set the old one to `legacy`: it is then left out of the page and the mean,
  and stays in the JSON and CSV files.
- The table shows one row per model and engine (the latest run), audio LLMs with their best prompt (one prompt for
  all the sets: the lowest mean over the active ones), and the list price per audio hour from `pricing.yaml` matched by provider, model id and mode (batch, real-time).
- `superseded: true` in `results/models.yaml` marks a version that a newer one replaced. It is then only in
  the JSON and CSV files, not on the page. Rerun `summarize.py` after a change.
- The page opens with two rankings, batch ("general transcription") above real-time, by Elo rating over the active
  sets, with each model's WER on eval-d1, eval-whatsapp and FLEURS (clean) beside it (`RANKING_SETS` in `site/build.py`).
  On each set, every two models that have it play one game, won by the lower WER. The ratings are the Bradley-Terry fit
  of all the games (as in Chatbot Arena), so their order does not matter, with a prior of one win and one loss for each
  model against a virtual opponent rated 1000. Models missing some sets play only on the sets they have and are marked
  with their count. The dot plot uses the same rating, over all current models, as its default order.
- Links to files in `assets/` get `?v=<hash>` at build time, so browsers fetch a changed file instead of a cached one.
- `site/notes.yaml`: remarks on single results, shown as a `*` in the table and a line under it.
- Latency (`timing` in `summary.json`) is shown for one test set at a time, since it depends on clip length. The set
  marked `timing_default` in `site/datasets.yaml` comes first, and the scatter chart uses it when WER is the mean.
- `site/samples/*.json`: example clips with every model's output, made with `site/make_sample.py`; see
  `site/samples/README.md`.
- Slices: if a dataset entry in `summary.json` has `"slices": {"<name>": {"wer": ..., "n_utterances": ...}}`, the
  page adds a table of WER per slice. `summarize.py` does not write slices yet.
- The build also writes `leaderboard.json`, `leaderboard.csv`, `llms.txt`, `robots.txt` (allows every crawler) and
  `sitemap.xml` (the two pages), and fails on unknown categories, a negative WER or a WER above 5.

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

### `Library libcublas.so.12 is not found` with faster-whisper

CTranslate2 is built for CUDA 12, while a fresh `torch` installs CUDA 13 libraries. `scripts/vm_setup.sh` installs
`nvidia-cublas-cu12` into a folder of its own and `run_all_evals.sh` puts it on `LD_LIBRARY_PATH`.
