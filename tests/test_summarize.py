import json

import numpy as np
import pandas
import pytest

import evaluate_model
import summarize


def write_run(root, name, model, engine, rows, run_json=True, dataset="fleurs"):
    run = root / name
    run.mkdir(parents=True)
    df = pandas.DataFrame(
        {
            "id": range(len(rows)),
            "reference_text": [r for r, _ in rows],
            "predicted_text": [p for _, p in rows],
            "model": model,
            "dataset": "google/fleurs",
            "dataset_split": "test",
            "engine": f"/abs/engines/{engine}",
        }
    )
    df.to_csv(run / f"{dataset}.csv", index=False, encoding="utf-8")
    if run_json:
        (run / "run.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "engine": engine,
                    "date": "2026-12-14",
                    "datasets": {
                        dataset: {"hf_id": "google/fleurs", "config": "he_il", "split": "test", "revision": "abc123"}
                    },
                }
            ),
            encoding="utf-8",
        )
    return df


ROWS = [
    ("אחת שתיים שלוש", "אחת שתיים שלוש"),
    ("ארבע חמש", "ארבע"),
    ("שש", "שש שבע"),
    ("שמונה תשע עשר", "שמונה תשע עשר"),
]


@pytest.fixture
def results(tmp_path):
    (tmp_path / "models.yaml").write_text(
        "gpt-audio-1.5: {category: audio-llm}\nmy-open: {category: open, display_name: My Open}\n", encoding="utf-8"
    )
    write_run(tmp_path, "open", "my-open", "faster_whisper_engine.py", ROWS)
    write_run(tmp_path, "llm-he", "gpt-audio-1.5@he", "openai_audio_llm_engine.py", ROWS)
    write_run(tmp_path, "llm-en", "gpt-audio-1.5@en", "openai_audio_llm_engine.py", [(r, r) for r, _ in ROWS])
    write_run(tmp_path, "legacy", "unregistered", "x_engine.py", ROWS, run_json=False)
    return tmp_path


def test_point_wer_matches_evaluate_model(results):
    summary = summarize.build_summary(results, results / "models.yaml", resamples=200)
    run = next(r for r in summary["runs"] if r["run"] == "open")
    df = pandas.read_csv(results / "open" / "fleurs.csv")
    assert run["datasets"]["fleurs"]["wer"] == pytest.approx(evaluate_model.calculate_final_metrics(df).wer)
    assert run["datasets"]["fleurs"]["wer"] == pytest.approx(2 / 9)  # 1 deletion + 1 insertion / 9 words


def test_run_fields(results):
    summary = summarize.build_summary(results, results / "models.yaml", resamples=200)
    assert summary["schema_version"] == 1
    assert summary["normalizer_sha"] == summarize.normalizer_fingerprint()
    runs = {r["run"]: r for r in summary["runs"]}

    open_run = runs["open"]
    assert open_run["category"] == "open"
    assert open_run["display_name"] == "My Open"
    assert open_run["prompt_variant"] is None
    assert open_run["engine"] == "faster_whisper_engine.py"
    assert open_run["date"] == "2026-12-14"
    fleurs = open_run["datasets"]["fleurs"]
    assert fleurs["revision"] == "abc123" and fleurs["config"] == "he_il"
    assert fleurs["n_utterances"] == 4 and fleurs["n_ref_words"] == 9
    lo, hi = fleurs["ci95"]
    assert 0 <= lo <= fleurs["wer"] <= hi

    assert runs["llm-he"]["prompt_variant"] == "he"
    assert runs["llm-he"]["base_model"] == "gpt-audio-1.5"

    # A run without run.json falls back to the CSV columns.
    legacy = runs["legacy"]
    assert legacy["model"] == "unregistered" and legacy["category"] == "unknown"
    assert legacy["engine"] == "x_engine.py"
    assert legacy["datasets"]["fleurs"]["hf_id"] == "google/fleurs"


def test_variant_aggregates(results):
    summary = summarize.build_summary(results, results / "models.yaml", resamples=200)
    (agg,) = summary["aggregates"]
    assert agg["base_model"] == "gpt-audio-1.5"
    assert agg["variants"] == ["en", "he"]
    d = agg["datasets"]["fleurs"]
    assert d["wer_min"] == 0.0
    assert d["wer_max"] == pytest.approx(2 / 9)
    assert d["wer_mean"] == pytest.approx(1 / 9)


def test_bootstrap_is_deterministic_and_sane():
    errors = np.array([0, 1, 2, 0, 3])
    refs = np.array([3, 2, 4, 5, 6])
    a = summarize.bootstrap_ci(errors, refs, resamples=500, seed=0)
    b = summarize.bootstrap_ci(errors, refs, resamples=500, seed=0)
    assert a == b
    assert a[0] <= errors.sum() / refs.sum() <= a[1]


def test_empty_reference_counts_insertions():
    df = pandas.DataFrame({"reference_text": ["", "אחת"], "predicted_text": ["שתיים שלוש", "אחת"]})
    errors, refs = summarize.per_utterance_counts(df, evaluate_model.HebrewTextNormalizer())
    assert list(errors) == [2, 0] and list(refs) == [0, 1]


def test_main_writes_summary(results, monkeypatch):
    monkeypatch.setattr("sys.argv", ["summarize.py", "--results-dir", str(results), "--resamples", "50"])
    summarize.main()
    data = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    assert len(data["runs"]) == 4


def test_duplicate_variant_runs_count_once(results):
    write_run(results, "llm-he-rerun", "gpt-audio-1.5@he", "openai_audio_llm_engine.py", [(r, r) for r, _ in ROWS])
    meta = json.loads((results / "llm-he-rerun" / "run.json").read_text(encoding="utf-8"))
    meta["date"] = "2026-12-15"
    (results / "llm-he-rerun" / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    (agg,) = summarize.build_summary(results, results / "models.yaml", resamples=50)["aggregates"]
    assert agg["variants"] == ["en", "he"]
    assert agg["runs"] == ["llm-en", "llm-he-rerun"]  # the later @he run replaces the earlier one
    assert agg["datasets"]["fleurs"]["n_variants"] == 2
    assert agg["datasets"]["fleurs"]["wer_mean"] == 0.0


def test_bare_audio_llm_id_is_default_variant(results):
    write_run(results, "llm-bare", "gpt-audio-1.5", "openai_audio_llm_engine.py", ROWS)
    summary = summarize.build_summary(results, results / "models.yaml", resamples=50)
    bare = next(r for r in summary["runs"] if r["run"] == "llm-bare")
    assert bare["prompt_variant"] == "he"


def test_registry_entry_pinned_to_engine(tmp_path):
    (tmp_path / "models.yaml").write_text(
        "enhanced: {category: commercial, engine: speechmatics_engine.py, display_name: Speechmatics Enhanced}\n",
        encoding="utf-8",
    )
    write_run(tmp_path, "sm", "enhanced", "speechmatics_engine.py", ROWS)
    write_run(tmp_path, "dg", "enhanced", "deepgram_engine.py", ROWS)
    runs = {r["run"]: r for r in summarize.build_summary(tmp_path, tmp_path / "models.yaml", resamples=50)["runs"]}
    assert runs["sm"]["display_name"] == "Speechmatics Enhanced"
    assert runs["dg"]["display_name"] == "enhanced" and runs["dg"]["category"] == "unknown"


def test_same_as_leaves_the_run_out(tmp_path):
    (tmp_path / "models.yaml").write_text(
        "a: {category: commercial}\nb: {category: commercial, engine: x_engine.py, same_as: a}\n", encoding="utf-8"
    )
    write_run(tmp_path, "a", "a", "x_engine.py", ROWS)
    write_run(tmp_path, "b", "b", "x_engine.py", ROWS)
    write_run(tmp_path, "b-rt", "b", "x_rt_engine.py", ROWS)  # another engine: not covered by the entry
    assert [r["run"] for r in summarize.build_summary(tmp_path, tmp_path / "models.yaml", resamples=50)["runs"]] == ["a", "b-rt"]


def test_bad_csv_is_skipped_not_fatal(results):
    (results / "open" / "broken.csv").write_text("", encoding="utf-8")
    (results / "empty-run").mkdir()
    (results / "empty-run" / "fleurs.csv").write_text("", encoding="utf-8")
    summary = summarize.build_summary(results, results / "models.yaml", resamples=50)
    runs = {r["run"]: r for r in summary["runs"]}
    assert "empty-run" not in runs
    assert set(runs["open"]["datasets"]) == {"fleurs"}


def test_csv_model_wins_over_stale_run_json(results):
    meta_path = results / "open" / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["model"] = "someone-else"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    runs = {r["run"]: r for r in summarize.build_summary(results, results / "models.yaml", resamples=50)["runs"]}
    assert runs["open"]["model"] == "my-open"


def test_fingerprint_covers_scoring_packages(monkeypatch):
    before = summarize.normalizer_fingerprint()
    monkeypatch.setattr(summarize, "scoring_versions", lambda: {"openai-whisper": "999", "hebrew": "x", "jiwer": "y"})
    assert summarize.normalizer_fingerprint() != before


def test_registry_engine_specific_key_wins():
    from summarize import lookup_model

    registry = {
        "enhanced": {"category": "commercial", "engine": "speechmatics_engine.py", "display_name": "Speechmatics Enhanced"},
        "speechmatics_rt_engine.py::enhanced": {"category": "commercial", "display_name": "Speechmatics Enhanced (real-time)"},
    }
    assert lookup_model(registry, "enhanced", "speechmatics_engine.py")["display_name"] == "Speechmatics Enhanced"
    assert lookup_model(registry, "enhanced", "speechmatics_rt_engine.py")["display_name"] == "Speechmatics Enhanced (real-time)"
    assert lookup_model(registry, "enhanced", "deepgram_engine.py") == {}


def timing_frame():
    return pandas.DataFrame(
        {
            "audio_duration": [3.0, 9.9, 10.0, 20.0, 30.0, 40.0],
            "speech_start_s": [0.0, 0.0, 1.0, 0.5, 0.0, None],  # not found in the last clip
            "engine_ttft_s": [9.0, 9.0, 3.0, 2.5, 4.0, 5.0],
            "engine_time_to_first_final_s": [9.0, 9.0, 5.0, 4.5, 8.0, 9.0],
            "engine_finalize_latency_s": [0.1, 0.3, 0.4, 0.5, 0.6, None],
        }
    )


def test_timing_counts_from_speech_on_long_clips_only():
    timing = summarize.timing_stats(timing_frame())
    assert timing["min_clip_s"] == 10.0
    assert timing["speech_to_first_text_s"] == {"median": 2.0, "p90": 3.6, "n": 3}
    assert timing["speech_to_first_final_s"]["median"] == 4.0
    assert timing["finalize_latency_short_s"] == {"median": 0.2, "p90": 0.28, "n": 2}
    assert timing["finalize_latency_long_s"]["median"] == 0.5
    json.dumps(timing)


def test_timing_without_long_clips_or_speech_start():
    short = summarize.timing_stats(timing_frame().head(2))
    assert short["speech_to_first_text_s"] == {"median": None, "p90": None, "n": 0}
    assert short["finalize_latency_short_s"]["n"] == 2
    old = summarize.timing_stats(timing_frame().drop(columns="speech_start_s"))
    assert old["speech_to_first_text_s"]["n"] == 0
    assert old["finalize_latency_long_s"]["n"] == 3


def test_summary_has_timing_for_real_time_runs_only(results):
    path = results / "open" / "fleurs.csv"
    df = pandas.read_csv(path)
    frame = timing_frame().iloc[2:].reset_index(drop=True)
    pandas.concat([df, frame], axis=1).to_csv(path, index=False, encoding="utf-8")
    runs = {r["run"]: r for r in summarize.build_summary(results, results / "models.yaml", resamples=50)["runs"]}
    assert runs["open"]["datasets"]["fleurs"]["timing"]["speech_to_first_text_s"]["n"] == 3
    assert runs["llm-he"]["datasets"]["fleurs"]["timing"] is None


def test_second_reference_is_scored_from_the_same_transcripts(results, capsys):
    path = results / "open" / "fleurs.csv"
    df = pandas.read_csv(path)
    df["metadata_text_polished"] = ["אחת שתיים", "ארבע", "שש", "שמונה תשע עשר"]
    df.to_csv(path, index=False, encoding="utf-8")
    runs = {r["run"]: r for r in summarize.build_summary(results, results / "models.yaml", resamples=50)["runs"]}
    verbatim, polished = (runs["open"]["datasets"][name] for name in ("fleurs", "fleurs_polished"))
    assert verbatim["wer"] == pytest.approx(2 / 9) and verbatim["n_ref_words"] == 9
    assert polished["wer"] == pytest.approx(2 / 7) and polished["n_ref_words"] == 7  # two insertions
    assert polished["revision"] == "abc123" and polished["timing"] is None
    assert set(runs["llm-he"]["datasets"]) == {"fleurs"}


def test_reference_in_hebrew_letters_is_listed_under_its_own_name(results):
    path = results / "open" / "fleurs.csv"
    df = pandas.read_csv(path)
    df["metadata_text_hebrew"] = df["predicted_text"]
    df.to_csv(path, index=False, encoding="utf-8")
    runs = {r["run"]: r for r in summarize.build_summary(results, results / "models.yaml", resamples=50)["runs"]}
    datasets = runs["open"]["datasets"]
    assert set(datasets) == {"fleurs", "fleurs_hebrew"}
    assert datasets["fleurs"]["wer"] > 0 and datasets["fleurs_hebrew"]["wer"] == 0


def test_warns_about_cut_off_transcripts(results, capsys):
    path = results / "open" / "fleurs.csv"
    df = pandas.read_csv(path)
    df["audio_duration"] = [300.0, 300.0, 300.0, 5.0]
    df["predicted_text"] = ["אחת", "ארבע", "שש", None]  # 1 of 3 words, 1 of 2, all, and a short clip
    df.to_csv(path, index=False, encoding="utf-8")
    summarize.build_summary(results, results / "models.yaml", resamples=50)
    assert "cut off? ids [0]" in capsys.readouterr().err


def test_clean_subset_is_scored_on_the_kept_clips_only(tmp_path):
    rows = [("אחת שתיים", "אחת שתיים"), ("שלוש", "ארבע"), ("חמש שש", "חמש שש")]
    df = write_run(tmp_path, "r", "m", "x_engine.py", rows)
    df["metadata_path"] = [r"C:\cache\a.wav", "/root/cache/b.wav", "c.wav"]  # full paths from other machines
    df.to_csv(tmp_path / "r" / "fleurs.csv", index=False, encoding="utf-8")
    run = summarize.summarize_run(tmp_path / "r", {}, evaluate_model.HebrewTextNormalizer(), 50, 0, {"fleurs": {"a.wav", "c.wav"}})
    assert run["datasets"]["fleurs"]["wer"] == pytest.approx(1 / 5)
    clean = run["datasets"]["fleurs_clean"]
    assert clean["wer"] == 0 and clean["n_utterances"] == 2 and clean["n_ref_words"] == 4
    assert clean["revision"] == "abc123" and clean["timing"] is None


def test_no_clean_score_when_a_kept_clip_is_missing(tmp_path, capsys):
    df = write_run(tmp_path, "r", "m", "x_engine.py", [("אחת", "אחת")])
    df["metadata_path"] = ["a.wav"]
    df.to_csv(tmp_path / "r" / "fleurs.csv", index=False, encoding="utf-8")
    run = summarize.summarize_run(tmp_path / "r", {}, evaluate_model.HebrewTextNormalizer(), 50, 0, {"fleurs": {"a.wav", "z.wav"}})
    assert "fleurs_clean" not in run["datasets"]
    assert "1 of the 2 kept clips are missing" in capsys.readouterr().err


def test_hanna_numbers_count_in_words_or_digits(tmp_path, monkeypatch):
    digits = tmp_path / "digits.tsv"
    digits.write_text("id\twritten\tdigits\n21.mp3\tעשרים ואחד\t21\n22.mp3\tעשרים ושתיים\t22\n", encoding="utf-8")
    monkeypatch.setattr(summarize.digit_references, "__defaults__", (digits,))
    rows = [("עשרים ואחד", "21."), ("עשרים ושתיים", "עשרים ושתיים"), ("שלום", "להתראות")]
    df = write_run(tmp_path, "r", "m", "x_engine.py", rows)
    df["metadata_id"] = ["21.mp3", "22.mp3", "a.opus"]
    df.to_csv(tmp_path / "r" / "hanna.csv", index=False, encoding="utf-8")
    (tmp_path / "r" / "fleurs.csv").unlink()
    score = lambda: summarize.summarize_run(tmp_path / "r", {}, evaluate_model.HebrewTextNormalizer(), 50, 0)["datasets"]
    assert score()["hanna"]["wer"] == pytest.approx(3 / 5)
    assert score()["hanna_numbers"]["wer"] == pytest.approx(1 / 5) and score()["hanna_numbers"]["n_ref_words"] == 5

    df[:1].to_csv(tmp_path / "r" / "hanna.csv", index=False, encoding="utf-8")  # a listed clip is missing
    assert set(score()) == {"hanna"}


def test_hanna_digits_list_the_number_clips():
    rows = pandas.read_csv(summarize.HANNA_DIGITS, sep="\t", dtype=str)
    assert len(rows) == 64 and rows["id"].is_unique
    numbers = rows[rows["id"].str.endswith(".mp3")]
    assert list(numbers["digits"] + ".mp3") == list(numbers["id"]) and len(numbers) == 60


def test_clean_list_covers_the_suite():
    kept = summarize.load_clean_clips()
    assert len(kept["fleurs"]) == 500 and len(kept["common_voice_17"]) == 186


def test_gpu_figures_come_from_the_metrics_file(tmp_path):
    write_run(tmp_path, "gpu-a", "a", "nemo_engine.py", ROWS)
    write_run(tmp_path, "api", "b", "deepgram_engine.py", ROWS)
    metrics = {"gpu": "NVIDIA L4", "rtf": 0.0062, "batch_size": 16, "precision": "native", "peak_gpu_memory_mb": 21410,
               "model_load_time_s": 52.0, "total_audio_s": 60703.1, "datasets": {"fleurs": {}, "saspeech": {}}}
    (tmp_path / "gpu-a" / "a_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    runs = {r["run"]: r for r in summarize.build_summary(tmp_path, None, resamples=50)["runs"]}
    assert runs["api"]["gpu"] is None
    assert runs["gpu-a"]["gpu"] == {"gpu": "NVIDIA L4", "rtf": 0.0062, "batch_size": 16, "precision": "native",
                                    "peak_gpu_memory_mb": 21410, "model_load_time_s": 52.0, "audio_s": 60703.1,
                                    "n_datasets": 2}


def test_broken_metrics_file_gives_no_gpu_figures(tmp_path):
    write_run(tmp_path, "gpu-a", "a", "nemo_engine.py", ROWS)
    (tmp_path / "gpu-a" / "a_metrics.json").write_text('{"gpu": "NVIDIA L4"}', encoding="utf-8")
    assert summarize.build_summary(tmp_path, None, resamples=50)["runs"][0]["gpu"] is None


def test_local_real_time_run_records_its_device(tmp_path):
    """sherpa_onnx_rt_engine.py columns: a device block per run and the local latency figures per set."""
    write_run(tmp_path, "rt-gpu", "zip", "sherpa_onnx_rt_engine.py", ROWS)
    write_run(tmp_path, "api", "b", "deepgram_engine.py", ROWS)
    path = tmp_path / "rt-gpu" / "fleurs.csv"
    df = pandas.read_csv(path)
    local = pandas.DataFrame({
        "engine_device": "cuda:0", "engine_hardware": "NVIDIA L4", "engine_num_threads": 2,
        "engine_token_latency_median_s": [0.8, 0.9, 1.0, 1.1], "engine_token_latency_p90_s": 1.3,
        "engine_compute_rtf": 0.02, "engine_max_backlog_s": [0.0, 0.01, 0.02, 0.5],
    })
    pandas.concat([df, timing_frame().iloc[2:].reset_index(drop=True), local], axis=1).to_csv(path, index=False)
    meta = json.loads((tmp_path / "rt-gpu" / "run.json").read_text(encoding="utf-8"))
    meta["datasets"]["fleurs"]["run"] = {"workers": 4}
    (tmp_path / "rt-gpu" / "run.json").write_text(json.dumps(meta), encoding="utf-8")

    runs = {r["run"]: r for r in summarize.build_summary(tmp_path, None, resamples=50)["runs"]}
    assert runs["api"]["device"] is None
    assert runs["rt-gpu"]["device"] == {"device": "cuda:0", "hardware": "NVIDIA L4", "num_threads": 2, "streams": 4}
    local_stats = runs["rt-gpu"]["datasets"]["fleurs"]["timing"]["local"]
    assert local_stats["token_latency_median_s"] == {"median": 0.95, "p90": 1.07, "n": 4}
    assert local_stats["max_backlog_s"]["n"] == 4
    # tinyasr_rt_engine.py has no token latencies; its compute and backlog are still reported.
    df = pandas.read_csv(path).drop(columns=["engine_token_latency_median_s", "engine_token_latency_p90_s"])
    assert set(summarize.timing_stats(df)["local"]) == {"compute_rtf", "max_backlog_s"}
    json.dumps(runs["rt-gpu"])
