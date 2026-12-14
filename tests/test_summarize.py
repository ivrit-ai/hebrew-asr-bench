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
