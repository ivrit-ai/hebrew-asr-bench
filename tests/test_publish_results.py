import json

import pandas
import pytest

import publish_results


def write_csv(path, dataset):
    path.parent.mkdir(parents=True, exist_ok=True)
    pandas.DataFrame(
        {
            "id": [0, 1],
            "reference_text": ["משפט אחד", "משפט שני"],
            "predicted_text": ["משפט אחד", "משפט שתיים"],
            "norm_reference_text": ["משפט אחד", "משפט שני"],
            "norm_predicted_text": ["משפט אחד", "משפט שתיים"],
            "wer": [0.0, 0.5],
            "hits": [2, 1],
            "metadata_speaker": ["a", "b"],
            "engine_ttft_s": [0.3, 0.4],
            "transcription_time": [0.1, 0.2],
            "dataset": dataset,
        }
    ).to_csv(path, index=False, encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "results"
    write_csv(root / "run1" / "fleurs.csv", "google/fleurs")
    write_csv(root / "run1" / "ivrit_ai_eval_d1.csv", "ivrit-ai/eval-d1")
    write_csv(root / "run1" / "ivrit_ai_eval_whatsapp.csv", "ivrit-ai/eval-whatsapp")
    (root / "run1" / "run.json").write_text("{}", encoding="utf-8")
    (root / "summary.json").write_text("{}", encoding="utf-8")
    return root


def test_every_dataset_is_staged_per_clip(results, tmp_path):
    stage = tmp_path / "stage"
    (results / "run1" / "broken.csv").write_text("", encoding="utf-8")  # unreadable: skipped
    manifest = publish_results.stage_results(results, stage)
    names = ["fleurs", "ivrit_ai_eval_d1", "ivrit_ai_eval_whatsapp"]
    assert manifest["runs"] == {"run1": names}
    assert sorted(p.name for p in (stage / "raw" / "run1").iterdir()) == [f"{n}.csv" for n in names] + ["run.json"]
    for name in names:
        raw = pandas.read_csv(stage / "raw" / "run1" / f"{name}.csv")
        source = pandas.read_csv(results / "run1" / f"{name}.csv")
        # The texts are in references/ and predictions/; raw/ keeps the rest as written.
        assert list(raw.columns) == [c for c in source.columns if c not in publish_results.RAW_TEXT_COLUMNS]
        assert raw["engine_ttft_s"].tolist() == source["engine_ttft_s"].tolist()
    assert (stage / "summary.json").exists() and (stage / "README.md").exists()


def test_no_push_without_flag(results, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr("huggingface_hub.HfApi.upload_folder", lambda *a, **k: called.append(k))
    monkeypatch.setattr("sys.argv", ["publish_results.py", "--results-dir", str(results), "--stage", str(tmp_path / "s")])
    publish_results.main()
    assert called == []
    assert json.loads((tmp_path / "s" / "manifest.json").read_text(encoding="utf-8"))["runs"]


def test_card_points_to_the_huji_corpus_license(results, tmp_path):
    publish_results.stage_results(results, tmp_path / "stage")
    card = (tmp_path / "stage" / "README.md").read_text(encoding="utf-8")
    assert "huji_corpus.csv" in card and "https://huji-corpus.huji.ac.il" in card


def test_card_credits_reversim(results, tmp_path):
    publish_results.stage_results(results, tmp_path / "stage")
    card = (tmp_path / "stage" / "README.md").read_text(encoding="utf-8")
    assert "reversim.csv" in card and "https://www.reversim.com" in card and "Ofer Forer" in card


def summary_with(results, runs):
    (results / "summary.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")


def test_predictions_per_run_and_set(results, tmp_path):
    stage = tmp_path / "stage"
    manifest = publish_results.stage_results(results, stage)
    assert manifest["predictions"] == {"fleurs": ["run1"], "ivrit_ai_eval_d1": ["run1"], "ivrit_ai_eval_whatsapp": ["run1"]}
    run = pandas.read_csv(stage / "predictions" / "fleurs" / "run1.csv")
    assert list(run.columns) == publish_results.RUN_COLUMNS
    assert run["prediction"].tolist() == ["משפט אחד", "משפט שתיים"]
    refs = pandas.read_csv(stage / "references" / "fleurs.csv")
    assert list(refs.columns) == publish_results.REFERENCE_COLUMNS
    assert refs["reference"].tolist() == ["משפט אחד", "משפט שני"]
    assert not list((stage / "predictions").rglob("*.json"))


def test_each_reference_is_stored_once(results, tmp_path):
    write_csv(results / "run2" / "fleurs.csv", "google/fleurs")
    stage = tmp_path / "stage"
    publish_results.stage_results(results, stage)
    fleurs = [stage / "references" / "fleurs.csv", stage / "predictions" / "fleurs.csv",
              *(stage / "predictions" / "fleurs").glob("*.csv"), *(stage / "raw").rglob("fleurs.csv")]
    # The reference and its normalized form in references/, and once in the wide file: not once per run.
    assert sum(p.read_text(encoding="utf-8").count("משפט שני") for p in fleurs) == 3
    assert all("reference" not in pandas.read_csv(p).columns for p in (stage / "predictions" / "fleurs").glob("*.csv"))


def test_wer_is_recomputed_not_copied(results, tmp_path):
    csv = results / "run1" / "fleurs.csv"
    df = pandas.read_csv(csv)
    df["wer"] = [0.9, 0.9]  # stale values from an older normalizer
    df.to_csv(csv, index=False, encoding="utf-8")
    publish_results.stage_results(results, tmp_path / "stage")
    out = pandas.read_csv(tmp_path / "stage" / "predictions" / "fleurs" / "run1.csv")
    assert out["wer"].tolist() == [0.0, 0.5]
    assert out["substitutions"].tolist() == [0, 1] and out["ref_words"].tolist() == [2, 2]


def test_clean_flag(results, tmp_path, monkeypatch):
    csv = results / "run1" / "fleurs.csv"
    pandas.read_csv(csv).assign(metadata_path=["x/a.wav", "C:\\y\\b.wav"]).to_csv(csv, index=False, encoding="utf-8")
    monkeypatch.setattr(publish_results.summarize, "load_clean_clips", lambda: {"fleurs": {"b.wav"}})
    publish_results.stage_results(results, tmp_path / "stage")
    refs = pandas.read_csv(tmp_path / "stage" / "references" / "fleurs.csv")
    assert refs["in_clean"].tolist() == [False, True]
    wide = pandas.read_csv(tmp_path / "stage" / "predictions" / "fleurs.csv")
    assert wide["in_clean"].tolist() == [False, True]


def test_second_reference_columns(results, tmp_path):
    csv = results / "run1" / "fleurs.csv"
    pandas.read_csv(csv).assign(metadata_text_polished=["משפט אחד", "משפט שתיים"]).to_csv(csv, index=False, encoding="utf-8")
    stage = tmp_path / "stage"
    publish_results.stage_results(results, stage)
    assert pandas.read_csv(stage / "references" / "fleurs.csv")["reference_polished"].tolist()[1] == "משפט שתיים"
    assert pandas.read_csv(stage / "predictions" / "fleurs" / "run1.csv")["wer_polished"].tolist() == [0.0, 0.0]
    assert "metadata_text_polished" not in pandas.read_csv(stage / "raw" / "run1" / "fleurs.csv").columns


def test_wide_file_has_a_column_per_run(results, tmp_path):
    write_csv(results / "run2" / "fleurs.csv", "google/fleurs")
    summary_with(results, [
        {"run": "run1", "display_name": "One", "superseded": False, "archived": False, "datasets": {"fleurs": {}}},
        {"run": "run2", "display_name": "Two", "superseded": True, "archived": False, "datasets": {"fleurs": {}}},
    ])
    manifest = publish_results.stage_results(results, tmp_path / "stage")
    wide = pandas.read_csv(tmp_path / "stage" / "predictions" / "fleurs.csv")
    assert list(wide.columns) == ["id", "reference", "run1", "run2"]
    assert wide["run2"].tolist() == ["משפט אחד", "משפט שתיים"]
    assert manifest["models"]["run2"]["superseded"] is True and manifest["models"]["run2"]["name"] == "Two"
    # Only the sets summary.json scored for run1: its d1 and whatsapp CSVs are left out.
    assert manifest["predictions"] == {"fleurs": ["run1", "run2"]}


def test_runs_left_out_of_the_summary_are_not_staged(results, tmp_path):
    write_csv(results / "oak" / "fleurs.csv", "google/fleurs")  # e.g. same_as: not in summary.json
    summary_with(results, [{"run": "run1", "datasets": {"fleurs": {}}}])
    manifest = publish_results.stage_results(results, tmp_path / "stage")
    assert "oak" not in manifest["runs"] and not (tmp_path / "stage" / "raw" / "oak").exists()


def test_card_has_a_viewer_config_per_set(results, tmp_path):
    publish_results.stage_results(results, tmp_path / "stage")
    card = (tmp_path / "stage" / "README.md").read_text(encoding="utf-8")
    assert "config_name: fleurs" in card and "path: predictions/fleurs.csv" in card
    assert "https://leaderboard.ivrit.ai" in card


def test_push_creates_the_repo(results, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("huggingface_hub.HfApi.create_repo", lambda self, *a, **k: calls.append(("create", a, k)))
    monkeypatch.setattr("huggingface_hub.HfApi.upload_folder", lambda self, **k: calls.append(("upload", k)))
    monkeypatch.setattr("sys.argv", ["publish_results.py", "--results-dir", str(results), "--stage",
                                     str(tmp_path / "s"), "--push", "org/repo"])
    publish_results.main()
    assert calls[0][0] == "create" and calls[0][2]["exist_ok"] and calls[1][1]["repo_id"] == "org/repo"


def test_local_paths_are_not_published(results, tmp_path):
    csv = results / "run1" / "fleurs.csv"
    df = pandas.read_csv(csv)
    df["engine"] = r"C:\Users\someone\repo\engines\demo_engine.py"
    df["metadata_path"] = "/home/someone/.cache/huggingface/extracted/abc/a.wav"
    df.to_csv(csv, index=False, encoding="utf-8")
    meta = json.loads((results / "run1" / "run.json").read_text(encoding="utf-8"))
    meta["original"] = {"engine": ["/root/asr-training/engines/demo_engine.py"]}
    (results / "run1" / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    stage = tmp_path / "stage"
    publish_results.stage_results(results, stage)
    raw = pandas.read_csv(stage / "raw" / "run1" / "fleurs.csv")
    assert set(raw["engine"]) == {"demo_engine.py"} and set(raw["metadata_path"]) == {"a.wav"}
    staged = json.loads((stage / "raw" / "run1" / "run.json").read_text(encoding="utf-8"))
    assert staged["original"] == {"engine": ["engines/demo_engine.py"]}
    assert "someone" not in "".join(p.read_text(encoding="utf-8") for p in stage.rglob("*") if p.is_file())


def test_staging_stops_on_a_leftover_path(results, tmp_path):
    (results / "models.yaml").write_text("note: see /home/someone/notes\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="local paths"):
        publish_results.stage_results(results, tmp_path / "stage")
