import json

import pandas
import pytest

import publish_results


def write_csv(path, dataset):
    path.parent.mkdir(parents=True, exist_ok=True)
    pandas.DataFrame(
        {
            "id": [0, 1],
            "reference_text": ["סוד אחד", "סוד שני"],
            "predicted_text": ["סוד אחד", "סוד שתיים"],
            "norm_reference_text": ["סוד אחד", "סוד שני"],
            "norm_predicted_text": ["סוד אחד", "סוד שתיים"],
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
    # A private set under an unexpected file name is still caught by its dataset column.
    write_csv(root / "run1" / "renamed.csv", "ivrit-ai/eval-whatsapp")
    (root / "run1" / "run.json").write_text("{}", encoding="utf-8")
    (root / "summary.json").write_text("{}", encoding="utf-8")
    return root


def staged_text(stage):
    return "".join(p.read_text(encoding="utf-8") for p in stage.rglob("*.csv"))


def test_private_sets_are_aggregate_only_by_default(results, tmp_path):
    stage = tmp_path / "stage"
    manifest = publish_results.stage_results(results, stage, private_outputs=False)
    files = sorted(p.name for p in (stage / "run1").iterdir())
    assert files == ["fleurs.csv", "run.json"]
    assert manifest["runs"]["run1"]["ivrit_ai_eval_d1"].startswith("aggregate only")
    assert manifest["runs"]["run1"]["renamed"].startswith("aggregate only")
    assert (stage / "summary.json").exists() and (stage / "README.md").exists()
    # The public set keeps its references.
    assert "reference_text" in pandas.read_csv(stage / "run1" / "fleurs.csv").columns


def test_private_outputs_never_include_references(results, tmp_path):
    stage = tmp_path / "stage"
    publish_results.stage_results(results, stage, private_outputs=True)
    for name in ("ivrit_ai_eval_d1.csv", "ivrit_ai_eval_whatsapp.csv", "renamed.csv"):
        cols = list(pandas.read_csv(stage / "run1" / name).columns)
        assert cols == ["id", "predicted_text", "norm_predicted_text", "transcription_time", "dataset", "engine_ttft_s"]
    # "סוד שני" appears only as a reference, never as a prediction: it must not be staged anywhere private.
    private_text = "".join((stage / "run1" / n).read_text(encoding="utf-8") for n in ("ivrit_ai_eval_d1.csv", "renamed.csv"))
    assert "סוד שני" not in private_text


def test_check_refuses_a_leaking_file(tmp_path):
    stage = tmp_path / "stage"
    write_csv(stage / "run1" / "ivrit_ai_eval_d1.csv", "ivrit-ai/eval-d1")
    with pytest.raises(SystemExit, match="Refusing to publish"):
        publish_results.check_staged(stage)


def test_no_push_without_flag(results, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr("huggingface_hub.HfApi.upload_folder", lambda *a, **k: called.append(k))
    monkeypatch.setattr("sys.argv", ["publish_results.py", "--results-dir", str(results), "--stage", str(tmp_path / "s")])
    publish_results.main()
    assert called == []
    assert json.loads((tmp_path / "s" / "manifest.json").read_text(encoding="utf-8"))["runs"]
