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
    assert sorted(p.name for p in (stage / "run1").iterdir()) == [f"{n}.csv" for n in names] + ["run.json"]
    for name in names:
        assert (stage / "run1" / f"{name}.csv").read_bytes() == (results / "run1" / f"{name}.csv").read_bytes()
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
