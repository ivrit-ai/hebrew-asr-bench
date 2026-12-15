import copy
import importlib.util
import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "site"

spec = importlib.util.spec_from_file_location("site_build", ROOT / "site" / "build.py")
site_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site_build)


def load_summary():
    return json.loads((FIXTURE / "summary.json").read_text(encoding="utf-8"))


def build(tmp_path, summary=None, **kwargs):
    path = FIXTURE / "summary.json"
    if summary is not None:
        path = tmp_path / "summary.json"
        path.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "dist"
    stats = site_build.build(
        path,
        out,
        "https://leaderboard.example",
        kwargs.get("cname"),
        ROOT / "results" / "pricing.yaml",
        kwargs.get("datasets", ROOT / "site" / "datasets.yaml"),
        kwargs.get("samples", FIXTURE / "samples"),
    )
    return out, stats


def test_builds_all_outputs(tmp_path):
    out, stats = build(tmp_path, cname="leaderboard.example")
    assert stats == {"rows": 12, "columns": 5, "samples": 1}
    for name in ("index.html", "leaderboard.json", "leaderboard.csv", "llms.txt", "CNAME", "assets/leaderboard.js"):
        assert (out / name).exists(), name
    page = (out / "index.html").read_text(encoding="utf-8")
    HTMLParser().feed(page)
    assert "{{" not in page
    assert page.count('<tr data-cat="') >= 12


def test_audio_llm_variants_shown_once_as_their_mean(tmp_path):
    out, _ = build(tmp_path)
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    gemini = [m for m in models if m["model"] == "gemini-3.8-flash"]
    assert len(gemini) == 1
    assert gemini[0]["prompt_variants"] == ["empty", "en", "he"]
    agg = load_summary()["aggregates"][0]["datasets"]["fleurs"]["wer_mean"]
    assert gemini[0]["wer"]["fleurs"] == pytest.approx(agg)


def test_mean_only_when_every_active_set_is_present(tmp_path):
    out, _ = build(tmp_path)
    models = {m["name"]: m for m in json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]}
    assert models["Google Chirp 3"]["wer_mean_over_active_sets"] is None  # fixture skips eval-whatsapp
    assert models["Soniox v6"]["wer_mean_over_active_sets"] is not None


def test_prices_match_provider_and_mode(tmp_path):
    out, _ = build(tmp_path)
    models = {m["name"]: m for m in json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]}
    # Speechmatics "enhanced" exists in batch and real-time at different prices.
    assert models["Speechmatics Enhanced"]["usd_per_audio_hour"] == pytest.approx(0.0125 * 60)
    assert models["Speechmatics Enhanced (real-time)"]["usd_per_audio_hour"] == pytest.approx(0.0133 * 60)
    assert models["Speechmatics Enhanced (real-time)"]["mode"] == "realtime"
    assert models["dm15/parakeet-tdt-0.6b-hebrew"]["usd_per_audio_hour"] is None


def test_latest_run_wins(tmp_path):
    summary = load_summary()
    older = copy.deepcopy(summary["runs"][0])
    older["run"], older["date"] = "old-run", "2025-01-01"
    for d in older["datasets"].values():
        d["wer"] = 0.9
    summary["runs"].append(older)
    out, stats = build(tmp_path, summary)
    assert stats["rows"] == 12
    assert "90.0" not in (out / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s["runs"][0].update(category="unknown"), "add"),
        (lambda s: s["runs"][0]["datasets"]["fleurs"].update(wer=-0.1), "non-negative"),
        (lambda s: s["runs"][0]["datasets"]["fleurs"].update(wer=7), "broken"),
        (lambda s: s.update(schema_version=2), "schema_version"),
    ],
)
def test_bad_summary_fails(tmp_path, change, message):
    summary = load_summary()
    change(summary)
    with pytest.raises(site_build.BuildError, match=message):
        build(tmp_path, summary)


def test_legacy_set_hidden_by_default(tmp_path):
    datasets = (ROOT / "site" / "datasets.yaml").read_text(encoding="utf-8")
    datasets = datasets.replace("hf_id: google/fleurs\n  status: active", "hf_id: google/fleurs\n  status: legacy")
    path = tmp_path / "datasets.yaml"
    path.write_text(datasets, encoding="utf-8")
    out, _ = build(tmp_path, datasets=path)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert 'id="show-legacy"' in page
    assert 'class="ds legacy"' in page
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    # The mean covers active sets only, so Chirp 3 still lacks eval-whatsapp but nobody is averaged over FLEURS.
    soniox = next(m for m in models if m["name"] == "Soniox v6")
    active = [soniox["wer"][k] for k in soniox["wer"] if k != "fleurs"]
    assert soniox["wer_mean_over_active_sets"] == pytest.approx(sum(active) / len(active))


def test_sample_needs_license_for_audio(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    sample = json.loads((FIXTURE / "samples" / "demo.json").read_text(encoding="utf-8"))
    sample["audio"] = "https://example.org/clip.opus"
    (samples / "a.json").write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(site_build.BuildError, match="audio_license"):
        build(tmp_path, samples=samples)


def test_word_diff_marks_errors():
    marked, errors = site_build.word_diff("אחת שתיים שלוש ארבע", "אחת שתיים, חמש ארבע שש")
    assert errors == 2
    assert "<mark" in marked and "<ins" in marked
