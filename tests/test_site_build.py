import copy
import importlib.util
import json
import re
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path

import pandas
import pytest

import summarize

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
    assert stats == {"rows": 12, "columns": 6, "samples": 1}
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
    out, _ = build(tmp_path)  # fleurs is legacy: fleurs_clean replaces it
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


def test_no_mean_while_an_active_set_has_no_results_at_all(tmp_path):
    summary = load_summary()
    for group in (summary["runs"], summary["aggregates"]):
        for item in group:
            item["datasets"].pop("hebrew_speech_kan", None)
    out, stats = build(tmp_path, summary)
    assert stats["columns"] == 5
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    assert all(m["wer_mean_over_active_sets"] is None for m in models)


def test_builds_from_what_summarize_writes(tmp_path, monkeypatch):
    """The fixture is hand-made: this catches summarize.py and the page drifting apart."""
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results", results, ignore=lambda d, names: [n for n in names if not n.endswith(".yaml")])
    rows = {
        "id": [0, 1],
        "reference_text": ["שלום עולם", "בוקר טוב"],
        "predicted_text": ["שלום עולם", "בוקר רע"],
        "audio_duration": [12.0, 4.0],
        "speech_start_s": [0.5, 0.5],
    }
    runs = {
        "batch": ("soniox_engine.py", "stt-async-v6", {}),
        "live": (
            "soniox_engine.py",
            "stt-rt-v6",
            {
                "engine_ttft_s": [1.5, 1.0],
                "engine_time_to_first_final_s": [2.5, 2.0],
                "engine_finalize_latency_s": [0.3, 0.2],
            },
        ),
    }
    for name, (engine, model, extra) in runs.items():
        (results / name).mkdir()
        frame = pandas.DataFrame({**rows, **extra, "model": model, "engine": f"engines/{engine}"})
        frame.to_csv(results / name / "fleurs.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["summarize.py", "--results-dir", str(results), "--resamples", "20"])
    summarize.main()

    out, _ = build(tmp_path, json.loads((results / "summary.json").read_text(encoding="utf-8")))
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    found = {m["model"]: (m["mode"], m["wer"]["fleurs"], m["usd_per_audio_hour"]) for m in models}
    assert found["stt-async-v6"] == ("batch", 0.25, pytest.approx(0.1002))
    assert found["stt-rt-v6"] == ("realtime", 0.25, pytest.approx(0.12))
    page = (out / "index.html").read_text(encoding="utf-8")
    embedded = json.loads(page.split('id="lb-data">')[1].split("</script>")[0])
    timing = next(r["timing"] for r in embedded["rows"] if r["mode"] == "realtime")
    assert timing["fleurs"] == {"first_final": 2.0, "finalize": 0.2}


def test_row_missing_an_active_set_is_marked_partial(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    rows = page_rows(page)
    assert "חסר: eval-whatsapp" in rows["Google Chirp 3"]
    assert "תוצאות חלקיות" not in rows["Soniox v6"]


def test_page_has_every_element_the_script_looks_up(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    script = (out / "assets" / "leaderboard.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'getElementById\("([^"]+)"\)', script)) - {"show-legacy", "show-old"}  # only with old sets or models
    assert "dots-scroll" in ids
    assert [i for i in ids if f'id="{i}"' not in page] == []


def page_rows(page):
    """The main table's rows, by model name."""
    body = page.split('<table id="lb">')[1].split("</table>")[0]
    return {re.search(r'class="model-name" dir="auto">([^<]+)<', r).group(1): r for r in body.split("<tr ")[1:]}


def test_superseded_model_is_hidden_and_not_ranked(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["run"] == "soniox-v6")
    run["superseded"] = True
    for d in run["datasets"].values():
        d["wer"] = 0.001  # best everywhere: must still not take the rank or the highlight
    out, stats = build(tmp_path, summary)
    page = (out / "index.html").read_text(encoding="utf-8")
    rows = page_rows(page)
    assert 'id="show-old"' in page
    assert 'data-old="1"' in rows["Soniox v6"] and '<td class="rank"></td>' in rows["Soniox v6"]
    assert "best" not in rows["Soniox v6"]
    assert any('class="num avg best"' in r for r in rows.values())
    ranks = [int(n) for n in re.findall(r'<td class="rank">(\d+)</td>', page)]
    assert ranks == list(range(1, stats["rows"]))
    assert f'{stats["rows"] - 1} מודלים' in page
    assert "<bdi>Soniox v6</bdi>" not in page.split('id="ranking"')[1].split("תמלול בזמן אמת")[0]
    assert "Soniox v6 (commercial, batch)" not in (out / "llms.txt").read_text(encoding="utf-8")
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    assert [m["name"] for m in models if m["superseded"]] == ["Soniox v6"]


def test_ranking_splits_modes_and_leaves_out_partial_models(tmp_path):
    out, _ = build(tmp_path)
    ranking = (out / "index.html").read_text(encoding="utf-8").split('id="ranking"')[1].split("</section>")[0]
    files, live = ranking.split('<div class="rk">')[1:]
    assert "ElevenLabs Scribe v3</bdi>" in files and "Scribe v3 Live" not in files
    assert "Scribe v3 Live" in live
    assert "Chirp 3" not in ranking  # no eval-whatsapp result


def test_mean_half_width_combines_the_sets():
    row = {"scores": {"a": {"ci95": [0.07, 0.13]}, "b": {"ci95": [0.16, 0.24]}, "c": {"ci95": None}}}
    assert site_build.mean_half_width(row, ["a", "b"]) == pytest.approx(0.025)  # sqrt(.03^2 + .04^2) / 2
    assert site_build.mean_half_width(row, ["a", "c"]) is None


def test_example_outputs_match_by_run():
    def row(key, model, superseded=False):
        return {"key": key, "model": model, "superseded": superseded}

    rows = [row("dg-rt", "nova-3"), row("dg", "nova-3"), row("old", "v1", True), row("agg:llm", "llm")]
    outputs = [{"run": r, "model": m} for r, m in
               [("dg", "nova-3"), ("dg-2025", "nova-3"), ("dg-rt", "nova-3"), ("old", "v1"), ("llm-he", "llm")]]
    pairs = site_build.match_outputs({"outputs": outputs}, rows)
    assert [(o["run"], r["key"]) for o, r in pairs] == [("dg-rt", "dg-rt"), ("dg", "dg"), ("llm-he", "agg:llm")]


def test_realtime_table_shows_one_set_at_a_time(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["run"] == "scribe-v3-live")
    run["datasets"]["fleurs"]["timing"] = None
    out, _ = build(tmp_path, summary)
    table = (out / "index.html").read_text(encoding="utf-8").split('id="rt-table"')[1].split("</table>")[0]
    shown = re.findall(r'<tbody data-set="([^"]+)">', table)
    assert shown == ["fleurs"]  # timing_default in datasets.yaml; the rest are hidden
    body = table.split('data-set="fleurs">')[1].split("</tbody>")[0]
    last = body.split("<tr>")[-1]
    assert "Scribe v3 Live" in last and last.count(">—</td>") >= 7


def test_set_that_is_not_on_the_hub_links_to_its_url(tmp_path):
    summary = load_summary()
    for run in summary["runs"]:
        run["datasets"]["huji_corpus"] = run["datasets"]["fleurs"]
    out, _ = build(tmp_path, summary)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<a href="https://huji-corpus.huji.ac.il/audio-archive" dir="ltr">huji-corpus.huji.ac.il</a>' in page
    assert "datasets/ivrit-ai/huji" not in page  # the suite's copy is private


def test_clean_sets_replace_the_full_ones_in_the_config():
    import yaml

    cfg = yaml.safe_load((ROOT / "site" / "datasets.yaml").read_text(encoding="utf-8"))
    assert cfg["fleurs_clean"]["replaces"] == "fleurs" and cfg["fleurs_clean"]["status"] == "active"
    assert cfg["fleurs"]["status"] == "legacy"
    assert cfg["common_voice_17_clean"]["replaces"] == "common_voice_17"
    # Only one version of a set counts in the mean.
    for label, entry in cfg.items():
        if entry.get("replaces") and entry["status"] == "active":
            assert cfg[entry["replaces"]]["status"] == "legacy", label
