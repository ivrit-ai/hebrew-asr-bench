import copy
import importlib.util
import json
import re
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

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
        kwargs.get("datasets", FIXTURE / "datasets.yaml"),
        kwargs.get("samples", FIXTURE / "samples"),
        notes_path=kwargs.get("notes", tmp_path / "no-notes.yaml"),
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


def test_robots_txt_allows_all_and_points_to_a_sitemap_of_both_pages(tmp_path):
    out, _ = build(tmp_path)
    assert (out / "robots.txt").read_text(encoding="utf-8").splitlines() == [
        "User-agent: *", "Allow: /", "", "Sitemap: https://leaderboard.example/sitemap.xml"
    ]
    root = ElementTree.parse(out / "sitemap.xml").getroot()
    ns = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
    assert root.tag == f"{ns}urlset"
    locs = [loc.text for loc in root.iter(f"{ns}loc")]
    assert locs == ["https://leaderboard.example/", "https://leaderboard.example/en/"]
    canonical = [
        re.search(r'<link rel="canonical" href="([^"]+)">', (out / page).read_text(encoding="utf-8")).group(1)
        for page in ("index.html", "en/index.html")
    ]
    assert locs == canonical


def test_audio_llm_shows_its_best_prompt(tmp_path):
    summary = load_summary()
    runs = {r["prompt_variant"]: r for r in summary["runs"] if r["base_model"] == "gemini-3.8-flash"}
    for prompt, wer in (("empty", 0.5), ("en", 0.1), ("he", 0.2)):
        for d in runs[prompt]["datasets"].values():
            d["wer"] = wer
    runs["he"]["datasets"]["saspeech"]["wer"] = 0.05  # better on one set: the choice is one prompt for all of them
    out, _ = build(tmp_path, summary)
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    gemini = [m for m in models if m["model"] == "gemini-3.8-flash"]
    assert len(gemini) == 1
    assert gemini[0]["prompt"] == "en" and gemini[0]["wer"]["saspeech"] == 0.1
    assert gemini[0]["wer_mean_by_prompt"] == pytest.approx({"empty": 0.5, "en": 0.1, "he": 0.17})
    row = next(r for r in page_rows((out / "index.html").read_text(encoding="utf-8")).values() if "gemini" in r)
    assert "הנחיה באנגלית" in row


def test_prompt_missing_an_active_set_is_not_the_best():
    def run(prompt, **wers):
        return {"prompt_variant": prompt, "datasets": {k: {"wer": v} for k, v in wers.items()}}

    best, means = site_build.best_prompt([run("en", a=0.1), run("he", a=0.2, b=0.4, old=0.9)], ["a", "b"])
    assert best["prompt_variant"] == "he"
    assert means == pytest.approx({"en": 0.1, "he": 0.3})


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


def test_legacy_set_is_only_in_the_data_files(tmp_path):
    out, _ = build(tmp_path)  # fleurs is legacy: fleurs_clean replaces it
    page = (out / "index.html").read_text(encoding="utf-8")
    head = page.split('<table id="lb">')[1].split("</thead>")[0]
    assert "FLEURS, נקי</button>" in head and "FLEURS</button>" not in head
    assert "<strong>FLEURS</strong>" not in page
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    soniox = next(m for m in models if m["name"] == "Soniox v6")
    active = [soniox["wer"][k] for k in soniox["wer"] if k != "fleurs"]
    assert len(active) == len(soniox["wer"]) - 1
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
    assert "חלקי" in rows["Google Chirp 3"] and "חלקי" not in rows["Soniox v6"]


def test_page_has_every_element_the_script_looks_up(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    script = (out / "assets" / "leaderboard.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'getElementById\("([^"]+)"\)', script))
    assert "dots-scroll" in ids
    assert [i for i in ids if f'id="{i}"' not in page] == []


def page_rows(page):
    """The main table's rows, by model name."""
    body = page.split('<table id="lb">')[1].split("</table>")[0]
    rows = {}
    for r in body.split("<tr ")[1:]:
        name = re.search(r'class="model-name" dir="auto">([^<]+)<', r).group(1)
        rows[name + (" (real-time)" if 'data-mode="realtime"' in r else "")] = r
    return rows


def test_superseded_model_is_greyed_at_the_end_of_the_full_table(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["run"] == "soniox-v6")
    run["superseded"] = True
    for d in run["datasets"].values():
        d["wer"] = 0.001  # best everywhere: must still not take the rank or the highlight
    out, stats = build(tmp_path, summary)
    page = (out / "index.html").read_text(encoding="utf-8")
    rows = page_rows(page)
    assert list(rows)[-1] == "Soniox v6" and len(rows) == stats["rows"]
    gone = rows["Soniox v6"]
    assert 'data-gone="1"' in gone and "לא זמין עוד" in gone
    assert "best" not in gone and '<td class="rank"></td>' in gone
    embedded = json.loads(page.split('id="lb-data">')[1].split("</script>")[0])
    assert "Soniox v6" not in [r["name"] for r in embedded["rows"]]  # nor in the charts
    assert any('class="num avg best"' in r for r in rows.values())
    ranks = [int(n) for n in re.findall(r'<td class="rank">(\d+)</td>', page)]
    assert ranks == list(range(1, stats["rows"] - 1))  # nor has Chirp 3 a rank: it lacks an active set
    assert f'{stats["rows"] - 1} מודלים' in page
    assert "<bdi>Soniox v6</bdi>" not in page.split('id="ranking"')[1].split("תמלול בזמן אמת")[0]
    assert "Soniox v6 (commercial, batch)" not in (out / "llms.txt").read_text(encoding="utf-8")
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    assert [m["name"] for m in models if m["superseded"]] == ["Soniox v6"]


def test_every_model_in_the_full_table_links_to_its_page(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["run"] == "soniox-v6")
    run["url"] = "https://github.com/example/model"
    out, _ = build(tmp_path, summary)
    rows = page_rows((out / "index.html").read_text(encoding="utf-8"))
    links = {name: re.search(r'class="model-link" href="([^"]+)"', r) for name, r in rows.items()}
    assert all(links.values()), [n for n, m in links.items() if not m]
    assert links["Soniox v6"].group(1) == "https://github.com/example/model"
    assert "<svg" in rows["Soniox v6"].split('class="model-link"')[1].split("</a>")[0]  # the GitHub mark
    open_rows = [r for r in rows.values() if 'data-cat="open"' in r and "huggingface.co/" in r]
    assert all("🤗" in r for r in open_rows)


def test_downloads_have_one_file_per_set_and_per_model(tmp_path):
    out, stats = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    section = page.split('id="downloads"')[1].split("</section>")[0]
    links = re.findall(r'href="(results/[^"]+)"', section)
    assert links and all((out / link).is_file() for link in links)
    by_model = sorted((out / "results" / "by-model").glob("*.csv"))
    assert len(by_model) == stats["rows"]
    assert len(list((out / "results" / "by-set").glob("*.json"))) == stats["columns"]
    one = json.loads((out / "results" / "by-model" / "soniox-v6.json").read_text(encoding="utf-8"))
    assert one["model"]["name"] == "Soniox v6" and one["results"] and 0 <= one["results"][0]["wer"] < 1
    header = (out / "results" / "by-set" / "fleurs.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("model,name,engine,category,mode,wer,ci95_low,ci95_high,clips")
    assert 'href="#downloads"' in page.split("</header>")[0]


def test_page_has_a_link_preview_with_an_absolute_image(tmp_path):
    out, _ = build(tmp_path)
    head = (out / "index.html").read_text(encoding="utf-8").split("</head>")[0]
    image = re.search(r'<meta property="og:image" content="([^"]+)"', head).group(1)
    assert image.startswith("https://") and image.endswith("/assets/og.png")
    assert (out / "assets" / "og.png").is_file()
    assert 'name="twitter:card" content="summary_large_image"' in head


def test_archived_model_is_only_in_the_data_files(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["run"] == "soniox-v6")
    run["archived"] = True
    out, stats = build(tmp_path, summary)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "Soniox v6" not in page_rows(page)
    embedded = json.loads(page.split('id="lb-data">')[1].split("</script>")[0])
    assert "Soniox v6" not in [r["name"] for r in embedded["rows"]]
    assert "<bdi>Soniox v6</bdi>" not in page.split('id="ranking"')[1].split("תמלול בזמן אמת")[0]
    csv_text = (out / "leaderboard.csv").read_text(encoding="utf-8")
    assert "Soniox v6," in csv_text
    assert "Soniox v6 (commercial" not in (out / "llms.txt").read_text(encoding="utf-8")


def test_audio_llm_note_follows_the_winning_prompt(tmp_path):
    summary = load_summary()
    llm = [r for r in summary["runs"] if r.get("prompt_variant")]
    assert len({r["run"] for r in llm}) > 1
    loser = max(llm, key=lambda r: sum(d["wer"] for d in r["datasets"].values()))
    notes = tmp_path / "notes.yaml"
    notes.write_text(f"{loser['run']}: {{saspeech: {{he: הערה על המודל, en: A note on the model}}}}\n", encoding="utf-8")
    out, _ = build(tmp_path, summary, notes=notes)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "הערה על המודל" in page.split('id="table-notes"')[1].split("</ul>")[0]


def test_ranking_splits_modes_and_rates_partial_models(tmp_path):
    out, _ = build(tmp_path)
    ranking = (out / "index.html").read_text(encoding="utf-8").split('id="ranking"')[1].split("</section>")[0]
    files, live = ranking.split('<div class="rk">')[1:]
    assert "תמלול הקלטות" in files and "תמלול בזמן אמת" in live  # batch first, real-time under it
    assert "ElevenLabs Scribe v3</bdi>" in files and "Scribe v3 Live" not in files
    assert "Scribe v3 Live" in live
    chirp = re.search(r'<li class="[^"]*"[^>]*>(?:(?!</li>).)*Google Chirp 3</bdi>(?:(?!</li>).)*</li>', files).group(0)
    assert '<span class="rk-tag">שירות מסחרי</span>' in chirp and "4/5" not in chirp  # rated on its sets, not flagged
    assert chirp.count('class="rk-wer"') == 4 and '<span class="rk-wer">—</span>' in chirp
    head = files.split('<div class="rk-head"')[1].split("</div>")[0]
    sets = re.findall(r'<span class="rk-wer"><bdi>(.*?)</bdi>', head)
    assert sets == ["eval-d1", "eval-whatsapp", "SASpeech", "FLEURS, נקי"]
    lists = "".join(re.findall(r'<ol class="rk-list".*?</ol>', ranking))
    assert "$" not in ranking and "<svg" not in ranking and "Elo" not in lists  # the method is told, not the ratings
    order = re.findall(r'<li class="[^"]*" title="([^"]*)">', files)
    data = site_build.collect(
        load_summary(),
        site_build.load_yaml(FIXTURE / "datasets.yaml"),
        site_build.load_yaml(ROOT / "results" / "pricing.yaml"),
    )
    labels = [c["label"] for c in data["columns"] if c["status"] == "active"]
    batch = [r for r in data["rows"] if r["mode"] != "realtime" and not r["superseded"]]
    rated = site_build.elo_ratings(batch, labels)
    assert order == [it["row"]["name"] for it in rated["items"]]  # in Elo order, without the rating


def test_ranking_names_drop_parentheses_unless_names_collide():
    names = ["Whisper large-v3", "Whisper large-v3 (2025-05)", "Caspi 1.7B (Qwen3-ASR)", "Scribe v3 Live (real-time)"]
    assert site_build.ranking_names(names) == {
        "Whisper large-v3": "Whisper large-v3",
        "Whisper large-v3 (2025-05)": "Whisper large-v3 (2025-05)",
        "Caspi 1.7B (Qwen3-ASR)": "Caspi 1.7B",
        "Scribe v3 Live (real-time)": "Scribe v3 Live",
    }


def test_elo_ratings():
    def row(name, **wers):
        return {"name": name, "scores": {k: {"wer": v} for k, v in wers.items()}}

    rows = [row("a", x=0.1, y=0.1), row("b", x=0.2, y=0.2), row("c", x=0.3, y=0.3), row("d", x=0.05), row("e", z=0.1)]
    rated = site_build.elo_ratings(rows, ["x", "y", "z"])
    got = {it["row"]["name"]: it for it in rated["items"]}
    assert rated["n_sets"] == 2  # z has one model: no games, and e is left out
    assert "e" not in got
    assert got["a"]["elo"] > got["b"]["elo"] > got["c"]["elo"]
    assert got["d"]["n_sets"] == 1 and got["d"]["elo"] > got["b"]["elo"]  # won its three games, on one set
    # Order of the rows changes nothing; equal records get equal ratings; a tie is half a game.
    again = {it["row"]["name"]: it["elo"] for it in site_build.elo_ratings(rows[::-1], ["x", "y", "z"])["items"]}
    assert all(again[n] == pytest.approx(got[n]["elo"]) for n in again)
    tie = site_build.elo_ratings([row("p", x=0.1), row("q", x=0.1)], ["x"])["items"]
    assert tie[0]["elo"] == pytest.approx(tie[1]["elo"]) == pytest.approx(site_build.ELO_BASE)
    # Two models, one beats the other every time: the prior's win and loss against ELO_BASE keep both finite
    two = site_build.elo_ratings([row("p", x=0.1, y=0.1), row("q", x=0.2, y=0.2)], ["x", "y"])["items"]
    assert two[0]["elo"] - site_build.ELO_BASE == pytest.approx(site_build.ELO_BASE - two[1]["elo"])
    assert 0 < two[0]["elo"] - two[1]["elo"] < 1000


def test_asset_links_carry_a_version(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert re.search(r'src="assets/leaderboard\.js\?v=[0-9a-f]{10}"', page)
    assert re.search(r'href="assets/leaderboard\.css\?v=[0-9a-f]{10}"', page)
    assert not re.search(r'(?:href|src)="assets/[^"?]+"', page)


def test_mean_half_width_combines_the_sets():
    row = {"scores": {"a": {"ci95": [0.07, 0.13]}, "b": {"ci95": [0.16, 0.24]}, "c": {"ci95": None}}}
    assert site_build.mean_half_width(row, ["a", "b"]) == pytest.approx(0.025)  # sqrt(.03^2 + .04^2) / 2
    assert site_build.mean_half_width(row, ["a", "c"]) is None


def test_example_outputs_match_by_run():
    def row(key, model, superseded=False):
        return {"key": key, "model": model, "superseded": superseded}

    rows = [row("dg-rt", "nova-3"), row("dg", "nova-3"), row("old", "v1", True), row("llm-he", "llm")]
    outputs = [{"run": r, "model": m} for r, m in
               [("dg", "nova-3"), ("dg-2025", "nova-3"), ("dg-rt", "nova-3"), ("old", "v1"), ("llm-en", "llm"), ("llm-he", "llm")]]
    pairs = site_build.match_outputs({"outputs": outputs}, rows)
    assert [(o["run"], r["key"]) for o, r in pairs] == [("dg-rt", "dg-rt"), ("dg", "dg"), ("llm-he", "llm-he")]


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
    assert "Scribe v3 Live" in last and last.count(">—</td>") >= 6
    assert ">קטעים<" not in table and "WER בסט" not in table
    assert ">WER<" not in table  # accuracy is in the main table; this one is latency only
    assert "גרסה אחרת" not in (out / "index.html").read_text(encoding="utf-8").split('id="realtime"')[1].split("</section>")[0]


def test_latency_chart_sits_above_the_latency_table(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "chart-tabs" not in page and "axis-finalize" not in page
    section = page.split('id="realtime"')[1].split("</section>")[0]
    assert section.index('id="rt-scatter"') < section.index('id="rt-table"')
    # fleurs is legacy, so its latency is plotted against WER on fleurs_clean, the set that replaces it
    option = re.search(r'<option value="fleurs"[^>]*>', section).group(0)
    assert 'data-wer="fleurs_clean"' in option
    assert 'id="show-open"' in page.split('id="chart"')[1].split("</section>")[0]
    assert "צפויים לשנות את התוצאות" not in page


def test_unclear_price_shows_a_question_mark():
    row = {"usd_per_hour": None, "price_unclear": "המחיר לא ברור"}
    assert site_build.price_cell(row) == '<span class="price-unclear" title="המחיר לא ברור">?</span>'
    assert site_build.price_cell({"usd_per_hour": None, "price_unclear": None}) == "—"
    assert site_build.price_cell({"usd_per_hour": 0.36, "price_unclear": "x"}) == "0.36"


def test_unclear_price_comes_from_the_pricing_entry(tmp_path):
    # An entry with no price and no unclear_he (Scribe v3's own price) still shows "—".
    pricing = {"entries": [
        {"provider": "elevenlabs", "model": "scribe_v3", "mode": "batch", "usd_per_audio_minute": None,
         "unclear_he": "המחיר לא ברור", "unclear_en": "Price unclear"},
        {"provider": "soniox", "model": "stt-async-v6", "mode": "batch", "usd_per_audio_minute": None},
    ]}
    path = tmp_path / "pricing.yaml"
    path.write_text(json.dumps(pricing, ensure_ascii=False), encoding="utf-8")
    site_build.build(
        FIXTURE / "summary.json", tmp_path / "dist", "https://leaderboard.example", None, path,
        FIXTURE / "datasets.yaml", FIXTURE / "samples", notes_path=tmp_path / "no-notes.yaml",
    )
    rows = page_rows((tmp_path / "dist" / "index.html").read_text(encoding="utf-8"))
    assert '<span class="price-unclear" title="המחיר לא ברור">?</span>' in rows["ElevenLabs Scribe v3"]
    assert sum("price-unclear" in r for r in rows.values()) == 1


def test_set_that_is_not_on_the_hub_links_to_its_url(tmp_path):
    summary = load_summary()
    for run in summary["runs"]:
        run["datasets"]["huji_corpus"] = run["datasets"]["fleurs"]
    out, _ = build(tmp_path, summary, datasets=ROOT / "site" / "datasets.yaml")
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<a href="https://huji-corpus.huji.ac.il/audio-archive">לאתר המקור</a>' in page
    assert '<a href="https://huggingface.co/datasets/ivrit-ai/eval-d1">Hugging Face</a>' in page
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


def test_only_one_scoring_of_the_same_clips_is_active():
    import yaml

    cfg = yaml.safe_load((ROOT / "site" / "datasets.yaml").read_text(encoding="utf-8"))
    active = {label for label, entry in cfg.items() if entry["status"] == "active"}
    assert {"common_voice_17_clean", "hanna_numbers", "huji_corpus", "reversim"} <= active
    assert not active & {"huji_corpus_polished", "reversim_hebrew"}
    assert [label for label in active if not (cfg[label].get("domain_he") and cfg[label].get("credit_he"))] == []


def test_note_marks_its_cell(tmp_path):
    notes = tmp_path / "notes.yaml"
    notes.write_text("soniox-v6: {saspeech: {he: הסבר על התוצאה, en: Why this result}}\n", encoding="utf-8")
    out, _ = build(tmp_path, notes=notes)
    page = (out / "index.html").read_text(encoding="utf-8")
    rows = page_rows(page)
    assert [name for name, r in rows.items() if "note-ref" in r] == ["Soniox v6"]
    assert "הסבר על התוצאה" in page.split('id="table-notes"')[1].split("</ul>")[0]


def test_notes_name_real_runs_and_sets():
    """results/ is not in the repo, so the names are checked against summary.json."""
    import yaml

    notes = yaml.safe_load((ROOT / "site" / "notes.yaml").read_text(encoding="utf-8"))
    runs = {r["run"]: r for r in json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))["runs"]}
    for run, texts in notes.items():
        assert set(texts) - {"partial"} <= set(runs[run]["datasets"]), run


def test_partial_note_is_the_tooltip_of_partial_results(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["run"] == "soniox-v6")
    del run["datasets"]["saspeech"]
    notes = tmp_path / "notes.yaml"
    notes.write_text("soniox-v6: {partial: {he: נבדק בחלק מהמערכים בגלל העלות, en: Tested on some sets because of the cost}}\n", encoding="utf-8")
    out, _ = build(tmp_path, summary, notes=notes)
    row = page_rows((out / "index.html").read_text(encoding="utf-8"))["Soniox v6"]
    assert 'class="partial" title="נבדק בחלק מהמערכים בגלל העלות חסר: ' in row
    assert "note-ref" not in row


def test_filters_offer_all_or_one(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert re.findall(r'name="mode" value="([^"]+)"', page) == ["all", "batch", "realtime"]
    assert re.findall(r'name="category" value="([^"]+)"', page) == ["all", "open", "commercial", "audio-llm"]
    assert set(re.findall(r'<tr data-cat="[^"]+" data-mode="([^"]+)"', page)) == {"batch", "realtime"}


def test_rebuild_removes_old_files(tmp_path):
    out, _ = build(tmp_path)
    (out / "assets" / "old.js").write_text("", encoding="utf-8")
    build(tmp_path)
    assert not (out / "assets" / "old.js").exists() and (out / "assets" / "leaderboard.js").exists()


def test_example_labels_follow_the_ranking():
    def row(key, category, mode="batch", avg=None):
        return {"key": key, "category": category, "mode": mode, "avg": avg, "superseded": False}

    # "top" has no mean (a set is missing) but leads the batch ranking: it, not the best mean, is the leader.
    pairs = [({}, row("mean-best", "commercial", avg=0.1)), ({}, row("top", "commercial")),
             ({}, row("open", "open", avg=0.2)), ({}, row("live", "commercial", "realtime", avg=0.15))]
    by_mode = {"top": 0, "mean-best": 1, "open": 2, "live": 0}
    overall = {"top": 0, "mean-best": 1, "live": 2, "open": 3}
    picks = site_build.featured(pairs, by_mode, overall)
    assert picks[1] == "המודל המסחרי המוביל" and picks[2] == "המודל הפתוח המוביל"
    assert picks[3] == "המוביל בתמלול בזמן אמת" and 0 not in picks  # middle and bottom of four are already picked


def test_duration_in_minutes_under_an_hour():
    assert site_build.duration(0.3) == "כ-18 דקות"
    assert site_build.duration(1) == "כשעה" and site_build.duration(1.4) == "1.4 שעות"


def gpu(rtf, batch=1, name="NVIDIA L4", memory=2164):
    return {"gpu": name, "rtf": rtf, "batch_size": batch, "precision": "native", "peak_gpu_memory_mb": memory,
            "model_load_time_s": 9.9, "audio_s": 60703.1, "n_datasets": 9}


def test_gpu_table_lists_gpu_runs_fastest_first(tmp_path):
    summary = load_summary()
    runs = [r for r in summary["runs"] if r["category"] == "open"]
    assert len(runs) >= 2
    runs[0]["gpu"], runs[1]["gpu"] = gpu(0.05), gpu(0.0062, batch=16, memory=21410)
    out, _ = build(tmp_path, summary)
    page = (out / "index.html").read_text(encoding="utf-8")
    table = page.split('id="gpu-table"')[1].split("</table>")[0]
    body = table.split("<tbody>")[1]
    names = re.findall(r'<th scope="row" class="name"><bdi>([^<]+)</bdi>', body)
    assert names == [runs[1]["display_name"], runs[0]["display_name"]]
    first, second = body.split("<tr>")[1:]
    assert "161×" in first and "22 שניות" in first and ">20.9<" in first and ">16<" in first
    assert "20×" in second and "3:00 דקות" in second
    assert "כרטיס מסך</th>" not in table  # one GPU: named in the text, not in a column
    assert "NVIDIA L4" in page.split('id="gpu"')[1].split("</section>")[0]
    models = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))["models"]
    assert sum(1 for m in models if m["gpu"]) == 2


def test_no_gpu_section_without_gpu_runs(tmp_path):
    out, _ = build(tmp_path)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert 'id="gpu-table"' not in page and 'id="gpu-compare-table"' not in page


def test_gpu_comparison_table_in_both_languages(tmp_path):
    """The real results/gpu_comparison.yaml: six GPUs, fastest first, and why the L4 differs from the table above it."""
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["category"] == "open")
    run["gpu"] = gpu(0.0505)
    run["model"] = run["base_model"] = "ivrit-ai/whisper-large-v3-turbo-ct2"
    out, _ = build(tmp_path, summary)
    for page, differs in (("index.html", "ההבדל מהטבלה שלמעלה"), ("en/index.html", "Why the table above differs")):
        section = (out / page).read_text(encoding="utf-8").split('id="gpu-compare"')[1].split("</section>")[0]
        body = section.split("<tbody>")[1].split("</tbody>")[0]
        assert re.findall(r'class="name"><bdi>([^<]+)</bdi>', body) == [
            "NVIDIA RTX 5090", "NVIDIA L40S", "NVIDIA A10", "NVIDIA RTX 2080 Ti", "NVIDIA L4", "NVIDIA T4"
        ]
        l4 = body.split("<tr>")[5]
        assert re.findall(r">([\d.×]+)<", l4) == ["405", "449", "495", "584", "603", "809", "31.0×", "24.9×"]
        assert differs in section and "<bdi>20×</bdi>" in section and "<bdi>31.0×</bdi>" in section.split("</table>")[1]
        assert "hebrew-transcription-leaderboard/blob/2472964/timing.csv" in section


def test_gpu_comparison_explains_no_difference_without_the_same_model_above(tmp_path):
    summary = load_summary()
    run = next(r for r in summary["runs"] if r["category"] == "open")
    run["gpu"], run["model"], run["base_model"] = gpu(0.0505), "org/another-model", "org/another-model"
    out, _ = build(tmp_path, summary)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert 'id="gpu-compare-table"' in page and "ההבדל מהטבלה שלמעלה" not in page


def test_local_real_time_model_has_a_latency_line_per_device(tmp_path):
    summary = load_summary()
    gpu = next(r for r in summary["runs"] if r["run"] == "scribe-v3-live")
    gpu["device"] = {"device": "cuda:0", "hardware": "NVIDIA L4", "num_threads": 1, "streams": 4}
    cpu = copy.deepcopy(gpu)
    cpu["run"], cpu["date"] = "scribe-cpu", "2026-12-01"
    cpu["device"] = {"device": "cpu", "hardware": "Xeon, 8 vCPU", "num_threads": 2, "streams": 4}
    for d in cpu["datasets"].values():
        if d.get("timing"):
            d["timing"]["speech_to_first_text_s"]["median"] = 7.77
    summary["runs"].append(cpu)
    out, stats = build(tmp_path, summary)
    assert stats["rows"] == 12  # one row in the main table, not two
    table = (out / "index.html").read_text(encoding="utf-8").split('id="rt-table"')[1].split("</table>")[0]
    body = table.split('data-set="fleurs">')[1].split("</tbody>")[0]
    assert "GPU · NVIDIA L4" in body and "CPU · Xeon, 8 vCPU" in body
    assert "7.77" in body


# ---------------------------------------------------------------- the English page

HEBREW = re.compile(r"[\u0590-\u05FF]")


class HebrewOutsideLangHe(HTMLParser):
    """Hebrew text or attribute values that are not inside an element marked lang="he". The script's table of
    translations (#lb-strings) is keyed by the Hebrew, so it is left out."""

    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.found = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        lang = "he" if a.get("id") == "lb-strings" else a.get("lang") or (self.stack[-1][1] if self.stack else None)
        if lang != "he":
            self.found += [f"<{tag} {k}={v[:60]!r}>" for k, v in attrs if v and HEBREW.search(v)]
        if tag not in self.VOID:
            self.stack.append((tag, lang))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if HEBREW.search(data) and not (self.stack and self.stack[-1][1] == "he"):
            self.found.append(f"{self.stack[-1][0] if self.stack else '?'}: {data.strip()[:60]!r}")


def test_both_pages_are_built(tmp_path):
    out, _ = build(tmp_path)
    he = (out / "index.html").read_text(encoding="utf-8")
    en = (out / "en" / "index.html").read_text(encoding="utf-8")
    HTMLParser().feed(en)
    assert '<html lang="he-IL" dir="rtl"' in he and '<html lang="en" dir="ltr"' in en
    assert '<link rel="canonical" href="https://leaderboard.example/">' in he
    assert '<link rel="canonical" href="https://leaderboard.example/en/">' in en
    for page in (he, en):
        assert '<link rel="alternate" hreflang="en" href="https://leaderboard.example/en/">' in page
        assert '<link rel="alternate" hreflang="he" href="https://leaderboard.example/">' in page
    assert 'href="en/" hreflang="en"' in he and 'href="../" hreflang="he"' in en
    assert "Model ranking" in en and "דירוג המודלים" in he
    assert en.count('<tr data-cat="') == he.count('<tr data-cat="')
    assert "og_en.png" in en and (ROOT / "site" / "assets" / "og_en.png").exists()


def test_english_page_has_no_hebrew_outside_hebrew_content(tmp_path):
    out, _ = build(tmp_path)
    parser = HebrewOutsideLangHe()
    parser.feed((out / "en" / "index.html").read_text(encoding="utf-8"))
    assert parser.found == []


def test_english_page_from_the_real_config_has_no_hebrew_ui(tmp_path):
    """The site's own datasets, notes and samples, which carry their English, over the fixture summary."""
    summary = load_summary()
    out, _ = build(tmp_path, summary, datasets=ROOT / "site" / "datasets.yaml", notes=ROOT / "site" / "notes.yaml",
                   samples=ROOT / "site" / "samples")
    parser = HebrewOutsideLangHe()
    parser.feed((out / "en" / "index.html").read_text(encoding="utf-8"))
    assert parser.found == []


def test_english_page_links_reach_the_root_files(tmp_path):
    out, _ = build(tmp_path)
    en = (out / "en" / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:href|src)="([^"#]+)"', en)
    local = [link for link in links if not re.match(r"https?:|mailto:", link)]
    assert local and all(link.startswith("../") for link in local), [x for x in local if not x.startswith("../")]
    for link in local:
        path = link[3:].split("?")[0]
        assert path == "" or (out / path).exists(), link
    assert "?v=" in en.split('src="../assets/leaderboard.js')[1][:5]


def test_only_the_hebrew_page_redirects(tmp_path):
    out, _ = build(tmp_path)
    he = (out / "index.html").read_text(encoding="utf-8")
    en = (out / "en" / "index.html").read_text(encoding="utf-8")
    assert "location.replace('en/'" in he and "location.replace" not in en
    assert "localStorage.setItem('lang'" in he and "localStorage.setItem('lang'" in en


def test_a_text_without_english_stops_the_build(tmp_path):
    strings = site_build.load_yaml(ROOT / "site" / "strings.yaml")
    strings["strings"] = [s for s in strings["strings"] if s["he"] != "דירוג המודלים"]
    path = tmp_path / "strings.yaml"
    path.write_text(json.dumps(strings, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(site_build.BuildError, match="דירוג המודלים"):
        site_build.build(FIXTURE / "summary.json", tmp_path / "dist", "https://leaderboard.example", None,
                         ROOT / "results" / "pricing.yaml", FIXTURE / "datasets.yaml", FIXTURE / "samples",
                         notes_path=tmp_path / "no-notes.yaml", strings_path=path)


def test_a_note_without_english_stops_the_build(tmp_path):
    notes = tmp_path / "notes.yaml"
    notes.write_text("soniox-v6: {saspeech: הסבר בעברית בלבד}\n", encoding="utf-8")
    with pytest.raises(site_build.BuildError, match="soniox-v6.saspeech"):
        build(tmp_path, notes=notes)


def test_the_script_texts_are_translated(tmp_path):
    """Every Hebrew text in leaderboard.js is inside tr("...") (comments aside), and the English page embeds them all."""
    source = (ROOT / "site" / "assets" / "leaderboard.js").read_text(encoding="utf-8")
    code = re.sub(r"//[^\n]*", "", source)
    assert not HEBREW.search(site_build.JS_STRING.sub("", code).replace('tr("', "")), "Hebrew outside tr()"
    out, _ = build(tmp_path)
    embedded = json.loads((out / "en" / "index.html").read_text(encoding="utf-8").split('id="lb-strings">')[1]
                          .split("</script>")[0])
    assert set(embedded) == {t for t in site_build.JS_STRING.findall(code) if HEBREW.search(t)}
    assert embedded["מודל פתוח"] == "Open model"
    he = (out / "index.html").read_text(encoding="utf-8")
    assert '<script type="application/json" id="lb-strings">{}</script>' in he


def test_every_translation_is_used():
    """An entry of strings.yaml whose Hebrew is no longer in the code or the template is left over from an edit."""
    sources = "".join(
        (ROOT / "site" / name).read_text(encoding="utf-8") for name in ("build.py", "template.html", "assets/leaderboard.js")
    )
    unused = [s["he"] for s in site_build.load_yaml(ROOT / "site" / "strings.yaml")["strings"] if s["he"] not in sources]
    assert unused == []


def test_site_content_has_english():
    datasets = site_build.load_yaml(ROOT / "site" / "datasets.yaml")
    for label, cfg in datasets.items():
        for field in ("name", "domain_he", "credit_he", "short_he"):
            if HEBREW.search(str(cfg.get(field) or "")):
                assert cfg.get(field.replace("_he", "") + "_en"), (label, field)
    for run, texts in site_build.load_yaml(ROOT / "site" / "notes.yaml").items():
        for key, text in texts.items():
            assert isinstance(text, dict) and text.get("he") and text.get("en"), (run, key)
            assert not HEBREW.search(text["en"]), (run, key)


def test_english_dates_and_labels():
    site_build.set_lang("en", site_build.load_strings())
    try:
        assert site_build.fmt_date("2026-12-24T10:00:00+00:00") == "24 December 2026"
        assert site_build.duration(0.3) == "About 18 minutes"
        assert site_build.label_case(site_build.tr("זמן אמת")) == "Real-time"
    finally:
        site_build.set_lang("he")
    assert site_build.fmt_date("2026-12-24T10:00:00+00:00") == "24.12.2026"
