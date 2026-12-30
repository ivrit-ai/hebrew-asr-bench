"""The OCR page, built from example results (tests/fixtures/site/ocr_summary.json; the run data in it is made up)."""

import copy
import csv
import io
import json
import re
from html.parser import HTMLParser

import pytest
from test_site_build import FIXTURE, HEBREW, ROOT, HebrewOutsideLangHe, build, site_build

OCR = FIXTURE / "ocr_summary.json"
PAGES = {"index.html": "", "en/index.html": "en/", "ocr/index.html": "ocr/", "en/ocr/index.html": "en/ocr/"}


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    return build(tmp_path_factory.mktemp("site"), ocr=OCR)[0]


@pytest.fixture(scope="module")
def without(tmp_path_factory):
    return build(tmp_path_factory.mktemp("site"))[0]


def read(out, name):
    return (out / name).read_text(encoding="utf-8")


def variant(tmp_path, change):
    data = json.loads(OCR.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "ocr.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_without_ocr_results_the_site_has_only_the_speech_page(without):
    assert not (without / "ocr").exists() and not (without / "en" / "ocr").exists()
    assert "board-switch" not in read(without, "index.html")


def test_ocr_results_change_nothing_in_the_speech_results(out, without):
    same = ["leaderboard.csv", *(f"results/{p.relative_to(out / 'results').as_posix()}"
                                 for p in (out / "results").rglob("*") if p.is_file())]
    assert len(same) > 10
    for name in same:
        assert (out / name).read_bytes() == (without / name).read_bytes(), name
    a, b = (json.loads(read(o, "leaderboard.json")) | {"built_at": None} for o in (out, without))
    assert a == b
    assert read(out, "llms.txt").startswith(read(without, "llms.txt"))
    for name in ("index.html", "en/index.html"):
        page = re.sub(r' *<nav class="board-switch".*?</nav>\n', "", read(out, name))
        assert page == read(without, name), name


@pytest.mark.parametrize("name", PAGES)
def test_every_link_reaches_a_file(out, name):
    page = read(out, name)
    HTMLParser().feed(page)
    folder = (out / name).parent
    links = [x for x in re.findall(r'(?:href|src)="([^"]*)"', page) if not re.match(r"https?:|mailto:|#", x)]
    assert links
    for link in links:
        target = folder / link.split("?")[0].split("#")[0]
        assert (target / "index.html" if target.is_dir() else target).is_file(), link
    if "ocr/" in name:
        ids = set(re.findall(r'id="([^"]+)"', page))
        assert {a for a in re.findall(r'href="#([^"]+)"', page)} <= ids


@pytest.mark.parametrize("name, folder", PAGES.items())
def test_each_page_names_its_own_addresses(out, name, folder):
    page, section = read(out, name), "ocr/" if "ocr" in folder else ""
    base = "https://leaderboard.example/"
    assert f'<link rel="canonical" href="{base}{folder}">' in page
    assert f'hreflang="he" href="{base}{section}">' in page
    assert f'hreflang="en" href="{base}en/{section}">' in page
    assert f"<loc>{base}{folder}</loc>" in read(out, "sitemap.xml")
    assert page.count('aria-current="page"') == 1


def resolve(folder, link):
    parts = [p for p in folder.split("/") if p]
    for step in link.split("/"):
        if step == "..":
            parts.pop()
        elif step not in ("", "."):
            parts.append(step)
    return "".join(p + "/" for p in parts)


@pytest.mark.parametrize("name, folder", PAGES.items())
def test_language_and_board_switches_keep_the_other_choice(out, name, folder):
    page = read(out, name)
    english, ocr = folder.startswith("en/"), folder.endswith("ocr/")
    lang = re.search(r'class="lang-switch" href="([^"]*)"', page).group(1)
    assert resolve(folder, lang) == ("" if english else "en/") + ("ocr/" if ocr else "")
    boards = re.findall(r'<a href="([^"]*)"', page.split('class="board-switch"')[1].split("</nav>")[0])
    assert [resolve(folder, b) for b in boards] == ["en/", "en/ocr/"] if english else ["", "ocr/"]


def test_the_hebrew_page_redirects_to_its_own_english_page(out):
    target = re.search(r"location\.replace\('([^']+)'", read(out, "ocr/index.html")).group(1)
    assert resolve("ocr/", target) == "en/ocr/"
    assert "location.replace" not in read(out, "en/ocr/index.html")


def test_english_page_has_no_hebrew_outside_hebrew_content(out):
    parser = HebrewOutsideLangHe()
    parser.feed(read(out, "en/ocr/index.html"))
    assert parser.found == []


def test_script_has_no_text(out):
    assert not HEBREW.search((ROOT / "site" / "assets" / "ocr.js").read_text(encoding="utf-8"))


def ranking(page, n):
    block = page.split('class="rk ocr-rk"')[n].split("</ol>")[0]
    return re.findall(r'class="rk-name"><bdi>([^<]+)</bdi>(<span class="tie")?', block)


def test_ranking_order_and_ties(out):
    page = read(out, "ocr/index.html")
    line, whole = ranking(page, 1), ranking(page, 2)
    assert [n for n, _ in line][:3] == ["Gemini 3.5 Flash-Lite", "Gemini 3.8 Flash", "GPT-5.6 Sol"]
    assert [n for n, _ in whole][:2] == ["GPT-5.6 Sol", "Gemini 3.5 Flash-Lite"]
    assert not line[0][1] and whole[1][1] and not whole[0][1]


def test_incomplete_result_is_listed_and_not_ranked(out):
    page = read(out, "en/ocr/index.html")
    assert "Claude Opus 5.6" not in [n for n, _ in ranking(page, 1)]
    assert "Claude Opus 5.6" in [n for n, _ in ranking(page, 2)]
    assert re.search(r"<bdi>Claude Opus 5\.6</bdi>: \d+ of 225 answers are missing", page)


def test_data_files(out):
    source = json.loads(OCR.read_text(encoding="utf-8"))
    assert json.loads(read(out, "ocr/leaderboard.json")) == source
    rows = list(csv.DictReader(io.StringIO(read(out, "ocr/leaderboard.csv"))))
    assert len(rows) == len(source["results"])
    assert {r["cer"] for r in rows if r["status"] == "incomplete"} == {""}


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(schema_version=2), "schema_version"),
    (lambda d: d["results"][0].update(scored=1), "scored"),
    (lambda d: d["results"][0].update(test_set="other"), "unknown"),
    (lambda d: d["results"][0].update(metrics=None), "disagree"),
    (lambda d: d["results"].append(copy.deepcopy(d["results"][0])), "twice"),
    (lambda d: d["results"][0]["metrics"]["cer"].update(value=1.5), "range"),
    (lambda d: d["test_sets"][0].update(status="legacy"), "active"),
])
def test_bad_results_stop_the_build(tmp_path, change, message):
    with pytest.raises(site_build.BuildError, match=message):
        build(tmp_path, ocr=variant(tmp_path, change))


def test_a_second_test_set_gets_its_own_ranking(tmp_path):
    def add(d):
        d["test_sets"].append(d["test_sets"][0] | {"id": "print-v1", "name_he": "דפוס", "name_en": "Printed text"})
        d["results"] += [r | {"test_set": "print-v1"} for r in d["results"] if r["model"] == "gpt-5.6-sol"]

    page = read(build(tmp_path, ocr=variant(tmp_path, add))[0], "en/ocr/index.html")
    assert page.count('class="set-name"') == 4 and page.count('class="ocr-table"') == 2
    assert [n for n, _ in ranking(page, 3)] == ["GPT-5.6 Sol"]


def test_example_lines(tmp_path):
    samples = tmp_path / "samples"
    (samples / "ocr").mkdir(parents=True)
    (samples / "ocr" / "a.png").write_bytes(b"png")
    sample = {"title": "דוגמה", "title_en": "Example", "image": "a.png", "image_license": "רישיון", "image_license_en": "License",
              "reference": "שלום עולם", "outputs": {"gpt-5.6-sol": "שלום עולס", "gemini-3.8-flash": ""}}
    path = samples / "ocr" / "a.json"
    path.write_text(json.dumps(sample), encoding="utf-8")
    out, _ = build(tmp_path, ocr=OCR, samples=samples)
    page = read(out, "en/ocr/index.html")
    assert 'src="../../ocr/samples/a.png"' in page and (out / "ocr" / "samples" / "a.png").exists()
    assert "<mark" in page.split('id="samples"')[1] and "(no text returned)" in page and 'href="#samples"' in page
    path.write_text(json.dumps(sample | {"image_license": ""}), encoding="utf-8")
    with pytest.raises(site_build.BuildError, match="image_license"):
        build(tmp_path, ocr=OCR, samples=samples)
