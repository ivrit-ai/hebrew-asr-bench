"""scripts/build_reversim.py: blog post to sections, and published lines to the two reference texts. The lines are invented."""

import importlib.util

import pytest
from conftest import REPO_ROOT

spec = importlib.util.spec_from_file_location("build_reversim", REPO_ROOT / "scripts" / "build_reversim.py")
reversim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reversim)

SPEAKERS = ["דנה", "רון"]
TERMS = {"context": "קונטקסט", "token": "טוקן", "data": "דאטה", "data-אות": "דאטות", "open": "אופן", "source": "סורס"}

PAGE = f"""<html><body><div>menu</div>
<div class='post-body entry-content'><p>[קישור לקובץ mp3]</p><p>תיאור של הפרק</p>
<b>00:40 </b><b>פתיחה</b><br>(רון) שלום&nbsp; <i>לכולם</i>
<ul><li>(דנה) היי</li><li>מה נשמע?</li></ul>
<p>12:05 סיום</p><div>(רון) תודה</div>
<p>{reversim.CREDIT}</p></div><div>comments</div></body></html>"""


def test_page_is_split_at_the_headings():
    assert reversim.split_sections(reversim.post_lines(PAGE)) == [
        ("00:40", ["(רון) שלום לכולם", "(דנה) היי", "מה נשמע?"]),
        ("12:05", ["(רון) תודה"]),
    ]


def test_page_without_the_last_line_is_refused():
    with pytest.raises(ValueError, match="credit"):
        reversim.split_sections(reversim.post_lines(PAGE)[:-1])


@pytest.mark.parametrize(
    "published, text",
    [
        ("(רון) שלום", "שלום"),
        ("(דנה, רון) לגמרי . . . .", "לגמרי"),
        ("(דנה ) . . . . פחות עבודה", "פחות עבודה"),
        ("אמר דנה [הערה (Note) של המתמלל] ככה", "אמר דנה ככה"),
        ("[רק הערה]", ""),
        ("מודל טרנספורמר (Transformer) גדול", "מודל טרנספורמר גדול"),
        ("לג’נרט “הרבה” טקסט", "לג'נרט \"הרבה\" טקסט"),
        ("ה- Domain שלנו", "ה-Domain שלנו"),
        ("נכון ,זה", "נכון, זה"),
        ("אבל...אז כן. טוב", "אבל אז כן. טוב"),
    ],
)
def test_clean_line(published, text):
    assert reversim.clean_line(published, SPEAKERS) == text


@pytest.mark.parametrize("line", ["(משה) שלום", "אוהב אוכל _____", "הערה (בעברית) באמצע", "סוגר ] לבד"])
def test_unknown_notation_is_an_error(line):
    with pytest.raises(ValueError, match="unknown notation"):
        reversim.clean_line(line, SPEAKERS)


@pytest.mark.parametrize(
    "text, hebrew",
    [
        ("כל ה-Context הזה", "כל הקונטקסט הזה"),
        ("ה-Token-ים", "הטוקנים"),  # the final letter changes
        ("וכשה-Data", "וכשהדאטה"),
        ("עשרות Data-אות", "עשרות דאטות"),
        ("ה-\"Context\"", "ה\"קונטקסט\""),
        ("של-Context", "של-קונטקסט"),  # a word, not a prefix
        ("Open-Source-י", "אופן-סורסי"),
        ("ב-GPU עם 256K ו-KPIs ל-R&D", "ב-GPU עם 256K ו-KPIs ל-R&D"),
    ],
)
def test_english_words_in_hebrew_letters(text, hebrew):
    assert reversim.to_hebrew(text, TERMS) == hebrew


def test_english_word_that_is_not_listed_is_an_error():
    with pytest.raises(ValueError, match="Router"):
        reversim.to_hebrew("ה-Router של ה-Token", TERMS)


def test_fix_must_match_once():
    lines, errors = reversim.apply_fixes(["אב גד", "גד הו"], [("אב", "א ב"), ("גד", "x"), ("זז", "x")])
    assert lines == ["א ב גד", "גד הו"]
    assert len(errors) == 2


def test_data_files_are_consistent():
    segments = reversim.read_tsv(reversim.SEGMENTS)
    assert [sum(row["episode"] == episode for row in segments) for episode in reversim.EPISODES] == [12, 6, 6]
    for row in segments:
        minutes, seconds = map(int, row["timestamp"].split(":"))
        assert abs(float(row["start"]) - (60 * minutes + seconds)) < 12  # the exact cut is close to the site's timestamp
        assert float(row["start"]) < float(row["end"])
    english = [row["english"].lower() for row in reversim.read_tsv(reversim.TERMS)]
    assert len(english) == len(set(english))
    assert all(row["reason"] for row in reversim.read_tsv(reversim.FIXES))
