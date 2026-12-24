"""scripts/build_huji_corpus.py: PDF glyphs to lines, and GAT2 notation to text. The lines here are invented."""

import importlib.util

import pytest
from conftest import REPO_ROOT

spec = importlib.util.spec_from_file_location("build_huji_corpus", REPO_ROOT / "scripts" / "build_huji_corpus.py")
huji = importlib.util.module_from_spec(spec)
spec.loader.exec_module(huji)

SPEAKERS = {"דנה", "רון"}


def glyphs(text, baseline, width=6.0, right=600.0):
    """The glyphs of a row as a reader sees it: Hebrew runs right to left, so the first character is the rightmost."""
    return [(baseline, right - (i + 1) * width, right - i * width, char) for i, char in enumerate(text)]


def test_rows_are_rebuilt_from_positions():
    page = [*glyphs("שורה ראשונה", 20.1), *glyphs("שורה שנייה", 40.0)]
    page.reverse()  # the order inside the file says nothing
    assert huji.visual_rows(page) == ["שורה ראשונה", "שורה שנייה"]


def test_line_number_is_turned_back_apart_from_latin_text():
    # On the page: 012 at the right edge, then "xyz" to its left. Both read left to right.
    assert huji.visual_rows(glyphs("210" + "   " + "zyx", 10.0)) == ["012   xyz"]


def test_space_drawn_on_a_letter_is_not_a_space():
    row = glyphs("שלום רב", 10.0)
    on_letter = (10.0, row[1][1] - 0.1, row[1][2] - 0.1, " ")
    wide = (10.0, row[3][1], row[2][2], " ")  # as wide as the two letters under it
    assert huji.visual_rows([*row, on_letter, wide]) == ["שלום רב"]


def test_numbered_lines():
    rows = [
        "שם:   שיחה", "זמן:  00:05-00:00", "001    דנה:   שלום ", "002           (0.5) מה ((צליל", "        ברקע)) נשמע ",
        "1 הערת שוליים ", "2 ", "004    רון:   בסדר ",
    ]  # fmt: skip
    assert huji.numbered_lines(rows) == [
        (1, "דנה:   שלום"), (2, "(0.5) מה ((צליל ברקע)) נשמע"), (4, "רון:   בסדר"),
    ]  # fmt: skip


@pytest.mark.parametrize(
    "line, expected",
    [
        ("דנה:   (0.5) שלום:: מה נש`מע?=", "שלום מה נשמע"),
        ("אלה: דברים", "אלה דברים"),  # lengthening, not a speaker
        ("(.) °הה טוב (--) @@ ((שיעול)) ה°", "טוב"),
        ("°ה [אז ככה]", "אז ככה"),  # a breath is not part of the next word
        ("<<h> כן <<צחוק, p> בטח> נו;>", "כן בטח נו"),
        ("<<1all> זה <<2h> טוב2> מאוד1>", "זה טוב מאוד"),
        ("<h> כן> <<f< לא>", "כן לא"),
        ("מה\u05b6 !יפ!ה ↑זה\uf068", "מה יפה זה"),
        ("צ׳יל מאץ’", "צ'יל מאץ'"),
        ("סוויץ' ((EN “switch”)) של חב\"ד", "סוויץ' של חב\"ד"),
        ("אני לא יודע ))loydea(( מתי ()matay()", "אני לא יודע מתי"),
        ("(אולי/עליי) (xxx xxx) (כן)", "אולי כן"),
        ("ה[עיק  ]ר [הזה", "העיקר הזה"),  # padding inside a word
        ("לג[  מרי] אח][  רת", "לגמרי אחרת"),
        ("אמר [לי   ] אז[ה", "אמר לי אזה"),
        ("טוב [זה  ((קליק))]אני", "טוב זה אני"),
        ("ב(כיתה) של(.)כולם", "בכיתה של כולם"),
        ("עם מוסררה1 מחר", "עם מוסררה מחר"),
    ],
)
def test_notation_is_removed(line, expected):
    assert huji.verbatim(huji.clean_line(line, SPEAKERS)) == expected


@pytest.mark.parametrize(
    "line, expected",
    [
        ("אֶה:: אני אמ רוצה", "אני רוצה"),
        ("מהמ, ממ:: אהא אההה", ""),
        ("הלכ-- הלכתי לב— לבית", "הלכתי לבית"),
        ("הלכתי ל:- לבית ו", "הלכתי לבית"),  # a restart, and a prefix with no word after it
        ("ו:: אני ש- אה רוצה", "ואני שרוצה"),  # prefixes said apart from their word
        ("ו ו- ל-- הלכתי", "הלכתי"),
        ("אם אמא אמה ממש", "אם אמא אמה ממש"),  # words that only look like hesitations
    ],
)
def test_polished(line, expected):
    tokens = huji.clean_line(line)
    assert huji.polished(tokens) == expected
    assert len(tokens) == len(line.replace(" -- ", " ").split())  # the verbatim text keeps them all


@pytest.mark.parametrize(
    "line",
    ["<<לוחש> כן>", "שלום world", "שלום 5", "((צליל) כן", "<<h כן", "-- כן", "שלום % רב"],
)
def test_unknown_notation_is_an_error(line):
    with pytest.raises(ValueError):
        huji.clean_line(line)


def test_fixes_must_match():
    lines = [(1, "דנה:   כן %"), (2, "לא")]
    cleaned, errors = huji.clean_transcript(lines, {1: ("%", "")}, SPEAKERS)
    assert errors == [] and [huji.verbatim(tokens) for _, _, tokens in cleaned] == ["כן", "לא"]
    _, errors = huji.clean_transcript(lines, {1: ("&", ""), 7: ("a", "b")}, SPEAKERS)
    assert len(errors) == 3  # nothing to fix, the unknown mark that stays, and a line that isn't there


def test_lists():
    files = huji.read_tsv(huji.FILES)
    assert len(files) == len({file["id"] for file in files}) == len({file["audio_sha256"] for file in files}) == 30
    assert all(len(file["pdf_sha256"]) == len(file["audio_sha256"]) == 64 for file in files)
    fixes = huji.read_tsv(huji.FIXES)
    assert {fix["id"] for fix in fixes} <= {file["id"] for file in files}
    assert len({(fix["id"], fix["line"]) for fix in fixes}) == len(fixes) and all(fix["reason"] for fix in fixes)
