"""scripts/audit_references.py: from transcripts to ranked suspects. The texts are invented.

Tests that align need he-llm-wer, which is not on PyPI. They are skipped where it is missing, as in CI.
"""

import importlib.util
import json

import pytest
import yaml
from conftest import REPO_ROOT

spec = importlib.util.spec_from_file_location("audit_references", REPO_ROOT / "scripts" / "audit_references.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def he_llm_wer():
    pytest.importorskip("rapidfuzz")
    try:
        audit.load_he_llm_wer()
    except SystemExit:
        pytest.skip("he-llm-wer is not checked out next to this repo")


def words(text):
    return tuple(text.split())


FAMILIES = {"a": ["a1", "a2"], "b": ["b1"], "c": ["c1"], "d": ["d1"], "e": ["e1"]}


def clip(text, transcripts, **extra):
    """A clip where every run has the text of the reference, except those in `transcripts`."""
    runs = [run for members in FAMILIES.values() for run in members]
    return {
        "id": "x", "row": "0", "text": text, "duration": 20.0, "timed": [], "families": FAMILIES, "verbatim": ["a", "b"],
        "transcripts": {run: transcripts.get(run, text) for run in runs}, **extra,
    }


def everyone(text):
    return {run: text for members in FAMILIES.values() for run in members}


# --- without he-llm-wer ---


def test_key_ignores_spacing_letters_and_hesitation_spelling(monkeypatch):
    monkeypatch.setattr(audit, "terms", lambda: {"logo": "לוגו"})
    audit.key.cache_clear()
    assert audit.key(words("ו הם")) == audit.key(words("והם"))
    assert audit.key(words("ה logo")) == audit.key(words("הלוגו"))
    assert audit.key(words("logo אים")) == audit.key(words("לוגואים"))
    assert audit.key(words("אהה")) == audit.key(words("אמ"))
    audit.key.cache_clear()


@pytest.mark.parametrize(
    "ref, new, old, expected",
    [
        ("אה טוב", "טוב", "אה, טוב", "hesitation"),
        ("שלוש מאות", "300", "שלוש מאות", "number"),
        ("ש הלכתי מ", "שהלכתי", "ש הלכתי מ", "cut-off"),
        ("הל הלכתי", "הלכתי", "הל הלכתי", "cut-off"),
        ("ה זמן", "זמן", "ה-זמן", "extra"),  # a prefix with a hyphen is not a cut-off word
        ("", "אז כן", "", "missing"),
        ("הלכתי גם אתמול", "הלכתי אתמול", "הלכתי גם אתמול", "extra"),
        ("המחלמה", "המלחמה", "המחלמה", "spelling"),
        ("שאתם", "כשאתם", "שאתם", "changed"),
        ("אתמול", "מחר", "אתמול", "changed"),
    ],
)
def test_classify(ref, new, old, expected):
    known = {"אתמול", "מחר", "הלכתי", "המלחמה", "כשאתם", "שאתם"}
    assert audit.classify(words(ref), words(new), known, old) == expected


def test_response_words_of_each_provider():
    soniox = {"tokens": [
        {"text": "שלו", "start_ms": 100, "end_ms": 200}, {"text": "ם", "start_ms": 200, "end_ms": 300},
        {"text": " רב", "start_ms": 400, "end_ms": 500},
    ]}
    eleven = {"words": [
        {"text": "שלום", "start": 0.1, "end": 0.3, "type": "word"}, {"text": " ", "start": 0.3, "end": 0.4, "type": "spacing"},
        {"text": "רב", "start": 0.4, "end": 0.5, "type": "word"},
    ]}
    deepgram = {"results": {"channels": [{"alternatives": [{"words": [
        {"word": "שלום", "start": 0.1, "end": 0.3}, {"word": "רב", "start": 0.4, "end": 0.5}]}]}]}}
    speechmatics = {"results": [
        {"type": "word", "start_time": 0.1, "end_time": 0.3, "alternatives": [{"content": "שלום"}]},
        {"type": "punctuation", "start_time": 0.3, "end_time": 0.3, "alternatives": [{"content": ","}]},
        {"type": "word", "start_time": 0.4, "end_time": 0.5, "alternatives": [{"content": "רב"}]},
    ]}
    for response in (soniox, eleven, deepgram, speechmatics):
        assert audit.response_words(response) == [("שלום", 0.1, 0.3), ("רב", 0.4, 0.5)]


def test_audio_range_uses_the_words_around_and_the_clip_ends():
    times = [(1.0, 1.5), None, (3.0, 3.5), (5.0, 5.5)]
    assert audit.audio_range(times, 1, 2, 20.0) == (0.0, 5.0)
    assert audit.audio_range(times, 3, 4, 20.0) == (1.5, 20.0)
    assert audit.audio_range([None], 0, 1, 20.0) == (0.0, 20.0)


def test_overlapping_words_follow_the_lines():
    lines = [
        {"id": "x", "line": "1", "published": "נועה: שלום", "text": "שלום"},
        {"id": "x", "line": "2", "published": "[מה] נשמע", "text": "מה נשמע"},
    ]
    assert audit.overlapping_words(lines, {"x": "שלום מה נשמע"}) == {"x": {1, 2}}
    with pytest.raises(SystemExit, match="not the text"):
        audit.overlapping_words(lines, {"x": "שלום מה שלומך"})


def test_every_run_votes_in_one_family():
    config = yaml.safe_load(audit.FAMILIES.read_text(encoding="utf-8"))
    runs = [run for members in config["families"].values() for run in members]
    assert len(runs) == len(set(runs))
    assert set(config["verbatim"]) <= set(config["families"]) and set(config["times"]) <= set(runs)


# --- with he-llm-wer ---


def test_consensus_against_the_reference(he_llm_wer):
    text = "אתמול פרצה המחלמה, בין שתי הממלכות"
    fixed = text.replace("המחלמה,", "המלחמה.")
    (s,) = audit.audit([clip(text, everyone(fixed))], "set")
    assert (s["old"], s["start"], s["end"], s["class"]) == ("המחלמה,", 2, 3, "spelling")
    assert s["readings"][0]["text"] == "המלחמה"  # as the models wrote it, without the punctuation at the end
    assert (s["readings"][0]["support"], s["ref_support"], s["score"]) == (1.0, 0.0, 1.0)
    assert (s["before"], s["after"]) == ("אתמול פרצה", "בין שתי הממלכות")
    json.dumps(s)


def test_related_runs_share_one_vote(he_llm_wer):
    text = "אתמול ראינו סרט ארוך מאוד בקולנוע"
    other = text.replace("ארוך", "קצר")
    (s,) = audit.audit([clip(text, {"a1": other, "b1": other, "c1": other, "d1": other})], "set")
    assert s["readings"][0]["families"] == {"b": 1.0, "c": 1.0, "d": 1.0, "a": 0.5}
    assert (s["readings"][0]["support"], s["ref_support"]) == (0.7, 0.3)
    assert audit.audit([clip(text, {"a1": other, "a2": other, "b1": other}, verbatim=["a"])], "set") == []


def test_harmless_differences_are_not_suspects(he_llm_wer):
    text = "אמרתי ו הם הלכו משם מהר"
    assert audit.audit([clip(text, everyone(text.replace("ו הם", "והם")))], "set") == []


def test_missing_words_go_before_the_next_word(he_llm_wer):
    text = "הלכנו לשם יחד בערב"
    (s,) = audit.audit([clip(text, everyone("הלכנו לשם כולם יחד בערב"))], "set")
    assert (s["start"], s["end"], s["old"], s["readings"][0]["text"], s["class"]) == (2, 2, "", "כולם", "missing")
    (s,) = audit.audit([clip(text, everyone(text + " אתמול"))], "set")
    assert (s["start"], s["end"], s["readings"][0]["text"]) == (4, 4, "אתמול")


def test_a_suspect_is_whole_words_of_the_original(he_llm_wer):
    text = "דיברנו על ה-Database הזה הרבה"
    (s,) = audit.audit([clip(text, everyone(text.replace("ה-Database", "ה-Dashboard")))], "set")
    assert (s["old"], s["start"], s["end"]) == ("ה-Database", 2, 3)
    assert s["readings"][0]["text"] == "ה-Dashboard"


def test_a_run_that_skipped_a_long_part_has_no_vote_there(he_llm_wer):
    middle = " ".join(f"מילה{letter}" for letter in "אבגדהוזחטיכלמנסעפצקר")
    text = f"התחלנו מוקדם {middle} וסיימנו מאוחר"
    assert audit.audit([clip(text, everyone("התחלנו מוקדם וסיימנו מאוחר"))], "set") == []


def test_words_left_out_by_habit_rank_below_other_words(he_llm_wer):
    text = "הלכנו אז לשם עם הצפרדע בערב"
    found = audit.audit([clip(text, everyone("הלכנו לשם עם בערב"))], "set")
    assert [(s["old"], s["class"]) for s in found] == [("הצפרדע", "extra"), ("אז", "habit")]


def test_two_verbatim_families_are_enough(he_llm_wer):
    text = "הלכנו לשם יחד בערב"
    longer = "הלכנו לשם לשם יחד בערב"
    (s,) = audit.audit([clip(text, {"a1": longer, "a2": longer, "b1": longer}, verbatim=["a", "b"])], "set")
    assert s["class"] == "missing" and s["readings"][0]["support"] == 0.4
    assert audit.audit([clip(text, {"c1": longer, "d1": longer})], "set") == []


def test_audio_position_comes_from_the_word_times(he_llm_wer):
    text = "אתמול פרצה המחלמה בין שתי הממלכות"
    fixed = text.replace("המחלמה", "המלחמה")
    timed = [[(w, 2.0 * i, 2.0 * i + 1) for i, w in enumerate(fixed.split())]]
    (s,) = audit.audit([clip(text, everyone(fixed), timed=timed)], "set")
    assert s["audio"] == [0.5, 8.5]  # from "פרצה" (2.0) to "בין" (7.0), and 1.5 s on each side


def test_load_clips_refuses_mixed_references(tmp_path):
    header = "id,metadata_id,reference_text,predicted_text,audio_duration,substitutions,deletions,insertions,hits\n"
    for run, text in (("r1", "שלום רב"), ("r2", "שלום לך")):
        (tmp_path / run).mkdir()
        (tmp_path / run / "set.csv").write_text(f"{header}0,x,{text},שלום רב,3.0,0,0,0,2\n", encoding="utf-8")
    config = {"families": {"a": ["r1"]}, "verbatim": ["a"], "times": []}
    (loaded,) = audit.load_clips(tmp_path, "set", config)
    assert (loaded["id"], loaded["transcripts"], loaded["families"]) == ("x", {"r1": "שלום רב"}, {"a": ["r1"]})
    config["families"]["b"] = ["r2"]
    with pytest.raises(SystemExit, match="another reference"):
        audit.load_clips(tmp_path, "set", config)
