#!/usr/bin/env python3
"""Rank the places where a test set's reference text is probably wrong, from the transcripts in results/.

Where independent models agree with each other against the reference, the reference may be wrong. Every run's transcript is
aligned to the reference with the normalizer and aligner of he-llm-wer, and each place where enough models differ becomes
a suspect: the reference words, the readings that compete with them, and which model families are behind each reading.
Nothing is transcribed again.

    python scripts/audit_references.py --dataset reversim --work <folder>
    python scripts/audit_references.py --dataset huji_corpus --work <folder> --lines <folder>/huji_corpus/lines.tsv

Writes <folder>/<dataset>/suspects.jsonl, best first, and the same as suspects.tsv to read. They hold reference text of
private datasets: keep the folder out of the repo.

A family of related models has one vote (scripts/audit_families.yaml). Readings that differ only in spacing, in Latin or
Hebrew letters, or in a way the rules of he-llm-wer call harmless count as the same reading, also when they match the
reference. score = share of the votes for the best competing reading * (1 - share for the reference) * CLASS_WEIGHT.

he-llm-wer is not on PyPI: it is read from ../he-llm-wer, or from the checkout that HE_LLM_WER_PATH names.
"""

import argparse
import csv
import difflib
import gzip
import hashlib
import importlib.util
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
FAMILIES = SCRIPTS / "audit_families.yaml"
TERMS = SCRIPTS / "reversim_terms.tsv"

# A place is a suspect when at least this many family votes differ from the reference there.
MIN_VOTES = 3.0
MIN_VERBATIM = 2
# A run that skips at least this many reference words in a row was cut off or lost its place: it has no vote there.
SKIPPED_WORDS = 15
MAX_WER = 0.6
AUDIO_MARGIN_S = 1.5
CONTEXT_WORDS = 12

# What a disagreement of each class says about the reference. Models leave out repetitions, short answers and small words by
# habit, so agreeing to leave those out ("habit") is weaker evidence than agreeing to leave out another word ("extra").
CLASS_WEIGHT = {
    "spelling": 1.0,
    "changed": 1.0,
    "missing": 1.0,
    "extra": 0.8,
    "habit": 0.3,
    "overlap": 0.3,
    "verbatim-only": 0.3,
    "script": 0.2,
    "number": 0.1,
    "cut-off": 0.1,
    "moved": 0.1,
    "hesitation": 0.1,
}
HESITATION = re.compile(r"א+ה+|א+ה*מ+|מ{2,}|מ+ה+מ+|א+הא+|ה+מ+")  # as in build_huji_corpus.py, and הממ
FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")
PREFIX_LETTERS = re.compile("^[ושהבכלמ]{1,4}")
END_PUNCTUATION = re.compile(r"[,.?!:;]+$")


def he_llm_wer_path() -> Path:
    return Path(os.environ.get("HE_LLM_WER_PATH") or REPO.parent / "he-llm-wer")


def load_he_llm_wer() -> None:
    """Make he_llm_wer importable from its checkout, unless it is installed."""
    if importlib.util.find_spec("he_llm_wer") is None:
        source = he_llm_wer_path() / "src"
        if not (source / "he_llm_wer").is_dir():
            raise SystemExit(f"he-llm-wer is not at {source.parent}. Set HE_LLM_WER_PATH to its checkout")
        sys.path.insert(0, str(source))


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


# --- comparing readings ---


@lru_cache(maxsize=1)
def terms() -> dict[str, str]:
    """English word -> Hebrew letters, single words only."""
    return {row["english"].lower(): row["hebrew"] for row in read_tsv(TERMS) if " " not in row["english"]}


@lru_cache(maxsize=None)
def key(words: tuple[str, ...]) -> str:
    """The reading without spaces, with known English words in Hebrew letters and one spelling for every hesitation."""
    parts = []
    for word in words:
        if HESITATION.fullmatch(word):
            word = "אה"
        parts.append(re.sub(r"[A-Za-z][A-Za-z']*", lambda m: terms().get(m[0].lower(), m[0].lower()), word))
    return "".join(parts).translate(FINAL_LETTERS)


@lru_cache(maxsize=1)
def _rules():
    from he_llm_wer.lang import get_pack
    from he_llm_wer.score.taxonomy import taxonomy_for_pack

    pack = get_pack("he")
    return pack.prejudge_rules(), taxonomy_for_pack(pack)


@lru_cache(maxsize=None)
def same_reading(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Whether two readings are the same words, written differently."""
    if key(a) == key(b):
        return True
    if not a or not b:
        return False
    from he_llm_wer.prejudge.engine import prejudge_spans
    from he_llm_wer.spans.extract import extract_spans
    from he_llm_wer.types import Token

    rules, taxonomy = _rules()
    spans = extract_spans(*([Token(w, (0, 0), (0, 0)) for w in side] for side in (a, b)))
    verdicts = prejudge_spans(spans, a, b, rules, taxonomy)
    return all(v is not None and v.label == "none" for v in verdicts)


def without_hesitations(words: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(w for w in words if not HESITATION.fullmatch(w))


def is_restart(ref: tuple[str, ...], new: tuple[str, ...], old: str) -> bool:
    """Whether the reference only has cut-off words that the models smooth over: "ש הייתי מ" for "שהייתי".

    Cut off are hesitations, beginnings of a word that follows in full, and letters that stand alone in the original text
    `old` (not the ה of "ה-Context")."""
    alone = {w for w in old.split() if len(w) == 1}
    cut = [
        i for i, word in enumerate(ref)
        if HESITATION.fullmatch(word) or word in alone or any(w != word and w.startswith(word) for w in ref[i + 1 : i + 3])
    ][:8]
    target = key(new)
    return bool(target) and any(
        key(tuple(w for i, w in enumerate(ref) if i not in left_out)) == target
        for size in range(1, len(cut) + 1)
        for left_out in itertools.combinations(cut, size)
    )


def without_prefix(words: tuple[str, ...]) -> str:
    return PREFIX_LETTERS.sub("", key(words))


def is_part_of(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    """Whether the words of `short` are all in `long`, in the same order."""
    rest = iter(long)
    return all(word in rest for word in short)


def skeleton(text: str) -> str:
    """Consonants only: English words are written with different vowel letters (וידאו, וידיאו)."""
    return re.sub("[אוי]", "", text)


def classify(ref: tuple[str, ...], new: tuple[str, ...], known: set[str], old: str = "") -> str:
    """What kind of difference it is. `known`: words that at least two model families write somewhere in the set.
    `old`: the reference as written."""
    if key(without_hesitations(ref)) == key(without_hesitations(new)):
        return "hesitation"
    if any(w.isdigit() for w in ref) != any(w.isdigit() for w in new):
        return "number"
    if any(re.search("[a-z]", w) for w in ref + new):
        a, b = skeleton(key(ref)), skeleton(key(new))
        latin_on_one_side = bool(re.search("[a-z]", "".join(ref))) != bool(re.search("[a-z]", "".join(new)))
        if a == b or (latin_on_one_side and len(ref) == len(new)):
            return "script"
    if is_restart(ref, new, old):
        return "cut-off"
    if is_part_of(ref, new):
        return "missing"
    if is_part_of(new, ref):
        return "extra"
    a, b = key(ref), key(new)
    if without_prefix(ref) == without_prefix(new):
        return "changed"  # "שאתם" for "כשאתם": another word, not a typo
    if any(w not in known for w in ref) and difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.7:
        return "spelling"
    return "changed"


# --- alignment ---


class Transcript:
    """One run's transcript of a clip against the reference: what it has for every reference word and every gap.

    Places are numbered 0..2n: place 2i is the gap before word i, and place 2i+1 is word i.
    """

    def __init__(self, ref: list[str], hyp: list[str]):
        from he_llm_wer.align.levenshtein import align_words

        n = len(ref)
        self.words = hyp
        self.at = [(0, 0)] * (2 * n + 1)  # place -> range of hyp words
        self.differs = [False] * (2 * n + 1)
        self.absent = [False] * (2 * n + 1)
        for block in align_words(ref, hyp):
            if block.tag == "insert":
                self.at[2 * block.ref_start] = (block.hyp_start, block.hyp_end)
                self.differs[2 * block.ref_start] = True
                continue
            for i in range(block.ref_start, block.ref_end):
                if block.tag != "delete":
                    j = block.hyp_start + i - block.ref_start
                    self.at[2 * i + 1] = (j, j + 1)
                self.differs[2 * i + 1] = block.tag != "equal"
            if block.tag == "delete" and block.ref_end - block.ref_start >= SKIPPED_WORDS:
                for place in range(2 * block.ref_start, 2 * block.ref_end + 1):
                    self.absent[place] = True

    def span(self, start: int, end: int) -> tuple[int, int] | None:
        """The hyp words at places start..end-1, or None if the run skipped this part."""
        if any(self.absent[start:end]):
            return None
        ranges = [r for r in self.at[start:end] if r[0] < r[1]]
        return (ranges[0][0], ranges[-1][1]) if ranges else (0, 0)


def word_ranges(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\S+", text)]


def token_words(tokens, text: str) -> list[int]:
    """For every normalized token, the index of the word of the original text it starts in."""
    owner = {}
    for index, (start, end) in enumerate(word_ranges(text)):
        owner.update(dict.fromkeys(range(start, end), index))
    return [owner[token.orig_range[0]] for token in tokens]


def hot_regions(hot: list[bool], word_of: list[int]) -> list[tuple[int, int]]:
    """Runs of hot places as (start, end). A quiet gap between two hot words does not split them, and a region that touches
    part of a word of the original text ("ה-Context" is two tokens) grows to the whole word."""
    regions: list[list[int]] = []
    for place, is_hot in enumerate(hot):
        if not is_hot:
            continue
        start, end = place, place + 1
        if place % 2:
            i = first = last = place // 2
            while first > 0 and word_of[first - 1] == word_of[i]:
                first -= 1
            while last + 1 < len(word_of) and word_of[last + 1] == word_of[i]:
                last += 1
            start, end = 2 * first + 1, 2 * last + 2
        elif 0 < place // 2 < len(word_of) and word_of[place // 2 - 1] == word_of[place // 2]:
            i = first = last = place // 2  # a gap inside a word
            while first > 0 and word_of[first - 1] == word_of[i]:
                first -= 1
            while last + 1 < len(word_of) and word_of[last + 1] == word_of[i]:
                last += 1
            start, end = 2 * first + 1, 2 * last + 2
        if regions and start <= regions[-1][1] + (1 if start % 2 else 0):
            regions[-1][1] = max(regions[-1][1], end)
        else:
            regions.append([start, end])
    return [tuple(r) for r in regions]


# --- audio times ---


def response_words(response) -> list[tuple[str, float, float]]:
    """(text, start, end) in seconds from a stored response of one of the runs in `times`."""
    if "tokens" in response:  # Soniox: pieces of words, a space starts a new one
        words = []
        for token in response["tokens"]:
            if token.get("start_ms") is None:
                continue
            if words and not token["text"].startswith(" "):
                words[-1][0] += token["text"]
                words[-1][2] = token["end_ms"] / 1000
            else:
                words.append([token["text"].strip(), token["start_ms"] / 1000, token["end_ms"] / 1000])
        return [tuple(w) for w in words]
    if "words" in response:  # ElevenLabs
        return [(w["text"], w["start"], w["end"]) for w in response["words"] if w.get("type") == "word"]
    if "channels" in (response.get("results") or {}):  # Deepgram
        words = response["results"]["channels"][0]["alternatives"][0]["words"]
        return [(w["word"], w["start"], w["end"]) for w in words]
    return [  # Speechmatics
        (r["alternatives"][0]["content"], r["start_time"], r["end_time"])
        for r in response["results"]
        if r["type"] == "word"
    ]


def reference_times(ref: list[str], timed: list[list[tuple[str, float, float]]]) -> list[tuple[float, float] | None]:
    """Median start and end of every reference word, over the providers that heard the same word there."""
    from he_llm_wer import normalize
    from he_llm_wer.align.levenshtein import align_words

    found: list[list[tuple[float, float]]] = [[] for _ in ref]
    for words in timed:
        tokens = [(t, start, end) for text, start, end in words for t in normalize(text, fillers=False).split()]
        for block in align_words(ref, [t for t, _, _ in tokens]):
            if block.tag == "equal":
                for i in range(block.ref_start, block.ref_end):
                    found[i].append(tokens[block.hyp_start + i - block.ref_start][1:])
    return [
        (statistics.median(s for s, _ in times), statistics.median(e for _, e in times)) if times else None
        for times in found
    ]


def audio_range(times: list, first: int, last: int, duration: float) -> tuple[float, float]:
    """Where to listen for reference tokens first..last-1: from the word before them to the word after, and a margin."""
    before = next((times[i][0] for i in range(min(first, len(times)) - 1, -1, -1) if times[i]), 0.0)
    after = next((times[i][1] for i in range(last, len(times)) if times[i]), duration)
    if after < before:  # overlapping speech, written in another order than it was heard
        before, after = after, before
    return round(max(0.0, before - AUDIO_MARGIN_S), 2), round(min(duration, after + AUDIO_MARGIN_S), 2)


# --- one clip ---


def audit_clip(clip: dict) -> tuple[list[dict], dict[str, set[str]]]:
    """The suspects of a clip, not yet classified, and the words each family writes."""
    load_he_llm_wer()
    from he_llm_wer import normalize

    text, families = clip["text"], clip["families"]
    ref_tokens = normalize(text, with_offsets=True, fillers=False).tokens()
    ref = [t.text for t in ref_tokens]
    word_of = token_words(ref_tokens, text)

    transcripts, tokens, vocabulary = {}, {}, {}
    for family, runs in families.items():
        for run in runs:
            tokens[run] = normalize(clip["transcripts"][run], with_offsets=True, fillers=False).tokens()
            transcripts[run] = Transcript(ref, [t.text for t in tokens[run]])
            vocabulary.setdefault(family, set()).update(transcripts[run].words)

    places = 2 * len(ref) + 1
    votes, verbatim = [0.0] * places, [0] * places
    for family, runs in families.items():
        for place in range(places):
            against = sum(transcripts[r].differs[place] and not transcripts[r].absent[place] for r in runs) / len(runs)
            votes[place] += against
            verbatim[place] += family in clip["verbatim"] and against >= 0.5
    hot = [v >= MIN_VOTES or n >= MIN_VERBATIM for v, n in zip(votes, verbatim)]
    times = reference_times(ref, clip["timed"])

    suspects = []
    for start, end in hot_regions(hot, word_of):
        ref_words = tuple(ref[start // 2 : end // 2])
        readings: list[dict] = []  # {"words", "votes": {family: share}, "texts": Counter}
        present = 0.0
        for family, runs in families.items():
            for run in runs:
                span = transcripts[run].span(start, end)
                if span is None:
                    continue
                words = tuple(transcripts[run].words[span[0] : span[1]])
                share = 1 / len(runs)
                present += share
                reading = next((r for r in readings if same_reading(r["words"], words)), None)
                if reading is None:
                    readings.append(reading := {"words": words, "votes": {}, "texts": Counter()})
                reading["votes"][family] = reading["votes"].get(family, 0) + share
                source, used = clip["transcripts"][run], tokens[run][span[0] : span[1]]
                written = source[used[0].orig_range[0] : used[-1].orig_range[1]] if used else ""
                reading["texts"][END_PUNCTUATION.sub("", written)] += share
        if present < MIN_VOTES:
            continue
        support = sum(sum(r["votes"].values()) for r in readings if same_reading(ref_words, r["words"])) / present
        others = sorted(
            (r for r in readings if not same_reading(ref_words, r["words"])), key=lambda r: -sum(r["votes"].values())
        )
        if not others or sum(others[0]["votes"].values()) < MIN_VERBATIM:
            continue
        # Words of the original text: first..last-1. An insertion has first == last: the new words go before word `first`.
        if start // 2 < end // 2:
            first, last = word_of[start // 2], word_of[end // 2 - 1] + 1
        else:
            first = last = word_of[start // 2] if start // 2 < len(ref) else len(text.split())
        original = text.split()
        first_s, last_s = audio_range(times, start // 2, end // 2, clip["duration"])
        suspects.append({
            "clip": clip["id"],
            "start": first,
            "end": last,
            "old": " ".join(original[first:last]),
            "before": " ".join(original[max(0, first - CONTEXT_WORDS) : first]),
            "after": " ".join(original[last : last + CONTEXT_WORDS]),
            "ref_support": round(support, 3),
            "readings": [
                {
                    "text": r["texts"].most_common(1)[0][0],
                    "support": round(sum(r["votes"].values()) / present, 3),
                    "families": {f: round(v, 2) for f, v in sorted(r["votes"].items(), key=lambda x: -x[1])},
                    "_words": r["words"],
                }
                for r in others[:4]
            ],
            "audio": [first_s, last_s],
            "_ref": ref_words,
        })
    return suspects, vocabulary


# --- the whole set ---


# Said often and left out often, next to the function words of he-llm-wer.
SMALL_WORDS = {"כן", "לא", "אוקיי", "אוקי", "נכון", "אז", "כאילו", "בעצם", "טוב", "פשוט", "זהו", "וואו", "נו", "רגע", "ממש", "יודע", "יודעת"}


def left_out_by_habit(suspect: dict) -> bool:
    """Whether every word the models leave out is a small word, a sound, or said again close by."""
    from he_llm_wer.lang import get_pack

    small = SMALL_WORDS | get_pack("he").stoplist()
    near = suspect["before"].split()[-5:] + suspect["after"].split()[:5]
    near = {END_PUNCTUATION.sub("", word) for word in near}
    gone = Counter(suspect["_ref"]) - Counter(suspect["readings"][0]["_words"])
    return all(w in small or w in near or len(w) == 1 or HESITATION.fullmatch(w) for w in gone)


def mark_moved(suspects: list[dict]) -> None:
    """Words that the models leave out here and add close by were heard in another order, as in overlapping speech."""
    for a in suspects:
        for b in suspects:
            if a["class"] == "extra" and b["class"] == "missing" and a["clip"] == b["clip"]:
                gone = Counter(a["_ref"]) - Counter(a["readings"][0]["_words"])
                come = Counter(b["readings"][0]["_words"]) - Counter(b["_ref"])
                if gone == come and abs(a["start"] - b["start"]) <= 20:
                    a["class"] = b["class"] = "moved"


def finish(suspects: list[dict], vocabularies: list[dict], dataset: str, overlapping: dict[str, set[int]]) -> list[dict]:
    """Classes, scores and ids; the best suspects first."""
    heard: dict[str, set[str]] = {}
    for vocabulary in vocabularies:
        for family, words in vocabulary.items():
            for word in words:
                heard.setdefault(word, set()).add(family)
    known = {word for word, families in heard.items() if len(families) >= 2}
    for s in suspects:
        s["class"] = classify(s["_ref"], s["readings"][0]["_words"], known, s["old"])
        if s["class"] == "missing" and s["readings"][0]["support"] < 1 / 3:
            s["class"] = "verbatim-only"
    mark_moved(suspects)
    for s in suspects:
        if s["class"] == "extra" and left_out_by_habit(s):
            s["class"] = "habit"
        place = range(s["start"], max(s["end"], s["start"] + 1))
        if s["class"] in ("extra", "missing", "changed") and overlapping.get(s["clip"], set()).intersection(place):
            s["class"] = "overlap"
        s["score"] = round(s["readings"][0]["support"] * (1 - s["ref_support"]) * CLASS_WEIGHT[s["class"]], 4)
        position = f"{dataset}|{s['clip']}|{s['start']}|{s['end']}|{s['old']}"
        s["id"] = hashlib.sha256(position.encode("utf-8")).hexdigest()[:12]
        del s["_ref"]
        for reading in s["readings"]:
            del reading["_words"]
    return sorted(suspects, key=lambda s: (-s["score"], s["clip"], s["start"]))


def overlapping_words(lines: list[dict], texts: dict[str, str]) -> dict[str, set[int]]:
    """Clip id -> indexes of the words on transcript lines with overlap brackets."""
    found: dict[str, set[int]] = {}
    position: Counter = Counter()
    for line in lines:
        words = line["text"].split()
        start = position[line["id"]]
        if texts[line["id"]].split()[start : start + len(words)] != words:
            raise SystemExit(f"{line['id']} line {line['line']}: not the text of the dataset")
        if "[" in line["published"] or "]" in line["published"]:
            found.setdefault(line["id"], set()).update(range(start, start + len(words)))
        position[line["id"]] += len(words)
    return found


def word_error_rate(rows: list[dict]) -> float:
    errors = sum(int(r["substitutions"]) + int(r["deletions"]) + int(r["insertions"]) for r in rows)
    return errors / max(1, sum(int(r["substitutions"]) + int(r["deletions"]) + int(r["hits"]) for r in rows))


def load_clips(results: Path, dataset: str, config: dict) -> list[dict]:
    """One dict per clip, with the transcripts of every voting run. SystemExit if the runs have different references."""
    csv.field_size_limit(2**31 - 1)
    families: dict[str, list[str]] = {}
    clips: dict[str, dict] = {}
    for family, runs in config["families"].items():
        for run in runs:
            path = results / run / f"{dataset}.csv"
            if not path.exists():
                print(f"Warning: no {path}", file=sys.stderr)
                continue
            with open(path, encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if (wer := word_error_rate(rows)) > MAX_WER:
                print(f"Warning: {run} left out, {wer:.0%} WER", file=sys.stderr)
                continue
            if clips and {r["metadata_id"] for r in rows} != set(clips):
                raise SystemExit(f"{path}: not the same clips as the other runs")
            for row in rows:
                clip = clips.setdefault(row["metadata_id"], {
                    "id": row["metadata_id"], "row": row["id"], "text": row["reference_text"],
                    "duration": float(row["audio_duration"]), "transcripts": {}, "timed": [],
                })
                if clip["text"] != row["reference_text"]:
                    raise SystemExit(f"{path}: clip {clip['id']} has another reference text than the other runs")
                clip["transcripts"][run] = row["predicted_text"]
            families.setdefault(family, []).append(run)
    by_row = {clip["row"]: clip for clip in clips.values()}
    for run in config["times"]:
        path = results / run / f"{dataset}.responses.jsonl.gz"
        if not path.exists():
            print(f"Warning: no {path}, so no word times from it", file=sys.stderr)
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                by_row[str(record["id"])]["timed"].append(response_words(record["response"]))
    for clip in clips.values():
        clip.update(families=families, verbatim=config["verbatim"])
    return list(clips.values())


def he_llm_wer_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=he_llm_wer_path(), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def audit(clips: list[dict], dataset: str, lines: list[dict] | None = None, processes: int = 1) -> list[dict]:
    if processes > 1:
        with ProcessPoolExecutor(processes) as pool:
            done = list(pool.map(audit_clip, sorted(clips, key=lambda c: -len(c["text"]))))
    else:
        done = [audit_clip(clip) for clip in clips]
    overlapping = overlapping_words(lines, {c["id"]: c["text"] for c in clips}) if lines else {}
    return finish([s for found, _ in done for s in found], [v for _, v in done], dataset, overlapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset label, the CSV name in results/<run>/")
    parser.add_argument("--work", required=True, type=Path, help="Output folder, outside the repo")
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--lines", type=Path, help="TSV of the HUJI transcript lines (id, line, published, text)")
    parser.add_argument("--processes", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()

    load_he_llm_wer()
    clips = load_clips(args.results, args.dataset, yaml.safe_load(FAMILIES.read_text(encoding="utf-8")))
    suspects = audit(clips, args.dataset, read_tsv(args.lines) if args.lines else None, args.processes)

    out = args.work / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "suspects.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in suspects)
    with open(out / "suspects.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("score\tclass\tclip\tword\told\tnew\tsupport\tref_support\tbefore\tafter\tid\n")
        for s in suspects:
            top = s["readings"][0]
            f.write("\t".join(map(str, (s["score"], s["class"], s["clip"], s["start"], s["old"], top["text"], top["support"],
                                        s["ref_support"], s["before"], s["after"], s["id"]))) + "\n")
    info = {
        "dataset": args.dataset,
        "text_sha256": {c["id"]: hashlib.sha256(c["text"].encode("utf-8")).hexdigest() for c in clips},
        "families": clips[0]["families"],
        "he_llm_wer": he_llm_wer_commit(),
        "suspects": len(suspects),
    }
    (out / "audit.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(suspects)} suspects in {out}: {dict(Counter(s['class'] for s in suspects).most_common())}")


if __name__ == "__main__":
    main()
