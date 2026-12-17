#!/usr/bin/env python3
"""Build a test set from the audio archive of the HUJI Corpus of Spoken Hebrew, and optionally upload it.

The archive (https://huji-corpus.huji.ac.il/audio-archive) has 30 phone calls. The transcribed part of each is 5 to 15
minutes long and comes as an audio file and a PDF in GAT2 notation, which marks pauses, overlaps and prosody. This reads
the PDFs, removes the notation and writes one row per call. For the corpus license see the website.

Two reference texts per call:
    text            everything that was said, in the order of the transcript's lines, overlapping speech included
    text_polished   the same without hesitations, listener sounds (mm, uh-huh) and cut-off words, and with prefixes that
                    were said apart from their word attached to it

scripts/huji_corpus_files.tsv lists the files with their sha256. scripts/huji_corpus_fixes.tsv corrects typos in the
notation, each with its reason. Notation that is not known is an error, so no text is dropped unnoticed.

    python scripts/build_huji_corpus.py --work <folder>                   # download, check, write <folder>/review.tsv
    python scripts/build_huji_corpus.py --work <folder> --push <repo id>  # private repo
"""

import argparse
import csv
import hashlib
import io
import re
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

SITE = "https://huji-corpus.huji.ac.il"
FILES = Path(__file__).resolve().parent / "huji_corpus_files.tsv"
FIXES = Path(__file__).resolve().parent / "huji_corpus_fixes.tsv"
SAMPLE_RATE = 16_000
GAP = " , "  # what removed notation leaves behind, so that the words around it stay apart

WORD, HESITATION, CUT_OFF, PREFIX = "word", "hesitation", "cut-off", "prefix"
# Hesitation and listener sounds in the corpus's conventions, after removing lengthening marks and niqqud.
HESITATIONS = re.compile(r"א+ה+|א+ה*מ+|מ{2,}|מ+ה+מ+|א+הא+")
# Prefixes written apart from their word, because the speaker drew them out or paused: "ו:: אני" for "ואני".
LONE_PREFIXES = set("משהוכלב")

# Labels of <<label> text>: how the text is said. Only the label is removed.
LABELS = set("""l h f ff p pp cresc dim all len acc rall ral marcato
    סדוק צחוק מחויך לחישה מאונפף חקייני משובש פיהוק מנושף חיוך שירה נשיפה אנחה אנקה מאומץ צרוד
    matcato אחורי מחונכך צוחק בזחילה""".split())
# Stress, pitch and loudness marks, some of them private-use glyphs of the Symbol font. They can stand inside a word.
INLINE_MARKS = re.compile("[:!`´^ˆˇ↑↓\u02c8\u030d\uf068\uf069\uf0ad\u0591-\u05bd\u05bf-\u05c7]")


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


CARD = f"""
# HUJI Corpus of Spoken Hebrew: phone calls, as an ASR test set

The transcribed parts of the 30 phone calls in the audio archive of the [HUJI Corpus of Spoken Hebrew]({SITE}), one row per
call. License: see the corpus license on the website, {SITE}

- `text`: everything that was said, without the GAT2 notation of the original transcripts.
- `text_polished`: without hesitations, listener sounds and cut-off words.

Built by `scripts/build_huji_corpus.py` in [hebrew-asr-bench](https://github.com/ivrit-ai/hebrew-asr-bench).
"""


# --- PDF to lines ---


def visual_rows(glyphs: list[tuple]) -> list[str]:
    """Text rows of a page, in reading order, from (baseline, x0, x1, character) glyphs.

    The order of the characters inside the PDF is scrambled, so it is rebuilt from their positions: right to left, then
    runs of Latin letters and digits are turned back.
    """
    rows = []
    for glyph in sorted(glyphs, key=lambda g: g[0]):
        if rows and glyph[0] - rows[-1][-1][0] < 4:
            rows[-1].append(glyph)
        else:
            rows.append([glyph])
    texts = []
    for row in rows:
        letters = [g for g in row if g[3].strip()]
        kept = list(letters)
        for space in (g for g in row if not g[3].strip()):
            # Some spaces are drawn on top of a letter. They are not spaces between words.
            center = (space[1] + space[2]) / 2
            if not any(g[1] + 0.5 < center < g[2] - 0.5 or _overlap(space, g) > 0.5 for g in letters):
                kept.append(space)
        kept.sort(key=lambda g: -(g[1] + g[2]) / 2)
        text = "".join(g[3] for g in kept)
        # The line number first, so that it isn't turned back together with Latin text next to it.
        number, rest = re.fullmatch(r"(\s*\d*)(.*)", text, re.S).groups()
        rest = re.sub(r"[A-Za-z0-9](?:(?:(?!\s\s)[^\u0590-\u05ff()\[\]<>])*[A-Za-z0-9])?", lambda m: m[0][::-1], rest)
        texts.append(re.sub(r"\d+", lambda m: m[0][::-1], number) + rest)
    return texts


def _overlap(a: tuple, b: tuple) -> float:
    """Share of glyph b's width that glyph a covers."""
    return (min(a[2], b[2]) - max(a[1], b[1])) / max(b[2] - b[1], 0.01)


def numbered_lines(rows: list[str]) -> list[tuple[int, str]]:
    """(line number, text) of the transcript, without the header, page numbers and footnotes."""
    lines = []
    for row in rows:
        match = re.match(r"\s*(\d{1,3})\s+(\S.*)", row)
        last = lines[-1][0] if lines else 0
        if match and last < int(match[1]) <= last + 2:  # the numbering of HCSH016 skips a number
            lines.append((int(match[1]), match[2].strip()))
        elif lines and row.strip() and not re.match(r"\s*\d+(\s|$)", row):
            lines[-1] = (last, f"{lines[-1][1]} {row.strip()}")  # a long line that wrapped, or a note on its own row
    return lines


def pdf_rows(path: Path) -> list[str]:
    import pymupdf  # only needed here: the tests run without it

    rows = []
    with pymupdf.open(path) as doc:
        for page in doc:
            glyphs = [
                (char["origin"][1], char["bbox"][0], char["bbox"][2], char["c"])
                for block in page.get_text("rawdict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
                for char in span["chars"]
            ]
            rows += visual_rows(glyphs)
    return rows


# --- GAT2 to text ---


def clean_line(line: str, speakers: set[str] = frozenset()) -> list[tuple[str, str]]:
    """(word, kind) for each word of a transcript line. Raises ValueError on notation it does not know."""
    text = re.sub(r"^\s*([^\s:]+)\s*:(?=\s|$)", lambda m: "" if m[1] in speakers else m[0], line)
    text = re.sub(r"\(\([^()]*\)\)", GAP, text)  # sounds, pronunciations, translations and other notes
    text = re.sub(r"\((?:[\d.]+|-+)\s*\)", GAP, text)  # pauses

    def drop_label(match):
        unknown = [part for part in re.split(r"[\s,:?]+", match[1]) if part and part not in LABELS]
        if unknown:
            raise ValueError(f"unknown label {' '.join(unknown)!r}")
        return GAP

    # "<<h> text>"; also "<h> text>" and "<<h< text>", and "<<1h> text1>" where labels cross
    text = re.sub(r"<{1,2}\d?([^<>]*)(?:>{1,2}|<(?=\s))", drop_label, text)
    text = re.sub(r"\d?>", GAP, text)
    text = re.sub(r"<(?=[\W_]*$)", GAP, text)  # a closing mark that was turned around

    # In many pronunciation notes the parentheses are turned around or one is missing. The Latin letters give them away.
    text = re.sub(r"[()]{1,2}[^()א-ת]*[A-Za-z][^()א-ת]*[()]{1,2}", GAP, text)
    if re.search(r"\(\(|\)\)", text):
        raise ValueError("a note that does not open or close")
    text = re.sub(r"(?<=[א-ת])1(?![\d.])", "", text)  # reference to a footnote
    text = re.sub(r"\(([^()/]*)/[^()]*\)", r"\1", text)  # a guess with two options: the first
    text = INLINE_MARKS.sub("", text)
    text = re.sub(r"(?<=[א-ת])[()](?=[א-ת])", "", text)  # a guess at part of a word
    # Overlap brackets: spaces inside them align the two speakers, also in the middle of a word: "ה[עיק  ]ר"
    text = re.sub(r"(?<=[א-ת])(?:\s+\]\[?|\]?\[\s+)(?=[א-ת])", "", text)
    text = re.sub(r"[\[\]]", "", text)
    text = re.sub(r"(?<![א-ת])(?:[°º]\s?ה+|ה+[°º])(?![א-ת])", " ", text)  # breaths
    text = re.sub(r"\bx{3,}\b", " ", text)  # unintelligible syllables
    text = re.sub(r"[()@=,;?.]", " ", text)
    text = re.sub(r"\s*[-–—]*(?:—|[-–]{2})", "— ", text)  # the cut-off mark belongs to the word before it
    text = re.sub(r"[-–]", " ", text)

    tokens = []
    for token in text.split():
        word = token.rstrip("—")
        if not word:
            raise ValueError("cut-off mark without a word")
        if not re.fullmatch(r"[א-ת]+(?:[\"'׳״’][א-ת]*)*", word):
            raise ValueError(f"unknown notation {token!r}")
        if token != word:
            kind = CUT_OFF
        elif word in LONE_PREFIXES:
            kind = PREFIX
        else:
            kind = HESITATION if HESITATIONS.fullmatch(word) else WORD
        tokens.append((re.sub("[׳’]", "'", word), kind))  # the normalizer turns a Hebrew geresh into a space
    return tokens


def verbatim(tokens: list[tuple[str, str]]) -> str:
    return " ".join(word for word, _ in tokens)


def polished(tokens: list[tuple[str, str]]) -> str:
    words, prefix = [], ""
    for word, kind in tokens:
        if kind == WORD:
            # "ל- לבית" is a restart: the prefix is there already.
            words.append(word if word.startswith(prefix) else prefix + word)
        if kind != HESITATION:
            prefix = word if kind == PREFIX else ""
    return " ".join(words)


def clean_transcript(lines: list[tuple[int, str]], fixes: dict[int, tuple[str, str]], speakers: set[str]):
    """[(number, line as published, tokens)] and a list of errors. fixes: line number -> (old text, new text)."""
    cleaned, errors = [], []
    for number, published in lines:
        line = published
        if number in fixes:
            old, new = fixes[number]
            if line.count(old) != 1:
                errors.append(f"line {number}: the text to fix is not there once: {old!r} in {line!r}")
            line = line.replace(old, new)
        try:
            cleaned.append((number, published, clean_line(line, speakers)))
        except ValueError as exc:
            errors.append(f"line {number}: {exc}: {line!r}")
    missing = sorted(set(fixes) - {number for number, _ in lines})
    errors += [f"line {number}: in the fixes, but not in the transcript" for number in missing]
    return cleaned, errors


# --- files ---


def fetch(url: str, sha256: str, folder: Path) -> Path:
    """The file at url, downloaded once. SystemExit if it is not the file the list was made from."""
    path = folder / url.rsplit("/", 1)[1]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        with urllib.request.urlopen(SITE + url, timeout=120) as response, open(temp, "wb") as f:
            while block := response.read(1 << 20):
                f.write(block)
        temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{path}: not the expected file. Delete it to download it again; if that does not help, it changed "
                         "on the website and has to be checked")
    return path


def to_flac(path: Path, seconds: float) -> bytes:
    """The audio as 16 kHz mono FLAC. Its length must match the list."""
    import librosa
    import soundfile

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if abs(len(audio) / SAMPLE_RATE - seconds) > 1:
        raise SystemExit(f"{path}: {len(audio) / SAMPLE_RATE:.1f} s long, expected {seconds}")
    buffer = io.BytesIO()
    soundfile.write(buffer, audio, SAMPLE_RATE, format="FLAC")
    return buffer.getvalue()


def build(work: Path):
    """The dataset. Also writes review.tsv: every line as published, next to its cleaned text."""
    import datasets

    fixes = {}
    for row in read_tsv(FIXES):
        fixes.setdefault(row["id"], {})[int(row["line"])] = (row["old"], row["new"])

    rows, review, errors = [], [], []
    for file in read_tsv(FILES):
        pdf = fetch(file["pdf"], file["pdf_sha256"], work / "pdf")
        lines = numbered_lines(pdf_rows(pdf))
        if len(lines) != int(file["lines"]):
            errors.append(f"{file['id']}: {len(lines)} lines, expected {file['lines']}")
        cleaned, line_errors = clean_transcript(lines, fixes.get(file["id"], {}), set(file["speakers"].split(",")))
        errors += [f"{file['id']} {error}" for error in line_errors]
        tokens = [token for _, _, line in cleaned for token in line]
        review += [(file["id"], number, published, verbatim(t), polished(t)) for number, published, t in cleaned]
        rows.append({"id": file["id"], "text": verbatim(tokens), "text_polished": polished(tokens)})

    with open(work / "review.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("id\tline\tpublished\ttext\ttext_polished\n")
        f.writelines("\t".join(map(str, line)) + "\n" for line in review)
    if errors:
        raise SystemExit("Can't read the transcripts:\n  " + "\n  ".join(errors))

    for row, file in zip(rows, read_tsv(FILES)):
        audio = fetch(file["audio"], file["audio_sha256"], work / "audio")
        row["audio"] = {"bytes": to_flac(audio, float(file["seconds"])), "path": f"{file['id']}.flac"}
    features = datasets.Features({
        "audio": datasets.Audio(sampling_rate=SAMPLE_RATE),
        "text": datasets.Value("string"),
        "text_polished": datasets.Value("string"),
        "id": datasets.Value("string"),
    })
    return datasets.Dataset.from_list(rows, features=features)


def main():
    load_dotenv()  # HF_TOKEN, for --push
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, type=Path, help="Folder for the downloads (about 2 GB) and review.tsv")
    parser.add_argument("--save", type=Path, help="Also write the dataset to this folder, as parquet")
    parser.add_argument("--push", metavar="REPO_ID", help="Upload to this HF dataset repo, created private")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    ds = build(args.work)
    counts = [sum(len(text.split()) for text in ds[column]) for column in ("text", "text_polished")]
    print(f"{len(ds)} calls, {counts[0]} words verbatim, {counts[1]} polished. Compare them in {args.work / 'review.tsv'}")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(args.save / "test.parquet")
    if args.push:
        from huggingface_hub import DatasetCard

        ds.push_to_hub(args.push, split="test", private=True)
        card = DatasetCard.load(args.push)  # push_to_hub wrote its metadata
        card.text = CARD
        card.push_to_hub(args.push)
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
