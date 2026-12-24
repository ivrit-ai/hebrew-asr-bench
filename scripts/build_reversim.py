#!/usr/bin/env python3
"""Build a test set from three episodes of the Reversim podcast, and optionally upload it.

The episode pages (https://www.reversim.com) have the audio and a transcript made by hand, divided into sections with a
timestamp. This reads the pages, cuts the audio at the sections and writes one row per section, from half a minute to 13
minutes long. The text is as published: only speaker names, the transcriber's notes and the formatting are removed.

Two reference texts per section:
    text         English words in Latin letters, as published ("ה-Context")
    text_hebrew  the same with English words in Hebrew letters ("הקונטקסט"), from scripts/reversim_terms.tsv. Acronyms and
                 codes (GPU, 256K) stay in Latin letters.

scripts/reversim_segments.tsv has the exact times of the cuts: the timestamps on the site are whole seconds and often fall
inside a word. scripts/reversim_fixes.tsv corrects formatting the rules here can't read, each with its reason. Notation or
English words that are not known are an error, so no text is dropped or left unconverted unnoticed.

    python scripts/build_reversim.py --work <folder>                   # download, check, write <folder>/review.tsv
    python scripts/build_reversim.py --work <folder> --push <repo id>  # private repo
"""

import argparse
import csv
import hashlib
import io
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SEGMENTS = SCRIPTS / "reversim_segments.tsv"
FIXES = SCRIPTS / "reversim_fixes.tsv"
TERMS = SCRIPTS / "reversim_terms.tsv"
SAMPLE_RATE = 16_000

# page_sha256 is of the transcript's lines (see post_lines), because the rest of the page changes by itself.
EPISODES = {
    "463": {
        "page": "https://www.reversim.com/2023/07/463-synthetic-data-generation-at.html",
        "page_sha256": "330bb928806d9d5525c600bd4709716eaeda7e9e464dc6b36cb1a80e1744c312",
        "audio": "https://m2.reversim.com/reversim463_synthetic_data_gen.mp3",
        "audio_sha256": "e8a3b8f8498759b59fbb3cfcbe3581ad6a7ff305ffd4ff56e5c9db8f101b6eb3",
        "speakers": ["רן", "אורי", "מאיה", "אייר"],
    },
    "473": {
        "page": "https://www.reversim.com/2024/07/473-product-thinking-for-devs-with-with.html",
        "page_sha256": "d7f898bf2c8f3768a96143c2b644d1d1a0694166445adb5f7b427dd69c15e7a8",
        "audio": "https://m2.reversim.com/reversim473_product-thinking.mp3",
        "audio_sha256": "40a3ef58a93c6cdd04ec6f617cdc21f99b13afe235e490306fe99538dab6d4d9",
        "speakers": ["רן", "אורי", "הילה"],
    },
    "475": {
        "page": "https://www.reversim.com/2024/08/475-jamba-with-hofit-from-ai21.html",
        "page_sha256": "bf2d28074be373a1ca8e97c2412c3beefc674049a82b2fc593b6a22c061ff0a6",
        "audio": "https://m2.reversim.com/reversim475_jamba.mp3",
        "audio_sha256": "cbb9bec60fbd682d1ee05bd454b6c517ba91c4c1a1cf5785f0b24412e5c5105e",
        "speakers": ["רן", "אורי", "חופית"],
    },
}

HEADING = re.compile(r"(\d\d:\d\d)\s+\S.*")
CREDIT = "האזנה נעימה ותודה רבה לעופר פורר על התמלול!"  # the last line, not speech
QUOTES = str.maketrans({"”": '"', "“": '"', "„": '"', "״": '"', "’": "'", "‘": "'", "׳": "'", "–": "-", "—": "-"})

PREFIX = r"(?!של-)[ושהבכלמ]{1,4}"  # "ה-", "וב-", "כשה-"; not the word "של"
LATIN = r"[A-Za-z0-9][A-Za-z0-9&%']*"
SUFFIX = r"אים|ים|יים|אות|ות|ית|י"
# An English word with the Hebrew prefix and suffix attached to it. A quotation mark can stand after the prefix.
ENGLISH = re.compile(rf"(?:(?<![א-ת])({PREFIX})-(\"?))?({LATIN})(?:-({SUFFIX})(?![א-ת]))?")
FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


# --- page to sections ---


class PostText(HTMLParser):
    """The text of the blog post, with a line break at the start and end of every block element."""

    BLOCKS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4"}

    def __init__(self):
        super().__init__()
        self.parts, self.depth = [], 0

    def handle_starttag(self, tag, attrs):
        if tag == "div" and (self.depth or "post-body" in (dict(attrs).get("class") or "").split()):
            self.depth += 1
        if self.depth and tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.depth and tag in self.BLOCKS:
            self.parts.append("\n")
        if tag == "div" and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.parts.append(re.sub(r"\s", " ", data))


def post_lines(page: str) -> list[str]:
    parser = PostText()
    parser.feed(page)
    parser.close()
    text = re.sub("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", "", "".join(parser.parts))
    return [line for line in (re.sub(r"\s+", " ", line).strip() for line in text.split("\n")) if line]


def lines_sha256(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def split_sections(lines: list[str]) -> list[tuple[str, list[str]]]:
    """[(timestamp, lines)]. What comes before the first heading describes the episode and is not a transcript."""
    if not lines or lines[-1] != CREDIT:
        raise ValueError("the last line is not the credit to the transcriber")
    sections = []
    for line in lines[:-1]:
        if heading := HEADING.fullmatch(line):
            sections.append((heading[1], []))
        elif sections:
            sections[-1][1].append(line)
    return sections


# --- published line to reference texts ---


def clean_line(line: str, speakers: list[str]) -> str:
    """The line without speaker, notes and formatting. Raises ValueError on notation it does not know."""
    names = "|".join(map(re.escape, speakers))
    text = re.sub(rf"^\s*\(\s*(?:{names})(?:\s*,\s*(?:{names}))*\s*\)", "", line)
    text = text.translate(QUOTES)
    text = re.sub(r"\[[^\[\]]*\]", " ", text)  # the transcriber's notes
    text = re.sub(r"\([A-Za-z][A-Za-z ,?]*\)", " ", text)  # an English word written again in Latin letters
    text = re.sub(r"…|\.(?:\s*\.)+", " ", text)  # pauses and interruptions
    if unknown := re.search(r"[^א-תA-Za-z0-9\s.,?!:;'\"%&/-]", text):
        raise ValueError(f"unknown notation {unknown[0]!r}")
    text = re.sub(rf"(?<![א-ת])({PREFIX})- (?=[A-Za-z])", r"\1-", text)  # "ה- Domain"
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r" ([,.?!:;])(?=[א-ת])", r"\1 ", text)  # "נכון ,זה"
    text = re.sub(r" ([,.?!:;])", r"\1", text)
    return re.sub(r"^[-,.:; ]+|[- ]+$", "", text)


def stays_latin(word: str) -> bool:
    """Acronyms, codes and numbers: "GPU", "KPIs", "R&D", "256K"."""
    return bool(re.search(r"[0-9&]", word) or re.fullmatch(r"[A-Z]{2,}s?", word))


def to_hebrew(text: str, terms: dict[str, str]) -> str:
    """The text with English words in Hebrew letters. Raises ValueError on a word that is not in terms."""
    missing = []

    def convert(match):
        prefix, quote, word, suffix = (group or "" for group in match.groups())
        closing = "'" if word.endswith("'") and word.lower() not in terms else ""  # a quotation mark, not an apostrophe
        word = word.removesuffix(closing) if closing else word
        key = word.lower()
        if suffix and f"{key}-{suffix}" in terms:
            hebrew = terms[f"{key}-{suffix}"]
        elif key in terms:
            hebrew = terms[key].translate(FINAL_LETTERS) + suffix if suffix else terms[key]
        else:
            if not stays_latin(word):
                missing.append(word)
            return match[0]
        return f"{prefix}{quote}{hebrew}{closing}"

    converted = ENGLISH.sub(convert, text)
    if missing:
        raise ValueError(f"not in {TERMS.name}: {', '.join(dict.fromkeys(missing))}")
    return converted


def apply_fixes(lines: list[str], fixes: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """The corrected lines, and an error for every fix whose text is not there exactly once."""
    lines, errors = list(lines), []
    for old, new in fixes:
        found = [i for i, line in enumerate(lines) if old in line]
        if len(found) != 1 or lines[found[0]].count(old) != 1:
            errors.append(f"the text to fix is not there once: {old!r}")
            continue
        lines[found[0]] = lines[found[0]].replace(old, new)
    return lines, errors


# --- files ---


def download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        with urllib.request.urlopen(url, timeout=120) as response, open(temp, "wb") as f:
            while block := response.read(1 << 20):
                f.write(block)
        temp.replace(path)
    return path


def changed(path: Path) -> SystemExit:
    return SystemExit(f"{path}: not the expected content. Delete it to download it again; if that does not help, it "
                      "changed on the website and has to be checked")


def to_flac(audio) -> bytes:
    import soundfile

    buffer = io.BytesIO()
    soundfile.write(buffer, audio, SAMPLE_RATE, format="FLAC")
    return buffer.getvalue()


def build(work: Path):
    """The dataset. Also writes review.tsv: every line as published, next to its two reference texts."""
    import datasets
    import librosa

    terms = {row["english"].lower(): row["hebrew"] for row in read_tsv(TERMS)}
    all_fixes, all_segments = read_tsv(FIXES), read_tsv(SEGMENTS)
    rows, review, errors = [], [], []
    for episode, source in EPISODES.items():
        page = download(source["page"], work / f"{episode}.html")
        lines = post_lines(page.read_text(encoding="utf-8"))
        if lines_sha256(lines) != source["page_sha256"]:
            raise changed(page)
        fixes = [(row["old"], row["new"]) for row in all_fixes if row["episode"] == episode]
        fixed, fix_errors = apply_fixes(lines, fixes)
        errors += [f"{episode}: {error}" for error in fix_errors]
        published = iter(lines[next(i for i, line in enumerate(lines) if HEADING.fullmatch(line)) :])

        segments = [row for row in all_segments if row["episode"] == episode]
        sections = split_sections(fixed)
        if [row["timestamp"] for row in segments] != [timestamp for timestamp, _ in sections]:
            raise SystemExit(f"{episode}: the sections on the page are not the ones in {SEGMENTS.name}")
        for number, (segment, (_, section)) in enumerate(zip(segments, sections), start=1):
            next(published)  # the heading
            id_ = f"{episode}_{number:02d}"
            texts, hebrew_texts = [], []
            for line in section:
                try:
                    text = clean_line(line, source["speakers"])
                    hebrew = to_hebrew(text, terms)
                except ValueError as exc:
                    errors.append(f"{id_}: {exc}: {line!r}")
                    text = hebrew = ""
                review.append((id_, next(published), text, hebrew))
                texts.append(text)
                hebrew_texts.append(hebrew)
            rows.append({
                "id": id_,
                "episode": episode,
                "text": " ".join(filter(None, texts)),
                "text_hebrew": " ".join(filter(None, hebrew_texts)),
                "_cut": (float(segment["start"]), float(segment["end"])),
            })

    with open(work / "review.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("id\tpublished\ttext\ttext_hebrew\n")
        f.writelines("\t".join(line) + "\n" for line in review)
    if errors:
        raise SystemExit("Can't read the transcripts:\n  " + "\n  ".join(errors))

    for episode, source in EPISODES.items():
        path = download(source["audio"], work / source["audio"].rsplit("/", 1)[1])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["audio_sha256"]:
            raise changed(path)
        audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        for row in (row for row in rows if row["episode"] == episode):
            start, end = row.pop("_cut")
            if not 0 <= start < end <= len(audio) / SAMPLE_RATE:
                raise SystemExit(f"{row['id']}: {start}-{end} is not inside the audio")
            clip = audio[round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)]
            row["audio"] = {"bytes": to_flac(clip), "path": f"{row['id']}.flac"}
    features = datasets.Features({
        "audio": datasets.Audio(sampling_rate=SAMPLE_RATE),
        "text": datasets.Value("string"),
        "text_hebrew": datasets.Value("string"),
        "id": datasets.Value("string"),
        "episode": datasets.Value("string"),
    })
    return datasets.Dataset.from_list(rows, features=features)


def main():
    from dotenv import load_dotenv

    load_dotenv()  # HF_TOKEN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, type=Path, help="Folder for the downloads (about 55 MB) and review.tsv")
    parser.add_argument("--save", type=Path, help="Also write the dataset to this folder, as parquet")
    parser.add_argument("--push", metavar="REPO_ID", help="Upload to this HF dataset repo, created private")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    ds = build(args.work)
    minutes = sum(float(row["end"]) - float(row["start"]) for row in read_tsv(SEGMENTS)) / 60
    words = sum(len(text.split()) for text in ds["text"])
    print(f"{len(ds)} clips, {minutes:.1f} min, {words} words. Compare the texts in {args.work / 'review.tsv'}")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(args.save / "test.parquet")
    if args.push:
        ds.push_to_hub(args.push, split="test", private=True)
        print(f"Uploaded to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
