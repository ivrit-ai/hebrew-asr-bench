#!/usr/bin/env python3
"""Build the static leaderboard site from results/summary.json.

    python site/build.py                                  # results/summary.json -> site/dist/
    python site/build.py --summary tests/fixtures/site/summary.json --out /tmp/site

Inputs:
    results/summary.json   summarize.py output: WER, CI and timing per run and dataset
    results/models.yaml    read by summarize.py already; not needed here
    results/pricing.yaml   list prices, matched to rows by provider, model id and mode
    site/datasets.yaml     column order, Hebrew names, status (active / legacy) of each dataset label
    site/notes.yaml        remarks on single results, shown under the table
    site/samples/*.json    optional example clips with every model's output (see site/samples/README.md)
    results/ocr/summary.json  optional: results of the OCR page, exported from ivrit-ai/ocr-eval (see site/ocr_page.py)
    site/samples/ocr/*.json   optional example lines of the OCR page (see site/samples/ocr/README.md)

The page is built twice: Hebrew at the root (index.html) and English in en/index.html. Hebrew text is the key of its
English: tr("...") in this file, <t>...</t> in template.html and tr("...") in assets/leaderboard.js, with the English in
site/strings.yaml. Content files carry their own English (<field>_en in datasets.yaml and the samples, {he:, en:} notes,
unclear_en in pricing.yaml). Any Hebrew text without English fails the build.

With OCR results, the same is done for ocr/index.html and en/ocr/index.html (template ocr.html, texts also in ocr_page.py),
and every page gets a switch between the two boards. Without them the site has the speech page only.

Outputs in --out: index.html, en/index.html, leaderboard.json, leaderboard.csv, llms.txt, robots.txt, sitemap.xml,
results/by-set/<set>.csv|json, results/by-model/<run>.csv|json, the assets, and CNAME if --cname is given.
The page needs no server: sorting, filtering and the chart run in the browser from data embedded in the page.
"""

import argparse
import csv
import datetime as dt
import difflib
import hashlib
import html
import io
import json
import math
import re
from urllib.parse import urlparse
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import yaml

SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(SITE))  # site/ is not a package

import ocr_page  # noqa: E402

ROOT = SITE.parent
SUPPORTED_SCHEMA = 1
CATEGORIES = {
    "open": "מודל פתוח",
    "commercial": "שירות מסחרי",
    "audio-llm": "מודל שפה כללי",
}
STATUSES = {"active", "legacy"}
MODES = {"batch": "הקלטות", "realtime": "זמן אמת"}
PROMPTS = {"empty": "בלי הנחיה", "en": "הנחיה באנגלית", "he": "הנחיה בעברית"}
# Engine file prefix -> provider name used in pricing.yaml.
PROVIDERS = {
    "amazon": "aws",
    "assemblyai": "assemblyai",
    "azure": "azure",
    "deepgram": "deepgram",
    "elevenlabs": "elevenlabs",
    "gemini": "google-gemini",
    "google": "google-cloud",
    "openai": "openai",
    "soniox": "soniox",
    "speechmatics": "speechmatics",
    "yoob": "yoob",
}
# Where a commercial model links to when results/models.yaml gives it no url: the provider's speech-to-text docs.
PROVIDER_URLS = {
    "assemblyai": "https://www.assemblyai.com/docs",
    "aws": "https://aws.amazon.com/transcribe/",
    "deepgram": "https://developers.deepgram.com/docs/models-languages-overview",
    "elevenlabs": "https://elevenlabs.io/speech-to-text",
    "google-gemini": "https://ai.google.dev/gemini-api/docs/audio",
    "google-cloud": "https://cloud.google.com/speech-to-text/docs",
    "openai": "https://developers.openai.com/api/docs/guides/speech-to-text",
    "soniox": "https://soniox.com/docs",
    "speechmatics": "https://docs.speechmatics.com/",
    "yoob": "https://www.yoob.com",
}
GITHUB_ICON = (
    '<svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 '
    "3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28"
    "-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87"
    ".31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82"
    ".44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21"
    '.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg>'
)
GLOBE_ICON = (
    '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true">'
    '<circle cx="8" cy="8" r="6.5"/><path d="M1.5 8h13M8 1.5c2 2.2 2 10.8 0 13M8 1.5c-2 2.2-2 10.8 0 13"/></svg>'
)
# WER above this is almost certainly a broken run (wrong language, empty output with many insertions).
WER_SANITY_MAX = 5.0


class BuildError(Exception):
    pass


# ---------------------------------------------------------------- languages

LANGUAGES = ("he", "en")
HEBREW = re.compile(r"[\u0590-\u05FF]")
STRINGS_PATH = SITE / "strings.yaml"
OCR_SUMMARY = ROOT / "results" / "ocr" / "summary.json"
# The language being rendered, its translations (Hebrew -> English) and the texts that had none. Set by set_lang.
LANG = "he"
TRANSLATIONS: dict[str, str] = {}
MISSING: list[str] = []


def load_strings(path: Path = STRINGS_PATH) -> dict[str, str]:
    """site/strings.yaml: a list of {he, en} pairs -> {he: en}."""
    out = {}
    for entry in load_yaml(path).get("strings") or []:
        he, en = (entry or {}).get("he"), (entry or {}).get("en")
        if not he or not en:
            raise BuildError(f"{path}: every entry needs he and en: {entry!r}")
        if he in out:
            raise BuildError(f"{path}: listed twice: {he!r}")
        out[he] = en
    return out


def set_lang(lang: str, translations: dict[str, str] | None = None) -> None:
    global LANG, TRANSLATIONS
    LANG = lang
    if translations is not None:
        TRANSLATIONS = translations
    MISSING.clear()


def tr(text: str, **fmt) -> str:
    """Text in the page's language. The Hebrew is the key; {name} fields are filled in after translation."""
    if LANG != "he" and HEBREW.search(text):
        found = TRANSLATIONS.get(text)
        if found is None:
            MISSING.append(f"site/strings.yaml: no English for {text!r}")
        else:
            text = found
    return text.format(**fmt) if fmt else text


def loc(he, en, where: str):
    """A content field in the page's language: `en` is the English sibling of `he`."""
    if LANG == "he" or not he:
        return he if LANG == "he" else (en or he)
    if en:
        return en
    if HEBREW.search(str(he)):
        MISSING.append(f"{where}: no English")
    return he


def note_text(value, where: str):
    """A note in notes.yaml: a string (Hebrew) or {he:, en:}."""
    if isinstance(value, dict):
        return loc(value.get("he"), value.get("en"), where)
    return loc(value, None, where)


def localize_column(col: dict) -> dict:
    where = f"site/datasets.yaml: {col['label']}"
    return {
        **col,
        "name": loc(col["name"], col.get("name_en"), where + ".name_en"),
        "domain_he": loc(col.get("domain_he"), col.get("domain_en"), where + ".domain_en"),
        "short_he": loc(col.get("short_he"), col.get("short_en"), where + ".short_en"),
        "credit_he": loc(col.get("credit_he"), col.get("credit_en"), where + ".credit_en"),
    }


def localize_row(row: dict) -> dict:
    notes = {k: note_text(v, f"site/notes.yaml: {row['key']}.{k}") for k, v in (row.get("notes") or {}).items()}
    unclear = row.get("price_unclear")
    if isinstance(unclear, dict):
        unclear = loc(unclear.get("he"), unclear.get("en"), f"results/pricing.yaml: {row['model']} unclear_en")
    return {**row, "notes": notes, "price_unclear": unclear}


def localize_sample(sample: dict) -> dict:
    where = f"site/samples/{sample.get('_file', '?')}"
    return {
        **sample,
        "title": loc(sample["title"], sample.get("title_en"), where + ": title_en"),
        "audio_license": loc(sample.get("audio_license"), sample.get("audio_license_en"), where + ": audio_license_en"),
    }


def hebrew_lang(text: str) -> str:
    """lang="he" for Hebrew data shown on the English page."""
    return ' lang="he"' if LANG != "he" and HEBREW.search(text) else ""


def label_case(text: str) -> str:
    """A label standing alone starts with a capital in English ("Real-time"); the same text inside a name does not."""
    return text[:1].upper() + text[1:] if LANG != "he" else text


def translate_template(template: str) -> str:
    """<t>Hebrew</t> -> the text in the page's language, tags removed."""
    return re.sub(r"<t>(.*?)</t>", lambda m: tr(m.group(1)), template, flags=re.S)


# Hebrew text inside tr("...") in the page script: the English page embeds their English.
JS_STRING = re.compile(r'\btr\(\s*"((?:[^"\\]|\\.)*)"')


def script_strings() -> dict[str, str]:
    """English of the page script's texts, for the English page; {} for the Hebrew page."""
    if LANG == "he":
        return {}
    texts = JS_STRING.findall((SITE / "assets" / "leaderboard.js").read_text(encoding="utf-8"))
    return {text: tr(text) for text in dict.fromkeys(texts) if HEBREW.search(text)}


# ---------------------------------------------------------------- data


def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def provider_of(engine: str | None) -> str | None:
    if not engine:
        return None
    return PROVIDERS.get(engine.split("_")[0])


def mode_of(category: str, engine: str | None, model: str, timing_seen: bool) -> str:
    if category == "audio-llm":
        return "chat-audio"
    # soniox_engine.py runs both modes; CSVs older than the timing columns are recognised by the model id.
    if timing_seen or (engine and "_rt_" in engine) or model.startswith("stt-rt-") or (engine == "amazon_transcribe_engine.py" and model == "stream"):
        return "realtime"
    return "batch"


def find_price(entries: list[dict], provider: str | None, model: str, mode: str) -> dict | None:
    matches = [e for e in entries if e.get("model") == model and e.get("mode") == mode]
    if provider:
        exact = [e for e in matches if e.get("provider") == provider]
        if exact:
            return exact[0]
    # Without a known provider, only a unique match is safe: ids such as "enhanced" exist at several vendors.
    return matches[0] if len(matches) == 1 and not provider else None


def check_wer(value, where: str, errors: list[str]) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or value != value or value < 0:
        errors.append(f"{where}: WER {value!r} is not a non-negative number")
        return None
    if value > WER_SANITY_MAX:
        errors.append(f"{where}: WER {value} is above {WER_SANITY_MAX}; is the run broken?")
    return float(value)


def mean_half_width(row: dict, labels: list[str]) -> float | None:
    """Approximate half width of the mean's 95% interval, from the per-set intervals (the sets are independent)."""
    intervals = [row["scores"][label].get("ci95") for label in labels]
    if not all(intervals):
        return None
    return math.sqrt(sum(((hi - lo) / 2) ** 2 for lo, hi in intervals)) / len(intervals)


def best_prompt(runs: list[dict], active: list[str]) -> tuple[dict, dict]:
    """The run of an audio LLM's best prompt, and every prompt's mean WER. One prompt for all the sets, not the best per
    set: the lowest mean over the active sets, among the prompts that were run on the most of them."""

    def wers(run):
        return [d["wer"] for label, d in run["datasets"].items() if label in active and d.get("wer") is not None]

    def mean(run):
        return sum(wers(run)) / len(wers(run)) if wers(run) else None

    ranked = sorted(runs, key=lambda r: (-len(wers(r)), mean(r) if wers(r) else math.inf))
    return ranked[0], {r["prompt_variant"]: mean(r) for r in runs}


# ---------------------------------------------------------------- Elo ratings (Bradley-Terry over set-by-set games)

# A rating of ELO_BASE is a model as strong as the prior's virtual opponent; ELO_SCALE points more means 10:1 odds.
ELO_BASE, ELO_SCALE = 1000, 400


def elo_ratings(rows: list[dict], labels: list[str]) -> dict:
    """Elo-scale ratings from games between models: on each set, every two models that have it play one game, won by
    the lower WER (a tie is half a game each). Order does not matter: the ratings are the Bradley-Terry maximum, the
    fit behind Chatbot Arena's Elo, found by Hunter's MM iterations. Every model also gets one win and one loss against
    a virtual opponent rated ELO_BASE, a prior that keeps a model that won every game finite and anchors the scale. A
    model that lacks some sets plays only on the sets it has.

    Returns {"items": [{"row", "elo", "n_sets"}] best first, "n_sets": sets with two models or more}."""
    k = len(rows)
    wins = [0.0] * k
    games = [[0] * k for _ in range(k)]
    n_sets = [0] * k
    used = 0
    for label in labels:
        have = [i for i in range(k) if label in rows[i]["scores"]]
        if len(have) < 2:  # one model alone on a set plays no game
            continue
        used += 1
        for i in have:
            n_sets[i] += 1
        for a, i in enumerate(have):
            for j in have[a + 1 :]:
                wi, wj = rows[i]["scores"][label]["wer"], rows[j]["scores"][label]["wer"]
                games[i][j] += 1
                games[j][i] += 1
                wins[i] += 1.0 if wi < wj else 0.5 if wi == wj else 0.0
                wins[j] += 1.0 if wj < wi else 0.5 if wi == wj else 0.0
    strength = [1.0] * k
    for _ in range(10000):
        new = []
        for i in range(k):
            denom = 2 / (strength[i] + 1) + sum(games[i][j] / (strength[i] + strength[j]) for j in range(k) if games[i][j])
            new.append((wins[i] + 1) / denom)
        done = max(abs(math.log(a / b)) for a, b in zip(new, strength)) < 1e-10 if k else True
        strength = new
        if done:
            break
    items = [
        {"row": rows[i], "elo": ELO_BASE + ELO_SCALE * math.log10(strength[i]), "n_sets": n_sets[i]}
        for i in range(k)
        if n_sets[i]
    ]
    items.sort(key=lambda it: (-it["elo"], -it["n_sets"], it["row"]["name"]))
    return {"items": items, "n_sets": used}


def device_kind(run: dict) -> tuple | None:
    """("cpu" or "cuda", hardware name) of a local real-time run; None for other runs."""
    device = run.get("device")
    if not device:
        return None
    return (str(device.get("device") or "").split(":")[0], device.get("hardware"))


def newer(a: dict, b: dict) -> bool:
    return (a.get("date") or "", a["run"]) > (b.get("date") or "", b["run"])


def device_label(device: dict) -> str:
    kind = "GPU" if str(device.get("device") or "").startswith("cuda") else "CPU"
    hardware = device.get("hardware")
    return f"{kind} · {hardware}" if hardware else kind


def device_lines(runs: dict[tuple, dict] | None) -> list[dict] | None:
    """Latency per device of a local real-time model, GPU first; None unless it ran on more than one device."""
    if not runs or len(runs) < 2:
        return None
    lines = []
    for kind, run in sorted(runs.items(), key=lambda kv: (kv[0][0] != "cuda", kv[0][1] or "")):
        timing = {label: d["timing"] for label, d in run.get("datasets", {}).items() if d.get("timing")}
        lines.append({"label": device_label(run["device"]), "streams": run["device"].get("streams"), "timing": timing})
    return lines


def collect(summary: dict, datasets_cfg: dict, pricing: dict, notes: dict | None = None) -> dict:
    """Turn summary.json into rows and columns for the page. Raises BuildError listing every problem found."""
    errors: list[str] = []
    if summary.get("schema_version") != SUPPORTED_SCHEMA:
        raise BuildError(
            f"summary.json schema_version {summary.get('schema_version')!r}; this build reads {SUPPORTED_SCHEMA}"
        )

    for label, cfg in datasets_cfg.items():
        if (cfg or {}).get("status", "active") not in STATUSES:
            errors.append(f"site/datasets.yaml: {label} has status {cfg.get('status')!r}; use active or legacy")

    price_entries = pricing.get("entries") or []
    rows = []

    all_labels = {label for run in summary.get("runs", []) for label in run.get("datasets", {})}
    # Includes active sets that no run has yet: otherwise the mean would silently cover fewer sets.
    active = [label for label, cfg in datasets_cfg.items() if (cfg or {}).get("status", "active") == "active"]
    active += sorted(all_labels - set(datasets_cfg))

    latest: dict[tuple, dict] = {}
    # A local real-time model run on several devices: one row, with the latency of each device's latest run.
    by_device: dict[tuple, dict[tuple, dict]] = {}
    for run in summary.get("runs", []):
        key = (run.get("base_model"), run.get("engine"), run.get("prompt_variant"))
        runs = by_device.setdefault(key, {})
        kind = device_kind(run)
        if kind and kind not in runs:
            pass  # a run on another device is expected: it gets its own line in the latency table
        elif key in latest:
            print(f"Warning: {key[0]} ({key[1]}) has several runs; showing the latest", file=sys.stderr)
        if kind and (kind not in runs or newer(run, runs[kind])):
            runs[kind] = run
        if key not in latest or (run.get("date") or "", run["run"]) > (
            latest[key].get("date") or "",
            latest[key]["run"],
        ):
            latest[key] = run

    # An audio LLM has one run per prompt and one row, its best prompt's.
    prompts: dict[tuple, list[dict]] = {}
    for (model, engine, variant), run in latest.items():
        if variant is not None:
            prompts.setdefault((model, engine), []).append(run)
    chosen = [(run, None) for (_, _, variant), run in latest.items() if variant is None]
    chosen += [best_prompt(runs, active) for runs in prompts.values()]
    # An audio LLM's notes may be keyed by any of its prompt runs: the row is whichever prompt wins, which can change.
    siblings = {run["run"]: runs for runs in prompts.values() for run in runs}

    def notes_of(run: dict) -> dict:
        merged = {}
        for r in siblings.get(run["run"], [run]):
            merged.update((notes or {}).get(r["run"]) or {})
        merged.update((notes or {}).get(run["run"]) or {})
        return merged

    for run, prompt_means in chosen:
        category = run.get("category")
        if category not in CATEGORIES:
            errors.append(
                f"run {run['run']}: category {category!r}; add {run.get('base_model')!r} to results/models.yaml"
            )
            continue
        scores, timing = {}, {}
        for label, d in run.get("datasets", {}).items():
            wer = check_wer(d.get("wer"), f"run {run['run']} / {label}", errors)
            if wer is None:
                continue
            slices = {}
            for name, s in (d.get("slices") or {}).items():
                swer = check_wer((s or {}).get("wer"), f"run {run['run']} / {label} / slice {name}", errors)
                if swer is not None:
                    slices[name] = {"wer": swer, "n_utterances": (s or {}).get("n_utterances")}
            scores[label] = {
                "wer": wer,
                "ci95": d.get("ci95"),
                "n_utterances": d.get("n_utterances"),
                "revision": d.get("revision"),
                "slices": slices or None,
            }
            if d.get("timing"):
                timing[label] = d["timing"]
        if not scores:
            continue
        mode = mode_of(category, run.get("engine"), run["base_model"], bool(timing))
        rows.append(
            {
                "key": run["run"],
                "name": run.get("display_name") or run["base_model"],
                "model": run["base_model"],
                "engine": run.get("engine"),
                "category": category,
                "superseded": bool(run.get("superseded")),
                "archived": bool(run.get("archived")),
                "url": run.get("url"),
                "mode": mode,
                "prompt": run.get("prompt_variant"),
                "prompt_means": prompt_means,
                "notes": notes_of(run),
                "date": run.get("date"),
                "scores": scores,
                "timing": timing or None,
                "gpu": run.get("gpu"),
                "devices": device_lines(by_device.get((run.get("base_model"), run.get("engine"), run.get("prompt_variant")))),
            }
        )

    if errors:
        raise BuildError("\n".join(errors))

    # Columns: datasets.yaml order first, then any label only summary.json knows.
    seen = {label for row in rows for label in row["scores"]}
    labels = [label for label in datasets_cfg if label in seen] + sorted(seen - set(datasets_cfg))
    columns = []
    for label in labels:
        cfg = datasets_cfg.get(label) or {}
        columns.append(
            {
                "label": label,
                "name": cfg.get("name", label),
                "hf_id": cfg.get("hf_id"),
                "url": cfg.get("url"),
                "status": cfg.get("status", "active"),
                "hours": cfg.get("hours"),
                "domain_he": cfg.get("domain_he"),
                "short_he": cfg.get("short_he"),
                "credit_he": cfg.get("credit_he"),
                "name_en": cfg.get("name_en"),
                "domain_en": cfg.get("domain_en"),
                "short_en": cfg.get("short_en"),
                "credit_en": cfg.get("credit_en"),
                "timing_default": bool(cfg.get("timing_default")),
                "replaces": cfg.get("replaces"),
            }
        )
    for row in rows:
        have = [row["scores"][label]["wer"] for label in active if label in row["scores"]]
        # A mean over different sets is not comparable, so a row missing an active set gets none.
        row["avg"] = sum(have) / len(have) if active and len(have) == len(active) else None
        row["avg_half"] = mean_half_width(row, active) if row["avg"] is not None else None
        price = find_price(price_entries, provider_of(row["engine"]), row["model"], row["mode"])
        per_min = price.get("usd_per_audio_minute") if price else None
        row["usd_per_hour"] = round(per_min * 60, 4) if isinstance(per_min, (int, float)) else None
        row["price_source"] = price.get("source") if price and per_min is not None else None
        # Why a listed model has no price, when the vendor's pricing page leaves it unclear.
        row["price_unclear"] = (
            {"he": price.get("unclear_he"), "en": price.get("unclear_en")}
            if price and per_min is None and price.get("unclear_he")
            else None
        )

    def sort_key(row):
        first = next((row["scores"][c]["wer"] for c in active if c in row["scores"]), None)
        return (row["avg"] is None, row["avg"] if row["avg"] is not None else 9, first if first is not None else 9)

    rows.sort(key=sort_key)
    return {
        "columns": columns,
        "rows": rows,
        "summary_generated_at": summary.get("generated_at"),
        "normalizer_sha": summary.get("normalizer_sha"),
        "bootstrap": summary.get("bootstrap"),
        "pricing_retrieved": str(pricing.get("retrieved")) if pricing.get("retrieved") else None,
    }


def load_samples(samples_dir: Path, rows: list[dict]) -> list[dict]:
    samples = []
    for path in sorted(samples_dir.glob("*.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        for field in ("title", "dataset", "reference", "outputs"):
            if field not in sample:
                raise BuildError(f"{path}: missing {field!r}")
        audio = sample.get("audio")
        if audio and not re.match(r"https://", audio):
            if not (samples_dir / audio).exists():
                raise BuildError(f"{path}: audio file {audio!r} not found next to it")
        if audio and not sample.get("audio_license"):
            raise BuildError(f"{path}: an audio clip needs audio_license, so the page says why it may be shared")
        sample["_file"] = path.name
        samples.append(sample)
    return samples


# ---------------------------------------------------------------- rendering

e = html.escape


def pct(wer: float | None) -> str:
    return "—" if wer is None else f"{wer * 100:.1f}"


def num_attr(value) -> str:
    return "" if value is None else f"{value:.6f}"


def word_diff(reference: str, hypothesis: str) -> tuple[str, int]:
    """Hypothesis words with errors marked, and the number of word errors (S + D + I), without the bench's normalizer."""

    def norm(word):
        return re.sub(r"[^\w]", "", word)

    ref, hyp = reference.split(), hypothesis.split()
    matcher = difflib.SequenceMatcher(a=[norm(w) for w in ref], b=[norm(w) for w in hyp], autojunk=False)
    out, errors = [], 0
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            out.append(e(" ".join(hyp[b0:b1])))
        elif op == "insert":
            errors += b1 - b0
            out.append(f'<ins title="{tr("מילה שנוספה")}">{e(" ".join(hyp[b0:b1]))}</ins>')
        elif op == "delete":
            errors += a1 - a0
            out.append(f'<del title="{tr("מילה שהושמטה")}">{e(" ".join(ref[a0:a1]))}</del>')
        else:
            errors += max(a1 - a0, b1 - b0)
            out.append(f'<mark title="{tr("במקום: {words}", words=e(" ".join(ref[a0:a1])))}">{e(" ".join(hyp[b0:b1]))}</mark>')
    return " ".join(out), errors


def model_url(row: dict) -> str | None:
    """The model's own page: the url in results/models.yaml, else its Hugging Face repo for an open model with an
    owner/repo id, else the provider's speech-to-text docs."""
    if row.get("url"):
        return row["url"]
    if row["category"] == "open" and "/" in row["model"]:
        return "https://huggingface.co/" + "/".join(row["model"].split("/")[:2])
    return PROVIDER_URLS.get(provider_of(row["engine"]))


def model_link(row: dict) -> str:
    """A small icon link after the model's name: Hugging Face, GitHub, or the website."""
    url = model_url(row)
    if not url:
        return ""
    host = urlparse(url).netloc
    if host.endswith("huggingface.co"):
        icon, label = '<span class="hf" aria-hidden="true">🤗</span>', tr("דף המודל ב-Hugging Face")
    elif host.endswith("github.com"):
        icon, label = GITHUB_ICON, tr("המודל ב-GitHub")
    else:
        icon, label = GLOBE_ICON, tr("אתר הספק")
    return f'<a class="model-link" href="{e(url)}" title="{label}" aria-label="{label}: {e(row["name"])}">{icon}</a>'


def short_name(name: str) -> str:
    """Name without the parts the section already says (real-time) or that only matter in the full table."""
    name = re.sub(r"\s*\((real-time|streaming|requested as [^)]*)\)", "", name)
    # "(real-time, Hebrew hint)" -> "(Hebrew hint)", "(WhisperLive, real-time)" -> "(WhisperLive)"
    return re.sub(r"\((?:real-time, )?([^()]*?)(?:, real-time)?\)", r"(\1)", name)


def ranking_names(names: list[str]) -> dict[str, str]:
    """Names for a ranking list: without parenthesised parts (date, base model, author), unless two names would then
    be the same, as for two releases of one model. The full name is the tooltip."""
    bare = {n: re.sub(r"\s*\([^)]*\)", "", n).strip() for n in names}
    seen = Counter(bare.values())
    return {n: b if seen[b] == 1 else short_name(n) for n, b in bare.items()}


def price_text(price: float | None) -> str:
    return "—" if price is None else f"{price:.2f}"


def price_cell(row: dict) -> str:
    """The price, or a "?" with the reason when the vendor's pricing leaves it unclear."""
    if row["usd_per_hour"] is None and row.get("price_unclear"):
        return f'<span class="price-unclear" title="{e(row["price_unclear"])}">?</span>'
    return price_text(row["usd_per_hour"])


# The ranking lists show this many models; the rest are under "more".
RANKING_SIZE = 10


# The sets whose WER the ranking lists show next to the rating, when they are active.
RANKING_SETS = ("ivrit_ai_eval_d1", "ivrit_ai_eval_whatsapp", "saspeech", "fleurs_clean")


def render_ranking(rows: list[dict], columns: list[dict]) -> str:
    """Per mode, models ordered by Elo rating over the active sets (see elo_ratings), showing only their WER on
    RANKING_SETS and a category tag. Models that lack some sets are rated on the sets they have."""
    current = [r for r in rows if not r["superseded"]]
    labels = [c["label"] for c in columns]
    wer_cols = [c for c in columns if c["label"] in RANKING_SETS]
    parts = []
    for title, sub, live in (
        (tr("תמלול הקלטות"), tr("תמלול של הקלטות קיימות."), False),
        (tr("תמלול בזמן אמת"), tr("התמלול מתקבל תוך כדי דיבור."), True),
    ):
        rated = elo_ratings([r for r in current if (r["mode"] == "realtime") == live], labels)
        items = rated["items"]
        if not items:
            continue
        names = ranking_names([it["row"]["name"] for it in items])

        def item(n: int, it: dict) -> str:
            row = it["row"]
            wers = "".join(
                f'<span class="rk-wer">{pct(row["scores"][c["label"]]["wer"]) if c["label"] in row["scores"] else "—"}</span>'
                for c in wer_cols
            )
            return (
                f'<li class="cat-{row["category"]}" title="{e(row["name"])}">'
                f'<span class="rk-n">{n + 1}</span>'
                f'<span class="rk-name"><bdi>{e(names[row["name"]])}</bdi></span>'
                f'<span class="rk-cat"><span class="rk-tag">{tr(CATEGORIES[row["category"]])}</span></span>{wers}</li>'
            )

        head = (
            f'<div class="rk-head" aria-hidden="true"><span></span><span>{tr("מודל")}</span><span>{tr("סוג המודל")}</span>'
            + "".join(f'<span class="rk-wer"><bdi>{e(c["name"])}</bdi></span>' for c in wer_cols)
            + "</div>"
        )
        body = head + f'<ol class="rk-list">{"".join(item(n, it) for n, it in enumerate(items[:RANKING_SIZE]))}</ol>'
        if len(items) > RANKING_SIZE:
            rest = "".join(item(n, it) for n, it in enumerate(items) if n >= RANKING_SIZE)
            body += (
                f'<details class="rk-more"><summary>{tr("הצגת {n} מודלים נוספים", n=len(items) - RANKING_SIZE)}</summary>'
                f'<ol class="rk-list" start="{RANKING_SIZE + 1}">{rest}</ol></details>'
            )
        note = f'<p class="small"><a href="#realtime">{tr("השוואת זמני התגובה")}</a></p>' if live else ""
        parts.append(
            f'<div class="rk"><h3>{title}</h3><p class="muted small rk-sub">{sub}</p>'
            f'<div class="rk-table" style="--wer-cols: {len(wer_cols)}">{body}{note}</div></div>'
        )
    if not parts:
        return f'<p class="muted">{tr("אין עדיין תוצאות.")}</p>'
    return "".join(parts)


def render_head(columns: list[dict]) -> str:
    cells = [
        '<th scope="col" class="rank">#</th>',
        f'<th scope="col" class="name">{tr("מודל")}</th>',
        f'<th scope="col">{tr("סוג המודל")}</th>',
        f'<th scope="col">{tr("אופן התמלול")}</th>',
        f'<th scope="col" class="ds avg"><button type="button">{tr("WER ממוצע")}</button></th>',
    ]
    for col in columns:
        title = col["hf_id"] or col["url"] or col["label"]
        sub = f'<span class="th-sub">{e(col["short_he"])}</span>' if col["short_he"] else ""
        cells.append(
            f'<th scope="col" class="ds"><button type="button" title="{e(title)}">{e(col["name"])}</button>{sub}</th>'
        )
    cells.append(
        f'<th scope="col" class="ds price"><button type="button" title="{tr("מחיר מחירון בדולרים לשעת הקלטה (לא לשעת עיבוד)")}">{tr("$/שעת הקלטה")}</button></th>'
    )
    return "".join(cells)


def tint(wer: float, best: float) -> int:
    """Cell tint in percent: none for the set's best model, full at three times its WER. Relative to the set, because
    the sets differ a lot in difficulty."""
    over = (wer / best - 1) / 2 if best else 1
    return round(min(max(over, 0), 1) * 45)


def mode_key(row: dict) -> str:
    """What the table and its filter call the mode: a chat model gets a file, so it counts as files."""
    return "realtime" if row["mode"] == "realtime" else "batch"


def render_rows(columns: list[dict], rows: list[dict]) -> str:
    """Rows of the main table, active sets only: current models, then the ones no longer available, greyed, without a
    rank or a best-result highlight. The JSON and CSV have the rest."""
    current = [r for r in rows if not r["superseded"]]
    rows = current + [r for r in rows if r["superseded"]]
    best = {}
    for col in columns:
        values = [r["scores"][col["label"]]["wer"] for r in current if col["label"] in r["scores"]]
        best[col["label"]] = min(values) if values else None
    best_avg = min((r["avg"] for r in current if r["avg"] is not None), default=None)

    out = []
    for rank, row in enumerate(rows, 1):
        gone = row["superseded"]
        missing = [c["name"] for c in columns if c["label"] not in row["scores"]]
        mode = mode_key(row)
        prompt = ""
        if row["prompt"]:
            means = " · ".join(f"{tr(PROMPTS.get(k, k))}: {pct(v)}%" for k, v in row["prompt_means"].items())
            prompt = f'<span class="prompt" title="{e(means)}">{e(tr(PROMPTS.get(row["prompt"], row["prompt"])))}</span>'
        if row["avg"] is not None:
            avg = f'<td class="num avg{" best" if row["avg"] == best_avg and not gone else ""}" data-v="{num_attr(row["avg"])}">{pct(row["avg"])}</td>'
        else:
            why = row["notes"].get("partial")
            tip = (why + " " if why else "") + tr("חסר: {sets}", sets=", ".join(missing))
            avg = f'<td class="num avg" data-v=""><span class="partial" title="{e(tip)}">{tr("תוצאות חלקיות")}</span></td>'
        price = row["usd_per_hour"]
        cells = [
            f'<td class="rank">{rank if row["avg"] is not None and not gone else ""}</td>',
            f'<th scope="row" class="name" title="{e(row["model"])} · {e(row["engine"] or "")}">'
            f'<span class="model-name" dir="auto">{e(short_name(row["name"]))}</span>{model_link(row)}{prompt}'
            + (f'<span class="gone-tag">{tr("לא זמין עוד")}</span>' if gone else "")
            + "</th>",
            f'<td class="cat cat-{row["category"]}">{tr(CATEGORIES[row["category"]])}</td>',
            f'<td class="mode">{label_case(tr(MODES[mode]))}</td>',
            avg,
        ]
        for col in columns:
            score = row["scores"].get(col["label"])
            if not score:
                cells.append('<td class="num" data-v="">—</td>')
                continue
            cls = "num best" if score["wer"] == best[col["label"]] and not gone else "num"
            title, ci = "", ""
            if score.get("ci95"):
                lo, hi = score["ci95"]
                title = tr("רווח סמך 95%: {lo}–{hi} · {n} קטעים", lo=pct(lo), hi=pct(hi), n=score.get("n_utterances") or "?")
                ci = f'<span class="ci" dir="ltr">{pct(lo)}–{pct(hi)}</span>'
            mark = f'<a class="note-ref" href="#table-notes" aria-label="{tr("הערה")}">*</a>' if col["label"] in row["notes"] else ""
            cells.append(
                f'<td class="{cls}" style="--tint:{tint(score["wer"], best[col["label"]])}%" '
                f'data-v="{num_attr(score["wer"])}" title="{e(title)}">{pct(score["wer"])}{mark}{ci}</td>'
            )
        cells.append(f'<td class="num price" data-v="{num_attr(price)}">{price_cell(row)}</td>')
        attrs = ' class="gone" data-gone="1"' if gone else ""
        out.append(f'<tr data-cat="{row["category"]}" data-mode="{mode}"{attrs}>' + "".join(cells) + "</tr>")
    return "\n".join(out)


def render_notes(columns: list[dict], rows: list[dict]) -> str:
    names = {c["label"]: c["name"] for c in columns}
    items = [
        f'<li>* <bdi>{e(row["name"])}</bdi>, {e(names[label])}: {e(text)}</li>'
        for row in rows
        for label, text in row["notes"].items()
        if label in names and label in row["scores"]
    ]
    return f'<ul id="table-notes" class="table-notes small">{"".join(items)}</ul>' if items else ""


def render_filter(name: str, title: str, options: dict[str, str]) -> str:
    """A row of buttons of which one is pressed (radio buttons, so the keyboard works)."""
    buttons = "".join(
        f'<label><input type="radio" name="{name}" value="{value}"{" checked" if value == "all" else ""}><span>{label_case(tr(label))}</span></label>'
        for value, label in {"all": "הכול", **options}.items()
    )
    return f'<fieldset class="seg"><legend>{tr(title)}</legend><div>{buttons}</div></fieldset>'


def timing_sets(columns: list[dict], rows: list[dict]) -> tuple[list[dict], dict | None]:
    """Columns with latency data for a current real-time model, and the one to show first."""
    rows = [r for r in rows if r["mode"] == "realtime" and not r["superseded"]]
    sets = [c for c in columns if any((r["timing"] or {}).get(c["label"]) for r in rows)]
    return sets, next((c for c in sets if c["timing_default"]), sets[0] if sets else None)


def seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}" if value < 10 else f"{value:.1f}"


def render_realtime(columns: list[dict], rows: list[dict]) -> str:
    """Latency table: one tbody per test set, since clip length changes these numbers too much to average sets."""
    sets, default = timing_sets(columns, rows)
    if not sets:
        return ""
    rows = [r for r in rows if r["mode"] == "realtime" and not r["superseded"]]

    bodies = []
    for col in sets:
        label, lines = col["label"], []
        # A model run on more than one device has a line per device, named after the device.
        entries = [
            (" · ".join(filter(None, [short_name(r["name"]), d["label"]])), d["timing"], r)
            for r in rows
            for d in (r.get("devices") or [{"label": None, "timing": r["timing"]}])
        ]
        for name, timing, r in entries:
            t = (timing or {}).get(label) or {}
            first, final = t.get("speech_to_first_text_s") or {}, t.get("speech_to_first_final_s") or {}
            short, long = t.get("finalize_latency_short_s") or {}, t.get("finalize_latency_long_s") or {}
            end = short if (short.get("n") or 0) >= (long.get("n") or 0) else long
            note = ""
            if end.get("n"):
                note = tr("{n} קטעים קצרים מ-10 שניות" if end is short else "{n} קטעים של 10 שניות ומעלה", n=end["n"])
            cells = [
                f'<td class="num{" sub" if key == "p90" else ""}" title="{e(title)}">{seconds(stat.get(key))}</td>'
                for stat, title in (
                    (first, tr("{n} קטעים של 10 שניות ומעלה", n=first["n"]) if first.get("n") else ""),
                    (final, tr("{n} קטעים של 10 שניות ומעלה", n=final["n"]) if final.get("n") else ""),
                    (end, note),
                )
                for key in ("median", "p90")
            ]
            measured = bool(first.get("n") or end.get("n"))
            order = (not measured, first.get("median") is None, first.get("median") or 0, end.get("median") or 0)
            lines.append(
                (
                    order,
                    f'<tr><th scope="row" class="name"><bdi>{e(name)}</bdi></th>{"".join(cells)}'
                    f'<td class="num">{price_cell(r)}</td></tr>',
                )
            )
        lines.sort(key=lambda x: x[0])
        hidden = "" if col is default else " hidden"
        bodies.append(f'<tbody data-set="{e(label)}"{hidden}>{"".join(line for _, line in lines)}</tbody>')

    # The latency chart plots WER on the same set, or on the active set that replaces a legacy one (FLEURS, filtered,
    # for all of FLEURS): the page data has WER only for active sets.
    active = {c["label"]: c for c in columns if c["status"] == "active"}
    replaced_by = {c["replaces"]: c for c in active.values() if c.get("replaces")}

    def wer_attrs(col: dict) -> str:
        wer = active.get(col["label"]) or replaced_by.get(col["label"])
        return f' data-wer="{e(wer["label"])}" data-wer-name="{e(wer["name"])}"' if wer else ""

    options = "".join(
        f'<option value="{e(c["label"])}"{wer_attrs(c)}{" selected" if c is default else ""}>{e(c["name"])}'
        f'{" · " + e(c["short_he"]) if c["short_he"] else ""}</option>'
        for c in sets
    )
    pair = (
        f'<th scope="col" class="ds" title="{tr("מחצית מהקטעים תומללו בפרק זמן זה או קצר ממנו")}">{tr("חציון")}</th>'
        f'<th scope="col" class="ds sub" title="{tr("ב-90% מהקטעים זמן התגובה היה קצר מערך זה או שווה לו")}">{tr("אחוזון 90")}</th>'
    )
    return translate_template(f"""<section id="realtime" class="block wide">
    <h2><t>זמני תגובה בזמן אמת</t></h2>
    <p class="muted"><t>הזמנים בשניות. שלחנו כל הקלטה למודל בקצב דיבור רגיל, כמו בשיחה חיה. אורך ההקלטות משפיע על הזמנים, ולכן כל מערך מוצג בנפרד.</t></p>
    <p id="rt-question" class="chart-question"><t>הגרף משווה את המודלים לתמלול בזמן אמת לפי שיעור השגיאות ולפי משך ההמתנה מרגע שהדובר מסיים לדבר ועד שהמודל מחזיר את התמלול הסופי. המשך הוא החציון בקטעים הקצרים מ-10 שניות.</t></p>
    <div class="controls chart-controls">
      <label><t>מערך בדיקה</t> <select id="rt-set">{options}</select></label>
      <ul id="rt-legend" class="chart-legend" aria-label="<t>מקרא</t>"></ul>
    </div>
    <figure class="rt-chart">
      <div id="rt-scatter" class="scatter" aria-describedby="rt-chart-note"></div>
      <figcaption id="rt-chart-note" class="muted small"><t>כל נקודה היא מודל: נמוך ושמאלי יותר הוא מדויק יותר ומהיר יותר. הקו המקווקו מחבר את המודלים שאין טובים מהם בשני המדדים. מוצגים המודלים שעוברים את הסינון ב<a href="#board">טבלה</a>.</t></figcaption>
    </figure>
    <div class="table-wrap" tabindex="0" role="region" aria-label="<t>זמני תגובה בזמן אמת</t>"><table id="rt-table">
      <thead>
        <tr><th scope="col" rowspan="2" class="name"><t>מודל</t></th><th scope="colgroup" colspan="2" class="ds"><t>תמלול ראשוני</t></th>
        <th scope="colgroup" colspan="2" class="ds"><t>תמלול ראשון שאינו משתנה</t></th><th scope="colgroup" colspan="2" class="ds"><t>השלמת התמלול</t></th>
        <th scope="col" rowspan="2" class="ds"><t>$/שעת הקלטה</t></th></tr>
        <tr>{pair * 3}</tr>
      </thead>
      {"".join(bodies)}
    </table></div>
    <dl class="rt-notes">
      <div><dt><t>תמלול ראשוני</t></dt><dd><t>מתחילת הדיבור עד הטקסט הראשון, גם אם ישתנה. בקטעים של 10 שניות ומעלה.</t></dd></div>
      <div><dt><t>תמלול ראשון שאינו משתנה</t></dt><dd><t>מתחילת הדיבור עד המקטע הראשון שהמודל מסמן כסופי. בקטעים של 10 שניות ומעלה; תלוי באופן שבו כל ספק מחלק את הדיבור.</t></dd></div>
      <div><dt><t>השלמת התמלול</t></dt><dd><t>מסוף ההקלטה עד התמלול המלא, בקבוצה הגדולה במערך: קטעים קצרים מ-10 שניות או ארוכים מהן.</t></dd></div>
    </dl>
  </section>""")


def speed_text(rtf: float) -> str:
    """How many times faster than real time, e.g. 227× or 7.6×."""
    x = 1 / rtf
    return f"{x:.0f}×" if x >= 10 else f"{x:.1f}×"


def hour_text(rtf: float) -> str:
    """How long an hour of audio takes at this speed."""
    total = round(rtf * 3600)
    if total < 60:
        return tr("{n} שניות", n=max(total, 1))
    return tr("{t} דקות", t=f"{total // 60}:{total % 60:02d}")


def render_gpu(rows: list[dict]) -> str:
    """Speed and memory of the models run on a GPU by scripts/gpu_eval.py, fastest first."""
    rows = sorted((r for r in rows if r.get("gpu") and not r["superseded"]), key=lambda r: r["gpu"]["rtf"])
    if not rows:
        return ""
    gpus = sorted({r["gpu"]["gpu"] for r in rows})
    lines = []
    for r in rows:
        g = r["gpu"]
        memory = g.get("peak_gpu_memory_mb")
        batch = g.get("batch_size")
        lines.append(
            f'<tr><th scope="row" class="name"><bdi>{e(r["name"])}</bdi></th>'
            f'<td class="num"><bdi>{speed_text(g["rtf"])}</bdi></td>'
            f'<td class="num">{hour_text(g["rtf"])}</td>'
            f'<td class="num">{"—" if memory is None else f"{memory / 1024:.1f}"}</td>'
            f'<td class="num">{"—" if batch is None else batch}</td>'
            + (f'<td class="gpu-name"><bdi>{e(g["gpu"])}</bdi></td>' if len(gpus) > 1 else "")
            + f'<td class="num">{pct(r["avg"])}</td></tr>'
        )
    where = (
        tr("כולם על {gpu} אחד.", gpu=f"<bdi>{e(gpus[0])}</bdi>")
        if len(gpus) == 1
        else tr("המודלים נבדקו על כרטיסי מסך שונים, ולכן ההשוואה ביניהם אינה מדויקת.")
    )
    gpu_head = f'<th scope="col" class="ds">{tr("כרטיס מסך")}</th>' if len(gpus) > 1 else ""
    return translate_template(f"""<section id="gpu" class="block wide">
    <h2><t>מהירות על כרטיס מסך</t></h2>
    <p class="muted"><t>מהירות התמלול של המודלים הפתוחים על כרטיס מסך (GPU), על פני כל מערכי הבדיקה.</t> {where}</p>
    <div class="table-wrap" tabindex="0" role="region" aria-label="<t>מהירות על כרטיס מסך</t>"><table id="gpu-table">
      <thead>
        <tr><th scope="col" class="name"><t>מודל</t></th><th scope="col" class="ds"><t>מהירות</t></th>
        <th scope="col" class="ds"><t>זמן לשעת הקלטה</t></th><th scope="col" class="ds"><t>זיכרון בשיא (GB)</t></th>
        <th scope="col" class="ds"><t>קטעים במקביל</t></th>{gpu_head}<th scope="col" class="ds"><t>WER ממוצע</t></th></tr>
      </thead>
      <tbody>{"".join(lines)}</tbody>
    </table></div>
    <dl class="rt-notes">
      <div><dt><t>מהירות</t></dt><dd><t>פי כמה התמלול מהיר מאורך ההקלטה: ב-100× שעת הקלטה מתומללת ב-36 שניות, בלי זמן הטעינה.</t></dd></div>
      <div><dt><t>קטעים במקביל</t></dt><dd><t>כמה קטעים תומללו יחד. יותר קטעים יחד מהיר יותר, ולכן ההשוואה בין מספרים שונים אינה מדויקת.</t></dd></div>
      <div><dt><t>זיכרון בשיא</t></dt><dd><t>הזיכרון המרבי בכרטיס המסך במהלך הבדיקה. גדל עם מספר הקטעים במקביל, ולכן אינו המינימום הנדרש.</t></dd></div>
    </dl>
  </section>""")


def render_slices(columns: list[dict], rows: list[dict]) -> str:
    parts = []
    for col in columns:
        names = []
        for row in rows:
            for name in row["scores"].get(col["label"], {}).get("slices") or {}:
                if name not in names:
                    names.append(name)
        if not names:
            continue
        # Slice names are data (summary.json), not page text: Hebrew ones stay Hebrew on the English page.
        head = "".join(f'<th scope="col" class="ds"{hebrew_lang(n)}>{e(n)}</th>' for n in names)
        body = []
        for row in rows:
            slices = row["scores"].get(col["label"], {}).get("slices")
            if not slices:
                continue
            cells = "".join(f'<td class="num">{pct(slices[n]["wer"]) if n in slices else "—"}</td>' for n in names)
            body.append(
                f'<tr data-cat="{row["category"]}" data-mode="{mode_key(row)}"><th scope="row" class="name"><span dir="auto">{e(row["name"])}</span></th>{cells}</tr>'
            )
        parts.append(
            f'<h3>{e(col["name"])}</h3><div class="table-wrap"><table class="slices">'
            f'<thead><tr><th scope="col" class="name">{tr("מודל")}</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
        )
    if not parts:
        return ""
    return (
        f'<section id="slices" class="block"><h2>{tr("פילוחים")}</h2>'
        f'<p class="muted">{tr("שיעור השגיאות לפי קבוצות בתוך כל מערך בדיקה.")}</p>' + "".join(parts) + "</section>"
    )


def match_outputs(sample: dict, rows: list[dict], order: dict[str, int] | None = None) -> list[tuple[dict, dict]]:
    """(output, row) for the runs the table shows, in `order` (run key -> place; table order by default). Model ids
    repeat (batch and real-time, reruns), so an output is matched by its run; by model only if it names no run. Old
    versions are left out."""
    by_key = {r["key"]: r for r in rows}
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], r)
    pairs = []
    for out in sample["outputs"]:
        if out.get("run") is None:
            row = by_model.get(out.get("model"))
        else:  # of an audio LLM's prompts, only the one in the table
            row = by_key.get(out["run"])
        if row and not row["superseded"]:
            pairs.append((out, row))
    if order is None:
        order = {r["key"]: i for i, r in enumerate(rows)}
    end = len(order)
    return sorted(pairs, key=lambda p: order.get(p[1]["key"], end))


def ranking_places(rows: list[dict], labels: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    """Places in the ranking section's two lists (batch and real-time, each from 0), and in one rating of all the
    current models: run key -> place. The examples use them, so their labels agree with the ranking."""
    current = [r for r in rows if not r["superseded"]]
    by_mode = {}
    for live in (False, True):
        items = elo_ratings([r for r in current if (r["mode"] == "realtime") == live], labels)["items"]
        by_mode.update({it["row"]["key"]: n for n, it in enumerate(items)})
    overall = {it["row"]["key"]: n for n, it in enumerate(elo_ratings(current, labels)["items"])}
    return by_mode, overall


def featured(pairs: list[tuple[dict, dict]], by_mode: dict[str, int], overall: dict[str, int]) -> dict[int, str]:
    """Which outputs to show first, by the ranking and not by how they did on the clip: index in pairs -> why."""
    picks = {}
    for why, live, test in (
        (tr("המודל המסחרי המוביל"), False, lambda r: r["category"] == "commercial"),
        (tr("המודל הפתוח המוביל"), False, lambda r: r["category"] == "open"),
        (tr("המוביל בתמלול בזמן אמת"), True, lambda r: True),
    ):
        fits = [i for i, (_, r) in enumerate(pairs) if r["key"] in by_mode and (r["mode"] == "realtime") == live and test(r)]
        if fits:
            picks.setdefault(min(fits, key=lambda i: by_mode[pairs[i][1]["key"]]), why)
    ranked = sorted((i for i, (_, r) in enumerate(pairs) if r["key"] in overall), key=lambda i: overall[pairs[i][1]["key"]])
    if ranked:
        picks.setdefault(ranked[len(ranked) // 2], tr("אמצע הדירוג"))
        picks.setdefault(ranked[-1], tr("תחתית הדירוג"))
    return dict(sorted(picks.items()))


def render_samples(samples: list[dict], rows: list[dict], columns: list[dict]) -> str:
    if not samples:
        return ""
    names = {c["label"]: c["name"] for c in columns}
    by_mode, overall = ranking_places(rows, [c["label"] for c in columns if c["status"] == "active"])
    parts = []
    for sample in samples:
        audio = ""
        if sample.get("audio"):
            src = sample["audio"] if sample["audio"].startswith("https://") else f"samples/{sample['audio']}"
            audio = (
                f'<audio controls preload="none" src="{e(src)}"></audio>'
                f'<p class="muted small credit">{e(sample["audio_license"])}</p>'
            )
        n_ref = max(len(sample["reference"].split()), 1)
        pairs = match_outputs(sample, rows, overall)
        picks = featured(pairs, by_mode, overall)

        def item(i: int, why: str = "") -> str:
            out, row = pairs[i]
            marked, errors = word_diff(sample["reference"], out.get("text") or "")
            count = tr("בלי שגיאות") if not errors else tr("שגיאה אחת") if errors == 1 else tr("{n} שגיאות", n=errors)
            why = f'<span class="why">{why}</span>' if why else ""
            return (
                f'<li data-run="{e(row["key"])}" data-name="{e(row["name"])}" data-errors="{errors}" data-order="{i}">'
                f'<div class="out-head"><span><bdi>{e(row["name"])}</bdi>{why}</span>'
                f'<span class="muted small">{count}</span></div>'
                f'<p class="out-text" dir="rtl" lang="he">{marked or tr("(לא הוחזר טקסט)")}</p></li>'
            )

        shown = "".join(item(i, why) for i, why in picks.items())
        rest = [i for i in range(len(pairs)) if i not in picks]
        if not shown:
            shown, rest = "".join(item(i) for i in rest), []
        more = (
            f'<details class="more"><summary>{tr("הצגת {n} תמלולים נוספים", n=len(rest))}</summary><ol class="outputs">{"".join(item(i) for i in rest)}</ol></details>'
            if rest
            else ""
        )
        parts.append(
            f'<article class="sample"><h3>{e(sample["title"])}</h3>'
            f'<p class="muted small">{e(names.get(sample["dataset"], sample["dataset"]))}'
            f'{" · " + tr("קטע {n}", n=e(str(sample["clip_id"]))) if sample.get("clip_id") is not None else ""} · {tr("{n} מילים", n=n_ref)}</p>{audio}'
            f'<p class="ref-label">{tr("תמלול ידני")}</p><p class="ref" dir="rtl" lang="he">{e(sample["reference"])}</p>'
            f'<ol class="outputs">{shown}</ol>{more}</article>'
        )
    return (
        f'<section id="samples" class="block"><h2>{tr("דוגמאות תמלול")}</h2>'
        f'<p class="muted">{tr("האזינו והשוו בין התמלולים. השגיאות מסומנות ביחס לתמלול הידני.")}</p>'
        f'<p class="muted small diff-key"><mark>{tr("מילה שהוחלפה")}</mark> · <ins>{tr("מילה שנוספה")}</ins> · <del>{tr("מילה שהושמטה")}</del></p>'
        f'<div id="sample-list">{"".join(parts)}</div>'
        f'<p class="muted small">{tr("WER סופר גם הבדלי כתיב שאינם משנים את המשמעות, ולכן אינו מעיד בהכרח על חומרת השגיאות.")}</p></section>'
    )


def duration(hours: float) -> str:
    """Audio length in words a reader takes in at once: minutes under an hour, hours from there."""
    if hours < 1:
        return tr("כ-{n} דקות", n=round(hours * 60))
    return tr("כשעה") if hours == 1 else tr("{n} שעות", n=f"{hours:g}")


def render_sets(columns: list[dict]) -> str:
    items = []
    for col in columns:
        # url is for a set whose Hugging Face copy is private: readers could not open that link.
        href, text = (col["url"], tr("לאתר המקור")) if col["url"] else (f'https://huggingface.co/datasets/{col["hf_id"]}', "Hugging Face")
        link = f'<a href="{e(href)}">{text}</a>' if col["url"] or col["hf_id"] else ""
        hours = tr("משך: {d}", d=duration(col["hours"])) if col["hours"] else ""
        credit = tr("מקור: {c}", c=e(col["credit_he"])) if col["credit_he"] else ""
        foot = " · ".join(f'<bdi dir="{"rtl" if LANG == "he" else "ltr"}">{x}</bdi>' for x in (hours, credit, link) if x)
        items.append(
            f'<li><strong>{e(col["name"])}</strong><p>{e(col["domain_he"] or "")}</p><p class="muted small">{foot}</p></li>'
        )
    return "\n".join(items)


def fmt_date(value: str | None) -> str:
    if not value:
        return "—"
    try:
        when = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return when.strftime("%d.%m.%Y") if LANG == "he" else f"{when.day} {when:%B %Y}"
    except ValueError:
        return value


def chart_data(data: dict) -> dict:
    """The fields the chart and the filters need, embedded in the page as JSON."""
    rows = []
    columns = [c for c in data["columns"] if c["status"] == "active"]
    # One rating of every current model, batch and real-time together, for the dot plot's default order.
    rated = elo_ratings([r for r in data["rows"] if not r["superseded"]], [c["label"] for c in columns])
    elo_of = {it["row"]["key"]: it["elo"] for it in rated["items"]}
    for row in data["rows"]:
        if row["superseded"]:
            continue
        timing = {}
        for label, t in (row["timing"] or {}).items():
            timing[label] = {
                "first_final": (t.get("speech_to_first_final_s") or {}).get("median"),
                "finalize": (t.get("finalize_latency_short_s") or {}).get("median"),
            }
        rows.append(
            {
                "name": row["name"],
                "category": row["category"],
                "mode": mode_key(row),
                "avg": row["avg"],
                "elo": round(elo_of[row["key"]], 1) if row["key"] in elo_of else None,
                "wer": {c["label"]: row["scores"][c["label"]]["wer"] for c in columns if c["label"] in row["scores"]},
                "usd_per_hour": row["usd_per_hour"],
                "timing": timing,
            }
        )
    return {
        "columns": [{"label": c["label"], "name": c["name"]} for c in columns],
        "rows": rows,
    }


def json_for_script(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


CODE_URL = "https://github.com/ivrit-ai/hebrew-asr-bench"


def page_path(section: str, lang: str) -> str:
    """Address of a page from the site root, as a folder: "" and "en/" for speech, "ocr/" and "en/ocr/" for OCR."""
    return ("" if lang == "he" else f"{lang}/") + section


def page_frame(section: str, sections: tuple[str, ...], base_url: str, nav: str, code_url: str, demo: bool) -> dict[str, str]:
    """The placeholders every page shares: its addresses in both languages, the header and the footer. Links are written
    from the site root; under() makes them relative to the page."""
    other = "en" if LANG == "he" else "he"
    switch = (
        f'<a class="lang-switch" href="{page_path(section, "en")}" hreflang="en" lang="en" data-lang="en">English</a>'
        if other == "en"
        else f'<a class="lang-switch" href="{page_path(section, "he")}" hreflang="he" lang="he" dir="rtl" data-lang="he">עברית</a>'
    )
    boards = ""
    if len(sections) > 1:
        links = "".join(
            f'<a href="{page_path(s, LANG)}"{" aria-current=" + chr(34) + "page" + chr(34) if s == section else ""}>{name}</a>'
            for s, name in (("", tr("תמלול")), ("ocr/", tr("כתב יד")))
            if s in sections
        )
        boards = f'<nav class="board-switch" aria-label="{tr("בחירת דירוג")}">{links}</nav>'
    parts = {name: translate_template((SITE / f"{name}.html").read_text(encoding="utf-8")) for name in ("header", "footer")}
    inner = {
        "{{NAV}}": translate_template(nav),
        "    {{BOARD_SWITCH}}\n": f"    {boards}\n" if boards else "",
        "{{LANG_SWITCH}}": switch,
        "{{CODE_URL}}": e(code_url),
    }
    for key, value in inner.items():
        parts = {name: part.replace(key, value) for name, part in parts.items()}
    return {
        "{{HEADER}}\n": parts["header"],
        "{{FOOTER}}\n": parts["footer"],
        "{{URL_HE}}": e(f"{base_url}/{page_path(section, 'he')}"),
        "{{URL_EN}}": e(f"{base_url}/{page_path(section, 'en')}"),
        "{{BASE_URL}}": e(base_url),
        "{{PAGE_URL}}": e(f"{base_url}/{page_path(section, LANG)}"),
        "{{LANG}}": "he-IL" if LANG == "he" else LANG,
        "{{DIR}}": "rtl" if LANG == "he" else "ltr",
        "{{OG_LOCALE}}": "he_IL" if LANG == "he" else "en_US",
        "{{LANG_SCRIPT}}": lang_script(section),
        "{{DEMO_BANNER}}": (
            f'<p class="demo-banner" role="note">{tr("תצוגה מקדימה עם נתוני דוגמה. המספרים כאן אינם תוצאות אמיתיות.")}</p>'
            if demo
            else ""
        ),
    }


def fill(template: str, replacements: dict[str, str]) -> str:
    page = template
    for key, value in replacements.items():
        page = page.replace(key, value)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", page)
    if leftover:
        raise BuildError(f"template placeholders left unfilled: {leftover}")
    return page


def render_page(
    template: str, data: dict, samples: list[dict], base_url: str, built_at: str, demo: bool = False,
    sections: tuple[str, ...] = ("",),
) -> str:
    # Archived runs (old checkpoints) are only in the JSON and CSV files.
    data = {
        **data,
        "columns": [localize_column(c) for c in data["columns"]],
        "rows": [localize_row(r) for r in data["rows"] if not r.get("archived")],
    }
    samples = [localize_sample(s) for s in samples]
    columns, rows = data["columns"], data["rows"]
    template = translate_template(template)
    page_url = f"{base_url}/{page_path('', LANG)}"
    shown = [c for c in columns if c["status"] == "active"]
    categories = {k: v for k, v in CATEGORIES.items() if any(r["category"] == k for r in rows)}
    jsonld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Hebrew ASR and speech-to-text (STT) leaderboard (ivrit.ai)",
        "description": (
            "Word error rate of open and commercial Hebrew ASR (automatic speech recognition) and speech-to-text (STT)"
            " models transcribing public Hebrew test sets, with price and latency."
        ),
        "keywords": [
            "Hebrew ASR",
            "Hebrew speech-to-text",
            "Hebrew STT",
            "Hebrew speech recognition",
            "Hebrew transcription",
            "word error rate",
        ],
        "url": page_url,
        "inLanguage": LANG,
        "creator": {"@type": "Organization", "name": "ivrit.ai", "url": "https://www.ivrit.ai/"},
        "isBasedOn": "https://github.com/ivrit-ai/hebrew-asr-bench",
        "dateModified": built_at[:10],
        "distribution": [
            {
                "@type": "DataDownload",
                "encodingFormat": "application/json",
                "contentUrl": base_url + "/leaderboard.json",
            },
            {"@type": "DataDownload", "encodingFormat": "text/csv", "contentUrl": base_url + "/leaderboard.csv"},
        ],
    }
    nav = (SITE / "nav.html").read_text(encoding="utf-8")
    replacements = {
        **page_frame("", sections, base_url, nav, CODE_URL, demo),
        "{{RANKING}}": render_ranking(rows, shown),
        "{{REALTIME}}": render_realtime(columns, rows),
        "{{GPU}}": render_gpu(rows),
        "{{HEAD_COLS}}": render_head(shown),
        "{{ROWS}}": render_rows(shown, rows)
        or f'<tr><td colspan="{len(shown) + 6}" class="empty">{tr("אין עדיין תוצאות.")}</td></tr>',
        "{{SETS}}": render_sets(shown),
        "{{DOWNLOADS}}": render_downloads(columns, rows),
        "{{NOTES}}": render_notes(shown, rows),
        "{{SLICES}}": render_slices(shown, [r for r in rows if not r["superseded"]]),
        "{{SAMPLES}}": render_samples(samples, rows, columns),
        "{{CATEGORY_FILTER}}": render_filter("category", "סוג המודל", categories),
        "{{MODE_FILTER}}": render_filter("mode", "אופן התמלול", MODES),
        "{{N_MODELS}}": str(sum(1 for r in rows if not r["superseded"])),
        "{{N_SETS}}": str(len(shown)),
        "{{UPDATED}}": fmt_date(data["summary_generated_at"]),
        "{{PRICING_DATE}}": fmt_date(data["pricing_retrieved"]),
        "{{OG_IMAGE}}": "og.png" if LANG == "he" else f"og_{LANG}.png",
        "{{STRINGS}}": json_for_script(script_strings()),
        "{{JSONLD}}": json_for_script(jsonld),
        "{{DATA}}": json_for_script(chart_data(data)),
    }
    return fill(template, replacements)


def render_ocr(data: dict, samples: list[dict], base_url: str, demo: bool, sections: tuple[str, ...]) -> str:
    ui = SimpleNamespace(
        lang=LANG, tr=tr, loc=loc, e=e, pct=pct, fmt_date=fmt_date, word_diff=word_diff, fill=fill,
        json_for_script=json_for_script, translate_template=translate_template,
    )
    template = (SITE / "ocr.html").read_text(encoding="utf-8")
    nav = (SITE / "nav_ocr.html").read_text(encoding="utf-8")
    return ocr_page.render(ui, template, nav, data, samples, base_url,
                           lambda nav, code_url: page_frame("ocr/", sections, base_url, nav, code_url, demo))


def lang_script(section: str = "") -> str:
    """A chosen language sticks (the switch saves it). On the Hebrew page, a first visit from a browser that asks for
    no Hebrew goes to the English page; crawlers stay, since both pages list each other as alternates."""
    remember = (
        "document.addEventListener('click',function(e){var a=e.target.closest&&e.target.closest('a[data-lang]');"
        "if(a)try{localStorage.setItem('lang',a.dataset.lang)}catch(x){}});"
    )
    if LANG != "he":
        return remember
    english = "../" * section.count("/") + page_path(section, "en")
    return remember + (
        "try{var l=localStorage.getItem('lang'),n=navigator.languages||[navigator.language||''];"
        "if(!l&&!/bot|crawl|spider|slurp|preview/i.test(navigator.userAgent)"
        "&&!n.some(function(x){return /^he|^iw/i.test(x)}))location.replace('" + english + "'+location.hash)}catch(x){}"
    )


# Links to the site's own files and pages, written from the site root.
ROOT_LINK = re.compile(r'\b(href|src)="(?!https?:|mailto:|#)([^"]*)"')


def under(page: str, folder: str) -> str:
    """Make a page's links relative to its folder: "en/ocr/" is two levels down, so "assets/x" becomes "../../assets/x"."""
    prefix = "../" * folder.count("/")
    return ROOT_LINK.sub(lambda m: f'{m.group(1)}="{prefix + m.group(2) or "./"}"', page)


def machine_outputs(data: dict, built_at: str, base_url: str) -> tuple[str, str, str]:
    columns, rows = data["columns"], data["rows"]
    public_rows = [
        {
            "model": r["model"],
            "name": r["name"],
            "engine": r["engine"],
            "category": r["category"],
            "mode": r["mode"],
            "superseded": r["superseded"],
            "archived": r.get("archived", False),
            "prompt": r["prompt"],
            "wer_mean_by_prompt": r["prompt_means"],
            "wer": {label: s["wer"] for label, s in r["scores"].items()},
            "ci95": {label: s["ci95"] for label, s in r["scores"].items() if s.get("ci95")},
            "wer_mean_over_active_sets": r["avg"],
            "usd_per_audio_hour": r["usd_per_hour"],
            "price_source": r["price_source"],
            "gpu": r["gpu"],
        }
        for r in rows
    ]
    as_json = json.dumps(
        {
            "built_at": built_at,
            "results_generated_at": data["summary_generated_at"],
            "metric": "WER (fraction, lower is better)",
            "normalizer_sha": data["normalizer_sha"],
            "pricing_retrieved": data["pricing_retrieved"],
            "datasets": columns,
            "models": public_rows,
        },
        ensure_ascii=False,
        indent=2,
    )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["model", "name", "engine", "category", "mode", *[c["label"] for c in columns], "mean", "usd_per_audio_hour", "superseded", "archived"]
    )
    for r in rows:
        writer.writerow(
            [r["model"], r["name"], r["engine"], r["category"], r["mode"]]
            + [f'{r["scores"][c["label"]]["wer"]:.4f}' if c["label"] in r["scores"] else "" for c in columns]
            + [
                f'{r["avg"]:.4f}' if r["avg"] is not None else "",
                r["usd_per_hour"] if r["usd_per_hour"] is not None else "",
                str(r["superseded"]).lower(),
                str(r.get("archived", False)).lower(),
            ]
        )

    active = [c for c in columns if c["status"] == "active"]
    lines = [
        "# Hebrew ASR and speech-to-text (STT) leaderboard (ivrit.ai)",
        "",
        "> Word error rate (WER, lower is better) of Hebrew ASR and speech-to-text (STT) models transcribing public Hebrew",
        "> test sets, with price per hour of audio and real-time latency.",
        f"> Results generated {data['summary_generated_at'] or 'n/a'}; normalizer {data['normalizer_sha'] or 'n/a'}.",
        "",
        f"- [Leaderboard page, English]({base_url}/en/)",
        f"- [Leaderboard page, Hebrew]({base_url}/)",
        f"- [Full table as JSON]({base_url}/leaderboard.json)",
        f"- [Full table as CSV]({base_url}/leaderboard.csv)",
        "- [Benchmark code](https://github.com/ivrit-ai/hebrew-asr-bench)",
        "",
        "## Ranking by mean WER over " + ", ".join(c["name"] for c in active),
        "",
    ]
    ranked = [r for r in rows if r["avg"] is not None and not r["superseded"] and not r.get("archived")]
    for i, r in enumerate(ranked, 1):
        lines.append(f"{i}. {r['name']} ({r['category']}, {r['mode']}): {r['avg'] * 100:.1f}%")
    if not ranked:
        lines.append("No model has results on every active set yet; see the JSON for per-set numbers.")
    return as_json + "\n", buf.getvalue(), "\n".join(lines) + "\n"


# Where the per-clip transcriptions are published; the downloads section links there once this is set.
PREDICTIONS_URL = "https://huggingface.co/datasets/ivrit-ai/hebrew-asr-bench-results"


def _csv(header: list[str], lines: list[list]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(lines)
    return buf.getvalue()


def _ci(score: dict) -> tuple:
    ci = score.get("ci95") or [None, None]
    return tuple("" if v is None else f"{v:.4f}" for v in ci)


def split_files(data: dict) -> dict[str, str]:
    """results/by-set/<set>.csv|json (every model on one set) and results/by-model/<run>.csv|json (one model on every
    set), from the same rows as leaderboard.csv. Paths relative to the site root."""
    columns, rows = data["columns"], data["rows"]
    files = {}
    model_fields = ["model", "name", "engine", "category", "mode", "superseded", "archived"]
    for col in columns:
        label = col["label"]
        have = sorted((r for r in rows if label in r["scores"]), key=lambda r: r["scores"][label]["wer"])
        results = [
            {
                **{k: r.get(k, False) for k in model_fields},
                "wer": r["scores"][label]["wer"],
                "ci95": r["scores"][label].get("ci95"),
                "clips": r["scores"][label].get("n_utterances"),
            }
            for r in have
        ]
        files[f"results/by-set/{label}.json"] = json.dumps(
            {"dataset": {k: col[k] for k in ("label", "name", "hf_id", "url", "status")}, "metric": "WER (fraction)",
             "results": results}, ensure_ascii=False, indent=2) + "\n"
        files[f"results/by-set/{label}.csv"] = _csv(
            ["model", "name", "engine", "category", "mode", "wer", "ci95_low", "ci95_high", "clips", "superseded", "archived"],
            [[r["model"], r["name"], r["engine"], r["category"], r["mode"], f'{r["scores"][label]["wer"]:.4f}',
              *_ci(r["scores"][label]), r["scores"][label].get("n_utterances") or "",
              str(r["superseded"]).lower(), str(r.get("archived", False)).lower()] for r in have],
        )
    names = {c["label"]: c for c in columns}
    for r in rows:
        order = [c["label"] for c in columns if c["label"] in r["scores"]]
        results = [
            {"dataset": label, "dataset_name": names[label]["name"], "status": names[label]["status"],
             "wer": r["scores"][label]["wer"], "ci95": r["scores"][label].get("ci95"),
             "clips": r["scores"][label].get("n_utterances"), "dataset_revision": r["scores"][label].get("revision")}
            for label in order
        ]
        files[f"results/by-model/{r['key']}.json"] = json.dumps(
            {"model": {k: r.get(k, False) for k in model_fields}, "wer_mean_over_active_sets": r["avg"],
             "metric": "WER (fraction)", "results": results}, ensure_ascii=False, indent=2) + "\n"
        files[f"results/by-model/{r['key']}.csv"] = _csv(
            ["dataset", "dataset_name", "status", "wer", "ci95_low", "ci95_high", "clips", "dataset_revision"],
            [[label, names[label]["name"], names[label]["status"], f'{r["scores"][label]["wer"]:.4f}',
              *_ci(r["scores"][label]), r["scores"][label].get("n_utterances") or "",
              r["scores"][label].get("revision") or ""] for label in order],
        )
    return files


def render_downloads(columns: list[dict], rows: list[dict]) -> str:
    """One place with every file: the full table, one file per test set, one per model, and the per-clip outputs."""
    def pair(path: str) -> str:
        return f'<a href="{path}.csv" download>CSV</a> · <a href="{path}.json" download>JSON</a>'

    sets = "".join(
        f'<li><bdi>{e(c["name"])}</bdi>{" " + tr("(גרסה קודמת)") if c["status"] == "legacy" else ""}: {pair("results/by-set/" + c["label"])}</li>'
        for c in sorted(columns, key=lambda c: c["status"] != "active")
    )
    current = [r for r in rows if not r["superseded"]] + [r for r in rows if r["superseded"]]
    models = "".join(
        f'<li><bdi>{e(r["name"])}</bdi>: {pair("results/by-model/" + r["key"])}</li>' for r in current
    )
    predictions = (
        tr('<a href="{url}">ב-Hugging Face</a>, לפי מודל ולפי מערך בדיקה.', url=e(PREDICTIONS_URL))
        if PREDICTIONS_URL
        else tr("יפורסמו בקרוב ב-Hugging Face, לפי מודל ולפי מערך בדיקה.")
    )
    return translate_template(f"""<section id="downloads" class="block wide">
    <h2><t>הורדת התוצאות</t></h2>
    <p class="muted"><t>כל הקבצים ב-CSV וב-JSON. שיעור השגיאות בהם הוא שבר: 0.052 הוא 5.2%.</t></p>
    <dl class="downloads">
      <div><dt><t>כל התוצאות</t></dt><dd><t>מודל בכל שורה, מערך בדיקה בכל עמודה, עם ממוצע ומחיר. כולל גרסאות קודמות של מודלים ומערכים, שאינן בממוצע ובדירוג:</t> {pair("leaderboard")}</dd></div>
      <div><dt><t>לפי מערך בדיקה</t></dt><dd><t>כל המודלים במערך אחד, עם רווח סמך ומספר קטעים.</t><details><summary>{tr("{n} מערכים", n=len(columns))}</summary><ul>{sets}</ul></details></dd></div>
      <div><dt><t>לפי מודל</t></dt><dd><t>מודל אחד בכל המערכים, עם רווח סמך ומספר קטעים.</t><details><summary>{tr("{n} מודלים", n=len(current))}</summary><ul>{models}</ul></details></dd></div>
      <div><dt><t>תמלול לכל קטע</t></dt><dd><t>התמלול הידני ותמלול המודל לכל הקלטה, עם שיעור השגיאות:</t> {predictions}</dd></div>
    </dl>
  </section>""")


def crawler_files(base_url: str, languages: tuple[str, ...], sections: tuple[str, ...] = ("",)) -> dict[str, str]:
    """robots.txt, which allows everything and points to the sitemap, and sitemap.xml with one address per page."""
    urls = [f"{base_url}/{page_path(section, lang)}" for section in sections for lang in languages]
    return {
        "robots.txt": f"User-agent: *\nAllow: /\n\nSitemap: {base_url}/sitemap.xml\n",
        "sitemap.xml": '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"  <url><loc>{e(url)}</loc></url>\n" for url in urls)
        + "</urlset>\n",
    }


def versioned_assets(page: str) -> str:
    """Add ?v=<hash of the file> to every link to a file in assets/, so a browser fetches it again when it changes
    rather than running a cached copy against the new page."""

    def version(m: re.Match) -> str:
        path = SITE / m.group(2)
        if not path.is_file():
            return m.group(0)
        return f'{m.group(1)}="{m.group(2)}?v={hashlib.sha256(path.read_bytes()).hexdigest()[:10]}"'

    return re.sub(r'\b(href|src)="(assets/[^"?#]+)"', version, page)


def build(
    summary_path: Path,
    out: Path,
    base_url: str,
    cname: str | None,
    pricing_path: Path,
    datasets_path: Path,
    samples_dir: Path,
    demo: bool = False,
    notes_path: Path = SITE / "notes.yaml",
    strings_path: Path = STRINGS_PATH,
    languages: tuple[str, ...] = LANGUAGES,
    ocr_summary: Path = OCR_SUMMARY,
) -> dict:
    if not summary_path.exists():
        raise BuildError(f"{summary_path} not found; run summarize.py first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = collect(summary, load_yaml(datasets_path), load_yaml(pricing_path), load_yaml(notes_path))
    samples = load_samples(samples_dir, data["rows"]) if samples_dir.exists() else []
    built_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    base_url = base_url.rstrip("/")

    ocr = ocr_page.load(ocr_summary, BuildError) if ocr_summary.exists() else None
    ocr_samples = ocr_page.load_samples(samples_dir / "ocr", ocr, BuildError) if ocr else []
    sections = ("", "ocr/") if ocr else ("",)

    template = (SITE / "template.html").read_text(encoding="utf-8")
    translations = load_strings(strings_path)
    pages = {}
    for lang in languages:
        set_lang(lang, translations)
        rendered = {"": render_page(template, data, samples, base_url, built_at, demo, sections)}
        if ocr:
            rendered["ocr/"] = render_ocr(ocr, ocr_samples, base_url, demo, sections)
        if MISSING:
            missing = list(dict.fromkeys(MISSING))
            set_lang("he")
            raise BuildError(f"{len(missing)} texts have no {lang} version:\n" + "\n".join(missing))
        for section, page in rendered.items():
            folder = page_path(section, lang)
            pages[folder] = under(versioned_assets(page), folder)
    set_lang("he")

    # Old files go, their folders stay: in a synced folder (Dropbox on Windows) deleting a folder often fails as "in use".
    for old in out.rglob("*"):
        if old.is_file():
            old.unlink()
    shutil.copytree(SITE / "assets", out / "assets", dirs_exist_ok=True)
    for folder, page in pages.items():
        path = out / f"{folder}index.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
    as_json, as_csv, llms = machine_outputs(data, built_at, base_url)
    (out / "leaderboard.json").write_text(as_json, encoding="utf-8")
    (out / "leaderboard.csv").write_text(as_csv, encoding="utf-8")
    if ocr:
        (out / "ocr" / "samples").mkdir(parents=True, exist_ok=True)
        ocr_json, ocr_csv = ocr_page.machine_outputs(ocr)
        (out / "ocr" / "leaderboard.json").write_text(ocr_json, encoding="utf-8")
        (out / "ocr" / "leaderboard.csv").write_text(ocr_csv, encoding="utf-8")
        for sample in ocr_samples:
            shutil.copy2(samples_dir / "ocr" / sample["image"], out / "ocr" / "samples" / sample["image"])
        llms += ocr_page.llms_section(ocr, base_url)
    (out / "llms.txt").write_text(llms, encoding="utf-8")
    for name, text in crawler_files(base_url, languages, sections).items():
        (out / name).write_text(text, encoding="utf-8")
    for rel, text in split_files(data).items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for sample in samples:
        audio = sample.get("audio")
        if audio and not audio.startswith("https://"):
            (out / "samples").mkdir(exist_ok=True)
            shutil.copy2(samples_dir / audio, out / "samples" / audio)
    if cname:
        (out / "CNAME").write_text(cname + "\n", encoding="utf-8")
    return {"rows": len(data["rows"]), "columns": len(data["columns"]), "samples": len(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", default=str(ROOT / "results" / "summary.json"))
    parser.add_argument("--pricing", default=str(ROOT / "results" / "pricing.yaml"))
    parser.add_argument("--datasets", default=str(SITE / "datasets.yaml"))
    parser.add_argument("--samples", default=str(SITE / "samples"))
    parser.add_argument("--ocr-summary", default=str(OCR_SUMMARY))
    parser.add_argument("--out", default=str(SITE / "dist"))
    parser.add_argument("--base-url", default="https://leaderboard.ivrit.ai")
    parser.add_argument(
        "--cname", default=None, help="Write a CNAME file for a custom domain, e.g. leaderboard.ivrit.ai"
    )
    parser.add_argument("--demo", action="store_true", help="Add a banner saying the numbers are example data")
    args = parser.parse_args()
    try:
        stats = build(
            Path(args.summary),
            Path(args.out),
            args.base_url,
            args.cname,
            Path(args.pricing),
            Path(args.datasets),
            Path(args.samples),
            args.demo,
            ocr_summary=Path(args.ocr_summary),
        )
    except BuildError as exc:
        print(f"Build failed:\n{exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Wrote {args.out}: {stats['rows']} models, {stats['columns']} datasets, {stats['samples']} samples")


if __name__ == "__main__":
    main()
