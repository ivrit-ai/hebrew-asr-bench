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

Outputs in --out: index.html, leaderboard.json, leaderboard.csv, llms.txt, the assets, and CNAME if --cname is given.
The page needs no server: sorting, filtering and the chart run in the browser from data embedded in the page.
"""

import argparse
import csv
import datetime as dt
import difflib
import html
import io
import json
import math
import re
import shutil
import sys
from pathlib import Path

import yaml

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
SUPPORTED_SCHEMA = 1
CATEGORIES = {
    "open": "קוד פתוח",
    "commercial": "מסחרי",
    "audio-llm": "מודל שפה",
}
STATUSES = {"active", "legacy"}
MODES = {"batch": "קבצים", "realtime": "זמן אמת"}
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
}
# WER above this is almost certainly a broken run (wrong language, empty output with many insertions).
WER_SANITY_MAX = 5.0


class BuildError(Exception):
    pass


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
    for run in summary.get("runs", []):
        key = (run.get("base_model"), run.get("engine"), run.get("prompt_variant"))
        if key in latest:
            print(f"Warning: {key[0]} ({key[1]}) has several runs; showing the latest", file=sys.stderr)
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
                "mode": mode,
                "prompt": run.get("prompt_variant"),
                "prompt_means": prompt_means,
                "notes": (notes or {}).get(run["run"]) or {},
                "date": run.get("date"),
                "scores": scores,
                "timing": timing or None,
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
            out.append(f'<ins title="מילה עודפת">{e(" ".join(hyp[b0:b1]))}</ins>')
        elif op == "delete":
            errors += a1 - a0
            out.append(f'<del title="מילה חסרה">{e(" ".join(ref[a0:a1]))}</del>')
        else:
            errors += max(a1 - a0, b1 - b0)
            out.append(f'<mark title="במקום: {e(" ".join(ref[a0:a1]))}">{e(" ".join(hyp[b0:b1]))}</mark>')
    return " ".join(out), errors


def short_name(name: str) -> str:
    """Name without the parts the section already says (real-time) or that only matter in the full table."""
    return re.sub(r"\s*\((real-time|streaming|requested as [^)]*)\)", "", name)


def price_text(price: float | None) -> str:
    return "—" if price is None else f"{price:.2f}"


# The two charts at the top show at most this many models each.
RANKING_SIZE = 10


def interval(row: dict) -> tuple[float, float]:
    half = row["avg_half"] or 0
    return max(row["avg"] - half, 0), row["avg"] + half


def ranking_axis(members: list[dict]) -> tuple:
    """Functions that place a WER and an interval on a list's axis, and the HTML of its labels and grid lines."""
    low, high = min(interval(r)[0] for r in members) * 100, max(interval(r)[1] for r in members) * 100
    step = next(t for t in (1, 2, 5, 10, 20, 50, 100) if (high - low) / t <= 7)
    start, end = math.floor(low / step) * step, math.ceil(high / step) * step
    end = max(end, start + step)

    def at(wer: float) -> float:
        return (wer * 100 - start) / (end - start) * 100

    def span(lo: float, hi: float) -> str:
        return f"inset-inline-start:{at(lo):.2f}%;inline-size:{at(hi) - at(lo):.2f}%"

    ticks = range(start, end + 1, step)
    labels = "".join(f'<span style="inset-inline-start:{at(t / 100):.2f}%">{t}%</span>' for t in ticks)
    grid = "".join(f'<i style="inset-inline-start:{at(t / 100):.2f}%"></i>' for t in ticks)
    return at, span, labels, grid


def render_ranking(rows: list[dict]) -> str:
    """Two lists of points with their 95% interval. The axis starts near the lowest value, not at zero, so that the
    differences show; that is fair for points, and would not be for bars."""
    current = [r for r in rows if not r["superseded"]]
    groups = []
    for title, sub, live in (
        ("תמלול קבצים", "מעלים הקלטה ומקבלים תמלול", False),
        ("תמלול בזמן אמת", "הטקסט מופיע תוך כדי דיבור", True),
    ):
        members = [r for r in current if (r["mode"] == "realtime") == live]
        ranked = [r for r in members if r["avg"] is not None][:RANKING_SIZE]
        groups.append((title, sub, live, ranked, [r for r in members if r["avg"] is None]))
    shown = [r for g in groups for r in g[3]]
    if not shown:
        return '<p class="muted">אין עדיין מודל עם תוצאות בכל הסטים.</p>'

    parts = []
    for title, sub, live, members, partial in groups:
        items = []
        # An axis per list: the real-time models are spread much wider, and one axis would squeeze the other list.
        at, span, labels, grid = ranking_axis(members) if members else (None, None, "", "")
        for rank, r in enumerate(members, 1):
            lead = f'<span class="rk-lead" style="{span(*interval(members[0]))}"></span>'
            lo, hi = interval(r)
            ci, around = "", ""
            if r["avg_half"] is not None:
                ci = f'<span class="rk-ci" style="{span(lo, hi)}"></span>'
                around = f"<bdi>{pct(lo)}–{pct(hi)}</bdi>"
            items.append(
                f'<li class="cat-{r["category"]}{" on" if rank == 1 else ""}" data-span="{span(lo, hi)}" title="{e(r["name"])} · {CATEGORIES[r["category"]]}">'
                f'<span class="rk-n">{rank}</span>'
                f'<button type="button" class="rk-name" aria-pressed="{"true" if rank == 1 else "false"}"><bdi>{e(short_name(r["name"]))}</bdi></button>'
                f'<span class="rk-track" aria-hidden="true">{grid}{lead}{ci}'
                f'<span class="rk-dot" style="inset-inline-start:{at(r["avg"]):.2f}%"></span></span>'
                f'<span class="rk-val">{pct(r["avg"])}%</span><span class="rk-range">{around}</span></li>'
            )
        body = (
            f'<div class="rk-head" aria-hidden="true"><span class="rk-axis">{labels}</span>'
            '<span class="rk-val">שגיאות</span><span class="rk-range">טווח 95%</span></div>'
            f'<ol class="rk-list">{"".join(items)}</ol>'
            if items
            else '<p class="muted small">אין עדיין מודל עם תוצאות בכל הסטים.</p>'
        )
        if partial:
            names = ", ".join(f'<bdi>{e(short_name(r["name"]))}</bdi>' for r in partial)
            body += (
                f'<details class="rk-partial small"><summary>{len(partial)} מודלים עוד לא בדירוג</summary>'
                f"<p>חסרות להם תוצאות בחלק מהסטים: {names}. מה שכבר נמדד מופיע בטבלה.</p></details>"
            )
        if live:
            body += '<p class="small"><a href="#realtime">זמני התגובה של המודלים בזמן אמת</a></p>'
        parts.append(f'<div class="rk"><h3>{title}</h3><p class="muted small rk-sub">{sub}</p>{body}</div>')
    legend = "".join(
        f'<li class="cat-{c}"><span class="rk-key"><span class="rk-dot"></span></span>{label}</li>'
        for c, label in CATEGORIES.items()
        if any(r["category"] == c for r in shown)
    )
    return (
        f'<ul class="rk-legend">{legend}<li><span class="rk-key-ci"></span>טווח סביר (95%)</li>'
        f'<li><span class="rk-key-lead"></span>הטווח של המודל המסומן. לחיצה על מודל אחר מסמנת אותו</li></ul><div class="rk-pair">{"".join(parts)}</div>'
    )


def render_head(columns: list[dict]) -> str:
    cells = [
        '<th scope="col" class="rank">#</th>',
        '<th scope="col" class="name">מודל</th>',
        '<th scope="col">סוג</th>',
        '<th scope="col">אופן</th>',
        '<th scope="col" class="ds avg"><button type="button">ממוצע</button></th>',
    ]
    for col in columns:
        title = col["hf_id"] or col["url"] or col["label"]
        sub = f'<span class="th-sub">{e(col["short_he"])}</span>' if col["short_he"] else ""
        cells.append(
            f'<th scope="col" class="ds"><button type="button" title="{e(title)}">{e(col["name"])}</button>{sub}</th>'
        )
    cells.append(
        '<th scope="col" class="ds price"><button type="button" title="מחיר מחירון לשעת אודיו, בדולרים">$ לשעה</button></th>'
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
    """Rows of the main table: current models and active sets only. The JSON and CSV have the rest."""
    rows = [r for r in rows if not r["superseded"]]
    best = {}
    for col in columns:
        values = [r["scores"][col["label"]]["wer"] for r in rows if col["label"] in r["scores"]]
        best[col["label"]] = min(values) if values else None
    best_avg = min((r["avg"] for r in rows if r["avg"] is not None), default=None)

    out = []
    for rank, row in enumerate(rows, 1):
        missing = [c["name"] for c in columns if c["label"] not in row["scores"]]
        mode = mode_key(row)
        prompt = ""
        if row["prompt"]:
            means = " · ".join(f"{PROMPTS.get(k, k)}: {pct(v)}%" for k, v in row["prompt_means"].items())
            prompt = f'<span class="prompt" title="{e(means)}">{e(PROMPTS.get(row["prompt"], row["prompt"]))}</span>'
        if row["avg"] is not None:
            avg = f'<td class="num avg{" best" if row["avg"] == best_avg else ""}" data-v="{num_attr(row["avg"])}">{pct(row["avg"])}</td>'
        else:
            avg = f'<td class="num avg" data-v=""><span class="partial" title="חסר: {e(", ".join(missing))}">חלקי</span></td>'
        price = row["usd_per_hour"]
        cells = [
            f'<td class="rank">{rank if row["avg"] is not None else ""}</td>',
            f'<th scope="row" class="name" title="{e(row["model"])} · {e(row["engine"] or "")}">'
            f'<span class="model-name" dir="auto">{e(short_name(row["name"]))}</span>{prompt}</th>',
            f'<td class="cat cat-{row["category"]}">{CATEGORIES[row["category"]]}</td>',
            f'<td class="mode">{MODES[mode]}</td>',
            avg,
        ]
        for col in columns:
            score = row["scores"].get(col["label"])
            if not score:
                cells.append('<td class="num" data-v="">—</td>')
                continue
            cls = "num best" if score["wer"] == best[col["label"]] else "num"
            title = ""
            if score.get("ci95"):
                lo, hi = score["ci95"]
                title = f"רווח סמך 95%: {pct(lo)}–{pct(hi)} · {score.get('n_utterances') or '?'} קטעים"
            mark = '<a class="note-ref" href="#table-notes" aria-label="הערה">*</a>' if col["label"] in row["notes"] else ""
            cells.append(
                f'<td class="{cls}" style="--tint:{tint(score["wer"], best[col["label"]])}%" '
                f'data-v="{num_attr(score["wer"])}" title="{e(title)}">{pct(score["wer"])}{mark}</td>'
            )
        cells.append(f'<td class="num price" data-v="{num_attr(price)}">{price_text(price)}</td>')
        out.append(f'<tr data-cat="{row["category"]}" data-mode="{mode}">' + "".join(cells) + "</tr>")
    return "\n".join(out)


def render_notes(columns: list[dict], rows: list[dict]) -> str:
    names = {c["label"]: c["name"] for c in columns}
    items = [
        f'<li>* <bdi>{e(row["name"])}</bdi>, {e(names[label])}: {e(text)}</li>'
        for row in rows
        if not row["superseded"]
        for label, text in row["notes"].items()
        if label in names and label in row["scores"]
    ]
    return f'<ul id="table-notes" class="table-notes small">{"".join(items)}</ul>' if items else ""


def render_filter(name: str, title: str, options: dict[str, str]) -> str:
    """A row of buttons of which one is pressed (radio buttons, so the keyboard works)."""
    buttons = "".join(
        f'<label><input type="radio" name="{name}" value="{value}"{" checked" if value == "all" else ""}><span>{label}</span></label>'
        for value, label in {"all": "הכול", **options}.items()
    )
    return f'<fieldset class="seg"><legend>{title}</legend><div>{buttons}</div></fieldset>'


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
        for r in rows:
            t = (r["timing"] or {}).get(label) or {}
            first, final = t.get("speech_to_first_text_s") or {}, t.get("speech_to_first_final_s") or {}
            short, long = t.get("finalize_latency_short_s") or {}, t.get("finalize_latency_long_s") or {}
            end = short if (short.get("n") or 0) >= (long.get("n") or 0) else long
            note = ""
            if end.get("n"):
                note = f'{end["n"]} קטעים {"קצרים מ-10 שניות" if end is short else "של 10 שניות ומעלה"}'
            cells = [
                f'<td class="num{" sub" if key == "p90" else ""}" title="{e(title)}">{seconds(stat.get(key))}</td>'
                for stat, title in (
                    (first, f'{first["n"]} קטעים של 10 שניות ומעלה' if first.get("n") else ""),
                    (final, f'{final["n"]} קטעים של 10 שניות ומעלה' if final.get("n") else ""),
                    (end, note),
                )
                for key in ("median", "p90")
            ]
            score = r["scores"].get(label)
            n = (first.get("n") or 0, end.get("n") or 0)
            count = f"<bdi>{n[0]} / {n[1]}</bdi>" if any(n) else "—"
            order = (not any(n), first.get("median") is None, first.get("median") or 0, end.get("median") or 0)
            lines.append(
                (
                    order,
                    f'<tr><th scope="row" class="name"><bdi>{e(short_name(r["name"]))}</bdi></th>{"".join(cells)}'
                    f'<td class="num">{count}</td><td class="num">{pct(score["wer"] if score else None)}</td>'
                    f'<td class="num">{price_text(r["usd_per_hour"])}</td></tr>',
                )
            )
        lines.sort(key=lambda x: x[0])
        hidden = "" if col is default else " hidden"
        bodies.append(f'<tbody data-set="{e(label)}"{hidden}>{"".join(line for _, line in lines)}</tbody>')

    options = "".join(
        f'<option value="{e(c["label"])}"{" selected" if c is default else ""}>{e(c["name"])}'
        f'{" · " + e(c["short_he"]) if c["short_he"] else ""}</option>'
        for c in sets
    )
    pair = '<th scope="col" class="ds">חציון</th><th scope="col" class="ds sub" title="90% מהקטעים מהירים מזה">אחוזון 90</th>'
    return f"""<section id="realtime" class="block wide">
    <h2>זמני תגובה בזמן אמת</h2>
    <p class="muted">כמה שניות מחכים לטקסט כשהאודיו נשלח בקצב דיבור רגיל. נמוך יותר עדיף. המספרים הם תמיד מסט בדיקה אחד, כי אורך הקטעים משפיע עליהם מאוד.</p>
    <div class="controls"><label>סט בדיקה <select id="rt-set">{options}</select></label></div>
    <div class="table-wrap" tabindex="0" role="region" aria-label="זמני תגובה בזמן אמת"><table id="rt-table">
      <thead>
        <tr><th scope="col" rowspan="2" class="name">מודל</th><th scope="colgroup" colspan="2" class="ds">טקסט ראשון</th>
        <th scope="colgroup" colspan="2" class="ds">טקסט סופי ראשון</th><th scope="colgroup" colspan="2" class="ds">המתנה אחרי סוף הדיבור</th>
        <th scope="col" rowspan="2" class="ds" title="קטעים במדידת הטקסט הראשון / במדידת ההמתנה">קטעים</th>
        <th scope="col" rowspan="2" class="ds">WER בסט</th><th scope="col" rowspan="2" class="ds">$ לשעה</th></tr>
        <tr>{pair * 3}</tr>
      </thead>
      {"".join(bodies)}
    </table></div>
    <dl class="rt-notes">
      <div><dt>טקסט ראשון</dt><dd>מתחילת הדיבור עד שמופיעה המילה הראשונה, גם אם היא עוד עשויה להשתנות. נמדד בקטעים של 10 שניות ומעלה.</dd></div>
      <div><dt>טקסט סופי ראשון</dt><dd>מתחילת הדיבור עד הטקסט הראשון שכבר לא ישתנה. תלוי מאוד בדרך שבה הספק מחלק את הדיבור למקטעים.</dd></div>
      <div><dt>המתנה אחרי סוף הדיבור</dt><dd>מסוף האודיו עד שהתמלול המלא מוכן. נמדד בקטעים הקצרים או הארוכים מ-10 שניות, לפי מה שיש יותר בסט.</dd></div>
    </dl>
  </section>"""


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
        head = "".join(f'<th scope="col" class="ds">{e(n)}</th>' for n in names)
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
            f'<thead><tr><th scope="col" class="name">מודל</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
        )
    if not parts:
        return ""
    return (
        '<section id="slices" class="block"><h2>פילוחים</h2>'
        '<p class="muted">WER לפי קבוצות בתוך כל סט, כפי ש-summarize.py מחשב אותן.</p>' + "".join(parts) + "</section>"
    )


def match_outputs(sample: dict, rows: list[dict]) -> list[tuple[dict, dict]]:
    """(output, row) for the runs the table shows, in table order. Model ids repeat (batch and real-time, reruns),
    so an output is matched by its run; by model only if it names no run. Old versions are left out."""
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
    order = {r["key"]: i for i, r in enumerate(rows)}
    return sorted(pairs, key=lambda p: order[p[1]["key"]])


def featured(pairs: list[tuple[dict, dict]]) -> dict[int, str]:
    """Which outputs to show first, by rule and not by how they did on the clip: index in pairs -> why."""
    ranked = [i for i, (_, row) in enumerate(pairs) if row["avg"] is not None]
    picks = {}
    for why, test in (
        ("המוביל במודלים המסחריים", lambda r: r["category"] == "commercial" and r["mode"] == "batch"),
        ("המוביל בקוד פתוח", lambda r: r["category"] == "open"),
        ("המוביל בזמן אמת", lambda r: r["mode"] == "realtime"),
    ):
        first = next((i for i in ranked if test(pairs[i][1])), None)
        if first is not None:
            picks.setdefault(first, why)
    if ranked:
        picks.setdefault(ranked[len(ranked) // 2], "אמצע הדירוג")
        picks.setdefault(ranked[-1], "סוף הדירוג")
    return dict(sorted(picks.items()))


def render_samples(samples: list[dict], rows: list[dict], columns: list[dict]) -> str:
    if not samples:
        return ""
    names = {c["label"]: c["name"] for c in columns}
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
        pairs = match_outputs(sample, rows)
        picks = featured(pairs)

        def item(i: int, why: str = "") -> str:
            out, row = pairs[i]
            marked, errors = word_diff(sample["reference"], out.get("text") or "")
            count = "בלי שגיאות" if not errors else "שגיאה אחת" if errors == 1 else f"{errors} שגיאות"
            why = f'<span class="why">{why}</span>' if why else ""
            return (
                f'<li><div class="out-head"><span><bdi>{e(row["name"])}</bdi>{why}</span>'
                f'<span class="muted small">{count}</span></div>'
                f'<p class="out-text" dir="rtl">{marked or "(לא הוחזר טקסט)"}</p></li>'
            )

        shown = "".join(item(i, why) for i, why in picks.items())
        rest = [i for i in range(len(pairs)) if i not in picks]
        if not shown:
            shown, rest = "".join(item(i) for i in rest), []
        more = (
            f'<details class="more"><summary>עוד {len(rest)} מודלים</summary><ol class="outputs">{"".join(item(i) for i in rest)}</ol></details>'
            if rest
            else ""
        )
        parts.append(
            f'<article class="sample"><h3>{e(sample["title"])}</h3>'
            f'<p class="muted small">{e(names.get(sample["dataset"], sample["dataset"]))}'
            f'{" · קטע " + e(str(sample["clip_id"])) if sample.get("clip_id") is not None else ""} · {n_ref} מילים</p>{audio}'
            f'<p class="ref-label">מה נאמר (תמלול ידני)</p><p class="ref" dir="rtl">{e(sample["reference"])}</p>'
            f'<ol class="outputs">{shown}</ol>{more}</article>'
        )
    return (
        '<section id="samples" class="block"><h2>איך זה נשמע ונראה</h2>'
        '<p class="muted">אותו קטע, כמה מודלים. <mark>מילה שהוחלפה</mark>, <ins>מילה עודפת</ins> ו<del>מילה חסרה</del> '
        "מסומנות לעומת התמלול הידני.</p>"
        f'<div id="sample-list">{"".join(parts)}</div>'
        '<p class="muted small">ניתן לראות בדוגמאות האלו מתי מילים נחשבות כשגיאה - כל שינוי בכתיבה, גם אם לא משנה משמעות, '
        "נספר כהבדל.</p></section>"
    )


def render_sets(columns: list[dict]) -> str:
    items = []
    for col in columns:
        # url is for a set whose Hugging Face copy is private: readers could not open that link.
        href, text = (col["url"], "לאתר המקור") if col["url"] else (f'https://huggingface.co/datasets/{col["hf_id"]}', "Hugging Face")
        link = f'<a href="{e(href)}">{text}</a>' if col["url"] or col["hf_id"] else ""
        hours = f'{col["hours"]:g} שעות' if col["hours"] else ""
        credit = f'קרדיט: {e(col["credit_he"])}' if col["credit_he"] else ""
        foot = " · ".join(f'<bdi dir="rtl">{x}</bdi>' for x in (hours, credit, link) if x)
        items.append(
            f'<li><strong>{e(col["name"])}</strong><p>{e(col["domain_he"] or "")}</p><p class="muted small">{foot}</p></li>'
        )
    return "\n".join(items)


def fmt_date(value: str | None) -> str:
    if not value:
        return "—"
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%d.%m.%Y")
    except ValueError:
        return value


def chart_data(data: dict) -> dict:
    """The fields the chart and the filters need, embedded in the page as JSON."""
    rows = []
    columns = [c for c in data["columns"] if c["status"] == "active"]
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
                "wer": {c["label"]: row["scores"][c["label"]]["wer"] for c in columns if c["label"] in row["scores"]},
                "usd_per_hour": row["usd_per_hour"],
                "timing": timing,
            }
        )
    return {
        "columns": [{"label": c["label"], "name": c["name"]} for c in columns],
        "timing_set": (timing_sets(data["columns"], data["rows"])[1] or {}).get("label"),
        "timing_set_name": (timing_sets(data["columns"], data["rows"])[1] or {}).get("name"),
        "rows": rows,
    }


def json_for_script(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def render_page(
    template: str, data: dict, samples: list[dict], base_url: str, built_at: str, demo: bool = False
) -> str:
    columns, rows = data["columns"], data["rows"]
    shown = [c for c in columns if c["status"] == "active"]
    categories = {k: v for k, v in CATEGORIES.items() if any(r["category"] == k for r in rows)}
    jsonld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Hebrew ASR leaderboard (ivrit.ai)",
        "description": "Word error rate of open and commercial Hebrew speech recognition models on public Hebrew test sets.",
        "url": base_url + "/",
        "inLanguage": "he",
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
    replacements = {
        "{{RANKING}}": render_ranking(rows),
        "{{REALTIME}}": render_realtime(columns, rows),
        "{{HEAD_COLS}}": render_head(shown),
        "{{ROWS}}": render_rows(shown, rows)
        or f'<tr><td colspan="{len(shown) + 6}" class="empty">אין עדיין תוצאות.</td></tr>',
        "{{SETS}}": render_sets(shown),
        "{{NOTES}}": render_notes(shown, rows),
        "{{SLICES}}": render_slices(shown, [r for r in rows if not r["superseded"]]),
        "{{SAMPLES}}": render_samples(samples, rows, columns),
        "{{CATEGORY_FILTER}}": render_filter("category", "סוג", categories),
        "{{MODE_FILTER}}": render_filter("mode", "אופן", MODES),
        "{{N_MODELS}}": str(sum(1 for r in rows if not r["superseded"])),
        "{{N_SETS}}": str(len(shown)),
        "{{UPDATED}}": fmt_date(data["summary_generated_at"]),
        "{{PRICING_DATE}}": fmt_date(data["pricing_retrieved"]),
        "{{BASE_URL}}": e(base_url),
        "{{JSONLD}}": json_for_script(jsonld),
        "{{DATA}}": json_for_script(chart_data(data)),
        "{{DEMO_BANNER}}": (
            '<p class="demo-banner" role="note">תצוגה מקדימה עם נתוני דוגמה. המספרים כאן אינם תוצאות אמיתיות.</p>'
            if demo
            else ""
        ),
    }
    page = template
    for key, value in replacements.items():
        page = page.replace(key, value)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", page)
    if leftover:
        raise BuildError(f"template placeholders left unfilled: {leftover}")
    return page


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
            "prompt": r["prompt"],
            "wer_mean_by_prompt": r["prompt_means"],
            "wer": {label: s["wer"] for label, s in r["scores"].items()},
            "ci95": {label: s["ci95"] for label, s in r["scores"].items() if s.get("ci95")},
            "wer_mean_over_active_sets": r["avg"],
            "usd_per_audio_hour": r["usd_per_hour"],
            "price_source": r["price_source"],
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
        ["model", "name", "engine", "category", "mode", *[c["label"] for c in columns], "mean", "usd_per_audio_hour", "superseded"]
    )
    for r in rows:
        writer.writerow(
            [r["model"], r["name"], r["engine"], r["category"], r["mode"]]
            + [f'{r["scores"][c["label"]]["wer"]:.4f}' if c["label"] in r["scores"] else "" for c in columns]
            + [
                f'{r["avg"]:.4f}' if r["avg"] is not None else "",
                r["usd_per_hour"] if r["usd_per_hour"] is not None else "",
                str(r["superseded"]).lower(),
            ]
        )

    active = [c for c in columns if c["status"] == "active"]
    lines = [
        "# Hebrew ASR leaderboard (ivrit.ai)",
        "",
        "> Word error rate (WER, lower is better) of Hebrew speech recognition models on public Hebrew test sets.",
        f"> Results generated {data['summary_generated_at'] or 'n/a'}; normalizer {data['normalizer_sha'] or 'n/a'}.",
        "",
        f"- [Full table as JSON]({base_url}/leaderboard.json)",
        f"- [Full table as CSV]({base_url}/leaderboard.csv)",
        "- [Benchmark code](https://github.com/ivrit-ai/hebrew-asr-bench)",
        "",
        "## Ranking by mean WER over " + ", ".join(c["name"] for c in active),
        "",
    ]
    ranked = [r for r in rows if r["avg"] is not None and not r["superseded"]]
    for i, r in enumerate(ranked, 1):
        lines.append(f"{i}. {r['name']} ({r['category']}, {r['mode']}): {r['avg'] * 100:.1f}%")
    if not ranked:
        lines.append("No model has results on every active set yet; see the JSON for per-set numbers.")
    return as_json + "\n", buf.getvalue(), "\n".join(lines) + "\n"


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
) -> dict:
    if not summary_path.exists():
        raise BuildError(f"{summary_path} not found; run summarize.py first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = collect(summary, load_yaml(datasets_path), load_yaml(pricing_path), load_yaml(notes_path))
    samples = load_samples(samples_dir, data["rows"]) if samples_dir.exists() else []
    built_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    base_url = base_url.rstrip("/")

    template = (SITE / "template.html").read_text(encoding="utf-8")
    page = render_page(template, data, samples, base_url, built_at, demo)

    # Old files go, their folders stay: in a synced folder (Dropbox on Windows) deleting a folder often fails as "in use".
    for old in out.rglob("*"):
        if old.is_file():
            old.unlink()
    shutil.copytree(SITE / "assets", out / "assets", dirs_exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    as_json, as_csv, llms = machine_outputs(data, built_at, base_url)
    (out / "leaderboard.json").write_text(as_json, encoding="utf-8")
    (out / "leaderboard.csv").write_text(as_csv, encoding="utf-8")
    (out / "llms.txt").write_text(llms, encoding="utf-8")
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
        )
    except BuildError as exc:
        print(f"Build failed:\n{exc}", file=sys.stderr)
        sys.exit(1)
    print(f"Wrote {args.out}: {stats['rows']} models, {stats['columns']} datasets, {stats['samples']} samples")


if __name__ == "__main__":
    main()
