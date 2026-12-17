#!/usr/bin/env python3
"""Build the static leaderboard site from results/summary.json.

    python site/build.py                                  # results/summary.json -> site/dist/
    python site/build.py --summary tests/fixtures/site/summary.json --out /tmp/site

Inputs:
    results/summary.json   summarize.py output: WER, CI and timing per run and dataset
    results/models.yaml    read by summarize.py already; not needed here
    results/pricing.yaml   list prices, matched to rows by provider, model id and mode
    site/datasets.yaml     column order, Hebrew names, status (active / legacy) of each dataset label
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
    "audio-llm": "מודל שפה עם אודיו",
}
STATUSES = {"active", "legacy"}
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


def collect(summary: dict, datasets_cfg: dict, pricing: dict) -> dict:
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

    # Plain runs. Audio-LLM prompt variants are shown once, as their aggregate, below.
    latest: dict[tuple, dict] = {}
    for run in summary.get("runs", []):
        if run.get("prompt_variant") is not None:
            continue
        key = (run.get("base_model"), run.get("engine"))
        if key in latest:
            print(f"Warning: {key[0]} ({key[1]}) has several runs; showing the latest", file=sys.stderr)
        if key not in latest or (run.get("date") or "", run["run"]) > (
            latest[key].get("date") or "",
            latest[key]["run"],
        ):
            latest[key] = run

    for run in latest.values():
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
                "variants": None,
                "date": run.get("date"),
                "scores": scores,
                "timing": timing or None,
            }
        )

    for agg in summary.get("aggregates", []):
        category = agg.get("category")
        if category not in CATEGORIES:
            errors.append(f"aggregate {agg.get('base_model')}: category {category!r}; add it to results/models.yaml")
            continue
        scores = {}
        for label, d in agg.get("datasets", {}).items():
            wer = check_wer(d.get("wer_mean"), f"aggregate {agg['base_model']} / {label}", errors)
            if wer is None:
                continue
            scores[label] = {
                "wer": wer,
                "range": [d.get("wer_min"), d.get("wer_max")],
                "n_variants": d.get("n_variants"),
            }
        if scores:
            rows.append(
                {
                    "key": "agg:" + agg["base_model"],
                    "name": agg.get("display_name") or agg["base_model"],
                    "model": agg["base_model"],
                    "engine": agg.get("engine"),
                    "category": category,
                    "superseded": bool(agg.get("superseded")),
                    "mode": "chat-audio",
                    "variants": agg.get("variants"),
                    "date": None,
                    "scores": scores,
                    "timing": None,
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
                "timing_default": bool(cfg.get("timing_default")),
                "replaces": cfg.get("replaces"),
            }
        )
    # Includes active sets that no run has yet: otherwise the mean would silently cover fewer sets.
    active = [label for label, cfg in datasets_cfg.items() if (cfg or {}).get("status", "active") == "active"]
    active += sorted(seen - set(datasets_cfg))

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


def render_ranking(rows: list[dict]) -> str:
    current = [r for r in rows if not r["superseded"]]
    ranked = [r for r in current if r["avg"] is not None]
    groups = [
        ("תמלול קבצים", "מעלים הקלטה ומקבלים תמלול", [r for r in ranked if r["mode"] != "realtime"][:RANKING_SIZE]),
        ("תמלול בזמן אמת", "הטקסט מופיע תוך כדי דיבור", [r for r in ranked if r["mode"] == "realtime"][:RANKING_SIZE]),
    ]
    shown = [r for _, _, members in groups for r in members]
    if not shown:
        return '<p class="muted">אין עדיין מודל עם תוצאות בכל הסטים.</p>'
    # One scale for both charts, so that bars can be compared across them.
    top = max(r["avg"] + (r["avg_half"] or 0) for r in shown) * 1.02

    parts = []
    for title, sub, members in groups:
        items = []
        for rank, r in enumerate(members, 1):
            ci, note = "", ""
            if r["avg_half"] is not None:
                lo, hi = max(r["avg"] - r["avg_half"], 0), r["avg"] + r["avg_half"]
                ci = f'<span class="rk-ci" style="inset-inline-start:{lo / top * 100:.2f}%;inline-size:{(hi - lo) / top * 100:.2f}%"></span>'
                note = f" · טווח משוער {pct(lo)}–{pct(hi)}"
            price = "" if r["usd_per_hour"] is None else f'<bdi>${price_text(r["usd_per_hour"])}</bdi>'
            items.append(
                f'<li title="{e(r["name"])} · {CATEGORIES[r["category"]]}{note}"><span class="rk-n">{rank}</span>'
                f'<span class="rk-name"><bdi>{e(short_name(r["name"]))}</bdi></span>'
                f'<span class="rk-track"><span class="rk-bar cat-{r["category"]}" style="inline-size:{r["avg"] / top * 100:.2f}%"></span>{ci}</span>'
                f'<span class="rk-val">{pct(r["avg"])}%</span><span class="rk-price">{price or "—"}</span></li>'
            )
        body = (
            '<div class="rk-head" aria-hidden="true"><span class="rk-val">שגיאות</span><span class="rk-price">$ לשעה</span></div>'
            f'<ol class="rk-list">{"".join(items)}</ol>'
            if items
            else '<p class="muted small">אין עדיין מודל עם תוצאות בכל הסטים.</p>'
        )
        if members and members[0]["mode"] == "realtime":
            partial = [r for r in current if r["mode"] == "realtime" and r["avg"] is None]
            if partial:
                names = ", ".join(f'<bdi>{e(short_name(r["name"]))}</bdi>' for r in partial)
                body += f'<p class="muted small">עוד לא בדירוג, כי חסרות להם תוצאות בחלק מהסטים: {names}.</p>'
            body += '<p class="small"><a href="#realtime">זמני התגובה של המודלים בזמן אמת</a></p>'
        parts.append(f'<div class="rk"><h3>{title}</h3><p class="muted small rk-sub">{sub}</p>{body}</div>')
    legend = "".join(
        f'<li><span class="rk-key cat-{c}"></span>{label}</li>'
        for c, label in CATEGORIES.items()
        if any(r["category"] == c for r in shown)
    )
    return f'<ul class="rk-legend">{legend}<li><span class="rk-key-ci"></span>טווח סביר (95%)</li></ul><div class="rk-pair">{"".join(parts)}</div>'


def render_head(columns: list[dict]) -> str:
    cells = [
        '<th scope="col" class="rank">#</th>',
        '<th scope="col" class="name">מודל</th>',
        '<th scope="col" class="ds avg"><button type="button">ממוצע</button></th>',
        '<th scope="col" class="ds price"><button type="button" title="מחיר מחירון לשעת אודיו, בדולרים">$ לשעה</button></th>',
    ]
    for col in columns:
        cls = "ds legacy" if col["status"] == "legacy" else "ds"
        title = col["hf_id"] or col["url"] or col["label"]
        sub = f'<span class="th-sub">{e(col["short_he"])}</span>' if col["short_he"] else ""
        cells.append(
            f'<th scope="col" class="{cls}"><button type="button" title="{e(title)}">{e(col["name"])}</button>{sub}</th>'
        )
    return "".join(cells)


# Cells are tinted from 0 (no tint) up to this WER (full tint), so a few failed sets don't flatten the rest.
TINT_MAX_WER = 0.3


def row_attrs(row: dict) -> str:
    old = ' class="old" data-old="1"' if row["superseded"] else ""
    return f'data-cat="{row["category"]}" data-mode="{row["mode"]}"{old}'


def render_rows(columns: list[dict], rows: list[dict]) -> str:
    # "Best" and the rank count current models only; the script redoes both when old versions are shown.
    current = [r for r in rows if not r["superseded"]]
    best = {}
    for col in columns:
        values = [r["scores"][col["label"]]["wer"] for r in current if col["label"] in r["scores"]]
        best[col["label"]] = min(values) if values else None
    avgs = [r["avg"] for r in current if r["avg"] is not None]
    best_avg = min(avgs) if avgs else None

    out, rank = [], 0
    for row in rows:
        rank += not row["superseded"]
        missing = [c["name"] for c in columns if c["status"] == "active" and c["label"] not in row["scores"]]
        tags = [f'<span class="cat cat-{row["category"]}">{CATEGORIES[row["category"]]}</span>']
        if row["mode"] == "realtime":
            tags.append('<span class="badge rt">זמן אמת</span>')
        if row["superseded"]:
            tags.append('<span class="badge">גרסה קודמת</span>')
        if missing:
            tags.append(f'<span class="badge" title="חסר: {e(", ".join(missing))}">תוצאות חלקיות</span>')
        engine = f' title="{e(row["model"])} · {e(row["engine"] or "")}"'
        avg_cls = "num avg best" if row["avg"] is not None and row["avg"] == best_avg and not row["superseded"] else "num avg"
        price = row["usd_per_hour"]
        cells = [
            f'<td class="rank">{"" if row["superseded"] else rank}</td>',
            f'<th scope="row" class="name"{engine}><span class="model-name" dir="auto">{e(row["name"])}</span>'
            f'<span class="tags">{"".join(tags)}</span></th>',
            f'<td class="{avg_cls}" data-v="{num_attr(row["avg"])}">{pct(row["avg"])}</td>',
            f'<td class="num price" data-v="{num_attr(price)}">{price_text(price)}</td>',
        ]
        for col in columns:
            score = row["scores"].get(col["label"])
            cls = ["num"]
            if col["status"] == "legacy":
                cls.append("legacy")
            if not score:
                cells.append(f'<td class="{" ".join(cls)}" data-v="">—</td>')
                continue
            if score["wer"] == best[col["label"]] and not row["superseded"]:
                cls.append("best")
            if score.get("ci95"):
                lo, hi = score["ci95"]
                note = f"רווח סמך 95%: {pct(lo)}–{pct(hi)} · {score.get('n_utterances') or '?'} קטעים"
            elif score.get("range"):
                lo, hi = score["range"]
                note = f"ממוצע על {score.get('n_variants')} הנחיות; טווח {pct(lo)}–{pct(hi)}"
            else:
                note = ""
            cells.append(
                f'<td class="{" ".join(cls)}" style="--tint:{min(score["wer"] / TINT_MAX_WER, 1) * 45:.0f}%" '
                f'data-v="{num_attr(score["wer"])}" title="{e(note)}">{pct(score["wer"])}</td>'
            )
        out.append(f"<tr {row_attrs(row)}>" + "".join(cells) + "</tr>")
    return "\n".join(out)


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
                f'<tr {row_attrs(row)}><th scope="row" class="name"><span dir="auto">{e(row["name"])}</span></th>{cells}</tr>'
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
        else:  # prompt variants of an audio LLM have a run each, but share one row
            row = by_key.get(out["run"]) or by_key.get("agg:" + str(out.get("model")))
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
                f'<li><div class="out-head"><span><bdi>{e(out.get("name") or row["name"])}</bdi>{why}</span>'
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
        '<p class="muted small">בחרנו קטעים שרמת הקושי שלהם אופיינית לסט שלהם. הספירה כאן פשוטה יותר מזו של המדד: '
        "למשל, מספר שנכתב בספרות במקום במילים נספר כשגיאה.</p></section>"
    )


def render_sets(columns: list[dict]) -> str:
    items = []
    for col in columns:
        if col["url"]:
            link = f'<a href="{e(col["url"])}" dir="ltr">{e(col["url"].split("//")[-1].split("/")[0])}</a>'
        elif col["hf_id"]:
            link = f'<a href="https://huggingface.co/datasets/{e(col["hf_id"])}" dir="ltr">{e(col["hf_id"])}</a>'
        else:
            link = e(col["label"])
        hours = f'{col["hours"]:g} שעות' if col["hours"] else ""
        status = ' <span class="badge">גרסה ישנה</span>' if col["status"] == "legacy" else ""
        extra = " · ".join(x for x in (col["domain_he"] and e(col["domain_he"]), hours) if x)
        items.append(
            f'<li class="{"legacy" if col["status"] == "legacy" else ""}"><strong>{e(col["name"])}</strong>{status} · {link}{" · " + extra if extra else ""}</li>'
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
    for row in data["rows"]:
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
                "old": row["superseded"],
                "mode": row["mode"],
                "avg": row["avg"],
                "wer": {label: s["wer"] for label, s in row["scores"].items()},
                "usd_per_hour": row["usd_per_hour"],
                "timing": timing,
            }
        )
    return {
        "columns": [{"label": c["label"], "name": c["name"], "status": c["status"]} for c in data["columns"]],
        "timing_set": (timing_sets(data["columns"], data["rows"])[1] or {}).get("label"),
        "rows": rows,
    }


def json_for_script(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def render_page(
    template: str, data: dict, samples: list[dict], base_url: str, built_at: str, demo: bool = False
) -> str:
    columns, rows = data["columns"], data["rows"]
    has_legacy = any(c["status"] == "legacy" for c in columns)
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
        "{{HEAD_COLS}}": render_head(columns),
        "{{ROWS}}": render_rows(columns, rows)
        or f'<tr><td colspan="{len(columns) + 4}" class="empty">אין עדיין תוצאות.</td></tr>',
        "{{SETS}}": render_sets(columns),
        "{{SLICES}}": render_slices(columns, rows),
        "{{SAMPLES}}": render_samples(samples, rows, columns),
        "{{LEGACY_TOGGLE}}": (
            '<label><input type="checkbox" id="show-legacy"> סטים ישנים</label>' if has_legacy else ""
        ),
        "{{OLD_TOGGLE}}": (
            '<label><input type="checkbox" id="show-old"> גרסאות קודמות</label>'
            if any(r["superseded"] for r in rows)
            else ""
        ),
        "{{N_MODELS}}": str(sum(1 for r in rows if not r["superseded"])),
        "{{N_SETS}}": str(sum(1 for c in columns if c["status"] == "active")),
        "{{UPDATED}}": fmt_date(data["summary_generated_at"]),
        "{{NORMALIZER}}": e(data["normalizer_sha"] or "—"),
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
            "prompt_variants": r["variants"],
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
) -> dict:
    if not summary_path.exists():
        raise BuildError(f"{summary_path} not found; run summarize.py first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    data = collect(summary, load_yaml(datasets_path), load_yaml(pricing_path))
    samples = load_samples(samples_dir, data["rows"]) if samples_dir.exists() else []
    built_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    base_url = base_url.rstrip("/")

    template = (SITE / "template.html").read_text(encoding="utf-8")
    page = render_page(template, data, samples, base_url, built_at, demo)

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(SITE / "assets", out / "assets")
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
