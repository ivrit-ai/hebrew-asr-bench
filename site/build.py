#!/usr/bin/env python3
"""Build the static leaderboard site from results/summary.json.

    python site/build.py                                  # results/summary.json -> site/dist/
    python site/build.py --summary tests/fixtures/site/summary.json --out /tmp/site

Inputs:
    results/summary.json   summarize.py output: WER, CI and timing per run and dataset
    results/models.yaml    read by summarize.py already; not needed here
    results/pricing.yaml   list prices, matched to rows by provider, model id and mode
    site/datasets.yaml     column order, Hebrew names and status (active / legacy / pending) of each dataset label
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
# pending: a set the suite will add, not yet run on every model. Kept off the page and out of the mean.
STATUSES = {"active", "legacy", "pending"}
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
    if timing_seen or (engine and "_rt_" in engine) or (engine == "amazon_transcribe_engine.py" and model == "stream"):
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


def collect(summary: dict, datasets_cfg: dict, pricing: dict) -> dict:
    """Turn summary.json into rows and columns for the page. Raises BuildError listing every problem found."""
    errors: list[str] = []
    if summary.get("schema_version") != SUPPORTED_SCHEMA:
        raise BuildError(
            f"summary.json schema_version {summary.get('schema_version')!r}; this build reads {SUPPORTED_SCHEMA}"
        )

    for label, cfg in datasets_cfg.items():
        if (cfg or {}).get("status", "active") not in STATUSES:
            errors.append(
                f"site/datasets.yaml: {label} has status {cfg.get('status')!r}; use active, legacy or pending"
            )

    # Scores on a pending set are dropped, so a trial run cannot reach the page or leaderboard.json too early.
    pending = {label for label, cfg in datasets_cfg.items() if (cfg or {}).get("status") == "pending"}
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
            if label in pending:
                continue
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
            if label in pending:
                continue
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
                "status": cfg.get("status", "active"),
                "hours": cfg.get("hours"),
                "domain_he": cfg.get("domain_he"),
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


def render_head(columns: list[dict]) -> str:
    cells = ['<th scope="col" class="rank">#</th>', '<th scope="col" class="name">מודל</th>']
    for i, col in enumerate(columns):
        cls = "ds legacy" if col["status"] == "legacy" else "ds"
        title = col["hf_id"] or col["label"]
        cells.append(
            f'<th scope="col" class="{cls}" data-col="{i + 2}"><button type="button" title="{e(title)}">'
            f'{e(col["name"])}</button></th>'
        )
    n = len(columns)
    cells.append(f'<th scope="col" class="ds avg" data-col="{n + 2}"><button type="button">ממוצע</button></th>')
    cells.append(
        f'<th scope="col" class="ds price" data-col="{n + 3}">'
        '<button type="button" title="מחיר מחירון לשעת אודיו, בדולרים">$ לשעה</button></th>'
    )
    return "".join(cells)


def render_rows(columns: list[dict], rows: list[dict]) -> str:
    best = {}
    for col in columns:
        values = [r["scores"][col["label"]]["wer"] for r in rows if col["label"] in r["scores"]]
        best[col["label"]] = min(values) if values else None
    avgs = [r["avg"] for r in rows if r["avg"] is not None]
    best_avg = min(avgs) if avgs else None

    out = []
    for rank, row in enumerate(rows, 1):
        badges = [f'<span class="badge cat-{row["category"]}">{CATEGORIES[row["category"]]}</span>']
        if row["mode"] == "realtime":
            badges.append('<span class="badge rt">זמן אמת</span>')
        engine = f' title="{e(row["model"])} · {e(row["engine"] or "")}"'
        cells = [
            f'<td class="rank">{rank}</td>',
            f'<th scope="row" class="name"{engine}><span class="model-name" dir="auto">{e(row["name"])}</span>'
            f' {"".join(badges)}</th>',
        ]
        for col in columns:
            score = row["scores"].get(col["label"])
            cls = ["num"]
            if col["status"] == "legacy":
                cls.append("legacy")
            if not score:
                cells.append(f'<td class="{" ".join(cls)}" data-v="">—</td>')
                continue
            if score["wer"] == best[col["label"]]:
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
                f'<td class="{" ".join(cls)}" data-v="{num_attr(score["wer"])}" title="{e(note)}">{pct(score["wer"])}</td>'
            )
        avg_cls = "num avg best" if row["avg"] is not None and row["avg"] == best_avg else "num avg"
        cells.append(f'<td class="{avg_cls}" data-v="{num_attr(row["avg"])}">{pct(row["avg"])}</td>')
        price = row["usd_per_hour"]
        price_text = "—" if price is None else f"{price:.2f}"
        cells.append(f'<td class="num price" data-v="{num_attr(price)}">{price_text}</td>')
        out.append(f'<tr data-cat="{row["category"]}" data-mode="{row["mode"]}">' + "".join(cells) + "</tr>")
    return "\n".join(out)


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
                f'<tr data-cat="{row["category"]}" data-mode="{row["mode"]}"><th scope="row" class="name"><span dir="auto">{e(row["name"])}</span></th>{cells}</tr>'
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


def render_samples(samples: list[dict], rows: list[dict], columns: list[dict]) -> str:
    if not samples:
        return ""
    names = {c["label"]: c["name"] for c in columns}
    order = {row["model"]: i for i, row in enumerate(rows)}
    parts = []
    for sample in samples:
        audio = ""
        if sample.get("audio"):
            src = sample["audio"] if sample["audio"].startswith("https://") else f"samples/{sample['audio']}"
            audio = (
                f'<audio controls preload="none" src="{e(src)}"></audio>'
                f'<p class="muted small">{e(sample["audio_license"])}</p>'
            )
        n_ref = max(len(sample["reference"].split()), 1)
        items = []
        outputs = sorted(sample["outputs"], key=lambda o: order.get(o.get("model"), len(order)))
        for out in outputs:
            marked, errors = word_diff(sample["reference"], out.get("text") or "")
            items.append(
                f'<li data-cat="{e(out.get("category") or "")}"><div class="out-head"><span dir="auto">{e(out.get("name") or out.get("model"))}</span>'
                f'<span class="muted small">{errors} שגיאות ב-{n_ref} מילים</span></div>'
                f'<p class="out-text" dir="rtl">{marked}</p></li>'
            )
        parts.append(
            f'<article class="sample"><h3>{e(sample["title"])}</h3>'
            f'<p class="muted small">{e(names.get(sample["dataset"], sample["dataset"]))}'
            f'{" · קטע " + e(str(sample["clip_id"])) if sample.get("clip_id") is not None else ""}</p>{audio}'
            f'<p class="ref-label">תמלול ידני</p><p class="ref" dir="rtl">{e(sample["reference"])}</p>'
            f'<ol class="outputs">{"".join(items)}</ol></article>'
        )
    return (
        '<section id="samples" class="block"><h2>דוגמה</h2>'
        '<p class="muted">מה כל מודל כתב על אותו קטע. <mark>החלפה</mark>, <ins>מילה עודפת</ins> ו<del>מילה חסרה</del> '
        "מסומנות לעומת התמלול הידני. ההשוואה כאן פשוטה ולא עוברת דרך הנרמול של הבנצ'מרק, "
        "ולכן מספר השגיאות בה יכול להיות שונה מה-WER בטבלה.</p>" + "".join(parts) + "</section>"
    )


def render_sets(columns: list[dict]) -> str:
    items = []
    for col in columns:
        link = (
            f'<a href="https://huggingface.co/datasets/{e(col["hf_id"])}" dir="ltr">{e(col["hf_id"])}</a>'
            if col["hf_id"]
            else e(col["label"])
        )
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
                "mode": row["mode"],
                "avg": row["avg"],
                "wer": {label: s["wer"] for label, s in row["scores"].items()},
                "usd_per_hour": row["usd_per_hour"],
                "timing": timing,
            }
        )
    return {
        "columns": [{"label": c["label"], "name": c["name"], "status": c["status"]} for c in data["columns"]],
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
        "{{HEAD_COLS}}": render_head(columns),
        "{{ROWS}}": render_rows(columns, rows)
        or f'<tr><td colspan="{len(columns) + 4}" class="empty">אין עדיין תוצאות.</td></tr>',
        "{{SETS}}": render_sets(columns),
        "{{SLICES}}": render_slices(columns, rows),
        "{{SAMPLES}}": render_samples(samples, rows, columns),
        "{{LEGACY_TOGGLE}}": (
            '<label><input type="checkbox" id="show-legacy"> להציג גרסאות ישנות של סטים</label>' if has_legacy else ""
        ),
        "{{N_MODELS}}": str(len(rows)),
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
        ["model", "name", "engine", "category", "mode", *[c["label"] for c in columns], "mean", "usd_per_audio_hour"]
    )
    for r in rows:
        writer.writerow(
            [r["model"], r["name"], r["engine"], r["category"], r["mode"]]
            + [f'{r["scores"][c["label"]]["wer"]:.4f}' if c["label"] in r["scores"] else "" for c in columns]
            + [
                f'{r["avg"]:.4f}' if r["avg"] is not None else "",
                r["usd_per_hour"] if r["usd_per_hour"] is not None else "",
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
    ranked = [r for r in rows if r["avg"] is not None]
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
