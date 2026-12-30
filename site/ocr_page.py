"""The OCR page (/ocr/ and /en/ocr/), from results/ocr/summary.json.

That file is written by scripts/export_summary.py in ivrit-ai/ocr-eval, which runs and scores the models. Here it is
checked and shown. build.py calls this module and passes its language helpers as `ui`, because the page's language is
state in build.py. Texts work as on the speech page: tr("...") here, <t>...</t> in ocr.html.

Example lines are JSON files in site/samples/ocr/ (see the README there).
"""

import csv
import io
import json
import re
from pathlib import Path

SUPPORTED_SCHEMA = 1
MODES = ("line", "page")
PRIMARY = {"line": "cer", "page": "word_coverage"}
SECOND = {"line": "word_coverage", "page": "cer"}
LOWER_IS_BETTER = {"cer": True, "word_coverage": False}


def load(path: Path, error: type[Exception]) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    check(data, str(path), error)
    return data


def check(data: dict, where: str, error: type[Exception]) -> None:
    if data.get("schema_version") != SUPPORTED_SCHEMA:
        raise error(f"{where}: schema_version {data.get('schema_version')!r}; this page reads {SUPPORTED_SCHEMA}")
    sets = {t["id"]: t for t in data["test_sets"]}
    models = {m["key"]: m for m in data["models"]}
    seen = set()
    for r in data["results"]:
        name = f"{where}: {r['model']} on {r['test_set']}, {r['mode']}"
        if r["test_set"] not in sets or r["model"] not in models or r["mode"] not in MODES:
            raise error(f"{name}: unknown model, test set or mode")
        if (key := (r["model"], r["test_set"], r["mode"])) in seen:
            raise error(f"{name}: listed twice")
        seen.add(key)
        if r["scored"] + r["blank"] + r["errors"] != r["expected"]:
            raise error(f"{name}: scored + blank + errors is not {r['expected']}")
        if (r["status"] == "complete") != (r["errors"] == 0) or (r["metrics"] is None) != (r["errors"] > 0):
            raise error(f"{name}: status {r['status']!r}, {r['errors']} errors and its metrics disagree")
        for metric, m in (r["metrics"] or {}).items():
            low, high = m.get("ci95", [m["value"], m["value"]])
            if not 0 <= low <= m["value"] <= high <= 1:
                raise error(f"{name}: {metric} {m} is out of range")
    if not any(t["status"] == "active" for t in sets.values()):
        raise error(f"{where}: no active test set")


def load_samples(folder: Path, data: dict, error: type[Exception]) -> list[dict]:
    names = {m["key"] for m in data["models"]}
    samples = []
    for path in sorted(folder.glob("*.json")):
        sample = json.loads(path.read_text(encoding="utf-8"))
        for field in ("title", "title_en", "image", "image_license", "image_license_en", "reference", "outputs"):
            if not sample.get(field):
                raise error(f"{path}: missing {field!r}")
        if not (folder / sample["image"]).is_file():
            raise error(f"{path}: image {sample['image']!r} not found next to it")
        if unknown := set(sample["outputs"]) - names:
            raise error(f"{path}: outputs of models that are not in the results: {sorted(unknown)}")
        samples.append(sample)
    return samples


def ranked(data: dict, set_id: str, mode: str) -> list[dict]:
    metric = PRIMARY[mode]
    rows = [r for r in data["results"]
            if r["test_set"] == set_id and r["mode"] == mode and r["status"] == "complete"]
    sign = 1 if LOWER_IS_BETTER[metric] else -1
    return sorted(rows, key=lambda r: (sign * r["metrics"][metric]["value"], r["model"]))


def tied(row: dict) -> bool:
    """No clear difference from first place: the interval of the difference includes 0."""
    low, high = row["vs_best"]["ci95"]
    return low <= 0 <= high


def updated(data: dict) -> str:
    return max(r["run_date"] for r in data["results"] if r["run_date"])


def _metric_name(ui, metric: str) -> str:
    return ui.tr("שגיאות בתווים") if metric == "cer" else ui.tr("כיסוי מילים")


def _interval(ui, m: dict) -> str:
    low, high = m["ci95"]
    return f'<span class="ci"><bdi dir="ltr">{ui.pct(low)}–{ui.pct(high)}</bdi></span>'


def _category(ui, model: dict) -> str:
    return ui.tr("מודל פתוח") if model["category"] == "open" else ui.tr("שירות מסחרי")


def render_ranking(ui, data: dict, set_id: str) -> str:
    models = {m["key"]: m for m in data["models"]}
    parts = []
    for mode, title, sub in (
        ("line", ui.tr("שורה בודדת"), ui.tr("המודל מקבל תמונה של שורה אחת. שיעור שגיאות נמוך יותר הוא טוב יותר.")),
        ("page", ui.tr("עמוד שלם"), ui.tr("המודל מקבל תמונה של עמוד שלם. כיסוי מילים גבוה יותר הוא טוב יותר.")),
    ):
        rows, items = ranked(data, set_id, mode), []
        for n, r in enumerate(rows, 1):
            model = models[r["model"]]
            mark = ""
            if n > 1 and tied(r):
                text = ui.tr("אין הבדל ברור מהמקום הראשון")
                mark = f'<span class="tie" title="{text}"><span aria-hidden="true">≈</span><span class="screen-reader-text">{text}</span></span>'
            cells = "".join(f'<span class="rk-wer">{ui.pct(r["metrics"][m]["value"])}{_interval(ui, r["metrics"][m])}</span>'
                            for m in (PRIMARY[mode], SECOND[mode]))
            items.append(
                f'<li class="cat-{model["category"]}"><span class="rk-n">{n}</span>'
                f'<span class="rk-name"><bdi>{ui.e(model["name"])}</bdi>{mark}</span>'
                f'<span class="rk-cat"><span class="rk-tag">{_category(ui, model)}</span></span>{cells}</li>'
            )
        failed = [r for r in data["results"] if r["test_set"] == set_id and r["mode"] == mode and r["status"] != "complete"]
        body = (
            f'<div class="rk-head" aria-hidden="true"><span></span><span>{ui.tr("מודל")}</span><span>{ui.tr("סוג המודל")}</span>'
            + "".join(f'<span class="rk-wer">{_metric_name(ui, m)}</span>' for m in (PRIMARY[mode], SECOND[mode]))
            + f'</div><ol class="rk-list">{"".join(items)}</ol>'
            if items else f'<p class="muted">{ui.tr("אין עדיין תוצאות.")}</p>'
        )
        if failed:
            lines = "".join(
                f'<li><bdi>{ui.e(models[r["model"]]["name"])}</bdi>: '
                + ui.tr("חסרות {n} תשובות מתוך {total}.", n=r["errors"], total=r["expected"]) + "</li>"
                for r in sorted(failed, key=lambda r: models[r["model"]]["name"])
            )
            body += f'<div class="incomplete small"><h4>{ui.tr("בדיקות שלא הושלמו, ולכן אינן מדורגות")}</h4><ul>{lines}</ul></div>'
        parts.append(f'<div class="rk ocr-rk"><h3>{title}</h3><p class="muted small rk-sub">{sub}</p>'
                     f'<div class="rk-table" style="--wer-cols: 2">{body}</div></div>')
    return "".join(parts)


def _price(row: dict) -> float | None:
    """Dollars per 1,000 images of the test's kind."""
    return None if row["cost_usd"] is None else row["cost_usd"] / row["expected"] * 1000


def render_table(ui, data: dict, set_id: str) -> str:
    """One row per model, both modes. Cells carry data-v for sorting by assets/ocr.js."""
    models = {m["key"]: m for m in data["models"]}
    by = {(r["model"], r["mode"]): r for r in data["results"] if r["test_set"] == set_id}
    order = [r["model"] for r in ranked(data, set_id, "line")]
    order += [r["model"] for r in ranked(data, set_id, "page") if r["model"] not in order]
    order += [k for k in models if k not in order and any((k, mode) in by for mode in MODES)]
    best = {(mode, metric): (min if LOWER_IS_BETTER[metric] else max)(
        (r["metrics"][metric]["value"] for r in ranked(data, set_id, mode)), default=None)
        for mode in MODES for metric in LOWER_IS_BETTER}

    def cell(text: str, value=None, cls: str = "") -> str:
        return f'<td class="num{cls}" data-v="{"" if value is None else f"{value:.6f}"}">{text}</td>'

    body = []
    for key in order:
        model, cells = models[key], []
        for mode in MODES:
            r = by.get((key, mode))
            if r is None:
                cells.append(cell("—") * 5)
                continue
            for metric in (PRIMARY[mode], SECOND[mode]):
                m = r["metrics"] and r["metrics"][metric]
                cells.append(cell(ui.pct(m["value"]) + _interval(ui, m), m["value"],
                                  " best" if m["value"] == best[mode, metric] else "") if m else cell("—"))
            cells.append(cell(str(r["blank"]), r["blank"]) if m else cell("—"))
            seconds = r["latency_s"]["median"] if m and r["latency_s"] else None
            cells.append(cell("—") if seconds is None else cell(f"{seconds:.1f}", seconds))
            price = _price(r)
            cells.append(cell("—") if price is None else cell(f"{price:.2f}", price))
        versions = [by[key, mode] for mode in MODES if (key, mode) in by]
        version = next((r["resolved_version"] for r in versions if r["resolved_version"]), versions[0]["requested_version"])
        if model["category"] == "open":
            version = version[:7]
        note = f'<a class="note-ref" href="#note-{ui.e(key)}">*</a>' if model["note_he"] else ""
        body.append(
            f'<tr><th scope="row" class="name"><a class="model-name" dir="auto" href="{ui.e(model["url"])}">{ui.e(model["name"])}</a>{note}'
            f'<span class="prompt"><bdi dir="ltr">{ui.e(version)}</bdi></span></th>'
            f'<td class="cat cat-{model["category"]}">{_category(ui, model)}</td>{"".join(cells)}</tr>'
        )

    def head(text: str, title: str = "") -> str:
        return f'<th scope="col" class="ds"><button type="button"{f" title={chr(34)}{title}{chr(34)}" if title else ""}>{text}</button></th>'

    columns = "".join(
        head(_metric_name(ui, PRIMARY[mode]) + " (%)") + head(_metric_name(ui, SECOND[mode]) + " (%)")
        + head(ui.tr("ללא תשובה")) + head(ui.tr("זמן (שניות)")) + head(ui.tr("מחיר ($)"), ui.tr("ל-1,000 תמונות"))
        for mode in MODES
    )
    return (
        f'<div class="table-wrap" tabindex="0" role="region" aria-label="{ui.tr("כל התוצאות")}"><table class="ocr-table">'
        f'<caption class="screen-reader-text">{ui.tr("תוצאות כל מודל בשורה בודדת ובעמוד שלם. לחצו על כותרת עמודה כדי למיין לפיה.")}</caption>'
        f'<thead><tr class="groups"><th colspan="2"></th><th colspan="5" scope="colgroup">{ui.tr("שורה בודדת")}</th>'
        f'<th colspan="5" scope="colgroup">{ui.tr("עמוד שלם")}</th></tr>'
        f'<tr><th scope="col" class="name">{ui.tr("מודל")}</th><th scope="col">{ui.tr("סוג המודל")}</th>{columns}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )


def render_notes(ui, data: dict) -> str:
    items = "".join(
        f'<li id="note-{ui.e(m["key"])}">* <bdi>{ui.e(m["name"])}</bdi>: {ui.e(ui.loc(m["note_he"], m["note_en"], "OCR summary: " + m["key"] + ".note_en"))}</li>'
        for m in data["models"] if m["note_he"]
    )
    return f'<ul class="table-notes muted small">{items}</ul>' if items else ""


def render_samples(ui, samples: list[dict], data: dict, set_id: str) -> str:
    if not samples:
        return ""
    names = {m["key"]: m["name"] for m in data["models"]}
    order = [r["model"] for r in ranked(data, set_id, "line")]
    parts = []
    for s in samples:
        outputs = []
        for key in sorted(s["outputs"], key=lambda k: order.index(k) if k in order else len(order)):
            marked, _ = ui.word_diff(s["reference"], s["outputs"][key] or "")
            outputs.append(f'<li><div class="out-head"><bdi>{ui.e(names[key])}</bdi></div>'
                           f'<p class="out-text" dir="rtl" lang="he">{marked if s["outputs"][key] else ui.tr("(לא הוחזר טקסט)")}</p></li>')
        title = ui.loc(s["title"], s["title_en"], "title_en")
        parts.append(
            f'<article class="sample"><h3>{ui.e(title)}</h3>'
            f'<img class="line-image" src="ocr/samples/{ui.e(s["image"])}" alt="{ui.tr("שורה בכתב יד. הטקסט הנכון מופיע מתחתיה.")}" loading="lazy">'
            f'<p class="muted small credit">{ui.e(ui.loc(s["image_license"], s["image_license_en"], "image_license_en"))}</p>'
            f'<p class="ref-label">{ui.tr("הטקסט הנכון")}</p><p class="ref" dir="rtl" lang="he">{ui.e(s["reference"])}</p>'
            f'<ol class="outputs">{"".join(outputs)}</ol></article>'
        )
    return (
        f'  <section id="samples" class="block"><h2>{ui.tr("דוגמאות")}</h2>'
        f'<p class="muted small diff-key"><mark>{ui.tr("מילה שהוחלפה")}</mark> · <ins>{ui.tr("מילה שנוספה")}</ins> · <del>{ui.tr("מילה שהושמטה")}</del></p>'
        f'{"".join(parts)}</section>\n'
    )


def render_sets(ui, sets: list[dict]) -> str:
    items = []
    for t in sets:
        size = ui.tr("{lines} שורות · {pages} עמודים · {writers} כותבים", lines=t["lines"], pages=t["pages"], writers=t["writers"])
        links = [f'<a href="https://huggingface.co/datasets/{ui.e(t["hf_id"])}">Hugging Face</a>'] if t["hf_id"] else []
        links.append(ui.tr("רישיון: {name}", name=ui.e(t["license"])))
        items.append(f'<li><strong>{ui.e(ui.loc(t["name_he"], t["name_en"], t["id"] + ".name_en"))}</strong> <bdi class="muted small">{ui.e(t["id"])}</bdi>'
                     f'<p>{size}</p><p class="muted small">{" · ".join(links)}</p></li>')
    return "\n".join(items)


def render(ui, template: str, nav: str, data: dict, samples: list[dict], base_url: str, frame) -> str:
    """The whole page, in ui's language. `frame(nav, code_url)` gives the placeholders shared with the speech page."""
    active = [t for t in data["test_sets"] if t["status"] == "active"]

    def per_set(render_one) -> str:
        """One block per test set, named once there are several. Sets are never mixed in one ranking."""
        if len(active) == 1:
            return render_one(ui, data, active[0]["id"])
        return "".join(f'<h3 class="set-name">{ui.e(ui.loc(t["name_he"], t["name_en"], t["id"]))}</h3>{render_one(ui, data, t["id"])}'
                       for t in active)

    nav = nav.replace("{{SAMPLES_LINK}}", '<a href="#samples"><t>דוגמאות</t></a>\n      ' if samples else "")
    complete = {r["model"] for r in data["results"] if r["status"] == "complete"}
    prices = [r["price_checked"] for r in data["results"] if r["price_checked"]]
    shared = frame(nav, "https://github.com/ivrit-ai/ocr-eval")
    jsonld = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "name": "Hebrew handwriting OCR leaderboard (ivrit.ai)",
        "description": "Accuracy of open and commercial models reading Hebrew handwriting, on single lines and whole pages,"
                       " with price and processing time.",
        "keywords": ["Hebrew OCR", "Hebrew handwriting recognition", "Hebrew HTR", "character error rate"],
        "url": shared["{{PAGE_URL}}"],
        "inLanguage": ui.lang,
        "creator": {"@type": "Organization", "name": "ivrit.ai", "url": "https://www.ivrit.ai/"},
        "isBasedOn": "https://github.com/ivrit-ai/ocr-eval",
        "dateModified": updated(data),
        "distribution": [
            {"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": base_url + "/ocr/leaderboard.json"},
            {"@type": "DataDownload", "encodingFormat": "text/csv", "contentUrl": base_url + "/ocr/leaderboard.csv"},
        ],
    }
    return ui.fill(ui.translate_template(template), {
        **shared,
        "{{RANKING}}": per_set(render_ranking),
        "{{TABLE}}": per_set(render_table),
        "{{NOTES}}": render_notes(ui, data),
        "{{SAMPLES}}": render_samples(ui, samples, data, active[0]["id"]),
        "{{SETS}}": render_sets(ui, active),
        "{{N_MODELS}}": str(len(complete)),
        "{{N_LINES}}": str(sum(t["lines"] for t in active)),
        "{{N_PAGES}}": str(sum(t["pages"] for t in active)),
        "{{N_WRITERS}}": str(sum(t["writers"] for t in active)),
        "{{UPDATED}}": ui.fmt_date(updated(data)),
        "{{PRICING_DATE}}": ui.fmt_date(max(prices) if prices else None),
        "{{OG_IMAGE}}": "og_ocr.png" if ui.lang == "he" else "og_ocr_en.png",
        "{{JSONLD}}": ui.json_for_script(jsonld),
    })


def machine_outputs(data: dict) -> tuple[str, str]:
    """ocr/leaderboard.json and ocr/leaderboard.csv. No build time in them: they change only when the results do."""
    models = {m["key"]: m for m in data["models"]}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["model", "name", "category", "test_set", "mode", "status", "cer", "cer_ci95_low", "cer_ci95_high",
                     "word_coverage", "word_coverage_ci95_low", "word_coverage_ci95_high", "expected", "scored", "blank",
                     "errors", "truncated", "median_seconds", "cost_usd", "version", "run_date"])
    for r in data["results"]:
        numbers = []
        for metric in ("cer", "word_coverage"):
            m = r["metrics"] and r["metrics"][metric]
            numbers += [f"{v:.4f}" for v in (m["value"], *m["ci95"])] if m else ["", "", ""]
        writer.writerow([r["model"], models[r["model"]]["name"], models[r["model"]]["category"], r["test_set"], r["mode"],
                         r["status"], *numbers, r["expected"], r["scored"], r["blank"], r["errors"], r["truncated"],
                         r["latency_s"]["median"] if r["latency_s"] else "", "" if r["cost_usd"] is None else r["cost_usd"],
                         r["resolved_version"] or r["requested_version"], r["run_date"] or ""])
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n", buf.getvalue()


def llms_section(data: dict, base_url: str) -> str:
    """The OCR part of llms.txt."""
    names = {m["key"]: m["name"] for m in data["models"]}
    lines = ["", "# Hebrew handwriting OCR leaderboard (ivrit.ai)", "",
             f"- [OCR leaderboard, English]({base_url}/en/ocr/)", f"- [OCR leaderboard, Hebrew]({base_url}/ocr/)",
             f"- [OCR results as JSON]({base_url}/ocr/leaderboard.json)", f"- [OCR results as CSV]({base_url}/ocr/leaderboard.csv)",
             "- [OCR benchmark code](https://github.com/ivrit-ai/ocr-eval)"]
    for t in (t for t in data["test_sets"] if t["status"] == "active"):
        for mode, title in (("line", "Single lines, by character error rate (lower is better)"),
                            ("page", "Whole pages, by word coverage (higher is better)")):
            lines += ["", f"## {t['name_en']} ({t['id']}): {title}", ""]
            lines += [f"{i}. {names[r['model']]}: {r['metrics'][PRIMARY[mode]]['value'] * 100:.1f}%"
                      for i, r in enumerate(ranked(data, t["id"], mode), 1)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)) + "\n"
