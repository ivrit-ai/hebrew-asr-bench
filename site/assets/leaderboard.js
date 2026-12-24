// Sorting, filtering, example tabs, the dot plot and the scatter chart. The ranking, the examples and both tables
// are complete without this script.
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("lb-data").textContent);
  // Texts are written in Hebrew; the English page embeds their English (build.py, from site/strings.yaml).
  const STRINGS = JSON.parse(document.getElementById("lb-strings")?.textContent || "{}");
  const tr = (text, fields) => (STRINGS[text] ?? text).replace(/\{(\w+)\}/g, (m, k) => (fields && k in fields ? fields[k] : m));
  const DIR = document.documentElement.dir === "ltr" ? "ltr" : "rtl";
  const table = document.getElementById("lb");
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows).filter((r) => r.dataset.cat);
  const CAT_NAMES = { open: tr("מודל פתוח"), commercial: tr("שירות מסחרי"), "audio-llm": tr("מודל שפה כללי") };

  let sortedBy = table.querySelector("th.avg").cellIndex;

  // ---- confidence intervals under each WER, on by default
  const showCi = document.getElementById("show-ci");
  if (showCi) showCi.addEventListener("change", () => table.classList.toggle("no-ci", !showCi.checked));

  // ---- sorting: WER and price ascending first, empty cells always last
  table.querySelectorAll("th.ds button").forEach((button) => {
    button.addEventListener("click", () => {
      const th = button.closest("th");
      const col = th.cellIndex;
      const dir = th.getAttribute("aria-sort") === "ascending" ? -1 : 1;
      table.querySelectorAll("th[aria-sort]").forEach((h) => h.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
      rows.sort((a, b) => {
        // Models no longer available stay at the end, whatever the order.
        if (!a.dataset.gone !== !b.dataset.gone) return a.dataset.gone ? 1 : -1;
        const va = a.cells[col].dataset.v, vb = b.cells[col].dataset.v;
        if (va === "" && vb === "") return 0;
        if (va === "") return 1;
        if (vb === "") return -1;
        return dir * (parseFloat(va) - parseFloat(vb));
      });
      rows.forEach((r) => tbody.appendChild(r));
      sortedBy = col;
      renumber();
    });
  });

  // ---- filters, shared by the table, the slices tables and the charts
  const radios = Array.from(document.querySelectorAll(".seg input"));
  const search = document.getElementById("q");
  const count = document.getElementById("shown-count");
  const picked = (name) => radios.find((r) => r.name === name && r.checked)?.value || "all";

  function visible(cat, mode, name) {
    const c = picked("category"), m = picked("mode"), q = search.value.trim().toLowerCase();
    return (c === "all" || c === cat) && (m === "all" || m === mode) && (!q || name.toLowerCase().includes(q));
  }

  function renumber() {
    // A model with no value in the column the table is sorted by is listed, but has no place in the order.
    let n = 0, place = 0;
    rows.forEach((r) => {
      if (r.hidden) return;
      n++;
      r.cells[0].textContent = r.cells[sortedBy].dataset.v === "" || r.dataset.gone ? "" : ++place;
    });
    count.textContent = n === rows.length ? tr("{n} מודלים", { n }) : tr("{n} מתוך {total} מודלים", { n, total: rows.length });
  }

  function applyFilters() {
    rows.forEach((r) => { r.hidden = !visible(r.dataset.cat, r.dataset.mode, r.querySelector(".model-name").textContent); });
    document.querySelectorAll("table.slices tbody tr").forEach((r) => { r.hidden = !visible(r.dataset.cat, r.dataset.mode, r.cells[0].textContent); });
    renumber();
    drawDots();
    drawChart();
  }
  radios.forEach((r) => r.addEventListener("change", applyFilters));
  search.addEventListener("input", applyFilters);

  // ---- real-time table: one tbody per test set. The same choice sets the latency chart above it.
  const rtSet = document.getElementById("rt-set");
  if (rtSet) {
    const pick = () => document.querySelectorAll("#rt-table tbody").forEach((b) => { b.hidden = b.dataset.set !== rtSet.value; });
    rtSet.addEventListener("change", () => { pick(); drawChart(); });
    pick();
  }

  // ---- example clips: tabs (without the script they are listed one after the other)
  const sampleList = document.getElementById("sample-list");
  if (sampleList && sampleList.children.length > 1) {
    const panels = Array.from(sampleList.children);
    const bar = document.createElement("div");
    bar.className = "tabs"; bar.setAttribute("role", "tablist"); bar.setAttribute("aria-label", tr("דוגמאות"));
    const tabs = panels.map((panel, i) => {
      const tab = document.createElement("button");
      tab.type = "button"; tab.id = "sample-tab-" + i; tab.textContent = panel.querySelector("h3").textContent;
      tab.setAttribute("role", "tab"); tab.setAttribute("aria-controls", "sample-" + i);
      panel.id = "sample-" + i;
      panel.setAttribute("role", "tabpanel"); panel.setAttribute("aria-labelledby", tab.id);
      tab.addEventListener("click", () => select(i));
      bar.append(tab);
      return tab;
    });
    const select = (n) => panels.forEach((panel, i) => {
      panel.hidden = i !== n;
      tabs[i].setAttribute("aria-selected", i === n);
      tabs[i].tabIndex = i === n ? 0 : -1;
      const audio = panel.querySelector("audio");
      if (audio && i !== n) audio.pause();
    });
    bar.addEventListener("keydown", (ev) => {
      const step = (DIR === "rtl" ? { ArrowLeft: 1, ArrowRight: -1 } : { ArrowLeft: -1, ArrowRight: 1 })[ev.key];
      if (!step) return;
      ev.preventDefault();
      const n = (tabs.indexOf(document.activeElement) + step + tabs.length) % tabs.length;
      select(n);
      tabs[n].focus();
    });
    sampleList.before(bar);
    sampleList.classList.add("tabbed");
    select(0);
  }

  // ---- example clips: choose models and sort by errors. Without a choice and in the default order, the page's own
  // layout comes back: the featured models first and the rest under "more".
  if (sampleList) {
    const clips = Array.from(sampleList.querySelectorAll(".sample")).map((article) => {
      const items = Array.from(article.querySelectorAll("ol.outputs > li"));
      const empty = document.createElement("p");
      empty.className = "muted small"; empty.hidden = true; empty.textContent = tr("אף אחד מהמודלים שנבחרו לא תמלל את הקטע הזה.");
      article.querySelector("ol.outputs").before(empty);
      return { main: article.querySelector("ol.outputs"), more: article.querySelector("details.more"),
        items, homes: items.map((li) => li.parentElement), empty };
    });
    const models = new Map();
    clips.forEach((c) => c.items.forEach((li) => {
      if (!models.has(li.dataset.run)) models.set(li.dataset.run, { name: li.dataset.name, order: +li.dataset.order });
    }));
    const bar = document.createElement("div");
    bar.className = "controls sample-controls";
    const sortLabel = document.createElement("label");
    sortLabel.textContent = tr("מיון לפי") + " ";
    const sortSelect = document.createElement("select");
    sortSelect.add(new Option(tr("דירוג כללי"), "rank"));
    sortSelect.add(new Option(tr("מספר השגיאות"), "errors"));
    sortLabel.append(sortSelect);
    const pick = document.createElement("details");
    pick.className = "pick";
    const summary = document.createElement("summary");
    const menu = document.createElement("div");
    menu.className = "pick-menu";
    const clear = document.createElement("button");
    clear.type = "button"; clear.className = "pick-clear"; clear.textContent = tr("כל המודלים");
    menu.append(clear);
    const boxes = Array.from(models.entries()).sort((a, b) => a[1].order - b[1].order).map(([run, m]) => {
      const label = document.createElement("label"), box = document.createElement("input"), name = document.createElement("bdi");
      box.type = "checkbox"; box.value = run; name.textContent = m.name;
      label.append(box, name); menu.append(label);
      return box;
    });
    pick.append(summary, menu);
    bar.append(pick, sortLabel);
    (sampleList.previousElementSibling?.classList.contains("tabs") ? sampleList.previousElementSibling : sampleList).before(bar);

    function applySamples() {
      const chosen = new Set(boxes.filter((b) => b.checked).map((b) => b.value));
      const byErrors = sortSelect.value === "errors";
      summary.textContent = chosen.size ? tr("בחירת מודלים: {n} נבחרו", { n: chosen.size }) : tr("בחירת מודלים: כל המודלים");
      clips.forEach((c) => {
        if (!chosen.size && !byErrors) {
          c.items.forEach((li, i) => { li.hidden = false; c.homes[i].append(li); });
          if (c.more) c.more.hidden = false;
          c.empty.hidden = true;
          return;
        }
        const list = c.items.slice().sort((a, b) =>
          (byErrors ? a.dataset.errors - b.dataset.errors : 0) || a.dataset.order - b.dataset.order);
        list.forEach((li) => { li.hidden = chosen.size > 0 && !chosen.has(li.dataset.run); c.main.append(li); });
        if (c.more) c.more.hidden = true;
        c.empty.hidden = list.some((li) => !li.hidden);
      });
    }
    boxes.forEach((b) => b.addEventListener("change", applySamples));
    sortSelect.addEventListener("change", applySamples);
    clear.addEventListener("click", () => { boxes.forEach((b) => { b.checked = false; }); applySamples(); });
    document.addEventListener("click", (ev) => { if (pick.open && !pick.contains(ev.target)) pick.open = false; });
    applySamples();
  }

  // ---- scatter charts: WER against price (under the main table) and against latency (above the latency table)
  const SVG = "http://www.w3.org/2000/svg";
  const ySelect = document.getElementById("y-axis");
  const showOpen = document.getElementById("show-open");
  ySelect.add(new Option(tr("ממוצע כל מערכי הבדיקה"), "avg"));
  data.columns.forEach((c) => ySelect.add(new Option(c.name, c.label)));
  ySelect.addEventListener("change", drawChart);
  showOpen.addEventListener("change", drawChart);

  const X_TITLES = {
    price: tr("מחיר לשעת הקלטה ($, סולם לוגריתמי) ← זול יותר"),
    finalize: tr("שניות מסוף הדיבור עד התמלול הסופי, חציון ← מהיר יותר"),
  };

  // The price chart: Y is the chosen set or the mean. An open model has no price; with the box ticked it stands at 0.
  const priceChart = {
    axis: "price",
    box: document.getElementById("scatter"),
    legend: document.getElementById("chart-legend"),
    yLabel: () => ySelect.value,
    x: (row) => {
      if (typeof row.usd_per_hour === "number" && row.usd_per_hour > 0) return row.usd_per_hour;
      return showOpen.checked && row.category === "open" ? 0 : null;
    },
    question: () => (showOpen.checked
      ? tr("השוואת שירותי תמלול מסחריים לפי מחיר לשעת הקלטה ושיעור השגיאות. עלות ההפעלה של מודלים פתוחים תלויה בתשתית המחשוב, והם מוצגים כאן במחיר אפס, בלי עלות המחשוב.")
      : tr("השוואת שירותי תמלול מסחריים לפי מחיר לשעת הקלטה ושיעור השגיאות. עלות ההפעלה של מודלים פתוחים תלויה בתשתית המחשוב; אפשר להציג אותם במחיר אפס.")),
    questionBox: document.getElementById("chart-question"),
    setName: () => "",
  };

  // The latency chart: X comes from the set chosen above the latency table, and Y from the same set, or from the
  // active set that replaces it when it is legacy (data-wer on the option).
  const rtOption = () => rtSet.options[rtSet.selectedIndex];
  const rtChart = rtSet && document.getElementById("rt-scatter") ? {
    axis: "finalize",
    box: document.getElementById("rt-scatter"),
    legend: document.getElementById("rt-legend"),
    yLabel: () => rtOption()?.dataset.wer || "",
    x: (row) => (row.timing[rtSet.value] || {}).finalize,
    setName: () => rtOption()?.textContent.split(" · ")[0] || "",
    yName: () => (rtOption()?.dataset.wer !== rtSet.value ? rtOption()?.dataset.werName || "" : ""),
  } : null;

  function drawChart() {
    drawScatter(priceChart);
    if (rtChart) drawScatter(rtChart);
  }

  function el(name, attrs, parent, text) {
    const node = document.createElementNS(SVG, name);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (text !== undefined) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }

  function niceTicks(lo, hi, n) {
    const step0 = (hi - lo) / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= step0);
    const ticks = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(+t.toFixed(10));
    return ticks;
  }

  // Names short enough to sit next to a point: without parenthesised parts, unless two would then be the same.
  // "זמן אמת" marks a real-time model, as in the dot plot.
  // In the latency chart every model is real-time, so the mark is left out.
  function shortNames(rows, markLive = true) {
    // A real-time version keeps a short mark, so it does not take the name of its batch version.
    const bare = rows.map((r) => r.name.replace(/\s*\((real-time|streaming)\)/, markLive ? " · " + tr("זמן אמת") : "").replace(/\s*\([^)]*\)/g, "").trim());
    return new Map(rows.map((r, i) => [r, bare.filter((b) => b === bare[i]).length > 1 ? r.name : bare[i]]));
  }

  function drawScatter(c) {
    const axis = c.axis, box = c.box, yLabel = c.yLabel();
    if (c.questionBox) c.questionBox.textContent = c.question();
    const points = data.rows
      .filter((r) => visible(r.category, r.mode, r.name))
      .map((r) => ({ r, x: c.x(r), y: yLabel === "avg" ? r.avg : r.wer[yLabel] }))
      .filter((p) => typeof p.x === "number" && typeof p.y === "number");

    c.legend.textContent = "";
    Object.keys(CAT_NAMES).filter((k) => points.some((p) => p.r.category === k)).forEach((k) => {
      const li = document.createElement("li");
      li.className = "cat-" + k;
      li.innerHTML = '<span class="key" aria-hidden="true"></span>';
      li.append(CAT_NAMES[k]);
      c.legend.append(li);
    });

    box.textContent = "";
    const W = 860, H = 520, m = { top: 20, right: 24, bottom: 56, left: 64 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": tr("גרף פיזור של דיוק מול {x}", { x: X_TITLES[axis] }) }, box);
    svg.setAttribute("direction", "ltr");
    const pw = W - m.left - m.right, ph = H - m.top - m.bottom;

    if (!points.length) {
      el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty-msg", direction: DIR }, svg,
        tr("אין עדיין מודלים עם נתונים לשני הצירים האלה."));
      return;
    }

    const log = axis === "price";
    const setName = c.setName();
    // A log axis has no 0: free models get a band of their own at the left edge, cut off from the scale.
    const ZERO_BAND = 56;
    const zeroBand = log && points.some((p) => p.x === 0) ? ZERO_BAND : 0;
    const scaled = points.filter((p) => !log || p.x > 0);
    const xs = scaled.map((p) => (log ? Math.log10(p.x) : p.x));
    let x0 = xs.length ? Math.min(...xs) : -1, x1 = xs.length ? Math.max(...xs) : 0;
    if (x0 === x1) { x0 -= 0.5; x1 += 0.5; }
    const xpad = (x1 - x0) * 0.08; x0 -= xpad; x1 += xpad;
    if (!log) x0 = Math.max(0, x0);
    // WER does not start at zero: the empty band below the best model would squeeze the labelled points together.
    const ys = points.map((p) => p.y), ymin = Math.min(...ys), ymax = Math.max(...ys);
    const ypad = Math.max((ymax - ymin) * 0.12, 0.01);
    const y0 = Math.max(0, Math.floor((ymin - ypad) * 50) / 50), y1 = ymax + ypad;
    const sx = (v) => (log && v === 0
      ? m.left + zeroBand / 2
      : m.left + zeroBand + ((log ? Math.log10(v) : v) - x0) / (x1 - x0) * (pw - zeroBand));
    const sy = (v) => m.top + ph - (v - y0) / (y1 - y0) * ph;

    const grid = el("g", { class: "grid" }, svg), axes = el("g", { class: "axis" }, svg);
    niceTicks(y0, y1, 5).forEach((t) => {
      el("line", { x1: m.left, x2: W - m.right, y1: sy(t), y2: sy(t) }, grid);
      el("text", { x: m.left - 8, y: sy(t) + 4, "text-anchor": "end" }, axes, +(t * 100).toFixed(6) + "%");
    });
    const xticks = log
      ? [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30].filter((t) => Math.log10(t) >= x0 && Math.log10(t) <= x1)
      : niceTicks(x0, x1, 6);
    xticks.forEach((t) => {
      el("line", { x1: sx(t), x2: sx(t), y1: m.top, y2: m.top + ph }, grid);
      el("text", { x: sx(t), y: m.top + ph + 18, "text-anchor": "middle" }, axes, (log ? "$" : "") + t);
    });
    if (zeroBand) {
      el("text", { x: sx(0), y: m.top + ph + 18, "text-anchor": "middle" }, axes, "$0");
      const bx = m.left + zeroBand, by = m.top + ph;
      el("line", { class: "axis-break", x1: bx, x2: bx, y1: m.top, y2: by }, grid);
      el("path", { class: "axis-break-mark", d: `M${bx - 7},${by + 6} l6,-12 M${bx - 1},${by + 6} l6,-12` }, axes);
    }
    el("text", { x: m.left + pw / 2, y: H - 12, "text-anchor": "middle", class: "axis-title", direction: DIR }, svg, X_TITLES[axis] + (!setName ? "" : " · " + setName));
    el("text", { x: 16, y: m.top + ph / 2, "text-anchor": "middle", class: "axis-title", direction: DIR,
      transform: `rotate(-90 16 ${m.top + ph / 2})` }, svg, tr("WER, באחוזים{set} ← מדויק יותר", { set: c.yName?.() ? " · " + c.yName() : "" }));
    // Starts just right of the free-models band, whichever way the text runs.
    el("text", { x: m.left + zeroBand + 8, y: m.top + ph - 8, class: "better", direction: DIR, "text-anchor": DIR === "rtl" ? "end" : "start" }, svg,
      tr("↙ כאן הטובים ביותר"));

    // Best-so-far line: the models no other model beats on both axes.
    const sorted = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
    const frontier = [];
    sorted.forEach((p) => { if (!frontier.length || p.y < frontier[frontier.length - 1].y) frontier.push(p); });
    if (frontier.length > 1) {
      el("polyline", { class: "frontier", points: frontier.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ") }, svg);
    }

    const onFrontier = new Set(frontier);
    const names = shortNames(points.map((p) => p.r), axis === "price");
    points.forEach((p) => {
      const g = el("g", {}, svg);
      el("circle", { class: "pt " + p.r.category, cx: sx(p.x), cy: sy(p.y), r: 6 }, g);
      const xText = axis !== "price" ? tr("{n} שניות", { n: p.x.toFixed(2) })
        : p.x === 0 ? tr("$0, בלי עלות המחשוב") : tr("${n} לשעת הקלטה", { n: p.x.toFixed(2) });
      el("title", {}, g, `${p.r.name} · ${CAT_NAMES[p.r.category]}\nWER ${(p.y * 100).toFixed(1)}% · ${xText}`);
      p.cx = sx(p.x); p.cy = sy(p.y);
    });

    // Every point gets its name where it hits no other point or label: right, left, above, below, then the corners.
    // The best-so-far models go first, then the more accurate. A name with no room is left out; the point keeps its
    // tooltip.
    const taken = points.map((p) => ({ x0: p.cx - 7, x1: p.cx + 7, y0: p.cy - 7, y1: p.cy + 7, p }));
    taken.push({ x0: m.left + zeroBand, x1: m.left + zeroBand + 150, y0: m.top + ph - 24, y1: m.top + ph });  // the "best" note
    points.slice()
      .sort((a, b) => onFrontier.has(b) - onFrontier.has(a) || a.y - b.y)
      .forEach((p) => {
        const label = el("text", { class: "lbl" + (onFrontier.has(p) ? " lead" : "") }, svg, names.get(p.r));
        const w = label.getComputedTextLength();
        const spot = [
          [p.cx + 9, p.cy + 4], [p.cx - 9 - w, p.cy + 4], [p.cx - w / 2, p.cy - 10], [p.cx - w / 2, p.cy + 18],
          [p.cx + 7, p.cy - 8], [p.cx - 7 - w, p.cy - 8], [p.cx + 7, p.cy + 16], [p.cx - 7 - w, p.cy + 16],
        ]
          .map(([x, y]) => ({ x0: x, x1: x + w, y0: y - 10, y1: y + 3, y }))
          .find((s) => s.x0 > m.left && s.x1 < W - 4 && s.y0 > 0 && s.y1 < m.top + ph
            && !taken.some((o) => o.p !== p && s.x0 < o.x1 && s.x1 > o.x0 && s.y0 < o.y1 && s.y1 > o.y0));
        if (!spot) { label.remove(); return; }
        label.setAttribute("x", spot.x0);
        label.setAttribute("y", spot.y);
        taken.push(spot);
      });
  }

  // ---- dot plot: one column per model, one mark per test set. There are too many sets to give each a colour, so the
  // marks are alike, the chosen set is highlighted and the tooltip names them all.
  const orderSelect = document.getElementById("dots-order");
  const dotsBox = document.getElementById("dots-scroll");
  const dotsTip = document.getElementById("dots-tip");
  const OVER = 0.4;  // marks above this sit on the top edge with their value above, so a few failures don't squash the rest
  const pct = (v) => (v * 100).toFixed(1);

  function setMark(x, y, parent) {
    return el("circle", { cx: x, cy: y, r: 4.5, class: "mark" }, parent);
  }
  function shortName(name) {
    const rt = /\((real-time|streaming)\)/.test(name);
    let s = name.replace(/\s*\((real-time|streaming|requested as [^)]*)\)/g, "").replace(/^.*\//, "").replace(/^ivrit-ai Whisper /, "ivrit-ai ");
    if (s.length > 36) s = s.slice(0, 35) + "…";
    return s + (rt ? " · " + tr("זמן אמת") : "");
  }

  orderSelect.add(new Option(tr("דירוג Elo"), "elo"));
  orderSelect.add(new Option(tr("ממוצע כל מערכי הבדיקה"), "avg"));
  data.columns.forEach((c) => orderSelect.add(new Option(c.name, c.label)));

  function drawDots() {
    const sets = data.columns, order = orderSelect.value;
    // Lower first for WER; for Elo, higher is better, so it sorts on minus the rating.
    const value = (r) => (order === "elo" ? (typeof r.elo === "number" ? -r.elo : null) : order === "avg" ? r.avg : r.wer[order]);
    const highlight = order !== "elo" && order !== "avg" ? order : null;  // the one set to bring forward
    const models = data.rows
      .filter((r) => visible(r.category, r.mode, r.name) && sets.some((c) => c.label in r.wer))
      .sort((a, b) => (value(a) ?? Infinity) - (value(b) ?? Infinity) || 0);

    dotsTip.hidden = true;
    dotsBox.textContent = "";
    if (!models.length) {
      const p = document.createElement("p");
      p.className = "muted"; p.dir = DIR; p.style.padding = "1rem"; p.textContent = tr("אין מודלים שמתאימים לסינון.");
      dotsBox.append(p);
      return;
    }

    const all = models.flatMap((r) => sets.map((c) => r.wer[c.label]).filter((v) => typeof v === "number"));
    const top = Math.max(...all);
    const yMax = top > OVER ? OVER : Math.max(0.05, Math.ceil(top / 0.05) * 0.05);
    const overCount = Math.max(...models.map((r) => sets.filter((c) => r.wer[c.label] > yMax + 1e-9).length));
    const m = { top: 14 + overCount * 12, right: 10, left: 100, bottom: 192 };
    const ph = 430, H = m.top + ph + m.bottom;
    const colW = Math.min(64, Math.max(23, (dotsBox.clientWidth - m.left - m.right) / models.length));
    const W = Math.max(dotsBox.clientWidth, m.left + m.right + colW * models.length);
    const plotRight = m.left + colW * models.length;
    const sy = (v) => m.top + ph - (v / yMax) * ph;
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: 0, direction: "ltr",
      "aria-label": tr("שיעור השגיאות של כל מודל בכל מערך בדיקה. אותם מספרים מופיעים בטבלה שמעל. החצים ימינה ושמאלה עוברים בין מודלים.") }, dotsBox);

    // Drawn in layers: column hit areas (highlight), then grid, then marks.
    const hits = el("g", {}, svg), grid = el("g", { class: "grid" }, svg), marks = el("g", {}, svg);
    for (let t = 0; t <= yMax + 1e-9; t += 0.05) {
      el("line", { x1: m.left, x2: plotRight, y1: sy(t), y2: sy(t) }, grid);
      el("text", { class: "tick", x: m.left - 8, y: sy(t) + 4, "text-anchor": "end" }, svg, Math.round(t * 100) + "%");
    }
    if (overCount) {
      el("text", { class: "tick", x: m.left - 8, y: m.top - 8, "text-anchor": "end" }, svg, tr("▲ מעל {n}%", { n: Math.round(yMax * 100) }));
    }
    el("text", { x: 18, y: m.top + ph / 2, "text-anchor": "middle", class: "axis-title", direction: DIR,
      transform: `rotate(-90 18 ${m.top + ph / 2})` }, svg, tr("WER (נמוך יותר עדיף)"));

    const spread = Math.min(3.2, (colW - 14) / Math.max(1, sets.length - 1));
    const groups = models.map((r, i) => {
      const cx = m.left + colW * (i + 0.5);
      const partial = r.avg === null;
      const g = el("g", { class: "col" + (partial ? " partial" : "") }, marks);
      const hitG = el("g", { class: "col" }, hits);
      el("rect", { class: "hit", x: cx - colW / 2, y: 0, width: colW, height: m.top + ph + 8 }, hitG);
      const vals = sets.map((c) => r.wer[c.label]).filter((v) => typeof v === "number");
      const lo = Math.min(...vals), hi = Math.min(yMax, Math.max(...vals));
      if (lo < hi) el("line", { class: "stem", x1: cx, x2: cx, y1: sy(lo), y2: sy(hi) }, g);
      let over = 0;
      // The highlighted set is drawn last, on top.
      sets.map((c, k) => [c, k]).sort((a, b) => (a[0].label === highlight) - (b[0].label === highlight)).forEach(([c, k]) => {
        const v = r.wer[c.label];
        if (typeof v !== "number") return;
        const dim = highlight !== null && highlight !== c.label;
        const x = cx + (k - (sets.length - 1) / 2) * spread;
        let mark;
        if (v > yMax + 1e-9) {
          // On the top edge as a triangle, the value above the plot; the tooltip has the exact number.
          const y = sy(yMax);
          mark = el("path", { class: "mark", d: `M${x - 5},${y + 4} L${x + 5},${y + 4} L${x},${y - 5} Z` }, g);
          el("text", { class: "over-val" + (dim ? " dim" : ""), x: cx, y: m.top - 8 - 12 * over++, "text-anchor": "middle" }, g, Math.round(v * 100));
        } else {
          mark = setMark(x, sy(v), g);
        }
        mark.classList.toggle("dim", dim);
        mark.classList.toggle("on", highlight === c.label);
      });
      if (!partial && r.avg <= yMax) {
        const half = Math.min(13, colW / 2 - 3);
        const line = el("line", { class: "mean", x1: cx - half, x2: cx + half, y1: sy(r.avg), y2: sy(r.avg) }, g);
        line.classList.toggle("dim", highlight !== null);
      }
      const ly = m.top + ph + 16;
      el("text", { class: "model", x: cx + 4, y: ly, "text-anchor": "end", transform: `rotate(-55 ${cx + 4} ${ly})` }, g, shortName(r.name));
      return [g, hitG];
    });

    let active = -1, keyScroll = false;
    function activate(i) {
      if (i === active) return;
      if (active >= 0) groups[active].forEach((g) => g.classList.remove("active"));
      active = i;
      dotsTip.hidden = i < 0;
      if (i < 0) return;
      groups[i].forEach((g) => g.classList.add("active"));
      const r = models[i];
      dotsTip.textContent = "";
      const name = document.createElement("strong");
      name.dir = "auto"; name.textContent = r.name;
      const sub = document.createElement("span");
      sub.className = "muted"; sub.textContent = CAT_NAMES[r.category] + (r.mode === "realtime" ? " · " + tr("זמן אמת") : "");
      const dl = document.createElement("dl");
      const add = (label, v, on) => {
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = label; dd.textContent = typeof v === "number" ? pct(v) + "%" : "—";
        dt.classList.toggle("on", on);
        dl.append(dt, dd);
      };
      sets.forEach((c) => add(c.name, r.wer[c.label], c.label === order));
      add(tr("ממוצע"), r.avg, order === "avg");
      const rankDt = document.createElement("dt"), rankDd = document.createElement("dd");
      rankDt.textContent = "Elo"; rankDd.textContent = typeof r.elo === "number" ? r.elo.toFixed(0) : "—";
      rankDt.classList.toggle("on", order === "elo");
      dl.append(rankDt, rankDd);
      dotsTip.append(name, sub, dl);
      const x = m.left + colW * (i + 0.5) - dotsBox.scrollLeft, w = dotsTip.offsetWidth, frame = dotsBox.clientWidth;
      const left = x + colW / 2 + 8 + w <= frame ? x + colW / 2 + 8 : x - colW / 2 - 8 - w;
      dotsTip.style.left = Math.max(0, Math.min(left, frame - w)) + "px";
      dotsTip.style.top = m.top + 8 + "px";
    }
    svg.addEventListener("pointermove", (ev) => {
      const box = svg.getBoundingClientRect();
      const i = Math.floor((ev.clientX - box.left - m.left) / colW);
      activate(i >= 0 && i < models.length && ev.clientY - box.top < m.top + ph + 30 ? i : -1);
    });
    svg.addEventListener("pointerleave", () => activate(-1));
    svg.addEventListener("blur", () => activate(-1));
    svg.addEventListener("keydown", (ev) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
      if (!step) return;
      ev.preventDefault();
      const i = Math.max(0, Math.min(models.length - 1, active + step));
      const x = m.left + colW * i;
      if (x < dotsBox.scrollLeft + m.left || x + colW > dotsBox.scrollLeft + dotsBox.clientWidth) {
        const before = dotsBox.scrollLeft;
        dotsBox.scrollLeft = x - dotsBox.clientWidth / 2;
        keyScroll = dotsBox.scrollLeft !== before;  // its scroll event comes later and must not close the tooltip
      }
      activate(i);
    });
    dotsBox.onscroll = () => { if (keyScroll) keyScroll = false; else activate(-1); };
  }
  orderSelect.addEventListener("change", drawDots);
  renumber();
  drawDots();
  let dotsWidth = dotsBox.clientWidth;
  new ResizeObserver(() => {
    if (dotsBox.clientWidth !== dotsWidth) { dotsWidth = dotsBox.clientWidth; requestAnimationFrame(drawDots); }
  }).observe(dotsBox);

  drawChart();
})();
