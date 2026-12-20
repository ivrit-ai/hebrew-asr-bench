// Sorting, filtering, example tabs, the dot plot and the scatter chart. The ranking, the examples and both tables
// are complete without this script.
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("lb-data").textContent);
  const table = document.getElementById("lb");
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows).filter((r) => r.dataset.cat);
  const CAT_NAMES = { open: "קוד פתוח", commercial: "מסחרי", "audio-llm": "מודל שפה" };

  // ---- ranking: the marked model, at first the leader, and the models the test cannot tell apart from it
  document.querySelectorAll(".rk-table").forEach((group) => {
    const items = Array.from(group.querySelectorAll(".rk-list li"));
    group.addEventListener("click", (ev) => {
      const chosen = ev.target.closest(".rk-list li");
      if (!chosen) return;
      const same = new Set(chosen.dataset.same.split(" ").map(Number));
      items.forEach((li, i) => {
        li.classList.toggle("on", li === chosen);
        li.classList.toggle("same", li !== chosen && same.has(i));
        li.querySelector(".rk-name").setAttribute("aria-pressed", li === chosen);
      });
    });
  });

  let sortedBy = table.querySelector("th.avg").cellIndex;

  // ---- sorting: WER and price ascending first, empty cells always last
  table.querySelectorAll("th.ds button").forEach((button) => {
    button.addEventListener("click", () => {
      const th = button.closest("th");
      const col = th.cellIndex;
      const dir = th.getAttribute("aria-sort") === "ascending" ? -1 : 1;
      table.querySelectorAll("th[aria-sort]").forEach((h) => h.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
      rows.sort((a, b) => {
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
      r.cells[0].textContent = r.cells[sortedBy].dataset.v === "" ? "" : ++place;
    });
    count.textContent = n === rows.length ? `${n} מודלים` : `${n} מתוך ${rows.length} מודלים`;
  }

  function applyFilters() {
    rows.forEach((r) => { r.hidden = !visible(r.dataset.cat, r.dataset.mode, r.querySelector(".model-name").textContent); });
    document.querySelectorAll("table.slices tbody tr").forEach((r) => { r.hidden = !visible(r.dataset.cat, r.dataset.mode, r.cells[0].textContent); });
    renumber();
    drawDots();
    drawChart();
  }
  radios.forEach((r) => r.addEventListener("change", () => {
    if (picked("mode") === "realtime" && xSelect.value === "price") xSelect.value = "first_final";
    if (picked("mode") === "batch") xSelect.value = "price";
    applyFilters();
  }));
  search.addEventListener("input", applyFilters);

  // ---- real-time table: one tbody per test set
  const rtSet = document.getElementById("rt-set");
  if (rtSet) {
    const pick = () => document.querySelectorAll("#rt-table tbody").forEach((b) => { b.hidden = b.dataset.set !== rtSet.value; });
    rtSet.addEventListener("change", pick);
    pick();
  }

  // ---- example clips: tabs (without the script they are listed one after the other)
  const sampleList = document.getElementById("sample-list");
  if (sampleList && sampleList.children.length > 1) {
    const panels = Array.from(sampleList.children);
    const bar = document.createElement("div");
    bar.className = "tabs"; bar.setAttribute("role", "tablist"); bar.setAttribute("aria-label", "דוגמאות");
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
      const step = { ArrowLeft: 1, ArrowRight: -1 }[ev.key];  // right to left page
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
      empty.className = "muted small"; empty.hidden = true; empty.textContent = "אף אחד מהמודלים שנבחרו לא תמלל את הקטע הזה.";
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
    sortLabel.textContent = "סדר ";
    const sortSelect = document.createElement("select");
    sortSelect.add(new Option("לפי הדירוג", "rank"));
    sortSelect.add(new Option("מהכי פחות שגיאות להכי הרבה", "errors"));
    sortLabel.append(sortSelect);
    const pick = document.createElement("details");
    pick.className = "pick";
    const summary = document.createElement("summary");
    const menu = document.createElement("div");
    menu.className = "pick-menu";
    const clear = document.createElement("button");
    clear.type = "button"; clear.className = "pick-clear"; clear.textContent = "כל המודלים";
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
      summary.textContent = chosen.size ? `מודלים: ${chosen.size} נבחרו` : "מודלים: כולם";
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

  // ---- chart
  const xSelect = document.getElementById("x-axis");
  const ySelect = document.getElementById("y-axis");
  const box = document.getElementById("scatter");
  const SVG = "http://www.w3.org/2000/svg";

  const avgOption = new Option("ממוצע על כל הסטים", "avg");
  ySelect.add(avgOption);
  data.columns.forEach((c) => ySelect.add(new Option(c.name, c.label)));
  xSelect.addEventListener("change", drawChart);
  ySelect.addEventListener("change", drawChart);

  const X_TITLES = {
    price: "מחיר מחירון לשעת אודיו ($, סולם לוגריתמי)",
    first_final: "חציון זמן מתחילת הדיבור עד טקסט סופי ראשון (שניות)",
    finalize: "חציון המתנה לטקסט אחרי סוף הדיבור, קטעים קצרים (שניות)",
  };

  // The set to take latency from: the chosen one, or the default if it has none (a set scored from another's run).
  function timingSet(label) {
    return data.rows.some((r) => r.timing[label]) ? label : data.timing_set;
  }

  function xValue(row, axis, yLabel) {
    if (axis === "price") return row.usd_per_hour;
    // Latency depends on clip length, so it always comes from one set, like the real-time table's default.
    const t = row.timing[timingSet(yLabel)];
    return t ? t[axis] : null;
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

  function drawChart() {
    const axis = xSelect.value, yLabel = ySelect.value;
    const points = data.rows
      .filter((r) => visible(r.category, r.mode, r.name))
      .map((r) => ({ r, x: xValue(r, axis, yLabel), y: yLabel === "avg" ? r.avg : r.wer[yLabel] }))
      .filter((p) => typeof p.x === "number" && typeof p.y === "number" && (axis !== "price" || p.x > 0));

    box.textContent = "";
    const W = 760, H = 440, m = { top: 20, right: 24, bottom: 56, left: 64 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "גרף פיזור של דיוק מול " + X_TITLES[axis] }, box);
    svg.setAttribute("direction", "ltr");
    const pw = W - m.left - m.right, ph = H - m.top - m.bottom;

    if (!points.length) {
      el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty-msg", direction: "rtl" }, svg,
        "אין עדיין מודלים עם נתונים לשני הצירים האלה.");
      return;
    }

    const log = axis === "price";
    const setName = timingSet(yLabel) === data.timing_set ? data.timing_set_name : data.columns.find((c) => c.label === yLabel)?.name;
    const xs = points.map((p) => (log ? Math.log10(p.x) : p.x));
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    if (x0 === x1) { x0 -= 0.5; x1 += 0.5; }
    const xpad = (x1 - x0) * 0.08; x0 -= xpad; x1 += xpad;
    if (!log) x0 = Math.max(0, x0);
    const y1 = Math.max(...points.map((p) => p.y)) * 1.1, y0 = 0;
    const sx = (v) => m.left + ((log ? Math.log10(v) : v) - x0) / (x1 - x0) * pw;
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
    el("text", { x: m.left + pw / 2, y: H - 12, "text-anchor": "middle", class: "axis-title", direction: "rtl" }, svg, X_TITLES[axis] + (log || !setName ? "" : " · " + setName));
    el("text", { x: 16, y: m.top + ph / 2, "text-anchor": "middle", class: "axis-title", direction: "rtl",
      transform: `rotate(-90 16 ${m.top + ph / 2})` }, svg, "WER (נמוך יותר עדיף)");

    // Best-so-far line: the models no other model beats on both axes.
    const sorted = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
    const frontier = [];
    sorted.forEach((p) => { if (!frontier.length || p.y < frontier[frontier.length - 1].y) frontier.push(p); });
    if (frontier.length > 1) {
      el("polyline", { class: "frontier", points: frontier.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ") }, svg);
    }

    const labelled = new Set(frontier);
    points.forEach((p) => {
      const g = el("g", {}, svg);
      el("circle", { class: "pt " + p.r.category, cx: sx(p.x), cy: sy(p.y), r: 6 }, g);
      const xText = axis === "price" ? "$" + p.x.toFixed(2) + " לשעה" : p.x.toFixed(2) + " שניות";
      el("title", {}, g, `${p.r.name} · ${CAT_NAMES[p.r.category]}\nWER ${(p.y * 100).toFixed(1)}% · ${xText}`);
      p.cx = sx(p.x); p.cy = sy(p.y);
    });

    // Labels go right, left, above or below their point, wherever they hit no other point or label. One with no room
    // is left out; its point still has the tooltip.
    const taken = points.map((p) => ({ p, x0: p.cx - 7, x1: p.cx + 7, y0: p.cy - 7, y1: p.cy + 7 }));
    points.filter((p) => labelled.has(p) || points.length <= 12)
      .sort((a, b) => labelled.has(b) - labelled.has(a))
      .forEach((p) => {
        const label = el("text", { class: "lbl" }, svg, p.r.name);
        const w = label.getComputedTextLength();
        const spot = [[p.cx + 10, p.cy + 4], [p.cx - 10 - w, p.cy + 4], [p.cx - w / 2, p.cy - 11], [p.cx - w / 2, p.cy + 19]]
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
    return s + (rt ? " · RT" : "");
  }

  orderSelect.add(new Option("דירוג ממוצע", "rank"));
  orderSelect.add(new Option("ממוצע על כל הסטים", "avg"));
  data.columns.forEach((c) => orderSelect.add(new Option(c.name, c.label)));

  function drawDots() {
    const sets = data.columns, order = orderSelect.value;
    const value = (r) => (order === "rank" ? r.rank : order === "avg" ? r.avg : r.wer[order]);
    const highlight = order !== "rank" && order !== "avg" ? order : null;  // the one set to bring forward
    const models = data.rows
      .filter((r) => visible(r.category, r.mode, r.name) && sets.some((c) => c.label in r.wer))
      .sort((a, b) => (value(a) ?? Infinity) - (value(b) ?? Infinity) || 0);

    dotsTip.hidden = true;
    dotsBox.textContent = "";
    if (!models.length) {
      const p = document.createElement("p");
      p.className = "muted"; p.dir = "rtl"; p.style.padding = "1rem"; p.textContent = "אין מודלים שמתאימים לסינון.";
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
      "aria-label": "WER של כל מודל בכל סט בדיקה. אותם מספרים מופיעים בטבלה שמעל. חצים ימינה ושמאלה עוברים בין מודלים." }, dotsBox);

    // Drawn in layers: column hit areas (highlight), then grid, then marks.
    const hits = el("g", {}, svg), grid = el("g", { class: "grid" }, svg), marks = el("g", {}, svg);
    for (let t = 0; t <= yMax + 1e-9; t += 0.05) {
      el("line", { x1: m.left, x2: plotRight, y1: sy(t), y2: sy(t) }, grid);
      el("text", { class: "tick", x: m.left - 8, y: sy(t) + 4, "text-anchor": "end" }, svg, Math.round(t * 100) + "%");
    }
    if (overCount) {
      el("text", { class: "tick", x: m.left - 8, y: m.top - 8, "text-anchor": "end" }, svg, `▲ מעל ${Math.round(yMax * 100)}%`);
    }
    el("text", { x: 18, y: m.top + ph / 2, "text-anchor": "middle", class: "axis-title", direction: "rtl",
      transform: `rotate(-90 18 ${m.top + ph / 2})` }, svg, "WER (נמוך יותר עדיף)");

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
      sub.className = "muted"; sub.textContent = CAT_NAMES[r.category] + (r.mode === "realtime" ? " · זמן אמת" : "");
      const dl = document.createElement("dl");
      const add = (label, v, on) => {
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = label; dd.textContent = typeof v === "number" ? pct(v) + "%" : "—";
        dt.classList.toggle("on", on);
        dl.append(dt, dd);
      };
      sets.forEach((c) => add(c.name, r.wer[c.label], c.label === order));
      add("ממוצע", r.avg, order === "avg");
      const rankDt = document.createElement("dt"), rankDd = document.createElement("dd");
      rankDt.textContent = "דירוג ממוצע"; rankDd.textContent = typeof r.rank === "number" ? r.rank.toFixed(1) : "—";
      rankDt.classList.toggle("on", order === "rank");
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

  const legend = document.createElement("ul");
  legend.className = "legend";
  Object.entries(CAT_NAMES).forEach(([k, v]) => {
    const li = document.createElement("li");
    li.className = k; li.textContent = v; legend.appendChild(li);
  });
  box.after(legend);
  drawChart();
})();
