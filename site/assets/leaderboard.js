// Sorting, filtering and the scatter chart. The table is complete without this script.
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("lb-data").textContent);
  const table = document.getElementById("lb");
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows).filter((r) => r.dataset.cat);
  const CAT_NAMES = { open: "קוד פתוח", commercial: "מסחרי", "audio-llm": "מודל שפה עם אודיו" };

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
      renumber();
    });
  });

  // ---- filters, shared by the table, the slices tables and the chart
  const catBoxes = Array.from(document.querySelectorAll(".cat-filter"));
  const rtOnly = document.getElementById("rt-only");
  const search = document.getElementById("q");
  const legacy = document.getElementById("show-legacy");

  function visible(cat, mode, name) {
    const cats = catBoxes.filter((b) => b.checked).map((b) => b.value);
    const q = (search.value || "").trim().toLowerCase();
    return cats.includes(cat) && (!rtOnly.checked || mode === "realtime") && (!q || name.toLowerCase().includes(q));
  }

  function renumber() {
    let n = 0;
    rows.forEach((r) => { if (!r.hidden) r.cells[0].textContent = ++n; });
  }

  function applyFilters() {
    rows.forEach((r) => {
      r.hidden = !visible(r.dataset.cat, r.dataset.mode, r.querySelector(".model-name").textContent);
    });
    document.querySelectorAll("table.slices tbody tr, .outputs li").forEach((r) => {
      if (r.dataset.cat) r.hidden = !catBoxes.find((b) => b.value === r.dataset.cat)?.checked;
    });
    renumber();
    drawChart();
  }
  catBoxes.forEach((b) => b.addEventListener("change", applyFilters));
  rtOnly.addEventListener("change", () => {
    if (rtOnly.checked && xSelect.value === "price") xSelect.value = "first_final";
    applyFilters();
  });
  search.addEventListener("input", applyFilters);
  if (legacy) legacy.addEventListener("change", () => document.body.classList.toggle("show-legacy", legacy.checked));

  // ---- chart
  const xSelect = document.getElementById("x-axis");
  const ySelect = document.getElementById("y-axis");
  const box = document.getElementById("scatter");
  const SVG = "http://www.w3.org/2000/svg";

  const avgOption = new Option("ממוצע על כל הסטים", "avg");
  ySelect.add(avgOption);
  data.columns.filter((c) => c.status === "active").forEach((c) => ySelect.add(new Option(c.name, c.label)));
  xSelect.addEventListener("change", drawChart);
  ySelect.addEventListener("change", drawChart);

  const X_TITLES = {
    price: "מחיר מחירון לשעת אודיו ($, סולם לוגריתמי)",
    first_final: "חציון זמן מתחילת הדיבור עד טקסט סופי ראשון (שניות)",
    finalize: "חציון המתנה לטקסט אחרי סוף הדיבור, קטעים קצרים (שניות)",
  };

  function mean(values) {
    const v = values.filter((x) => typeof x === "number");
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
  }

  function xValue(row, axis, yLabel) {
    if (axis === "price") return row.usd_per_hour;
    const labels = yLabel === "avg" ? Object.keys(row.timing) : [yLabel];
    return mean(labels.map((l) => row.timing[l] && row.timing[l][axis]));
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
    el("text", { x: m.left + pw / 2, y: H - 12, "text-anchor": "middle", class: "axis-title", direction: "rtl" }, svg, X_TITLES[axis]);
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
      if (labelled.has(p) || points.length <= 12) {
        const label = el("text", { class: "lbl", x: sx(p.x) + 9, y: sy(p.y) + 4 }, g, p.r.name);
        if (sx(p.x) + 9 + label.getComputedTextLength() > W - 4) {  // no room on the right: put it on the left
          label.setAttribute("x", sx(p.x) - 9);
          label.setAttribute("text-anchor", "end");
        }
      }
    });
  }

  const legend = document.createElement("ul");
  legend.className = "legend";
  Object.entries(CAT_NAMES).forEach(([k, v]) => {
    const li = document.createElement("li");
    li.className = k; li.textContent = v; legend.appendChild(li);
  });
  box.after(legend);
  drawChart();
})();
