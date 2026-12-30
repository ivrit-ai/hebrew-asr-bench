// Sorting the results table of the OCR page. The page is complete without this script.
(function () {
  "use strict";
  document.querySelectorAll(".ocr-table").forEach((table) => {
    const tbody = table.tBodies[0];
    table.querySelectorAll("th.ds button").forEach((button) => {
      button.addEventListener("click", () => {
        const th = button.closest("th");
        const col = th.cellIndex;
        const dir = th.getAttribute("aria-sort") === "ascending" ? -1 : 1;
        table.querySelectorAll("th[aria-sort]").forEach((h) => h.removeAttribute("aria-sort"));
        th.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
        // Empty cells stay last in both directions.
        const value = (row) => parseFloat(row.cells[col].dataset.v);
        Array.from(tbody.rows)
          .sort((a, b) => {
            const va = value(a), vb = value(b);
            if (Number.isNaN(va) || Number.isNaN(vb)) return Number.isNaN(va) - Number.isNaN(vb);
            return dir * (va - vb);
          })
          .forEach((row) => tbody.appendChild(row));
      });
    });
  });
})();
