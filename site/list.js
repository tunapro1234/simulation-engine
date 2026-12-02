// Experiments page (Tuna, 2 Dec): filter the table by the selects and the text box, sort by clicking a column header,
// show or hide columns under "columns" (th data-default="1": shown at first).
// Rows carry data-<key> for the selects and data-text (the words of the header search); cells carry data-v to sort by.
// Without this file the full table shows, newest first.
(function () {
  var table = document.querySelector(".list table");
  if (!table) return;
  var body = table.tBodies[0], rows = Array.prototype.slice.call(body.rows);
  var controls = Array.prototype.slice.call(document.querySelectorAll(".filters [data-key]"));
  var count = document.querySelector(".filters .count");

  function filter() {
    var shown = 0;
    rows.forEach(function (row) {
      var ok = controls.every(function (c) {
        var want = c.value.trim().toLowerCase();
        if (!want) return true;
        if (c.dataset.key === "text") {
          return want.split(/\s+/).every(function (w) { return row.dataset.text.indexOf(w) >= 0; });
        }
        return row.dataset[c.dataset.key].toLowerCase() === want;
      });
      row.hidden = !ok;
      if (ok) shown++;
    });
    count.textContent = shown === rows.length ? "" : shown + " of " + rows.length;
  }
  controls.forEach(function (c) { c.addEventListener("input", filter); });

  function value(row, i) {  // a number when the cell holds one, else its text; empty cells sort last
    var cell = row.cells[i], v = cell.dataset.v !== undefined ? cell.dataset.v : cell.textContent.trim();
    var n = Number(v);  // not parseFloat: the date "2026-12-02-1530" would read as 2026
    return v === "" ? null : (isNaN(n) || cell.dataset.v === undefined ? v.toLowerCase() : n);
  }
  var sorted = { column: 0, up: false };  // the build writes newest first: date, descending
  Array.prototype.forEach.call(table.tHead.rows[0].cells, function (th, i) {
    th.tabIndex = 0;
    th.title = "Sort by " + th.textContent;
    function sort() {
      sorted.up = sorted.column === i ? !sorted.up : true;
      sorted.column = i;
      rows.sort(function (a, b) {
        var x = value(a, i), y = value(b, i);
        if (x === null || y === null) return (x === null) - (y === null);
        return (x < y ? -1 : x > y ? 1 : 0) * (sorted.up ? 1 : -1);
      });
      rows.forEach(function (row) { body.appendChild(row); });
      Array.prototype.forEach.call(table.tHead.rows[0].cells, function (h) { h.classList.remove("up", "down"); });
      th.classList.add(sorted.up ? "up" : "down");
    }
    th.addEventListener("click", sort);
    th.addEventListener("keydown", function (e) { if (e.key === "Enter") sort(); });
  });
  // Columns: one tick box per header; a hidden column hides its cell in every row.
  var heads = Array.prototype.slice.call(table.tHead.rows[0].cells), ticks = document.querySelector(".columns .ticks");
  function columns() {
    var off = heads.map(function (th, i) { return !ticks.children[i].firstChild.checked; });
    Array.prototype.forEach.call(table.rows, function (row) {
      Array.prototype.forEach.call(row.cells, function (c, i) { c.style.display = off[i] ? "none" : ""; });
    });
  }
  heads.forEach(function (th) {
    var label = document.createElement("label"), box = document.createElement("input");
    box.type = "checkbox";
    box.checked = th.dataset.default === "1";
    box.addEventListener("change", columns);
    label.appendChild(box);
    label.appendChild(document.createTextNode(" " + th.textContent));
    ticks.appendChild(label);
  });
  columns();
  filter();
})();
