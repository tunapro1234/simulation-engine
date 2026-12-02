// Search box in the main header: filters experiments by any text (name, method, changed variable, hypothesis, verdict, abstract).
// Reads search.json (written by site/build.py); Enter opens the first match.
(function () {
  var box = document.getElementById("q"), hits = document.getElementById("hits"), items = [];
  if (!box) return;
  fetch("search.json").then(function (r) { return r.json(); }).then(function (j) { items = j; });
  var esc = function (s) { return s.replace(/[&<>"]/g, function (c) { return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]; }); };
  box.addEventListener("input", function () {
    var words = box.value.toLowerCase().split(/\s+/).filter(Boolean);
    var found = items.filter(function (x) { return words.every(function (w) { return x.text.indexOf(w) >= 0; }); });
    hits.innerHTML = found.slice(0, 8).map(function (x) {
      return '<a href="' + esc(x.href) + '"><b>' + esc(x.title) + "</b><small>" + esc(x.sub) + "</small></a>";
    }).join("") || '<p class="note">No experiment matches.</p>';
    hits.hidden = !words.length;
  });
  box.form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var a = hits.querySelector("a");
    if (a) location.href = a.href;
  });
  document.addEventListener("click", function (ev) { if (!box.form.contains(ev.target)) hits.hidden = true; });
})();

// Experiment pages: the list on the left scrolls inside itself (style.css); open it at the current experiment.
(function () {
  document.querySelectorAll(".side").forEach(function (side) {
    var on = side.querySelector("a.on");
    var show = function () {  // positions on screen, not offsetTop: the box is not always the link's offsetParent
      if (on) side.scrollTop += on.getBoundingClientRect().top - side.getBoundingClientRect().top - side.clientHeight / 3;
    };
    show();
    var details = side.closest("details");  // phones: the list is collapsed until opened
    if (details) details.addEventListener("toggle", show);
  });
})();
