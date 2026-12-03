// Research page: filter the paper list by topic and by words (li data-topic, data-text). Without it, all papers show.
(function () {
  var items = Array.prototype.slice.call(document.querySelectorAll(".papers li"));
  var controls = Array.prototype.slice.call(document.querySelectorAll(".filters [data-key]"));
  var count = document.querySelector(".filters .count");
  if (!items.length) return;
  function filter() {
    var shown = 0;
    items.forEach(function (li) {
      var ok = controls.every(function (c) {
        var want = c.value.trim().toLowerCase();
        if (!want) return true;
        if (c.dataset.key === "text") {
          return want.split(/\s+/).every(function (w) { return li.dataset.text.indexOf(w) >= 0; });
        }
        return li.dataset.topic.toLowerCase() === want;
      });
      li.hidden = !ok;
      if (ok) shown++;
    });
    count.textContent = shown === items.length ? "" : shown + " of " + items.length;
  }
  controls.forEach(function (c) { c.addEventListener("input", filter); });
})();
