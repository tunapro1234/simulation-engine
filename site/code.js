// Code tab: shows the file named in the address (#path), fetched from code/<commit>/<path>.html (written by
// site/browser.py). Files of the experiment's own folder come from a newer commit (data-own-commit).
(function () {
  var pane = document.getElementById("file"), tree = document.getElementById("tree");
  if (!pane) return;
  if (window.matchMedia("(min-width: 861px)").matches) tree.open = true;  // on phones the tree starts closed
  function show() {
    var path = decodeURIComponent(location.hash.slice(1)) || pane.dataset.first;
    var own = path.indexOf(pane.dataset.own) === 0;
    var commit = own ? pane.dataset.ownCommit : pane.dataset.commit;
    tree.querySelectorAll("a").forEach(function (a) {
      var on = a.getAttribute("href") === "#" + path;
      a.classList.toggle("on", on);
      for (var d = a.closest("details"); on && d !== tree; d = d.parentElement.closest("details")) d.open = true;
    });
    fetch("code/" + commit + "/" + path + ".html").then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.text();
    }).then(function (html) {
      pane.innerHTML = "<h3></h3>" + html;
      pane.firstChild.textContent = path;
    }).catch(function () {
      pane.innerHTML = '<p class="note">This file is not shown (binary, too large, or not in this commit).</p>';
    });
  }
  window.addEventListener("hashchange", show);
  show();
})();
