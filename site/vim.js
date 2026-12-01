// Code tab: show the read-only vim (iframe) only when /vim/ answers ok. While it is locked (no password yet) or down,
// the iframe stays hidden and the static file listing below it is the code view.
(function () {
  var frame = document.querySelector("iframe.vim");
  if (!frame) return;
  fetch("/vim/").then(function (response) {
    if (response.ok) {
      frame.src = frame.getAttribute("data-src");
      frame.hidden = false;
    }
  }).catch(function () {});
})();
