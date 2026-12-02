// Home tree as a canvas (Tuna, 2 Dec; CONTRACT, Home): drag to pan, wheel or pinch to zoom around the pointer,
// + / − / fit buttons, a dot grid that moves with the tree. Only the SVG viewBox changes; nodes stay links.
// Without this file the static tree shows as before (sideways scroll on narrow screens).
(function () {
  var box = document.querySelector(".canvas");
  if (!box) return;
  var svg = box.querySelector("svg");
  var all = svg.viewBox.baseVal;
  var tree = { x: all.x, y: all.y, w: all.width, h: all.height };  // the whole tree, in SVG units
  var GRID = 24, PAD = 24;
  var view = { x: 0, y: 0, s: 1 };  // top-left corner in SVG units, s = screen pixels per SVG unit
  var smallest = 0.2, touched = false;
  box.classList.add("live");
  box.closest("section").classList.add("canvas-on");
  svg.removeAttribute("style");  // the static tree's min-width

  function rect() { return box.getBoundingClientRect(); }
  function draw() {
    var r = rect();
    svg.setAttribute("viewBox", [view.x, view.y, r.width / view.s, r.height / view.s].join(" "));
    var g = GRID * view.s;
    while (g < 12) g *= 2;  // zoomed far out: fewer dots, not a grey haze
    box.style.backgroundSize = g + "px " + g + "px";
    box.style.backgroundPosition = -view.x * view.s + "px " + -view.y * view.s + "px";
  }
  function fit() {
    var r = rect();
    view.s = Math.min((r.width - 2 * PAD) / tree.w, (r.height - 2 * PAD) / tree.h, 1.2);
    smallest = Math.min(0.2, view.s * 0.6);
    view.x = tree.x - (r.width / view.s - tree.w) / 2;
    view.y = tree.y - (r.height / view.s - tree.h) / 2;
    draw();
  }
  function opening() {  // phones (narrow canvas): a readable 0.7 with the root in view, not a fit at ~0.2; desktop: fit
    fit();
    var r = rect(), root = svg.querySelector(".node.accent rect");
    if (r.width >= 640 || view.s >= 0.6 || !root) return;
    var b = root.getBBox();
    view.s = 0.7;
    view.x = b.x - PAD / view.s;
    view.y = b.y + b.height / 2 - r.height / 2 / view.s;
    draw();
  }
  function zoom(factor, px, py) {  // px, py: the point on the canvas (pixels) that stays where it is
    var s = Math.min(4, Math.max(smallest, view.s * factor));
    view.x += px / view.s - px / s;
    view.y += py / view.s - py / s;
    view.s = s;
    touched = true;
    draw();
  }

  // Buttons (made here, so the static tree has none).
  var bar = document.createElement("div");
  bar.className = "zoom";
  [["+", "Zoom in", function () { var r = rect(); zoom(1.4, r.width / 2, r.height / 2); }],
   ["−", "Zoom out", function () { var r = rect(); zoom(1 / 1.4, r.width / 2, r.height / 2); }],
   ["fit", "Show the whole tree", function () { touched = false; fit(); }]].forEach(function (b) {
    var button = document.createElement("button");
    button.type = "button";
    button.textContent = b[0];
    button.title = b[1];
    button.setAttribute("aria-label", b[1]);
    button.addEventListener("click", b[2]);
    bar.appendChild(button);
  });
  box.appendChild(bar);

  // Drag and pinch: one code path for mouse, pen and touch (pointer events).
  var pointers = {}, last = null, start = null, moved = false;
  function local(e) { var r = rect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }
  function state() {  // centre and spread of the pointers that are down
    var ps = Object.keys(pointers).map(function (k) { return pointers[k]; });
    if (!ps.length) return null;
    var x = 0, y = 0;
    ps.forEach(function (p) { x += p.x / ps.length; y += p.y / ps.length; });
    var d = ps.length > 1 ? Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y) : 0;
    return { x: x, y: y, d: d };
  }
  box.addEventListener("pointerdown", function (e) {
    if (e.button !== 0 || e.target.closest(".zoom")) return;
    pointers[e.pointerId] = local(e);
    last = start = state();
    if (Object.keys(pointers).length > 1) moved = true;  // a pinch is never a click
    else moved = false;
  });
  box.addEventListener("pointermove", function (e) {
    if (!(e.pointerId in pointers)) return;
    pointers[e.pointerId] = local(e);
    var now = state();
    if (!moved && Math.hypot(now.x - start.x, now.y - start.y) < 5) return;
    if (!moved) {
      moved = true;
      Object.keys(pointers).forEach(function (id) { try { box.setPointerCapture(+id); } catch (err) {} });
      box.classList.add("dragging");
    }
    view.x -= (now.x - last.x) / view.s;
    view.y -= (now.y - last.y) / view.s;
    touched = true;
    if (now.d && last.d) zoom(now.d / last.d, now.x, now.y);
    else draw();
    last = now;
  });
  function up(e) {
    delete pointers[e.pointerId];
    last = state();
    if (!last) box.classList.remove("dragging");
  }
  box.addEventListener("pointerup", up);
  box.addEventListener("pointercancel", up);
  box.addEventListener("click", function (e) {  // a drag that ends on a node does not open it
    if (moved) { e.preventDefault(); e.stopPropagation(); moved = false; }
  }, true);
  box.addEventListener("dragstart", function (e) { e.preventDefault(); });
  box.addEventListener("wheel", function (e) {
    e.preventDefault();
    var p = local(e), step = e.deltaMode ? e.deltaY * 33 : e.deltaY;
    zoom(Math.exp(-step * (e.ctrlKey ? 0.01 : 0.002)), p.x, p.y);  // ctrlKey: a trackpad pinch
  }, { passive: false });

  // Starts fitted (phones: readable, root in view); on resize again until the reader has moved it.
  opening();
  new ResizeObserver(function () { if (touched) draw(); else opening(); }).observe(box);
})();
